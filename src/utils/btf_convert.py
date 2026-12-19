"""# MỚI (BTF2TIF, 2026-11-26): streaming BigTIFF (.btf) -> pyramidal tiled TIFF (.tif).

Why: a single-level RGB BigTIFF (e.g. a 10x ``*_tissue_image.btf``) is opened by
OpenSlide's ``generic-tiff`` driver as ONE level, so stage 02's thumbnail has to
decode the whole level 0 and raises ``DecodeBudgetExceeded``
(docs/qc/2026-11-25_btf_to_tif/check_rgb.json). This module writes the same
level-0 samples plus a reduced-resolution pyramid that OpenSlide reads.

Invariants (contract tests: tests/test_btf_to_tif.py):
  * Level 0 == the source's decoded samples (dtype, shape, values), stored
    losslessly. Proof: a SHA-256 over every tile's valid region (tile-major,
    C order) computed while writing and recomputed from the published file.
  * Level k+1 = 2x2 box mean of level k, rounded half up in integer
    arithmetic; a partial edge block averages its valid pixels only; size
    ceil(w/2) x ceil(h/2); the pyramid stops once the longest side fits in one
    tile. Levels are top-level IFDs (NewSubfileType=1): OpenSlide ignores
    SubIFD pyramids.
  * Physical pixel size: OME ``Pixels@PhysicalSizeX/Y`` (+unit), else TIFF
    XResolution in inch/cm finer than 20 um/px (coarser is print DPI and is
    ignored -- the 03b source-QC rule). Written per level in px/cm so
    ``openslide.mpp-x`` reports it. Uncalibrated sources stay uncalibrated
    (ResolutionUnit NONE). The 10x sources carry 96-DPI INCH tags that
    OpenSlide reads as 264.58 um/px; their outputs carry the OME value.
  * Never materialises a full raster: bounded windows (tile rows x column
    chunks); reduced levels pass through temporary raw rasters inside the
    private staging folder, deleted before publication.
  * Publication: ``artifact_transactions.atomic_output`` (staging on the same
    volume, validator before ``os.replace``, create-only or SHA-256 CAS).
  * Scope: ONE logical RGB uint8 plane stored losslessly. OME channel stacks
    (IF), multi-plane, non-RGB, >8-bit and lossy (JPEG, JPEG 2000, WebP,
    JPEG XL) sources are rejected; no channel or colour policy is applied here.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from src.utils.artifact_transactions import atomic_output, atomic_write_json, file_sha256

CONVERTER_VERSION = "1"
SIDECAR_KIND = "btf2tif_conversion"
SIDECAR_SUFFIX = ".btf2tif.json"
SOFTWARE = "he-patch-pipeline btf2tif/1"
DESCRIPTION = ("he-patch-pipeline btf2tif v1: level 0 = lossless copy of the source plane; "
               "reduced levels = 2x2 mean, round half up")
PIXEL_DIGEST_RULE = "sha256 over each tile's valid region, tile-major order, C order, little-endian samples"
PYRAMID_RULE = "2x2 box mean, round half up, integer arithmetic; partial edge blocks average valid pixels only"
DEFAULT_TILE = 512
DEFAULT_WINDOW_BUDGET = 128 * 1024 * 1024
COMPRESSIONS = ("none", "deflate", "lzw", "zstd")
BIGTIFF_MODES = ("auto", "always", "never")
THUMBNAIL_PROBE_SIZE = 2048  # stage 02 DEFAULT_THUMB_MAX_SIZE

_CLASSIC_TIFF_LIMIT = 2**32 - 2**26          # bytes; margin for IFDs and tile tables
_DISK_MARGIN = 64 * 1024 * 1024
_PRINT_DPI_UM_PER_PX = 20.0                   # == 03b _SOURCE_QC_PRINT_DPI_UM_PER_PX
_UNIT_TO_UM = {"µm": 1.0, "μm": 1.0, "um": 1.0, "micron": 1.0, "microns": 1.0, "micrometer": 1.0,
               "nm": 1e-3, "mm": 1e3, "cm": 1e4, "m": 1e6}
_OME_XML_MAX_BYTES = 4 * 1024 * 1024          # == registry_probe.OME_XML_MAX_BYTES
# TIFF Compression codes whose decode is exact.
_LOSSLESS_CODES = {1: "none", 5: "lzw", 8: "adobe_deflate", 32946: "deflate", 32773: "packbits",
                   34925: "lzma", 50000: "zstd"}
_OUTPUT_CODES = {"none": 1, "deflate": 8, "lzw": 5, "zstd": 50000}
_PREDICTOR = {"none": False, "deflate": True, "lzw": True, "zstd": False}


class ConversionError(Exception):
    """Conversion did not produce an output; ``status`` is a short outcome code (never a path)."""

    def __init__(self, status: str, detail: str = "") -> None:
        super().__init__(f"{status}: {detail}" if detail else status)
        self.status = status
        self.detail = detail


class ConversionRejected(ConversionError):
    """The source is outside the converter's scope."""


class ConversionBlocked(ConversionError):
    """A precondition (existing output, disk space, TIFF size) stops the conversion."""


@dataclass(frozen=True)
class SourceFacts:
    """Metadata of the source plane (no pixel was decoded to obtain it)."""

    width: int
    height: int
    samples: int
    dtype: str
    tiled: bool
    segment: tuple[int, int]
    compression: str
    is_ome: bool
    is_bigtiff: bool
    pages: int
    um_per_px: tuple[float, float] | None
    um_source: str


# --------------------------------------------------------------------------- probing


def _plane_kind(tf: Any) -> tuple[str, str]:
    """Logical planes, mirroring slide_reader._TifffileBackend._plane_analysis (metadata only)."""
    if tf.is_ome and tf.series and tf.series[0].kind == "ome":
        first = tf.series[0]
        sizes = dict(zip(first.axes, first.shape))
        main = (int(sizes.get("Y", 0)), int(sizes.get("X", 0)))
        for other in tf.series[1:]:
            other_sizes = dict(zip(other.axes, other.shape))
            if not (int(other_sizes.get("Y", 0)) < main[0] and int(other_sizes.get("X", 0)) < main[1]):
                return "multi_series", f"OME file with {len(tf.series)} comparable series"
        if int(sizes.get("C", 1)) > 1:
            return "ome_channels", f"OME SizeC={int(sizes['C'])} axes={first.axes}"
        if int(sizes.get("Z", 1)) > 1 or int(sizes.get("T", 1)) > 1:
            return "plane_selection", f"OME axes {first.axes} shape {tuple(first.shape)}"
        return "single", "OME single plane"
    for flag in ("is_imagej", "is_shaped"):
        if getattr(tf, flag, False) and tf.series:
            first = tf.series[0]
            if any(int(n) > 1 for axis, n in zip(first.axes, first.shape) if axis in "CZTQ"):
                return "plane_selection", f"declared axes {first.axes}"
    head = tf.pages[0].keyframe
    dims = (int(head.imagelength), int(head.imagewidth))
    full = 0
    for index in range(len(tf.pages)):
        layout = getattr(tf.pages[index], "keyframe", tf.pages[index])
        if getattr(layout, "is_reduced", False) or getattr(layout, "is_mask", False):
            continue
        if (int(layout.imagelength), int(layout.imagewidth)) == dims:
            full += 1
            if full > 1:
                return "multi_page", "several full-resolution pages"
    return "single", "single full-resolution page"


def _ome_um_per_px(description: str) -> tuple[float, float] | None:
    """OME ``Pixels@PhysicalSizeX/Y`` in micrometres (default unit um), else None."""
    if not description or len(description.encode("utf-8", "surrogatepass")) > _OME_XML_MAX_BYTES:
        return None
    import xml.etree.ElementTree as ElementTree

    try:
        root = ElementTree.fromstring(description)
    except ElementTree.ParseError:
        return None
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] != "Pixels":
            continue
        values = []
        for axis in ("X", "Y"):
            raw = element.get(f"PhysicalSize{axis}")
            factor = _UNIT_TO_UM.get(element.get(f"PhysicalSize{axis}Unit") or "µm")
            try:
                size = None if raw is None or factor is None else float(raw) * factor
            except ValueError:
                size = None
            values.append(size if size is not None and math.isfinite(size) and size > 0 else None)
        if values[0] is None:
            return None
        return values[0], values[1] if values[1] is not None else values[0]
    return None


def _tag_um_per_px(page: Any) -> tuple[tuple[float, float] | None, str]:
    """TIFF XResolution/YResolution with ResolutionUnit inch or cm; print DPI is ignored."""
    tags = page.tags
    xres, yres, unit = tags.get("XResolution"), tags.get("YResolution"), tags.get("ResolutionUnit")
    if xres is None:
        return None, "no calibration"
    unit_value = int(unit.value) if unit is not None else 2  # TIFF default unit: inch
    if unit_value not in (2, 3):
        return None, "no calibration (ResolutionUnit NONE)"
    per_um = 25400.0 if unit_value == 2 else 10000.0
    sizes = []
    for tag in (xres, yres if yres is not None else xres):
        numerator, denominator = tag.value
        if not numerator or not denominator:
            return None, "no calibration"
        sizes.append(per_um * denominator / numerator)
    name = "inch" if unit_value == 2 else "cm"
    if max(sizes) > _PRINT_DPI_UM_PER_PX:
        return None, f"TIFF resolution/{name} ignored (print DPI)"
    return (sizes[0], sizes[1]), f"TIFF resolution/{name}"


def _enum_name(value: Any) -> str:
    """tifffile exposes some tags as enums and others (e.g. 1-sample planarconfig) as plain ints."""
    return str(getattr(value, "name", value))


def probe_source(path: str | Path) -> SourceFacts:
    """Classify the source from metadata only; raise ConversionRejected outside the scope."""
    import tifffile

    path = Path(path)
    with path.open("rb") as handle:
        magic = handle.read(4)
    if magic not in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        raise ConversionRejected("rejected:not_tiff", "no TIFF/BigTIFF magic bytes")
    try:
        tf = tifffile.TiffFile(path)
    except Exception as exc:  # noqa: BLE001 - untrusted header boundary
        raise ConversionRejected("rejected:corrupt", type(exc).__name__) from exc
    with tf:
        try:
            if not tf.pages:
                raise ConversionRejected("rejected:corrupt", "no pages")
            kind, reason = _plane_kind(tf)
            page = tf.pages[0].keyframe
        except ConversionError:
            raise
        except Exception as exc:  # noqa: BLE001 - untrusted header boundary
            raise ConversionRejected("rejected:corrupt", type(exc).__name__) from exc
        if kind != "single":
            raise ConversionRejected(f"rejected:{kind}", reason)
        code = int(page.compression)  # before the layout: JPEG RGB is usually stored as YCbCr
        if code not in _LOSSLESS_CODES:
            raise ConversionRejected("rejected:lossy_source", f"compression={_enum_name(page.compression)}")
        layout = (f"photometric={_enum_name(page.photometric)} samples={page.samplesperpixel} "
                  f"bits={page.bitspersample} dtype={page.dtype} planar={_enum_name(page.planarconfig)}")
        if (int(page.photometric) != 2 or int(page.samplesperpixel) != 3 or int(page.bitspersample) != 8
                or np.dtype(page.dtype) != np.uint8 or int(page.planarconfig) != 1
                or tuple(page.extrasamples) or int(page.imagedepth) != 1):
            raise ConversionRejected("rejected:not_rgb8", layout)
        width, height = int(page.imagewidth), int(page.imagelength)
        if width <= 0 or height <= 0:
            raise ConversionRejected("rejected:corrupt", "empty image")
        calibration = _ome_um_per_px(tf.pages[0].description or "") if tf.is_ome else None
        source = "OME PhysicalSize" if calibration else ""
        if calibration is None:
            calibration, source = _tag_um_per_px(tf.pages[0])
        segment = ((int(page.tilelength), int(page.tilewidth)) if page.is_tiled
                   else (min(height, int(page.rowsperstrip)), width))
        return SourceFacts(width=width, height=height, samples=3, dtype="uint8", tiled=bool(page.is_tiled),
                           segment=segment, compression=_LOSSLESS_CODES[code], is_ome=bool(tf.is_ome),
                           is_bigtiff=bool(tf.is_bigtiff), pages=len(tf.pages), um_per_px=calibration,
                           um_source=source)


# --------------------------------------------------------------------------- pyramid math


def plan_levels(width: int, height: int, tile: int) -> list[tuple[int, int]]:
    """Level sizes (width, height): ceil halves until the longest side fits in one tile."""
    levels = [(int(width), int(height))]
    while max(levels[-1]) > tile:
        w, h = levels[-1]
        levels.append(((w + 1) // 2, (h + 1) // 2))
    return levels


def mean2x2(block: np.ndarray) -> np.ndarray:
    """2x2 box mean, round half up, over the valid pixels of each block (contract formula).

    out[i, j] = (sum + n // 2) // n with n in {1, 2, 4} the number of block[2i:2i+2, 2j:2j+2]
    pixels inside the window; exact integer arithmetic, dtype preserved.
    """
    if block.ndim != 3:
        raise ValueError("block must be (rows, cols, samples)")
    rows, cols, _ = block.shape
    accumulator = np.uint32 if block.dtype.itemsize <= 2 else np.uint64
    total = block[0::2, 0::2].astype(accumulator)
    count = np.ones(total.shape[:2] + (1,), dtype=accumulator)
    half_rows, half_cols = rows // 2, cols // 2
    if half_cols:
        total[:, :half_cols] += block[0::2, 1::2]
        count[:, :half_cols] += 1
    if half_rows:
        total[:half_rows] += block[1::2, 0::2]
        count[:half_rows] += 1
    if half_rows and half_cols:
        total[:half_rows, :half_cols] += block[1::2, 1::2]
        count[:half_rows, :half_cols] += 1
    return ((total + count // 2) // count).astype(block.dtype)


def _chunk_width(width: int, tile: int, pixel_bytes: int, budget: int) -> int:
    """Columns per window: the full width when one tile row fits the budget, else whole tiles."""
    if tile * width * pixel_bytes <= budget:
        return width
    return min(width, max(1, budget // (tile * tile * pixel_bytes)) * tile)


def estimate_bytes(levels: list[tuple[int, int]], tile: int, pixel_bytes: int) -> dict[str, int]:
    """Uncompressed worst case: padded tiles of every level, and the two largest temp rasters."""
    output = sum(math.ceil(w / tile) * math.ceil(h / tile) * tile * tile * pixel_bytes for w, h in levels)
    output += sum(math.ceil(w / tile) * math.ceil(h / tile) * 16 for w, h in levels) + 1024 * len(levels)
    raw = [w * h * pixel_bytes for w, h in levels[1:]]
    temp = max((raw[i] + (raw[i + 1] if i + 1 < len(raw) else 0) for i in range(len(raw))), default=0)
    return {"output": output, "temp": temp}


# --------------------------------------------------------------------------- bounded I/O


class _RawRaster:
    """Row-major temporary raster of one reduced level on disk; bounded reads and writes."""

    def __init__(self, path: Path, width: int, height: int, samples: int, dtype: Any) -> None:
        self.path, self.width, self.height, self.samples = path, width, height, samples
        self.dtype = np.dtype(dtype)
        self.pixel_bytes = samples * self.dtype.itemsize
        self._handle = path.open("x+b")
        self._handle.truncate(width * height * self.pixel_bytes)

    def write_block(self, y: int, x: int, block: np.ndarray) -> None:
        data = np.ascontiguousarray(block, dtype=self.dtype)
        rows, cols = data.shape[:2]
        if y + rows > self.height or x + cols > self.width:
            raise ValueError("block outside the reduced level")
        row_bytes = self.width * self.pixel_bytes
        if x == 0 and cols == self.width:
            self._handle.seek(y * row_bytes)
            self._handle.write(memoryview(data).cast("B"))
            return
        for row in range(rows):
            self._handle.seek((y + row) * row_bytes + x * self.pixel_bytes)
            self._handle.write(memoryview(data[row]).cast("B"))

    def read_window(self, y: int, x: int, rows: int, cols: int) -> np.ndarray:
        out = np.empty((rows, cols, self.samples), dtype=self.dtype)
        row_bytes = self.width * self.pixel_bytes
        targets = ([(y * row_bytes, memoryview(out).cast("B"))] if x == 0 and cols == self.width else
                   [((y + row) * row_bytes + x * self.pixel_bytes, memoryview(out[row]).cast("B"))
                    for row in range(rows)])
        for offset, view in targets:
            self._handle.seek(offset)
            if self._handle.readinto(view) != len(view):
                raise ConversionError("error:temp_raster", "short read")
        return out

    def discard(self) -> None:
        if not self._handle.closed:
            self._handle.close()
        self.path.unlink(missing_ok=True)


class _SourceWindows:
    """Level-0 windows through the pipeline reader (tifffile backend, decode budget enforced)."""

    def __init__(self, path: Path, facts: SourceFacts, read_budget: int) -> None:
        from src.utils.slide_reader import SlideReader

        self._facts = facts
        self._reader: Any = SlideReader(path, max_decode_bytes=read_budget, backend_priority=("tifffile",))

    def read_window(self, y: int, x: int, rows: int, cols: int) -> np.ndarray:
        window = self._reader.read_window(x, y, cols, rows)
        if window.shape != (rows, cols, self._facts.samples) or window.dtype != np.dtype(self._facts.dtype):
            raise ConversionError("error:decode", f"window shape {window.shape} dtype {window.dtype}")
        return window

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()
            self._reader = None


def _level_tiles(read: Callable[[int, int, int, int], np.ndarray], width: int, height: int, tile: int,
                 chunk: int, digest: Any, reduced: _RawRaster | None) -> Iterator[np.ndarray]:
    """Tiles of one level in TIFF storage order (row-major); feeds the next level's 2x2 mean."""
    little = sys.byteorder == "little"
    for y in range(0, height, tile):
        for x in range(0, width, chunk):
            window = read(y, x, min(tile, height - y), min(chunk, width - x))
            if reduced is not None:
                reduced.write_block(y // 2, x // 2, mean2x2(window))
            for offset in range(0, window.shape[1], tile):
                piece = np.ascontiguousarray(window[:, offset:offset + tile])
                digest.update(memoryview(piece if little else piece.byteswap()).cast("B"))
                yield piece
            del window


def _write_pyramid(candidate: Path, source: Path, facts: SourceFacts, levels: list[tuple[int, int]], *,
                   tile: int, compression: str, bigtiff: bool, window_budget: int,
                   progress: Callable[[str], None] | None) -> list[str]:
    """Write every level into ``candidate``; return the per-level pixel digests."""
    import tifffile

    pixel_bytes = facts.samples * np.dtype(facts.dtype).itemsize
    digests = [hashlib.sha256() for _ in levels]
    rasters: list[_RawRaster | None] = [None] * len(levels)
    reader = _SourceWindows(source, facts, max(512 * 1024 * 1024, 2 * window_budget + 64 * 1024 * 1024))
    resolution = None if facts.um_per_px is None else (1e4 / facts.um_per_px[0], 1e4 / facts.um_per_px[1])
    try:
        with tifffile.TiffWriter(candidate, bigtiff=bigtiff) as writer:
            for index, (width, height) in enumerate(levels):
                if index + 1 < len(levels):
                    rasters[index + 1] = _RawRaster(candidate.parent / f"level{index + 1}.raw",
                                                    *levels[index + 1], facts.samples, facts.dtype)
                read = reader.read_window if index == 0 else rasters[index].read_window  # type: ignore[union-attr]
                options: dict[str, Any] = dict(
                    shape=(height, width, facts.samples), dtype=facts.dtype, tile=(tile, tile),
                    photometric="rgb", planarconfig="contig", compression=_OUTPUT_CODES[compression],
                    subfiletype=0 if index == 0 else 1, software=SOFTWARE, metadata=None)
                if _PREDICTOR[compression]:
                    options["predictor"] = True
                if index == 0:
                    options["description"] = DESCRIPTION
                if resolution is not None:
                    options.update(resolution=(resolution[0] * width / levels[0][0],
                                               resolution[1] * height / levels[0][1]),
                                   resolutionunit="CENTIMETER")
                chunk = _chunk_width(width, tile, pixel_bytes, window_budget)
                writer.write(_level_tiles(read, width, height, tile, chunk, digests[index],
                                          rasters[index + 1] if index + 1 < len(levels) else None), **options)
                if index == 0:
                    reader.close()
                else:
                    rasters[index].discard()  # type: ignore[union-attr]
                    rasters[index] = None
                if progress is not None:
                    progress(f"level {index + 1}/{len(levels)} written ({width}x{height})")
    finally:
        reader.close()
        for raster in rasters:
            if raster is not None:
                raster.discard()
    return [digest.hexdigest() for digest in digests]


# --------------------------------------------------------------------------- verification


def verify_published(path: str | Path, levels: list[tuple[int, int]], digests: list[str] | None, *,
                     tile: int, compression: str, um_per_px: tuple[float, float] | None) -> dict[str, Any]:
    """Re-read the file: structure, pixel digests, OpenSlide levels/mpp, stage-02 thumbnail budget."""
    import tifffile

    path = Path(path)
    little = sys.byteorder == "little"
    with tifffile.TiffFile(path) as tf:
        if len(tf.pages) != len(levels):
            raise ConversionError("error:verify", f"{len(tf.pages)} pages for {len(levels)} levels")
        for index, (width, height) in enumerate(levels):
            page = tf.pages[index]
            shape = (int(page.imagewidth), int(page.imagelength))
            if (shape != (width, height) or not page.is_tiled or (page.tilelength, page.tilewidth) != (tile, tile)
                    or int(page.samplesperpixel) != 3 or np.dtype(page.dtype) != np.uint8
                    or int(page.photometric) != 2 or int(page.compression) != _OUTPUT_CODES[compression]
                    or int(page.subfiletype) != (0 if index == 0 else 1)):
                raise ConversionError("error:verify", f"level {index} layout differs from the plan")
            if digests is None:
                continue
            digest, across = hashlib.sha256(), math.ceil(width / tile)
            handle = tf.filehandle
            for segment in range(len(page.dataoffsets)):
                handle.seek(page.dataoffsets[segment])
                data = page.decode(handle.read(page.databytecounts[segment]), segment)[0]
                data = data[0] if data.ndim == 4 else data
                row, col = divmod(segment, across)
                piece = np.ascontiguousarray(data[:min(tile, height - row * tile), :min(tile, width - col * tile)])
                digest.update(memoryview(piece if little else piece.byteswap()).cast("B"))
            if digest.hexdigest() != digests[index]:
                raise ConversionError("error:verify", f"level {index} pixel digest differs")
    result: dict[str, Any] = {"layout": True, "pixels": digests is not None}
    try:
        import openslide
    except (ImportError, OSError):
        openslide = None
    if openslide is None:
        result["openslide"] = "unavailable"
    else:
        vendor = openslide.OpenSlide.detect_format(str(path))
        if vendor != "generic-tiff":
            raise ConversionError("error:verify", f"OpenSlide vendor {vendor}")
        with openslide.OpenSlide(str(path)) as slide:
            dims = [tuple(int(v) for v in d) for d in slide.level_dimensions]
            mpp = slide.properties.get("openslide.mpp-x")
        if dims != [tuple(level) for level in levels]:
            raise ConversionError("error:verify", "OpenSlide level dimensions differ")
        if um_per_px is not None and (mpp is None or not math.isclose(float(mpp), um_per_px[0], rel_tol=1e-5)):
            raise ConversionError("error:verify", "OpenSlide mpp differs from the source calibration")
        if um_per_px is None and mpp is not None:
            # OpenSlide also reads INCH tags; an uncalibrated source must not gain a calibration.
            raise ConversionError("error:verify", "OpenSlide reports a calibration the source does not have")
        result["openslide"] = {"vendor": vendor, "level_count": len(dims), "mpp_x": None if mpp is None else float(mpp)}
        from src.utils.slide_reader import SlideReader

        with SlideReader(path) as reader:  # default 512 MiB budget: the stage-02 failure point
            thumbnail = reader.get_thumbnail(max_size=THUMBNAIL_PROBE_SIZE)
            result["stage02_thumbnail"] = {"backend": reader.backend, "size": list(thumbnail.size)}
    return result


# --------------------------------------------------------------------------- sidecar / resume


def sidecar_path(target: str | Path) -> Path:
    target = Path(target)
    return target.with_name(target.name + SIDECAR_SUFFIX)


def conversion_params(tile: int, compression: str, bigtiff: str) -> dict[str, Any]:
    return {"tile": int(tile), "compression": compression, "bigtiff": bigtiff}


def is_up_to_date(source: str | Path, target: str | Path, params: dict[str, Any]) -> bool:
    """True only when the sidecar proves this target came from this exact source and params."""
    try:
        record = json.loads(sidecar_path(target).read_text(encoding="utf-8"))
        source_stat, target_stat = Path(source).stat(), Path(target).stat()
        return (record.get("kind") == SIDECAR_KIND and record.get("version") == 1
                and record.get("converter_version") == CONVERTER_VERSION and record.get("params") == params
                and record["source"]["size"] == source_stat.st_size
                and record["source"]["mtime_ns"] == source_stat.st_mtime_ns
                and record["output"]["size"] == target_stat.st_size
                and record["output"]["mtime_ns"] == target_stat.st_mtime_ns)
    except (OSError, ValueError, KeyError, TypeError):
        return False


# --------------------------------------------------------------------------- entry point


def _validate_params(tile: int, compression: str, bigtiff: str, window_budget: int) -> None:
    if type(tile) is not int or tile % 16 or not 16 <= tile <= 4096:
        raise ValueError("tile must be a multiple of 16 in [16, 4096]")
    if compression not in COMPRESSIONS:
        raise ValueError(f"compression must be one of {COMPRESSIONS}")
    if bigtiff not in BIGTIFF_MODES:
        raise ValueError(f"bigtiff must be one of {BIGTIFF_MODES}")
    if type(window_budget) is not int or window_budget < 1024 * 1024:
        raise ValueError("window budget must be at least 1 MiB")


def convert(source: str | Path, target: str | Path, *, tile: int = DEFAULT_TILE, compression: str = "none",
            bigtiff: str = "auto", overwrite: bool = False, verify: bool = True,
            window_budget: int = DEFAULT_WINDOW_BUDGET,
            progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Convert one source plane into a pyramidal tiled TIFF and publish it with a sidecar.

    Returns the sidecar record. Raises ConversionRejected/ConversionBlocked (nothing written)
    or ConversionError/ArtifactValidationError (staging discarded, target unchanged).
    """
    _validate_params(tile, compression, bigtiff, window_budget)
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        raise ConversionBlocked("blocked:same_path", "source and target are the same file")
    started = time.perf_counter()
    source_stat = source.stat()
    facts = probe_source(source)
    pixel_bytes = facts.samples * np.dtype(facts.dtype).itemsize
    levels = plan_levels(facts.width, facts.height, tile)
    estimate = estimate_bytes(levels, tile, pixel_bytes)
    use_bigtiff = bigtiff == "always" or (bigtiff == "auto" and estimate["output"] > _CLASSIC_TIFF_LIMIT)
    if bigtiff == "never" and estimate["output"] > _CLASSIC_TIFF_LIMIT:
        raise ConversionBlocked("blocked:classic_tiff_limit", f"needs up to {estimate['output']} bytes")
    target.parent.mkdir(parents=True, exist_ok=True)
    needed = estimate["output"] + estimate["temp"] + _DISK_MARGIN
    free = shutil.disk_usage(target.parent).free
    if free < needed:
        raise ConversionBlocked("blocked:disk_space", f"free {free} bytes < needed {needed} bytes")
    expected_sha256 = None
    if target.exists():
        if not overwrite:
            raise ConversionBlocked("blocked:output_exists", "an output without a matching sidecar exists")
        expected_sha256 = file_sha256(target)
    state: dict[str, Any] = {}

    def validate(candidate: Path) -> bool:
        now = source.stat()
        if (now.st_size, now.st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
            raise ConversionError("error:source_changed", "source changed during conversion")
        state["verification"] = (verify_published(candidate, levels, state["digests"], tile=tile,
                                                  compression=compression, um_per_px=facts.um_per_px)
                                 if verify else {"skipped": True})
        return True

    with atomic_output(target, validate, expected_sha256=expected_sha256) as candidate:
        state["digests"] = _write_pyramid(candidate, source, facts, levels, tile=tile, compression=compression,
                                          bigtiff=use_bigtiff, window_budget=window_budget, progress=progress)
    wall = time.perf_counter() - started
    output_stat = target.stat()
    record = {
        "kind": SIDECAR_KIND, "version": 1, "converter_version": CONVERTER_VERSION,
        "source": {"name": source.name, "size": source_stat.st_size, "mtime_ns": source_stat.st_mtime_ns,
                   "layout": {key: value for key, value in asdict(facts).items() if key not in ("um_per_px", "um_source")}},
        "params": conversion_params(tile, compression, bigtiff),
        "output": {"name": target.name, "size": output_stat.st_size, "mtime_ns": output_stat.st_mtime_ns,
                   "bigtiff": use_bigtiff},
        "levels": [{"width": w, "height": h, "pixel_sha256": digest} for (w, h), digest in zip(levels, state["digests"])],
        "pixel_digest_rule": PIXEL_DIGEST_RULE, "pyramid_rule": PYRAMID_RULE,
        "um_per_px": None if facts.um_per_px is None else list(facts.um_per_px), "um_source": facts.um_source,
        "verification": state["verification"],
        "timing": {"wall_seconds": round(wall, 3), "source_mb_per_s": round(source_stat.st_size / 2**20 / max(wall, 1e-9), 1)},
    }
    record = json.loads(json.dumps(record, allow_nan=False))  # the returned record == the sidecar content
    sidecar = sidecar_path(target)
    atomic_write_json(sidecar, record, expected_sha256=file_sha256(sidecar) if sidecar.exists() else None)
    return record
