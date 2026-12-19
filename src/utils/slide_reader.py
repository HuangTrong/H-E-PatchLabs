"""# SỌA: Bounded, probe-based WSI/TIFF/raster reader with distinct error classes.

Replaces the catch-all OpenSlide-or-PIL fallback with three explicit backends
(openslide, tifffile, pil) selected by magic-byte probe, not file extension.
Every decode path is bounded by DecodeBudget; the legacy API (read_patch,
get_thumbnail, level_downsamples, get_mpp, close, context manager) is preserved
byte-for-byte on valid 8-bit regions. Additive surface: read_window,
read_channel, capability_report.

Backend selection priority:
  1. OpenSlide -- if openslide is importable AND detect_format returns a vendor.
  2. tifffile  -- TIFF files not opened by OpenSlide (e.g. stripped OME).
  3. PIL       -- small single-resolution rasters within budget.

PIL.Image.MAX_IMAGE_PIXELS is *never* disabled; the decompression-bomb guard
is the caller’s last-resort safety net. Large non-tiled rasters that exceed
budget are terminal UnsupportedFormat, not silent full-raster decode.

# MỚI (P05 r2): DecodeBudget separates persistent charges from transient
working sets on every backend; multi-plane TIFF/OME sources never fall back to
their first plane (explicit ``page=`` or a ChannelPolicy is required); the
user-approved ``ome_pseudocolor_subtractive`` v1 policy renders multichannel
OME through the RGB API; tifffile RGB conversion follows ``tifffile_rgb_v2``
(photometric-aware, legacy-identical for gray/RGB); missing codecs are
MissingNativeDependency and programming errors propagate.
"""

from __future__ import annotations

import logging
import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("slide_reader")
try:  # MỚI (QA/SEC 2026-11-28, SEC-10): tifffile names the slide file in its warnings; mask it first.
    from src.utils.logger import redact_library_logs
except ImportError:  # loaded by file path outside the repository package
    pass
else:
    redact_library_logs()

_DEFAULT_MAX_DECODE_BYTES = 512 * 1024 * 1024  # 512 MiB


# =========================================================================== #
# Error hierarchy                                                             #
# =========================================================================== #

class ReaderError(Exception):
    """Base for all reader-specific errors."""


class MissingNativeDependency(ReaderError):
    """A required native library (e.g. openslide) is not importable."""


class UnsupportedFormat(ReaderError):
    """File format is recognized but no backend can open it within budget."""


class CorruptImage(ReaderError):
    """File header or pixel data is malformed or truncated."""


class OutOfRangeRegion(ReaderError):
    """Requested region or level is outside image bounds."""


class DecodeBudgetExceeded(ReaderError):
    """Cumulative decoded bytes exceed the allowed budget."""


class ChannelPolicyUndefined(ReaderError):
    """Multi-channel image requires an explicit conversion policy."""


# MỚI (r2): subclass keeps every existing ``except ChannelPolicyUndefined`` valid.
class PlaneSelectionRequired(ChannelPolicyUndefined):
    """Source holds several full-resolution planes; select one explicitly."""


# =========================================================================== #
# DecodeBudget                                                                #
# =========================================================================== #

class DecodeBudget:
    """Reader memory budget.

    # SỬA (r2): ``charge``/``check`` are persistent caller reservations (API
    unchanged); ``observe_working_set`` preflights the transient buffers of one
    call against ``charged + live <= max``.  Transient working sets never
    accumulate across calls; ``used_bytes`` is a high-water mark.
    """

    def __init__(self, max_decode_bytes: int = _DEFAULT_MAX_DECODE_BYTES) -> None:
        if max_decode_bytes <= 0:
            raise ValueError(f"max_decode_bytes must be positive, got {max_decode_bytes}")
        self.max_decode_bytes = int(max_decode_bytes)
        self.used_bytes = 0
        self.charged_bytes = 0  # MỚI (r2): persistent reservations only

    def charge(self, nbytes: int) -> None:
        # SỬA (r2): persistent reservation; used_bytes is the high-water mark.
        self.charged_bytes += nbytes
        self.used_bytes = max(self.used_bytes, self.charged_bytes)
        if self.charged_bytes > self.max_decode_bytes:
            raise DecodeBudgetExceeded(
                f"Decoded {self.charged_bytes:,} bytes exceeds budget "
                f"{self.max_decode_bytes:,}"
            )

    def check(self, nbytes: int) -> None:
        """Pre-check without charging; raise if would overflow."""
        if self.charged_bytes + nbytes > self.max_decode_bytes:
            raise DecodeBudgetExceeded(
                f"Would decode {nbytes:,} bytes "
                f"(used {self.charged_bytes:,}/{self.max_decode_bytes:,})"
            )

    # MỚI: TIFF streaming accounts live buffers separately from byte traffic.
    def observe_working_set(self, components: dict[str, int]) -> None:
        """Preflight simultaneous reader-owned buffers, never cumulative I/O."""
        total = sum(components.values())
        # SỬA (r2): persistent caller charges reduce the room for live buffers.
        if self.charged_bytes + total > self.max_decode_bytes:
            reserved = f" (+{self.charged_bytes:,} reserved)" if self.charged_bytes else ""
            raise DecodeBudgetExceeded(
                f"Working buffers {total:,}{reserved} exceed budget {self.max_decode_bytes:,}"
            )
        self.used_bytes = max(self.used_bytes, self.charged_bytes + total)


# =========================================================================== #
# MỚI (r2): multichannel RGB policy, photometric conversion, segment reuse    #
# =========================================================================== #

# Known decode/format failures.  Anything else (TypeError, AttributeError, ...)
# is a programming error and propagates unchanged.
_FORMAT_ERRORS: tuple[type[BaseException], ...] = (
    ValueError, OSError, EOFError, struct.error, zlib.error, IndexError, KeyError, RuntimeError)


def _map_decode_error(exc: BaseException) -> ReaderError | None:
    """Missing codec -> MissingNativeDependency; corrupt data -> CorruptImage; else None."""
    text = str(exc)
    if isinstance(exc, ImportError) or "imagecodecs" in text:
        return MissingNativeDependency(f"TIFF codec unavailable: {text}")
    if isinstance(exc, _FORMAT_ERRORS):
        return CorruptImage(f"TIFF segment decode failed: {text}")
    return None


# Fallback display colours, used only when OME Channel@Color is absent/default.
_FLUOROPHORE_COLORS: dict[str, tuple[int, int, int]] = {
    "DAPI": (0, 0, 255), "FITC": (0, 255, 0), "TRITC": (255, 0, 0), "CY5": (255, 0, 255)}


@dataclass(frozen=True)
class ChannelPolicy:
    """Explicit multichannel -> RGB rendering policy (versioned, recorded in provenance).

    Invariants: integer arithmetic only; native values never change.  Each
    channel is windowed to 0..255, then ``subtractive`` lets every channel
    absorb the complement of its display colour on white (tissue darker than
    background, compatible with the unchanged stage-02 tissue formula) while
    ``additive`` sums colours on black.  ``percentile`` windows come from a
    deterministic strided row sample; ``fixed``/``bitshift``/``legacy_scale``
    are explicit alternatives.
    """

    composition: str = "subtractive"
    colors: tuple[tuple[int, int, int], ...] | None = None
    window_mode: str = "percentile"
    windows: tuple[tuple[int, int], ...] | None = None
    percentiles: tuple[float, float] = (0.5, 99.5)
    sample_pixels: int = 16_777_216
    version: int = 1

    @property
    def policy_id(self) -> str:
        return f"ome_pseudocolor_{self.composition}"

    def validate(self, sizec: int) -> None:
        if self.composition not in ("subtractive", "additive"):
            raise ValueError(f"unknown composition {self.composition!r}")
        if self.window_mode not in ("percentile", "fixed", "bitshift", "legacy_scale"):
            raise ValueError(f"unknown window_mode {self.window_mode!r}")
        low, high = self.percentiles
        if not 0.0 <= float(low) < float(high) <= 100.0:
            raise ValueError("percentiles must satisfy 0 <= low < high <= 100")
        if int(self.sample_pixels) < 1:
            raise ValueError("sample_pixels must be positive")
        if self.colors is not None and (
                len(self.colors) != sizec
                or any(len(c) != 3 or any(not 0 <= int(v) <= 255 for v in c) for c in self.colors)):
            raise ValueError(f"colors must list {sizec} RGB triplets in 0..255")
        if self.window_mode == "fixed" and (
                self.windows is None or len(self.windows) != sizec
                or any(int(hi) <= int(lo) for lo, hi in self.windows)):
            raise ValueError(f"fixed window_mode needs {sizec} (low, high) pairs with high > low")


def _resolve_channel_colors(meta: list[dict[str, Any]], sizec: int
                            ) -> tuple[tuple[tuple[int, int, int], ...] | None, str]:
    """Display colours from OME Channel@Color, else the fluorophore table; never guessed."""
    if len(meta) != sizec:
        return None, f"OME lists {len(meta)} Channel elements for SizeC={sizec}"
    raw = [m.get("color") for m in meta]
    if any(r == "invalid" for r in raw):
        return None, "non-integer Channel@Color"
    specified = [r is not None and (int(r) & 0xFFFFFFFF) != 0xFFFFFFFF for r in raw]
    if all(specified):
        packed = [int(r) & 0xFFFFFFFF for r in raw]
        if all(v & 0xFF for v in packed):  # OME spec RGBA: alpha byte non-zero
            return (tuple(((v >> 24) & 255, (v >> 16) & 255, (v >> 8) & 255) for v in packed),
                    "ome_color_rgba")
        if all(v < (1 << 24) for v in packed):  # non-conformant writers: 0x00RRGGBB
            return (tuple(((v >> 16) & 255, (v >> 8) & 255, v & 255) for v in packed),
                    "ome_color_rgb24_nonconformant")
        return None, "ambiguous Channel@Color encoding"
    names = [str(m.get("name") or "").strip().upper() for m in meta]
    if not any(specified) and all(n in _FLUOROPHORE_COLORS for n in names):
        return tuple(_FLUOROPHORE_COLORS[n] for n in names), "fluorophore_table_v1"
    return None, "channel colours not resolvable from OME Color or fluorophore names"


def _channel_to_u8(values: Any, mode: str, window: tuple[int, int] | None) -> Any:
    """Native channel -> int32 levels 0..255 (integer, round half up; 65535*510 < 2**31)."""
    import numpy as np
    level = values.astype(np.int32)
    if mode in ("percentile", "fixed"):
        low, high = window
        span = high - low
        return np.clip(((level - low) * 510 + span) // (2 * span), 0, 255)
    if mode == "bitshift":
        return level >> 8 if values.dtype.itemsize == 2 else level
    return _legacy_scale_u8(values).astype(np.int32)  # legacy_scale


def _accumulate_color(acc: Any, level: Any, color: tuple[int, int, int], composition: str) -> None:
    for k in range(3):
        weight = (255 - int(color[k])) if composition == "subtractive" else int(color[k])
        if weight:
            acc[..., k] += level * weight


def _finish_composite(acc: Any, composition: str) -> Any:
    import numpy as np
    level = np.minimum((acc + 127) // 255, 255)
    return (255 - level).astype(np.uint8) if composition == "subtractive" else level.astype(np.uint8)


def _legacy_scale_u8(arr: Any) -> Any:
    """Unchanged P05 integer->uint8 scaling (float32 floor), kept byte-identical."""
    import numpy as np
    if arr.dtype == np.uint8:
        return arr
    return (arr.astype(np.float32) / np.iinfo(arr.dtype).max * 255).clip(0, 255).astype(np.uint8)


def _rgb_conversion_info(page: Any) -> dict[str, Any]:
    """tifffile_rgb_v2: validate photometric/sample layout before any decode allocation."""
    import numpy as np
    layout = page.keyframe
    photometric = int(layout.photometric)
    samples = int(layout.samplesperpixel)
    dtype = np.dtype(layout.dtype)
    extras = tuple(int(e) for e in (layout.extrasamples or ()))
    if int(layout.sampleformat) != 1 or dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        raise UnsupportedFormat(f"RGB policy supports 8/16-bit unsigned samples only (dtype {dtype})")
    info: dict[str, Any] = {"photometric": photometric, "samples": samples, "extras": extras,
                            "colormap": None}
    if photometric in (0, 1):  # MINISWHITE / MINISBLACK
        if samples not in (1, 2) or (samples == 2 and extras[:1] == (1,)):
            raise UnsupportedFormat("Gray RGB conversion supports one sample or gray + unassociated alpha")
    elif photometric == 2 or (photometric == 6 and int(layout.compression) == 7):
        # RGB, or YCbCr JPEG that the codec already returns as RGB.
        if samples < 3 or (samples > 3 and extras[:1] == (1,) and dtype != np.uint8):
            raise UnsupportedFormat("RGB conversion needs >= 3 samples (8-bit for associated alpha)")
    elif photometric == 3:
        if samples != 1 or layout.colormap is None:
            raise UnsupportedFormat("Palette conversion needs one index sample and a ColorMap")
        info["colormap"] = layout.colormap
    elif photometric == 5:
        inkset = layout.tags.get("InkSet")
        if samples != 4 or dtype != np.uint8 or (inkset is not None and int(inkset.value) != 1):
            raise UnsupportedFormat("Separated conversion supports 8-bit CMYK only")
    else:
        raise UnsupportedFormat(f"Photometric {photometric} has no approved RGB conversion")
    return info


def _to_rgb8(arr: Any, info: dict[str, Any]) -> Any:
    """Native (h, w, samples) -> (h, w, 3) uint8; matches PIL convert('RGB') semantics."""
    import numpy as np
    photometric = info["photometric"]
    if photometric == 3:  # PALETTE: 16-bit ColorMap high byte, as Pillow
        lut = (np.asarray(info["colormap"], dtype=np.uint32) // 256).astype(np.uint8)
        return np.ascontiguousarray(np.moveaxis(lut[:, arr[:, :, 0]], 0, -1))
    if photometric == 5:  # CMYK: Pillow cmyk2rgb integer formula
        cyan, magenta, yellow, black = (arr[:, :, i].astype(np.int32) for i in range(4))
        inverse_black = 255 - black

        def muldiv255(value: Any) -> Any:
            tmp = value * inverse_black + 128
            return ((tmp >> 8) + tmp) >> 8

        return np.stack([np.clip(inverse_black - muldiv255(v), 0, 255) for v in (cyan, magenta, yellow)],
                        axis=2).astype(np.uint8)
    if photometric in (0, 1):
        gray = arr[:, :, :1]
        if photometric == 0:  # MINISWHITE: invert in the native range
            gray = np.iinfo(gray.dtype).max - gray
        return np.repeat(_legacy_scale_u8(gray), 3, axis=2)
    rgb = arr[:, :, :3]
    if info["samples"] > 3 and info["extras"][:1] == (1,):  # associated alpha: Pillow unpremultiply
        alpha = arr[:, :, 3:4].astype(np.int32)
        restored = (rgb.astype(np.int32) * 255) // np.maximum(alpha, 1)
        rgb = np.where(alpha == 0, 0, np.minimum(restored, 255)).astype(np.uint8)
    return _legacy_scale_u8(rgb)


class _SegmentCache:
    """Bounded reuse of decoded TIFF segments inside ONE streaming call.

    Keeps only segments whose last row lies after ``keep_from`` (rows still
    needed by the next output row).  Never shared across calls or processes;
    its byte cap is reserved in the caller's working set.
    """

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self.keep_from = 0
        self.nbytes = 0
        self.peak_bytes = 0
        self.hits = 0
        self._items: dict[Any, tuple[int, Any]] = {}

    def get(self, key: Any) -> Any:
        item = self._items.get(key)
        if item is None:
            return None
        self.hits += 1
        return item[1]

    def put(self, key: Any, y_end: int, array: Any) -> None:
        if y_end <= self.keep_from or self.nbytes + array.nbytes > self.max_bytes:
            return
        self._items[key] = (y_end, array)
        self.nbytes += array.nbytes
        self.peak_bytes = max(self.peak_bytes, self.nbytes)

    def evict_through(self, row: int) -> None:
        for key in [k for k, (y_end, _) in self._items.items() if y_end <= row]:
            self.nbytes -= self._items.pop(key)[1].nbytes

    def clear(self) -> None:
        self._items.clear()
        self.nbytes = 0


# =========================================================================== #
# Probe: magic-byte inspection, no pixel decode                               #
# =========================================================================== #

def _read_magic(path: Path) -> bytes:
    with path.open("rb") as f:
        return f.read(16)


def _is_tiff_magic(magic: bytes) -> bool:
    return magic[:4] in {b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"}


def inspect_reader_source(path: Path) -> dict[str, Any]:
    """Magic-first metadata probe; never decodes pixels or allocates from claimed dims.

    Returns a dict describing the file: magic, is_tiff, is_ome, is_bigtiff,
    tiled, stripped, pages (capped), dtype, samples, openslide_vendor,
    width, height, recommended_backend.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(str(path))

    magic = _read_magic(path)
    result: dict[str, Any] = {
        "path": str(path), "magic": None, "is_tiff": False,
        "is_ome": False, "is_bigtiff": False,
        "tiled": False, "stripped": False, "pages": 0,
        "width": None, "height": None, "dtype": None, "samples": None,
        "rowsperstrip": None, "compression": None,
        "photometric": None, "planarconfig": None,  # MỚI (P09): additive
        "openslide_vendor": None, "recommended_backend": None,
        "ome_sizec": None, "ome_sizez": None, "ome_sizet": None,
        "ome_axes": None, "ome_shape": None,
    }

    is_tiff = _is_tiff_magic(magic)
    result["is_tiff"] = is_tiff

    if is_tiff:
        result["magic"] = "TIFF"
        result["is_bigtiff"] = magic[:4] in {b"II+\x00", b"MM\x00+"}
        try:
            import tifffile
            with tifffile.TiffFile(path) as tf:
                tf.pages.cache = False
                count = 0
                first_page = None
                for page in tf.pages:
                    count += 1
                    if count > 4096:
                        break
                    if first_page is None:
                        first_page = page
                        result.update(
                            width=int(page.imagewidth),
                            height=int(page.imagelength),
                            dtype=str(page.dtype),
                            samples=int(page.samplesperpixel),
                            tiled=bool(page.is_tiled),
                            stripped=not bool(page.is_tiled),
                            rowsperstrip=int(page.rowsperstrip) if hasattr(page, "rowsperstrip") else None,
                            compression=str(getattr(page, "compression", None)),
                            # MỚI (P09): additive color-layout metadata so
                            # callers can gate windowed decode parity
                            # (miniswhite/planar-sep/CMYK decode differently
                            # between tifffile windows and the legacy PIL path).
                            photometric=str(getattr(page, "photometric", None)),
                            planarconfig=str(getattr(page, "planarconfig", None)),
                        )
                    else:
                        result["tiled"] |= bool(page.is_tiled)
                        result["stripped"] |= not bool(page.is_tiled)
                result["pages"] = count
                if count == 0:
                    raise CorruptImage(f"TIFF contains no pages: {path.name}")
                result["is_ome"] = bool(tf.is_ome)
                # OME metadata
                if tf.is_ome and tf.series:
                    s0 = tf.series[0]
                    result["ome_axes"] = getattr(s0, "axes", None)
                    result["ome_shape"] = list(s0.shape) if hasattr(s0, "shape") else None
                    from xml.etree.ElementTree import ParseError, fromstring
                    try:
                        ome_xml = tf.ome_metadata
                        if ome_xml:
                            root = fromstring(ome_xml) if isinstance(ome_xml, str) else ome_xml
                            ns = {"ome": "http://www.openmicroscopy.org/Schemas/OME/2016-06"}
                            px = root.find(".//ome:Pixels", ns)
                            if px is None:
                                for child in root.iter():
                                    if child.tag.endswith("Pixels"):
                                        px = child
                                        break
                            if px is not None:
                                result["ome_sizec"] = int(px.get("SizeC", 0)) or None
                                result["ome_sizez"] = int(px.get("SizeZ", 0)) or None
                                result["ome_sizet"] = int(px.get("SizeT", 0)) or None
                    except (ParseError, ValueError):  # SỬA (r2): only malformed metadata
                        pass
        except ImportError:
            pass
        except _FORMAT_ERRORS as exc:  # SỬA (r2): programming errors propagate
            raise CorruptImage(f"tifffile probe failed: {exc}") from exc

    elif magic.startswith(b"\x89PNG\r\n\x1a\n"):
        result["magic"] = "PNG"
        # Read IHDR without PIL (no allocation)
        try:
            with path.open("rb") as f:
                f.seek(16)
                w, h = struct.unpack(">II", f.read(8))
            result.update(width=w, height=h, samples=None, dtype="uint8")
        except Exception as exc:
            raise CorruptImage(f"PNG header read failed: {exc}") from exc

    elif magic[:3] == b"\xff\xd8\xff":
        result["magic"] = "JPEG"
        # Use PIL metadata-only (lazy open, no full decode)
        try:
            from PIL import Image
            with Image.open(path) as im:
                result.update(width=im.width, height=im.height,
                              samples=len(im.getbands()), dtype="uint8")
        except Exception as exc:
            raise CorruptImage(f"JPEG header read failed: {exc}") from exc

    elif path.suffix.lower() in {".mrxs", ".vms", ".vmu"}:
        result["magic"] = "INI_ENTRYPOINT"
    else:
        raise UnsupportedFormat(f"Unrecognized magic bytes for {path.name}")

    # OpenSlide vendor probe (cheap detect_format, no handle retained)
    if is_tiff or path.suffix.lower() in {".mrxs", ".vms", ".vmu",
                                            ".svs", ".ndpi", ".qptiff", ".bif"}:
        # SỬA (r2): a broken native library is recorded, not mistaken for a format verdict.
        try:
            import openslide
        except ImportError:
            openslide = None
        except OSError as exc:
            openslide = None
            result["openslide_error"] = type(exc).__name__
        if openslide is not None:
            try:
                vendor = openslide.OpenSlide.detect_format(str(path))
            except (openslide.OpenSlideError, OSError, ValueError) as exc:
                vendor = None
                result["openslide_error"] = type(exc).__name__
            if vendor:
                result["openslide_vendor"] = vendor
                result["recommended_backend"] = "openslide"

    # Decide recommended backend
    if result["recommended_backend"] is None:
        if is_tiff:
            result["recommended_backend"] = "tifffile"
        elif result["magic"] in {"PNG", "JPEG"}:
            result["recommended_backend"] = "pil"
        elif result["magic"] == "INI_ENTRYPOINT":
            result["recommended_backend"] = "openslide"

    return result


def probe_capabilities() -> dict[str, Any]:
    """Runtime environment capabilities; versions of available backends."""
    import sys
    caps: dict[str, Any] = {"python": sys.version}
    try:
        from PIL import Image
        caps["PIL"] = Image.__version__
        caps["PIL_max_image_pixels"] = Image.MAX_IMAGE_PIXELS
    except ImportError:
        caps["PIL"] = None
    try:
        import openslide
        caps["openslide"] = openslide.__version__
        caps["openslide_library"] = getattr(openslide, "__library_version__",
                                             getattr(openslide.lowlevel, "_lib_version", None)  # type: ignore[attr-defined]
                                             if hasattr(openslide, "lowlevel") else None)
    except ImportError:
        caps["openslide"] = None
    try:
        import tifffile
        caps["tifffile"] = tifffile.__version__
    except ImportError:
        caps["tifffile"] = None
    try:
        import imagecodecs
        caps["imagecodecs"] = imagecodecs.__version__
    except ImportError:
        caps["imagecodecs"] = None
    try:
        import numpy
        caps["numpy"] = numpy.__version__
    except ImportError:
        caps["numpy"] = None
    caps["tiatoolbox"] = None
    try:
        import tiatoolbox
        caps["tiatoolbox"] = tiatoolbox.__version__
    except ImportError:
        pass
    return caps


# MỚI (PB-008): one boundary contract shared by every read_window backend.
def _window_extent(x: int, y: int, w: int, h: int, width: int, height: int,
                   pad: bool) -> tuple[int, int, int, int]:
    """Validate a window of a ``width`` x ``height`` image; return its in-image part.

    Contract (PB-008, user decision 2026-11-27), identical for every backend:
      * ``w <= 0`` or ``h <= 0`` -> OutOfRangeRegion.
      * ``pad=False``: the window must lie fully inside the image, otherwise
        OutOfRangeRegion. A window is never clipped or shifted.
      * ``pad=True``: the requested origin is kept, the output is exactly (h, w, C)
        and every pixel outside the image is 0; a window entirely outside the
        image (empty intersection, ``x1 <= x0`` or ``y1 <= y0``) is all zeros.
    In-bounds windows are byte-identical to the readers before PB-008.
    """
    if w <= 0 or h <= 0:
        raise OutOfRangeRegion("Window size must be positive")
    if not pad and (x < 0 or y < 0 or x + w > width or y + h > height):
        raise OutOfRangeRegion("Window is not fully inside the image (pad=True pads with 0)")
    return max(0, x), max(0, y), min(width, x + w), min(height, y + h)


# =========================================================================== #
# Backend: OpenSlide                                                          #
# =========================================================================== #

class _OpenSlideBackend:
    """Wraps openslide.OpenSlide with distinct errors and bounded thumbnail."""

    def __init__(self, path: Path, level: int, budget: DecodeBudget) -> None:
        try:
            import openslide
        except (ImportError, OSError) as exc:  # SỬA (r2): missing/broken DLL is a dependency error
            raise MissingNativeDependency(f"openslide is not usable: {type(exc).__name__}") from exc

        vendor = openslide.OpenSlide.detect_format(str(path))
        if not vendor:
            raise UnsupportedFormat(f"OpenSlide cannot open {path.name}")

        try:
            self._slide = openslide.OpenSlide(str(path))
        except openslide.OpenSlideError as exc:
            raise CorruptImage(f"OpenSlide open failed: {exc}") from exc

        lc = self._slide.level_count
        if level < 0 or level >= lc:
            self._slide.close()
            raise OutOfRangeRegion(
                f"level {level} out of range [0, {lc - 1}]"
            )

        self._level = level
        self._budget = budget
        self._vendor = vendor
        self.width, self.height = self._slide.level_dimensions[level]
        self.name = "openslide"

    @property
    def level_downsamples(self) -> list[float]:
        return [float(d) for d in self._slide.level_downsamples]

    def get_mpp(self) -> tuple[float | None, float | None]:
        try:
            mx = self._slide.properties.get("openslide.mpp-x")
            my = self._slide.properties.get("openslide.mpp-y")
            return (float(mx) if mx else None, float(my) if my else None)
        except (ValueError, TypeError):
            return None, None

    # MỚI (r2): native ARGB buffer, RGBA image and RGB copy live together.
    def _reserve_region(self, w: int, h: int) -> None:
        pixels = int(w) * int(h)
        self._budget.observe_working_set({"openslide_argb": 4 * pixels, "rgba_image": 4 * pixels,
                                          "rgb_image": 4 * pixels})

    def read_patch(self, x: int, y: int, size: int) -> Any:
        from PIL import Image
        # SỬA (r2): per-call working set, never cumulative (2049th read no longer fails).
        self._reserve_region(size, size)
        try:
            region = self._slide.read_region((int(x), int(y)), self._level, (size, size))
        except Exception as exc:
            raise CorruptImage(f"OpenSlide read_region failed: {exc}") from exc
        return region.convert("RGB")

    def read_window(self, x: int, y: int, w: int, h: int, pad: bool = False) -> Any:
        # SỬA (PB-008): pad=False rejects a window not fully inside the open level;
        # pad=True keeps OpenSlide's transparent border, i.e. black (0) after convert.
        x, y, w, h = int(x), int(y), int(w), int(h)
        if w <= 0 or h <= 0:
            raise OutOfRangeRegion("Window size must be positive")
        if not pad and not self._window_inside(x, y, w, h):
            raise OutOfRangeRegion("Window is not fully inside the image (pad=True pads with 0)")
        self._reserve_region(w, h)  # SỬA (r2)
        try:
            region = self._slide.read_region((x, y), self._level, (w, h))
        except Exception as exc:
            raise CorruptImage(f"OpenSlide read_region failed: {exc}") from exc
        return region.convert("RGB")

    # MỚI (PB-008): OpenSlide origins are level-0 pixels; w, h are pixels of the open level.
    def _window_inside(self, x: int, y: int, w: int, h: int) -> bool:
        if x < 0 or y < 0:
            return False
        ds = float(self._slide.level_downsamples[self._level])
        if ds == 1.0:
            return x + w <= self.width and y + h <= self.height
        return x / ds + w <= self.width and y / ds + h <= self.height

    def get_thumbnail(self, max_size: int = 2048) -> Any:
        """Preserve native pixels; reserve raster buffers before native decoding."""
        # SỬA: OpenSlide decodes a selected level BEFORE producing its RGB
        # thumbnail. Output dimensions alone cannot bound that allocation.
        size = (int(max_size), int(max_size))
        downsample = max(dim / bound for dim, bound in zip(self._slide.dimensions, size))
        level = self._slide.get_best_level_for_downsample(downsample)
        lw, lh = self._slide.level_dimensions[level]
        # Conservative reservation: native RGBA buffer + PIL RGBA, RGB
        # background, reduction, resampling intermediate and resized RGB.
        # Each is bounded by the selected level and 4-byte PIL pixel storage;
        # also reserve the final convert(RGB) copy. This is raster accounting,
        # not an exact process-RSS bound (native caches/codec overhead differ).
        raster_bytes = 6 * 4 * lw * lh + 4 * min(lw, size[0]) * min(lh, size[1])
        # SỬA (r2): transient preflight before native decode; persistent charges still count.
        self._budget.observe_working_set({"openslide_level_rasters": raster_bytes})
        thumb = self._slide.get_thumbnail(size)
        return thumb.convert("RGB")

    def close(self) -> None:
        self._slide.close()


# =========================================================================== #
# Backend: tifffile                                                           #
# =========================================================================== #

class _TifffileBackend:
    """Window reads via page.decode on dataoffsets; strip budget counted."""

    def __init__(self, path: Path, level: int, budget: DecodeBudget,
                 probe: dict[str, Any] | None = None, *,
                 channel_policy: "str | ChannelPolicy | None" = "auto",
                 page: int | None = None) -> None:
        if level != 0:
            raise OutOfRangeRegion(
                f"tifffile backend supports level=0 only (pages are not pyramid levels); got level={level}"
            )
        try:
            import tifffile
        except ImportError as exc:
            raise MissingNativeDependency("tifffile is not installed") from exc

        try:
            self._tf = tifffile.TiffFile(path)
        except _FORMAT_ERRORS as exc:  # SỬA (r2): programming errors propagate
            raise CorruptImage(f"tifffile open failed: {exc}") from exc

        if not self._tf.pages:
            self._tf.close()
            raise CorruptImage(f"No pages in {path.name}")

        self._page = self._tf.pages[0]
        self._budget = budget
        self._probe = probe or {}
        self.width = int(self._page.imagewidth)
        self.height = int(self._page.imagelength)
        self._level = 0
        self.name = "tifffile"

        # OME metadata
        self._is_ome = bool(self._tf.is_ome)
        self._ome_sizec: int | None = None
        if self._is_ome and self._tf.series:
            s0 = self._tf.series[0]
            axes = getattr(s0, "axes", "")
            shape = s0.shape if hasattr(s0, "shape") else ()
            if "C" in axes:
                ci = axes.index("C")
                self._ome_sizec = int(shape[ci])

        # MỚI (r2): explicit page, logical-plane analysis and lazily resolved RGB policy.
        self._explicit_page = None if page is None else int(page)
        if self._explicit_page is not None:
            if not 0 <= self._explicit_page < len(self._tf.pages):
                self._tf.close()
                raise OutOfRangeRegion(f"TIFF page {self._explicit_page} out of range")
            self._page = self._tf.pages[self._explicit_page]
            self.width = int(self._page.keyframe.imagewidth)
            self.height = int(self._page.keyframe.imagelength)
        if not (channel_policy is None or channel_policy in ("auto", "strict")
                or isinstance(channel_policy, ChannelPolicy)):
            self._tf.close()
            raise ValueError(f"unknown channel_policy {channel_policy!r}")
        self._channel_policy_arg = channel_policy
        self._policy_state: tuple[Any, ...] | None = None
        self._windows_state: tuple[Any, ...] | None = None
        self._plane_kind, self._plane_reason = self._plane_analysis()

    @property
    def level_downsamples(self) -> list[float]:
        return [1.0]

    def get_mpp(self) -> tuple[float | None, float | None]:
        return None, None

    # MỚI (r2): never silently pick the first of several full-resolution planes.
    def _plane_analysis(self) -> tuple[str, str]:
        """Classify the source: one logical plane, an OME channel stack, or ambiguous."""
        tf = self._tf
        if self._explicit_page is not None:
            return "single", f"explicit page {self._explicit_page}"
        if self._is_ome and tf.series and tf.series[0].kind == "ome":
            s0 = tf.series[0]
            sizes = dict(zip(s0.axes, s0.shape))
            if len(tf.series) != 1:
                # Associated images (label/macro/thumbnail) are strictly smaller than the
                # main image; any same-size or larger series makes the choice ambiguous.
                main_y, main_x = int(sizes.get("Y", 0)), int(sizes.get("X", 0))
                for other in tf.series[1:]:
                    other_sizes = dict(zip(other.axes, other.shape))
                    if not (int(other_sizes.get("Y", 0)) < main_y and int(other_sizes.get("X", 0)) < main_x):
                        return "ambiguous", f"OME file with {len(tf.series)} comparable series"
            sizec, sizez, sizet = sizes.get("C", 1), sizes.get("Z", 1), sizes.get("T", 1)
            if sizec == sizez == sizet == 1:
                return "single", "OME single plane"
            if sizec >= 2 and sizez == sizet == 1 and set(s0.axes) <= set("CYX"):
                return "ome_channels", f"OME SizeC={sizec}"
            return "ambiguous", f"OME axes {s0.axes} shape {tuple(s0.shape)}"
        if getattr(tf, "is_imagej", False) and tf.series:
            s0 = tf.series[0]
            if any(n > 1 for axis, n in zip(s0.axes, s0.shape) if axis not in "YXS"):
                return "ambiguous", f"ImageJ hyperstack axes {s0.axes}"
        first = tf.pages[0].keyframe
        dims = (int(first.imagelength), int(first.imagewidth))
        full = 0
        for index in range(len(tf.pages)):
            candidate = tf.pages[index]
            layout = getattr(candidate, "keyframe", candidate)
            if getattr(layout, "is_reduced", False) or getattr(layout, "is_mask", False):
                continue
            if (int(layout.imagelength), int(layout.imagewidth)) == dims:
                full += 1
                if full > 1:
                    return "ambiguous", "multiple full-resolution TIFF pages"
        return "single", "single full-resolution TIFF page"

    def _require_single_plane(self, api: str) -> None:
        if self._plane_kind == "ambiguous":
            raise PlaneSelectionRequired(
                f"{self._plane_reason}: {api} needs SlideReader(page=...) or read_channel(...)")
        if self._plane_kind == "ome_channels":
            raise ChannelPolicyUndefined(
                f"OME image has {self._sizec()} channels: {api} returns native single-plane data; "
                f"use read_channel(c, ...) or the RGB API with a channel policy")

    # MỚI (r2): user-approved multichannel RGB policy (resolved once per handle).
    def _sizec(self) -> int:
        s0 = self._tf.series[0]
        return int(dict(zip(s0.axes, s0.shape)).get("C", 1))

    def _ome_channels_meta(self) -> list[dict[str, Any]]:
        """Channel Name/Color of OME Image 0 (metadata only, nothing logged)."""
        from xml.etree.ElementTree import ParseError, fromstring
        try:
            root = fromstring(self._tf.ome_metadata or "")
        except (ParseError, ValueError):
            return []
        ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
        image = root.find(f"{ns}Image")
        pixels = image.find(f"{ns}Pixels") if image is not None else None
        if pixels is None:
            return []
        meta: list[dict[str, Any]] = []
        for channel in pixels.findall(f"{ns}Channel"):
            color: Any = channel.get("Color")
            if color is not None:
                try:
                    color = int(color)
                except ValueError:
                    color = "invalid"
            meta.append({"name": channel.get("Name"), "color": color})
        return meta

    def _channel_pages(self) -> list[Any]:
        return [self._resolve_channel(c) for c in range(self._sizec())]

    def _rgb_policy(self) -> tuple[ChannelPolicy, tuple[tuple[int, int, int], ...], str]:
        """Resolve (policy, colours, colour source) or raise ChannelPolicyUndefined."""
        import numpy as np
        if self._policy_state is not None:
            return self._policy_state
        sizec = self._sizec()
        arg = self._channel_policy_arg
        if arg is None or arg == "strict":
            raise ChannelPolicyUndefined(f"OME image has {sizec} channels; explicit conversion policy required")
        policy = ChannelPolicy() if arg == "auto" else arg
        policy.validate(sizec)
        if policy.colors is not None:
            colors = tuple(tuple(int(v) for v in c) for c in policy.colors)
            source = "explicit"
        else:
            colors, source = _resolve_channel_colors(self._ome_channels_meta(), sizec)
            if colors is None:
                raise ChannelPolicyUndefined(
                    f"OME image has {sizec} channels; {source}; explicit conversion policy required")
        if policy.composition == "subtractive" and any(c == (255, 255, 255) for c in colors):
            raise ChannelPolicyUndefined(
                "White display colour cannot be rendered subtractively; pass ChannelPolicy(colors=...)")
        if np.dtype(self._channel_pages()[0].keyframe.dtype) not in (np.dtype(np.uint8), np.dtype(np.uint16)):
            raise UnsupportedFormat("Channel policy supports uint8/uint16 planes only")
        self._policy_state = (policy, colors, source)
        return self._policy_state

    def _channel_windows(self, policy: ChannelPolicy, pages: list[Any]) -> tuple[Any, ...]:
        """Per-channel (low, high); percentile mode samples rows y = k*stride, all columns."""
        import numpy as np
        if self._windows_state is not None:
            return self._windows_state[0]
        details: dict[str, Any] = {}
        if policy.window_mode == "fixed":
            windows: tuple[Any, ...] = tuple((int(lo), int(hi)) for lo, hi in policy.windows)
        elif policy.window_mode in ("bitshift", "legacy_scale"):
            windows = tuple(None for _ in pages)
        else:
            layout = pages[0].keyframe
            height, width = int(layout.imagelength), int(layout.imagewidth)
            stride = max(1, math.ceil(height * width / int(policy.sample_pixels)))
            bins = 1 << (8 * np.dtype(layout.dtype).itemsize)
            low_p, high_p = (float(p) for p in policy.percentiles)
            found = []
            count = 0
            for page in pages:
                hist = np.zeros(bins, dtype=np.int64)
                count = 0
                for row in range(0, height, stride):
                    values = self._decode_window(0, row, width, 1, page=page,
                                                 reserve_bytes=2 * bins * 8 + width * 8)
                    hist += np.bincount(values.reshape(-1), minlength=bins)
                    count += width
                cdf = np.cumsum(hist)
                low = int(np.searchsorted(cdf, max(1, math.ceil(low_p / 100.0 * count))))
                high = int(np.searchsorted(cdf, max(1, math.ceil(high_p / 100.0 * count))))
                found.append((low, max(high, low + 1)))
            windows = tuple(found)
            details = {"sample_stride": stride, "sample_pixels_per_channel": count}
        self._windows_state = (windows, details)
        return windows

    def _composite_region(self, x: int, y: int, w: int, h: int) -> Any:
        """RGB rendering of a level-0 window; outside the image renders as level 0 (background)."""
        import numpy as np
        policy, colors, _source = self._rgb_policy()
        pages = self._channel_pages()
        windows = self._channel_windows(policy, pages)
        layout = pages[0].keyframe
        width, height = int(layout.imagewidth), int(layout.imagelength)
        x0, y0, x1, y1 = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
        if x1 <= x0 or y1 <= y0:
            raise OutOfRangeRegion("Window is outside image bounds")
        rh, rw = y1 - y0, x1 - x0
        reserve = rh * rw * 48 + w * h * 7  # accumulator/temporaries + output and PIL copy
        acc = np.zeros((rh, rw, 3), dtype=np.int32)  # max 4*255*255 per component
        for page, color, window in zip(pages, colors, windows):
            native = self._decode_window(x0, y0, rw, rh, page=page, reserve_bytes=reserve)
            _accumulate_color(acc, _channel_to_u8(native[:, :, 0], policy.window_mode, window),
                              color, policy.composition)
            del native
        rgb = _finish_composite(acc, policy.composition)
        if (x0, y0, x1, y1) == (x, y, x + w, y + h):
            return rgb
        out = np.full((h, w, 3), 255 if policy.composition == "subtractive" else 0, dtype=np.uint8)
        out[y0 - y:y1 - y, x0 - x:x1 - x] = rgb
        return out

    def _composite_band(self, composite: tuple[Any, ...], y: int, h: int, width: int, *,
                        reserve_bytes: int, cache: Any) -> Any:
        """Composed RGB rows [y, y+h); each source row is composed once per streaming call."""
        import numpy as np
        pages, policy, colors, windows = composite
        out = np.empty((h, width, 3), dtype=np.uint8)
        row = y
        while row < y + h:
            cached = cache.get(("rgb", row)) if cache is not None else None
            if cached is not None:
                out[row - y] = cached
                row += 1
                continue
            end = row + 1
            while end < y + h and (cache is None or cache.get(("rgb", end)) is None):
                end += 1
            acc = np.zeros((end - row, width, 3), dtype=np.int32)  # max 4*255*255 per component
            for page, color, window in zip(pages, colors, windows):
                native = self._decode_window(0, row, width, end - row, page=page,
                                             reserve_bytes=reserve_bytes, cache=cache)
                _accumulate_color(acc, _channel_to_u8(native[:, :, 0], policy.window_mode, window),
                                  color, policy.composition)
                del native
            rgb = _finish_composite(acc, policy.composition)
            out[row - y:end - y] = rgb
            if cache is not None:
                for index in range(row, end):
                    cache.put(("rgb", index), index + 1, rgb[index - row].copy())
            del acc, rgb
            row = end
        return out

    def _reduced_level_index(self, series: int, max_size: int) -> int | None:
        """First pyramid level whose longest side is <= 2*max_size (legacy SubIFD rule)."""
        levels = list(getattr(self._tf.series[series], "levels", []))
        for index, level in enumerate(levels[1:], start=1):
            if max(int(level.shape[-1]), int(level.shape[-2])) <= max_size * 2:
                return index
        return None

    def channel_policy_report(self) -> dict[str, Any]:
        """Provenance of plane selection and of the RGB policy (no identifiers)."""
        report: dict[str, Any] = {"plane_kind": self._plane_kind, "plane_reason": self._plane_reason,
                                  "explicit_page": self._explicit_page, "rgb_conversion": "tifffile_rgb_v2"}
        if self._plane_kind == "ome_channels":
            try:
                policy, colors, source = self._rgb_policy()
            except (ChannelPolicyUndefined, UnsupportedFormat, ValueError) as exc:
                report["policy"] = None
                report["unresolved_reason"] = str(exc)
            else:
                state = self._windows_state
                report["policy"] = {
                    "policy_id": policy.policy_id, "version": policy.version,
                    "composition": policy.composition, "color_source": source,
                    "colors": [list(c) for c in colors], "window_mode": policy.window_mode,
                    "percentiles": list(policy.percentiles), "sample_pixels": int(policy.sample_pixels),
                    "windows": ([list(w) if w is not None else None for w in state[0]]
                                if state is not None else "not computed yet"),
                    **(state[1] if state is not None else {})}
        return report

    # SỬA: Frame layout and frame payload are deliberately different objects.
    def _memory_components(self, page: Any) -> dict[str, int]:
        """Reserve metadata/Python/native overhead; no persistent pixel cache."""
        # Offsets/counts are Python tuples/ints in this runtime. Reserve more
        # than their measured storage, including the other OME plane handles.
        count = len(page.dataoffsets) + len(page.databytecounts)
        planes = max(1, len(self._tf.pages))
        # Interpreter and already-loaded DLL residency belongs to worker RSS,
        # not reader buffers. XML/tag/handle storage scales with source metadata.
        xml_bytes = len((self._tf.ome_metadata or "").encode("utf-8"))
        return {"metadata_and_handle_reserve": 64 * 1024 + count * 96 * planes + xml_bytes * 4,
                "pixel_cache_prefetch_queue": 0}

    def _decode_window(self, x: int, y: int, w: int, h: int, *,
                       page: Any = None, reserve_bytes: int = 0, cache: Any = None) -> Any:
        """Decode intersecting segments; preserve native values and frame offsets.

        # SỬA (r2): ``cache`` (one streaming call only) reuses decoded segments;
        uncompressed strips read just the requested bytes; codec/corruption/
        programming errors are kept distinct.
        """
        import numpy as np
        page = self._page if page is None else page
        layout = page.keyframe
        width, height = int(layout.imagewidth), int(layout.imagelength)
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(width, x0 + int(w)), min(height, y0 + int(h))
        if x1 <= x0 or y1 <= y0:
            raise OutOfRangeRegion("Window is outside image bounds")
        samples = int(layout.samplesperpixel)
        if int(layout.planarconfig) != 1 or int(layout.imagedepth) != 1:
            raise UnsupportedFormat("Window decoder requires contiguous 2D samples")
        dtype = np.dtype(layout.dtype)
        item_bytes = dtype.itemsize * samples
        rh, rw = y1-y0, x1-x0
        if layout.is_tiled:
            sw, sh = int(layout.tilewidth), int(layout.tilelength)
            across = (width+sw-1)//sw
            indices = (tr*across+tc for tr in range(y0//sh,(y1-1)//sh+1)
                       for tc in range(x0//sw,(x1-1)//sw+1))
        else:
            sw, sh = width, int(layout.rowsperstrip)
            across = 1
            indices = iter(range(y0//sh,(y1-1)//sh+1))
        components = self._memory_components(page)
        components.update(output_window=rh*rw*item_bytes,
                          caller_live_buffers=reserve_bytes,
                          decoded_segment_and_codec_workspace=2*sw*sh*item_bytes,
                          compressed_segment=max(page.databytecounts, default=0))
        # Preflight happens before output, compressed read, and native decode.
        self._budget.observe_working_set(components)
        self.last_working_set = dict(components, total_bytes=sum(components.values()))
        out = np.zeros((rh,rw,samples),dtype=dtype)
        # MỚI (r2): uncompressed strips -> read only the requested byte range of each row.
        if (not layout.is_tiled and int(layout.compression) == 1 and int(layout.predictor) == 1
                and int(layout.fillorder) == 1 and int(layout.bitspersample) == 8 * dtype.itemsize):
            file_dtype = dtype.newbyteorder(self._tf.byteorder)
            full_rows = x0 == 0 and x1 == width
            fh = self._tf.filehandle
            for row in range(y0, y1):
                key = (page.offset, "row", row)
                data = cache.get(key) if cache is not None and full_rows else None
                if data is None:
                    strip = row // sh
                    if strip >= len(page.dataoffsets):
                        raise CorruptImage("Missing intersecting TIFF segment")
                    start = ((row % sh) * width + x0) * item_bytes
                    nbytes = rw * item_bytes
                    if start + nbytes > page.databytecounts[strip]:
                        raise CorruptImage("Truncated TIFF strip")
                    fh.seek(page.dataoffsets[strip] + start)
                    raw = fh.read(nbytes)
                    if len(raw) != nbytes:
                        raise CorruptImage("Truncated TIFF segment")
                    data = np.frombuffer(raw, dtype=file_dtype).reshape(rw, samples)
                    self.decoded_bytes_total = getattr(self, "decoded_bytes_total", 0) + nbytes
                    if cache is not None and full_rows:
                        cache.put(key, row + 1, data)
                out[row - y0] = data
            return out
        # SỬA (P06 R2/X8, người dùng cho phép 2026-10-12): JPEG-in-TIFF segments may be
        # abbreviated streams; pass JPEGTables/JPEGHeader exactly like tifffile's own
        # TiffPage.segments(). Non-JPEG compressions get no extra argument (unchanged).
        decodeargs: dict[str, Any] = {}
        if int(layout.compression) in {6, 7, 34892, 33007}:
            decodeargs = {"jpegtables": page.jpegtables, "jpegheader": layout.jpegheader}
        for idx in indices:
            key = (page.offset, idx)
            data = cache.get(key) if cache is not None else None  # MỚI (r2)
            if data is None:
                if idx >= len(page.dataoffsets):
                    raise CorruptImage("Missing intersecting TIFF segment")
                fh = self._tf.filehandle
                fh.seek(page.dataoffsets[idx])
                raw = fh.read(page.databytecounts[idx])
                if len(raw) != page.databytecounts[idx]:
                    raise CorruptImage("Truncated TIFF segment")
                try:
                    decoded = page.decode(raw,idx,**decodeargs)[0]  # SỬA (X8)
                except Exception as exc:
                    # SỬA (r2): missing codec vs corrupt data; programming errors propagate.
                    mapped = _map_decode_error(exc)
                    if mapped is None:
                        raise
                    raise mapped from exc
                if decoded is None:
                    raise CorruptImage("Empty TIFF segment")
                data = decoded[0] if decoded.ndim == 4 else decoded
                self.decoded_bytes_total = getattr(self,"decoded_bytes_total",0) + data.nbytes
                if cache is not None:
                    cache.put(key, min(height, (idx // across + 1) * sh), data)
                # Do not retain the previous raw/decoded segment across next read.
                del raw, decoded
            tx, ty = (idx % across)*sw, (idx//across)*sh
            sx, sy = max(0,x0-tx), max(0,y0-ty)
            ex, ey = min(data.shape[1],x1-tx), min(data.shape[0],y1-ty)
            dx, dy = tx+sx-x0, ty+sy-y0
            out[dy:dy+ey-sy,dx:dx+ex-sx] = data[sy:ey,sx:ex]
            del data
        return out

    def read_patch(self, x: int, y: int, size: int) -> Any:
        import numpy as np
        from PIL import Image
        x, y, size = int(x), int(y), int(size)
        # SỬA (r2): logical-plane gate replaces the SizeC-in-(1,3) guard (no plane-0 fallback).
        if self._plane_kind == "ome_channels":
            return Image.fromarray(self._composite_region(x, y, size, size), "RGB")
        if self._plane_kind == "ambiguous":
            raise PlaneSelectionRequired(f"{self._plane_reason}: read_patch needs SlideReader(page=...)")
        info = _rgb_conversion_info(self._page)
        width, height = self.width, self.height
        x0, y0, x1, y1 = max(0, x), max(0, y), min(width, x + size), min(height, y + size)
        if x1 <= x0 or y1 <= y0:
            raise OutOfRangeRegion("Window is outside image bounds")
        arr = self._decode_window(x0, y0, x1 - x0, y1 - y0)
        # SỬA (r2): tifffile_rgb_v2 (photometric-aware; legacy-identical for gray/RGB).
        img = Image.fromarray(_to_rgb8(arr, info), "RGB")
        # Pad if needed (legacy white padding), now preserving the requested origin.
        if img.size != (size, size):
            padded = Image.new("RGB", (size, size), (255, 255, 255))
            padded.paste(img, (x0 - x, y0 - y))
            img = padded
        return img

    def read_window(self, x: int, y: int, w: int, h: int, pad: bool = False) -> Any:
        import numpy as np
        # SỬA (r2): one logical plane only; never shift a window; honour pad.
        self._require_single_plane("read_window")
        x, y, w, h = int(x), int(y), int(w), int(h)
        # SỬA (PB-008): shared contract -- pad=False no longer clips right/bottom
        # overflow (OutOfRangeRegion); pad=True also answers a window entirely
        # outside the image (all zeros). In-bounds reads are the same decode call.
        x0, y0, x1, y1 = _window_extent(x, y, w, h, self.width, self.height, pad)
        if (x0, y0, x1, y1) == (x, y, x + w, y + h):
            return self._decode_window(x, y, w, h)
        layout = self._page.keyframe
        if int(layout.planarconfig) != 1 or int(layout.imagedepth) != 1:
            raise UnsupportedFormat("Window decoder requires contiguous 2D samples")
        samples, dtype = int(layout.samplesperpixel), np.dtype(layout.dtype)
        # MỚI (PB-008): the padded output is a live buffer of this call -> preflighted.
        padded_bytes = h * w * samples * dtype.itemsize
        if x1 <= x0 or y1 <= y0:
            self._budget.observe_working_set({"padded_output": padded_bytes})
            return np.zeros((h, w, samples), dtype=dtype)
        arr = self._decode_window(x0, y0, x1 - x0, y1 - y0, reserve_bytes=padded_bytes)
        out = np.zeros((h, w, arr.shape[2]), dtype=arr.dtype)
        out[y0 - y:y1 - y, x0 - x:x1 - x] = arr
        return out

    # SỬA: series.pages follows OME TiffData, not physical IFD=c.
    def _resolve_channel(self, c: int, *, series: int = 0, z: int = 0,
                         t: int = 0, level: int = 0) -> Any:
        """Resolve named axes through tifffile's metadata-mapped logical pages."""
        if not self._is_ome:
            raise UnsupportedFormat("read_channel requires OME TIFF")
        if series < 0 or series >= len(self._tf.series):
            raise OutOfRangeRegion("OME series out of range")
        base = self._tf.series[series]
        if base.kind != "ome" or base.is_multifile:
            raise UnsupportedFormat("Native channels require local validated OME mapping")
        # MỚI (r2): pyramid level (0 = full resolution, unchanged behaviour).
        levels = list(getattr(base, "levels", None) or [base])
        if not 0 <= level < len(levels):
            raise OutOfRangeRegion("OME pyramid level out of range")
        selected = levels[level]
        if not selected.axes.endswith("YX") or any(a not in "CZTYX" for a in selected.axes):
            raise UnsupportedFormat("Unsupported OME channel/sample axes")
        sizes = dict(zip(selected.axes, selected.shape))
        values = {"C":c,"Z":z,"T":t}
        for axis,value in values.items():
            if value < 0 or value >= sizes.get(axis,1):
                raise OutOfRangeRegion(f"OME {axis} index out of range")
        index = 0
        for axis in selected.axes[:-2]:
            index = index*sizes[axis]+values[axis]
        if index >= len(selected.pages) or selected.pages[index] is None:
            raise UnsupportedFormat("OME plane is missing or external")
        page = selected.pages[index]
        if page.parent is not self._tf:
            raise UnsupportedFormat("External OME companion planes are not supported")
        if int(page.keyframe.samplesperpixel) != 1:
            raise UnsupportedFormat("Native channel contract requires scalar OME planes")
        return page

    def read_channel(self, c: int, x: int, y: int, w: int, h: int, *,
                     series: int = 0, z: int = 0, t: int = 0) -> Any:
        """Native [h,w,1] values; explicit series/Z/T, no active-page mutation."""
        page = self._resolve_channel(c,series=series,z=z,t=t)
        layout = page.keyframe
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x+w > layout.imagewidth or y+h > layout.imagelength:
            raise OutOfRangeRegion("Native channel window out of range")
        return self._decode_window(x,y,w,h,page=page)

    # MỚI: BILINEAR coefficients/rounding match Pillow's separable integer path.
    @staticmethod
    def _bilinear_weights(height: int, out_height: int, row: int) -> tuple[int, list[float]]:
        """Full-image filter footprint, including edge normalization and halo."""
        scale = height/out_height
        support = max(1.0,scale)
        center = (row+0.5)*scale
        first = max(0,int(center-support+0.5))
        last = min(height,int(center+support+0.5))
        weights = []
        total = 0.0
        inv = 1.0/support
        for yy in range(first,last):
            distance = abs((yy-center+0.5)*inv)
            weight = 1.0-distance if distance < 1.0 else 0.0
            weights.append(weight)
            total += weight
        return first,[weight/total for weight in weights]

    # SỬA: Footprint halo is streamed; it is never a whole source raster.
    def _stream_thumbnail(self, page: Any, max_size: int, *, native: bool,
                          cancel: Any = None, composite: Any = None) -> Any:
        """Bounded full-footprint BILINEAR, preserving global pass/row order.

        # SỬA (r2): ``composite=(pages, policy, colours, windows)`` streams the
        approved multichannel RGB rendering through the same resize; a per-call
        _SegmentCache reuses decoded segments needed by the next output row,
        within budget headroom reserved in every band preflight.
        """
        import numpy as np
        from PIL import Image
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        layout = page.keyframe
        width,height = int(layout.imagewidth),int(layout.imagelength)
        if width > 2**24 or height > 2**24:
            raise UnsupportedFormat("Pillow float32 box dimensions require exact integers")
        scale = min(1.0,float(max_size)/max(width,height))
        ow,oh = max(1,int(width*scale)),max(1,int(height*scale))
        if native and (np.dtype(layout.dtype) != np.uint16 or int(layout.samplesperpixel) != 1):
            raise UnsupportedFormat("Native preview currently requires scalar uint16")
        # MỚI (r2): reject unsupported photometric/sample layouts before any allocation.
        info = None if native or composite is not None else _rgb_conversion_info(page)
        channels = 1 if native else 3
        dtype = np.uint16 if native else np.uint8
        vertical_first = height > width*100
        row_width = width if vertical_first else ow
        item_bytes = int(layout.samplesperpixel)*np.dtype(layout.dtype).itemsize
        output_bytes = oh*ow*channels*np.dtype(dtype).itemsize
        # Both coefficient lists coexist during normalization; reserve before
        # creating either list, including Python float/list storage and padding.
        max_footprint = min(height,int(2*max(1.0,height/oh))+3)
        coefficient_bytes = max_footprint*96+1024
        components = self._memory_components(page)
        # SỬA: RGB PIL storage is four bytes/pixel, NumPy RGB is three.
        components.update(thumbnail_output_and_copy=2*output_bytes if native else oh*ow*8,
                          accumulator_product_cast=6*row_width*channels*8,
                          coefficient_lists=coefficient_bytes)
        self._budget.observe_working_set(components)
        fixed = sum(components.values())-sum(self._memory_components(page).values())
        result = np.empty((oh,ow,channels),dtype=dtype)
        chunk_rows = max(1,min(128,(1024*1024)//(width*item_bytes)))

        # Reserve source/float conversion temporaries, RGB Pillow's
        # 4-byte storage, horizontal image and np.asarray bytes copy.
        def workspace(rows: int) -> int:
            if composite is None:
                return rows*width*item_bytes*16+rows*ow*channels*8+16*width+64*ow
            # MỚI (r2): int64 accumulator/level/temporaries + composite uint8 and PIL copy.
            return rows*width*55+rows*ow*channels*8+16*width+64*ow

        # MỚI (r2): segment reuse only inside the headroom left by the first band.
        segment = (int(layout.tilewidth)*int(layout.tilelength) if layout.is_tiled
                   else width*min(height, int(layout.rowsperstrip)))
        first_band = (sum(self._memory_components(page).values()) + fixed + workspace(chunk_rows)
                      + chunk_rows*width*item_bytes + 2*segment*item_bytes
                      + max(page.databytecounts, default=0))
        headroom = self._budget.max_decode_bytes - self._budget.charged_bytes - first_band
        cache = _SegmentCache(min(256*1024*1024, headroom//2) if headroom > 0 else 0)
        fixed += cache.max_bytes
        peak_components = dict(components, segment_reuse_cache=cache.max_bytes,
                               total_bytes=sum(components.values())+cache.max_bytes)
        for row in range(oh):
            first,weights = self._bilinear_weights(height,oh,row)
            # MỚI (r2): keep only segments the next output row still needs.
            next_first = self._bilinear_weights(height,oh,row+1)[0] if row+1 < oh else height
            cache.keep_from = next_first
            accum = (np.zeros((row_width,channels),dtype=np.float64) if native
                     else np.full((row_width,channels),1<<21,dtype=np.int64))
            offset = 0
            while offset < len(weights):
                if cancel is not None:
                    cancel()
                band_height = min(chunk_rows,len(weights)-offset)
                while True:
                    try:
                        if composite is None:
                            band = self._decode_window(0,first+offset,width,band_height,page=page,
                                                       reserve_bytes=fixed+workspace(band_height),
                                                       cache=cache)
                        else:
                            band = self._composite_band(composite,first+offset,band_height,width,
                                                        reserve_bytes=fixed+workspace(band_height),
                                                        cache=cache)
                        break
                    except DecodeBudgetExceeded:
                        if band_height == 1:
                            raise
                        band_height = max(1,band_height//2)
                if self.last_working_set["total_bytes"] > peak_components["total_bytes"]:
                    peak_components = dict(self.last_working_set)
                if native:
                    image = Image.fromarray(band[:,:,0])
                else:
                    if composite is None:
                        band = _to_rgb8(band, info)  # SỬA (r2): tifffile_rgb_v2
                    image = Image.fromarray(band)
                if not vertical_first and ow != width:
                    resized = image.resize((ow,band_height),Image.Resampling.BILINEAR)
                    image.close()
                    image = resized
                horizontal = np.asarray(image)
                if horizontal.ndim == 2:
                    horizontal = horizontal[:,:,None]
                for yy in range(band_height):
                    weight = weights[offset+yy]
                    if native:
                        accum += horizontal[yy].astype(np.float64)*weight
                    else:
                        accum += horizontal[yy].astype(np.int64)*int(weight*(1<<22)+0.5)
                image.close()
                del band,horizontal,image
                offset += band_height
            pixels = (np.clip(np.floor(accum+0.5),0,65535).astype(np.uint16) if native
                      else np.clip(accum>>22,0,255).astype(np.uint8))
            if vertical_first and ow != width:
                one = Image.fromarray(pixels[:,0][None,:] if native else pixels[None,:,:])
                reduced = one.resize((ow,1),Image.Resampling.BILINEAR)
                result[row] = np.asarray(reduced).reshape(ow,channels)
                one.close()
                reduced.close()
            else:
                result[row] = pixels
            del accum,pixels,weights
            cache.evict_through(next_first)  # MỚI (r2)
        cache.clear()
        self.last_working_set = peak_components
        self.last_segment_cache = {"cap_bytes": cache.max_bytes, "peak_bytes": cache.peak_bytes,
                                   "hits": cache.hits}  # MỚI (r2): evidence only
        return result[:,:,0] if native else Image.fromarray(result)

    def get_channel_thumbnail(self, c: int, max_size: int = 2048, *,
                              series: int = 0, z: int = 0, t: int = 0,
                              cancel: Any = None, prefer_reduced: bool = False) -> Any:
        """Explicit native uint16 preview; no RGB/intensity/tissue mapping.

        # MỚI (r2): ``prefer_reduced`` (opt-in) streams the first pyramid level with
        longest side <= 2*max_size; the default keeps the full-resolution definition.
        """
        level = self._reduced_level_index(series, max_size) if prefer_reduced else None
        page = self._resolve_channel(c,series=series,z=z,t=t,level=level or 0)
        return self._stream_thumbnail(page,max_size,native=True,cancel=cancel)

    def get_thumbnail(self, max_size: int = 2048) -> Any:
        """Keep legacy RGB conversion/resizing and corrected SubIFD selection."""
        # SỬA (r2): OME channel stacks use the resolved ChannelPolicy; ambiguous sources refuse.
        if self._plane_kind == "ome_channels":
            policy, colors, _source = self._rgb_policy()
            pages = self._channel_pages()
            windows = self._channel_windows(policy, pages)
            level = self._reduced_level_index(0, max_size)
            if level is not None:
                pages = [self._resolve_channel(c, level=level) for c in range(len(pages))]
            return self._stream_thumbnail(pages[0], max_size, native=False,
                                          composite=(pages, policy, colors, windows))
        if self._plane_kind == "ambiguous":
            raise PlaneSelectionRequired(f"{self._plane_reason}: get_thumbnail needs SlideReader(page=...)")
        page = self._page
        if page.keyframe.subifds:
            for sub_page in page.pages:
                if sub_page.is_reduced and max(sub_page.imagewidth,sub_page.imagelength) <= max_size*2:
                    page = sub_page
                    break
        return self._stream_thumbnail(page,max_size,native=False)

    def close(self) -> None:
        self._tf.close()


# =========================================================================== #
# Backend: PIL                                                                #
# =========================================================================== #

class _PILBackend:
    """Small single-resolution rasters within budget; decompression guard kept."""

    def __init__(self, path: Path, level: int, budget: DecodeBudget) -> None:
        if level != 0:
            raise OutOfRangeRegion(
                f"PIL backend supports level=0 only; got level={level}"
            )

        from PIL import Image
        # NEVER disable decompression bomb guard
        if Image.MAX_IMAGE_PIXELS is None:
            Image.MAX_IMAGE_PIXELS = 89478485  # restore Pillow default

        try:
            self._image = Image.open(path)
        except Exception as exc:
            raise CorruptImage(f"PIL open failed: {exc}") from exc

        self.width, self.height = self._image.size
        bands = len(self._image.getbands())
        bpp = 2 if self._image.mode.startswith("I;16") else 1
        raw_bytes = self.width * self.height * bands * bpp
        working_bytes = self.width * self.height * 3  # RGB conversion
        total = raw_bytes + working_bytes

        if total > budget.max_decode_bytes:
            self._image.close()
            raise UnsupportedFormat(
                f"Raster {self.width}x{self.height}x{bands} ({total:,} bytes) "
                f"exceeds decode budget {budget.max_decode_bytes:,}"
            )

        self._budget = budget
        self._level = 0
        self.name = "pil"
        self._sample_bytes = bands * bpp  # MỚI (r2): per-pixel decoded bytes

    @property
    def level_downsamples(self) -> list[float]:
        return [1.0]

    def get_mpp(self) -> tuple[float | None, float | None]:
        return None, None

    # MỚI (r2): crop + RGB conversion (+ pad) live together; never cumulative.
    def _reserve_region(self, w: int, h: int, *, padded: bool) -> None:
        pixels = int(w) * int(h)
        components = {"pil_crop": pixels * self._sample_bytes, "pil_rgb": 4 * pixels}
        if padded:
            components["pil_pad"] = 4 * pixels
        self._budget.observe_working_set(components)

    def read_patch(self, x: int, y: int, size: int) -> Any:
        from PIL import Image
        box = (int(x), int(y), int(x) + size, int(y) + size)
        self._reserve_region(size, size, padded=True)  # SỬA (r2)
        patch = self._image.crop(box).convert("RGB")
        if patch.size != (size, size):
            padded = Image.new("RGB", (size, size), (255, 255, 255))
            padded.paste(patch, (0, 0))
            patch = padded
        return patch

    def read_window(self, x: int, y: int, w: int, h: int, pad: bool = False) -> Any:
        from PIL import Image
        x, y, w, h = int(x), int(y), int(w), int(h)
        # SỬA (PB-008): shared contract. The border is black RGB whatever the source
        # mode (PIL's own crop fill is index 0 / CMYK 0, which is not always black).
        x0, y0, x1, y1 = _window_extent(x, y, w, h, self.width, self.height, pad)
        inside = (x0, y0, x1, y1) == (x, y, x + w, y + h)
        self._reserve_region(w, h, padded=not inside)  # SỬA (r2)
        if inside:
            return self._image.crop((x, y, x + w, y + h)).convert("RGB")
        canvas = Image.new("RGB", (w, h), (0, 0, 0))
        if x1 > x0 and y1 > y0:
            canvas.paste(self._image.crop((x0, y0, x1, y1)).convert("RGB"), (x0 - x, y0 - y))
        return canvas

    def get_thumbnail(self, max_size: int = 2048) -> Any:
        from PIL import Image
        # Use draft() for decode-time downscale when available
        try:
            self._image.draft("RGB", (int(max_size), int(max_size)))
        except Exception:
            pass
        # SỬA (r2): transient preflight BEFORE the full RGB conversion (was charged after).
        w, h = self._image.size
        scale = min(1.0, float(max_size) / max(w, h))
        out_pixels = (max(1, int(w * scale)) * max(1, int(h * scale))) if scale < 1.0 else w * h
        self._budget.observe_working_set({"rgb_full": w * h * 3, "resized": out_pixels * 3})
        image = self._image.convert("RGB")
        w, h = image.size
        if scale < 1.0:
            new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
            image = image.resize(new_size, Image.BILINEAR)
        return image

    def close(self) -> None:
        self._image.close()


# =========================================================================== #
# Facade: SlideReader (legacy API preserved)                                  #
# =========================================================================== #

class SlideReader:
    """Crop level-0 regions from a WSI (OpenSlide) or a plain image (PIL).

    # SỌA: Backend selected by probe, not suffix or catch-all try/except.
    Legacy API unchanged: read_patch, get_thumbnail, level_downsamples,
    get_mpp, close, context manager, .backend, .width, .height.
    Additive: read_window, read_channel, capability_report.
    """

    def __init__(self, path: str | Path, level: int = 0, *,
                 max_decode_bytes: int = _DEFAULT_MAX_DECODE_BYTES,
                 backend_priority: tuple[str, ...] | None = None,
                 channel_policy: "str | ChannelPolicy | None" = "auto",
                 page: int | None = None) -> None:
        self.path = Path(path).expanduser().resolve()
        self.level = int(level)
        self._budget = DecodeBudget(max_decode_bytes)
        self._backend: _OpenSlideBackend | _TifffileBackend | _PILBackend | None = None
        self._probe: dict[str, Any] | None = None
        # MỚI (P09): additive, opt-in backend order hint.  None (default) keeps
        # the exact P05 selection behavior; e.g. ("tifffile",) routes a TIFF
        # source to the tifffile window reader (03b grid path needs the same
        # byte stream libtiff/PIL sees, which openslide's generic-tiff driver
        # cannot guarantee for tifffile-written tiled files).
        self._backend_priority = backend_priority
        # MỚI (r2): "auto" applies the approved multichannel policy only when every
        # channel colour is resolvable; None/"strict" keeps the legacy refusal.
        # ``page`` explicitly selects one TIFF page of a multi-page source.
        self._channel_policy = channel_policy
        self._page_index = page
        # Lazy: backend materialized on first use

    # MỚI (r2): explicit page selection exists only for TIFF pages.
    def _check_page_support(self, backend: Any) -> Any:
        if self._page_index not in (None, 0) and not isinstance(backend, _TifffileBackend):
            backend.close()
            raise UnsupportedFormat("Explicit page selection requires the tifffile backend")
        return backend

    def _tifffile_backend(self, probe: dict[str, Any]) -> "_TifffileBackend":
        return _TifffileBackend(self.path, self.level, self._budget, probe,
                                channel_policy=self._channel_policy, page=self._page_index)

    def _ensure_backend(self) -> _OpenSlideBackend | _TifffileBackend | _PILBackend:
        if self._backend is not None:
            return self._backend

        probe = inspect_reader_source(self.path)
        self._probe = probe
        rec = probe.get("recommended_backend")
        # MỚI (r2): OpenSlide's generic TIFF driver cannot represent OME C/Z/T planes and
        # would silently render the first IFD; such sources always use tifffile.
        multi_plane_ome = bool(probe.get("is_ome")) and any(
            int(n) > 1 for axis, n in zip(probe.get("ome_axes") or "", probe.get("ome_shape") or [])
            if axis in "CZT")

        if self._backend_priority is not None:
            # MỚI (P09): explicit order hint -- same per-backend checks, only
            # the traversal order (and allowed set) changes.  Unhandled names
            # in the tuple raise immediately (contract bug, not input error).
            for name in self._backend_priority:
                if name == "openslide":
                    # SỬA (r2): an explicit TIFF page selects tifffile page semantics.
                    explicit_tiff_page = self._page_index is not None and probe.get("is_tiff")
                    if ((rec == "openslide" or probe.get("openslide_vendor"))
                            and not explicit_tiff_page and not multi_plane_ome):
                        try:
                            self._backend = self._check_page_support(
                                _OpenSlideBackend(self.path, self.level, self._budget))
                            return self._backend
                        except MissingNativeDependency:
                            if probe.get("magic") == "INI_ENTRYPOINT":
                                raise
                            LOGGER.debug("OpenSlide not available; trying next hint for %s", self.path.name)
                        except (UnsupportedFormat, CorruptImage):
                            LOGGER.debug("OpenSlide rejected %s; trying next hint", self.path.name)
                elif name == "tifffile":
                    if probe.get("is_tiff"):
                        try:
                            self._backend = self._tifffile_backend(probe)  # SỬA (r2)
                            return self._backend
                        except (MissingNativeDependency, CorruptImage, OutOfRangeRegion):
                            raise
                elif name == "pil":
                    self._backend = self._check_page_support(_PILBackend(self.path, self.level, self._budget))
                    return self._backend
                else:
                    raise ValueError(f"unknown backend name in backend_priority: {name!r}")
            raise UnsupportedFormat(
                f"No backend in {self._backend_priority} can open {self.path.name} "
                f"(probe: magic={probe.get('magic')}, vendor={probe.get('openslide_vendor')})"
            )

        # Priority 1: OpenSlide
        # SỬA (r2): an explicit TIFF page selects tifffile page semantics.
        explicit_tiff_page = self._page_index is not None and probe.get("is_tiff")
        if ((rec == "openslide" or probe.get("openslide_vendor"))
                and not explicit_tiff_page and not multi_plane_ome):
            try:
                self._backend = self._check_page_support(
                    _OpenSlideBackend(self.path, self.level, self._budget))
                return self._backend
            except MissingNativeDependency:
                if probe.get("magic") == "INI_ENTRYPOINT":
                    raise  # INI entrypoints NEED openslide
                LOGGER.debug("OpenSlide not available; trying tifffile for %s", self.path.name)
            except (UnsupportedFormat, CorruptImage):
                LOGGER.debug("OpenSlide rejected %s; trying tifffile", self.path.name)

        # Priority 2: tifffile (TIFF family)
        if probe.get("is_tiff"):
            try:
                self._backend = self._tifffile_backend(probe)  # SỬA (r2)
                return self._backend
            except (MissingNativeDependency, CorruptImage, OutOfRangeRegion):
                raise

        # Priority 3: PIL (small rasters)
        if probe.get("magic") in {"PNG", "JPEG"} or (probe.get("is_tiff") and rec == "pil"):
            self._backend = self._check_page_support(_PILBackend(self.path, self.level, self._budget))
            return self._backend

        raise UnsupportedFormat(
            f"No backend can open {self.path.name} "
            f"(probe: magic={probe.get('magic')}, vendor={probe.get('openslide_vendor')})"
        )

    @property
    def width(self) -> int:
        return self._ensure_backend().width

    @property
    def height(self) -> int:
        return self._ensure_backend().height

    @property
    def backend(self) -> str:
        return self._ensure_backend().name

    @property
    def level_downsamples(self) -> list[float]:
        return self._ensure_backend().level_downsamples

    def get_mpp(self) -> tuple[float | None, float | None]:
        return self._ensure_backend().get_mpp()

    def read_patch(self, x: int, y: int, size: int) -> Any:
        """Return an RGB PIL patch of ``size`` px at level-0 coordinates (x, y)."""
        return self._ensure_backend().read_patch(x, y, size)

    def read_window(self, x: int, y: int, w: int, h: int, pad: bool = False) -> Any:
        """# MỚI: Read a rectangular (w, h) window; native dtype for tifffile.

        # SỬA (PB-008): one boundary contract for every backend. ``pad=False``: a
        window not fully inside the image, or ``w``/``h`` <= 0, raises
        OutOfRangeRegion (never clipped or shifted). ``pad=True``: the requested
        origin is kept, the output is exactly (h, w, C) and every pixel outside the
        image is 0 (black), also for a window entirely outside the image. In-bounds
        windows are byte-identical to the readers before PB-008. ``read_patch``
        keeps its legacy padding (white on tifffile/PIL, black on OpenSlide).
        """
        return self._ensure_backend().read_window(x, y, w, h, pad=pad)

    # MỚI (P09-FX OME): additive read-only accessor; every existing API is unchanged.
    def read_composite_window(self, x: int, y: int, w: int, h: int) -> Any:
        """(h, w, 3) uint8 RGB of an OME channel stack under the resolved ChannelPolicy.

        Same per-pixel rendering as ``read_patch`` on such a source (both call
        ``_TifffileBackend._composite_region``), for a rectangular window fully
        inside the image; native planes are never modified. Raises
        UnsupportedFormat when the source is not an OME channel stack on the
        tifffile backend, OutOfRangeRegion for a window not inside the image,
        ChannelPolicyUndefined when the policy cannot be resolved.
        """
        be = self._ensure_backend()
        if not isinstance(be, _TifffileBackend) or be._plane_kind != "ome_channels":
            raise UnsupportedFormat("Composite windows require an OME channel stack on the tifffile backend")
        x, y, w, h = int(x), int(y), int(w), int(h)
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > be.width or y + h > be.height:
            raise OutOfRangeRegion("Composite window out of range")
        return be._composite_region(x, y, w, h)

    # SỬA: Explicit logical series/Z/T arguments, backwards-compatible defaults.
    def read_channel(self, c: int, x: int, y: int, w: int, h: int, *,
                     series: int = 0, z: int = 0, t: int = 0) -> Any:
        """Read native scalar OME plane, preserving [h,w,1] shape/dtype."""
        be = self._ensure_backend()
        if not isinstance(be,_TifffileBackend):
            raise UnsupportedFormat("Native OME channels require tifffile backend")
        try:
            return be.read_channel(c,x,y,w,h,series=series,z=z,t=t)
        except BaseException:
            self.close()
            self._backend = None
            raise

    # MỚI: Native preview is independent of unresolved RGB/tissue policy.
    def get_channel_thumbnail(self, c: int, max_size: int = 2048, *,
                              series: int = 0, z: int = 0, t: int = 0,
                              cancel: Any = None, prefer_reduced: bool = False) -> Any:
        """Return bounded uint16 [height,width] BILINEAR OME channel preview."""
        be = self._ensure_backend()
        if not isinstance(be,_TifffileBackend):
            raise UnsupportedFormat("Native OME previews require tifffile backend")
        try:
            return be.get_channel_thumbnail(c,max_size,series=series,z=z,t=t,cancel=cancel,
                                            prefer_reduced=prefer_reduced)  # SỬA (r2)
        except BaseException:
            self.close()
            self._backend = None
            raise

    def get_thumbnail(self, max_size: int = 2048) -> Any:
        """Return an RGB PIL thumbnail no larger than ``max_size`` on its longest side."""
        return self._ensure_backend().get_thumbnail(max_size)

    def capability_report(self) -> dict[str, Any]:
        """# MỚI: Runtime backend + probe + capabilities."""
        be = self._ensure_backend()
        return {
            "path": str(self.path),
            "backend": be.name,
            "probe": self._probe,
            "capabilities": probe_capabilities(),
            "budget": {
                "max_decode_bytes": self._budget.max_decode_bytes,
                "used_bytes": self._budget.used_bytes,
                "charged_bytes": self._budget.charged_bytes,  # MỚI (r2)
            },
            # MỚI (r2): plane selection + multichannel RGB policy provenance (additive key).
            "channel_policy": (be.channel_policy_report() if isinstance(be, _TifffileBackend) else None),
        }

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()

    def __enter__(self) -> "SlideReader":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()
