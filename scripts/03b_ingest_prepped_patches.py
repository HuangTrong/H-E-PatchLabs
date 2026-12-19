"""Ingest pre-cut patches (not a whole-slide image) into the pipeline's
data/patches/<slide_id>/ + patches.csv, so 04_extract_features.py can run on
them without ever having gone through 01/02/03.

Input shapes are routed with --mode (P08 # SỬA: legacy resize/grid giữ nguyên
trên input hợp lệ; auto/mixed là route opt-in mới):

  --mode resize   (legacy) Every input image is smaller than --size (e.g.
                   Kaggle's "Human Histopathological H&E-stained Nuclei
                   Images", sourced from NuInsSeg, 224x224px pre-cut patches
                   with no spatial coordinates). Each image is resized up to
                   exactly --size x --size and kept as ONE patch. Since there
                   is no real position on any parent slide, x/y are assigned
                   on a synthetic grid (file order -> row/col * --size) purely
                   so 07b/07d's rasterizer has *something* regular to plot --
                   this grid position is NOT a real spatial location and
                   heatmaps built from it are not spatially meaningful.

  --mode grid     (legacy) Every input image is larger than --size (e.g. a
                   10x Genomics "free size" tile/crop that is not a full WSI
                   but is bigger than one patch). A tissue mask is built for
                   that single image with the same Otsu-threshold + open/close
                   approach as 02_tissue_mask.py::create_tissue_mask, then it
                   is diced into a --size x --size grid and filtered by
                   --tissue-ratio-threshold exactly like 03_extract_patches.py
                   does for a real WSI. Coordinates are real *within that one
                   input image*, but that image is itself a crop of an
                   unknown position on the original slide, so they are still
                   not absolute WSI coordinates.

  --mode auto     (P08, opt-in) Per-file policy routing based on a
                   metadata-only header probe (P04 contract) + the policy
                   matrix of (width, height) vs --size:
                     SMALL      (both <= size, at least one < size)
                     EXACT      (both == size)
                     LARGE      (both >= size, at least one > size)
                     MIXED_DIMS (one < size AND one > size, e.g. 128x1024)
                   WSI-role sources (vendor-detected) are never given
                   synthetic coordinates -> status skipped_wsi_origin.
                   Requires --small-policy and --mixed-dims-policy explicitly
                   (no silent upscale/pad).

  --mode mixed    (P08) alias of --mode auto.

P08 notes (declared):
  * New pixel policies (small pad/native, mixed resize/pad, resize kernel and
    aspect options) are class-C transforms with their own pixel oracles --
    they are NOT claimed byte-identical to legacy. Legacy --mode resize/grid
    keep their exact legacy pixel path (BILINEAR distort / Otsu+dice).
  * Images without a WSI origin get synthetic coordinates with additive
    provenance columns (coord_space/source_image/page/source_role/
    generation_fp). Synthetic coords are NEVER attached to a real WSI, and a
    folder is not a patient until a mapping exists.
  * 224x224 PNGs are supported without forcing 256 via --small-policy native
    (the model/profile transform is decided at P10; this gate uses PIL
    resize/pad as a declared stub -- real-model acceptance is P25).
  * Resume is fully fixed: existing A + new B are exported together (rows are
    always emitted, never only for freshly written JPEGs); append/overwrite
    ownership is explicit and dedupe is by patch identity; adding/removing a
    source changes the ingest generation fingerprint (sidecar) and therefore
    invalidates the synthetic geometry generation instead of silently
    shifting old coordinates. Pixel reuse is ownership-gated (Draft_v2):
    pre-existing JPEGs are only reused when the committed sidecar fingerprint
    matches the current generation; a layout change forces re-extraction of
    the current layout instead of pairing stale pixels with new provenance.
  * One bad file/slide gets a terminal status in the status CSV; independent
    inputs keep processing (no cohort abort).

P09-FX note (OME channel stacks, opt-in):
  * --mode grid --channel-policy ome_pseudocolor_subtractive renders an OME
    channel stack (one plane per channel, e.g. CYX uint16) with the P05 reader
    policy v1 approved by the user on 2026-10-12 -- the same rendering stages
    02/03 use via SlideReader -- and then runs the unchanged 03b grid math on
    it. Default --channel-policy reject keeps the stack rejected. The policy
    identity is part of the generation fingerprint; per-source provenance
    (colours, windows) is written to the slide sidecar. Class C (declared).

P09 run_002 note (declared routing / status contract of the bounded grid path):
  * The windowed (bounded) TIFF route serves ONLY classes proven equal to PIL
    ``convert("RGB")``: uint8, lossless compression the runtime can decode,
    MINISBLACK x1 / RGB x3 / RGB x4 with ExtraSamples 0 or 2, chunky planes.
    Associated alpha, MINISBLACK with extra samples, MINISWHITE, CMYK, planar,
    16-bit/float go to the legacy PIL decode (in budget) or a terminal status.
  * Layouts that decode whole segments (tiled, compressed strips) run under a
    FIXED reader working-set cap; uncompressed strips are read row by row.
  * JPEG / YCbCr-in-TIFF above the PIL decode budget (F-04, pixel policy approved by the
    user 2026-10-19): served by the SAME bounded windowed route under a versioned
    decoder-parity policy, ``tiff_jpeg_windowed`` v1. Covered layouts (``_jpeg_tiff_layout_ok``):
    JPEG-compressed, uint8, chunky, 3 samples tagged YCbCr or RGB, or 1 gray sample; any chroma
    subsampling, tiled or stripped. The pixels are those of ``TiffPage.decode`` (imagecodecs
    libjpeg-turbo) and are BYTE-EQUAL to PIL ``convert("RGB")`` (proven on a 900-case matrix on
    two runtimes and re-proven by a run-time decoder self-test; if it ever fails the route
    closes and the source is BLOCKED with the reason). Files within the PIL budget keep the
    PIL route. A slide that uses the route records ``jpeg_tiff_route`` (policy id, version,
    decoder versions, sources) in its generation payload, hence its fingerprint; every other
    layout above the budget is still ``error_decode_budget`` naming the blocker.
  * Page policy of a plain multi-page TIFF (F-03, decided by the user): ONE flag,
    ``--tiff-page-policy first|reject``, for every --mode. A non-OME TIFF with
    several full-resolution pages and no declared channel/Z/T axes is read as
    page 0 on every route under ``first`` (default; the pixels of the frozen
    pre-P09 engine, which opened PIL frame 0 for every codec; --mode grid rows
    record ``page`` "0") and refused as ``rejected:multi_page`` under ``reject``.
    Channel / Z / T stacks are not a page choice and keep their own verdicts
    (``rejected:plane_selection`` / ``rejected:ome_*``). A non-default policy is
    part of the generation fingerprint (absent key == ``first``), so one policy
    never reuses the JPEGs of the other.
  * Status labels: ``error_decode_budget`` (reader/PIL memory limit),
    ``error_dependency`` (missing codec library), ``error_write`` (full temp
    volume), ``error_corrupt`` (unreadable data); all are failed statuses.
  * Resume hygiene after a hard kill (P09 JPEG-temp sweep): ``_save_jpeg_atomic`` publishes through a
    temp ``.<patch_id>.jpg.<16 hex>.tmp``; a TerminateProcess / SIGKILL while it writes leaves that temp
    behind. Before the first JPEG write of each slide the run removes ONLY files of exactly that name
    shape (this slide's ids) that sit directly in the slide's own patch dir; JPEGs, sidecars and every
    other name stay (outputs, row order and the ownership / --append / --overwrite rules are unchanged).

QC-01 note (source-QC gate, --mode grid, 2026-11-09):
  * Motivation: 10x CytAssist slide-overview photos (3000x3000 / 3000x3200 px, ~4.6 um/px, fiducial
    frame and black background) were ingested as microscope images; the unchanged Otsu mask then kept
    the frame/background or no cell at all, without any status (QC_REPORT in docs/qc/2026-11-09_*).
  * ``--source-qc warn`` (CLI default): metadata-only check before any decode (``qc_warning:low_resolution``
    = calibrated pixel size > ``--qc-max-um-per-px``; ``qc_warning:overview_image`` = uncalibrated 8-bit
    RGB in a CytAssist capture format) plus a read-only check of the mask counts after each source's mask
    pass (``qc_warning:no_tissue_cells``, ``qc_warning:mask_on_border``). Not failed statuses: rows, JPEG
    bytes, sidecar, generation fingerprint and exit code are those of the legacy engine.
  * ``--source-qc reject``: the two metadata verdicts become ``rejected:qc_*`` before any decode (no rows,
    no x_offset advance, like every rejected source); the policy joins the generation fingerprint
    (absent key == warn/off). ``off``: no check. Otsu / tissue_ratio / dice math is untouched (A).

QC-02 note (`.btf` + slide-folder advisory, 2026-11-10):
  * ``.btf`` (BigTIFF, e.g. 10x microscope images) is a supported source extension and a TIFF extension
    for every TIFF-specific branch (``_TIFF_EXTENSIONS``): same verdicts, routes and pixels as the same
    bytes named ``.tif``. It used to be skipped without any status. A slide folder that never held a
    ``.btf`` keeps its ``sources_digest``, generation fingerprint and JPEG ownership.
  * Under ``--source-qc warn|reject`` and every ``--mode``, a slide folder gets at most one advisory
    status: ``qc_warning:no_supported_images`` (the slide yields no patch) or
    ``qc_warning:unsupported_files`` (image-like files such as .svs/.bmp sit next to supported images
    and are not ingested). Not failed statuses; ``off`` keeps the legacy silence.

Output layout matches 03_extract_patches.py exactly: data/patches/<slide_id>/
*.jpg + a patches.csv with the required columns patch_id, slide_id, x, y,
level, size, tissue_ratio, path -- 04_extract_features.py needs no changes to
consume it (additive columns are ignored by its DictReader, same pattern as
PATCH_MANIFEST_FIELDS_V2).

Input layout: --input-dir/<slide_id>/*.png|*.jpg (one subfolder per slide),
matching the "mỗi slide 1 thư mục riêng" structure already in use.

Example:
    python scripts/03b_ingest_prepped_patches.py \\
        --input-dir data/raw/prepped_patches --mode resize --overwrite
"""

from __future__ import annotations

import argparse
import csv
import errno  # MỚI (P09 run_002 F-06): disk-full staging is a write failure, not a corrupt source
import hashlib
import io  # MỚI (P08-FX #6): in-memory JPEG encode + decode-validate
import json
import logging
import math  # MỚI (P08-FX #14): CLI value validation
import os
import re  # MỚI (P09 JPEG-temp sweep): exact name pattern of this stage's own JPEG temp files
import secrets  # MỚI (P08-FX #6): unique temp names (never PID-based)
import sqlite3
import sys
import tempfile
import unicodedata  # MỚI (P08-FX #15): NFC-casefold collision key (P07 I6)
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any, Callable, Container, Iterable, Iterator

import numpy as np
from PIL import Image, ImageFilter

# MỚI (P08): src.utils contracts (P03 atomic writes, P04 probe, P05 reader).
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.artifact_transactions import (  # noqa: E402
    ArtifactConflict,  # MỚI (P08-FX #6): sidecar CAS conflict is a slide-level status
    _retry_sharing,  # MỚI (P08-FX #6): P03 bounded Windows sharing retry (same as P07)
    atomic_write_json,
    file_sha256,
)
from src.utils.grid_tissue_mask import GridTissueMaskStream  # noqa: E402  # MỚI (P09)
from src.utils.grid_tissue_mask import mask_backend_from_config  # noqa: E402  # MỚI (P09 F-09)
from src.utils.logger import get_logger  # noqa: E402  # MỚI (P08-FX #16): common logger
from src.utils.mask_contract import mask_alias  # noqa: E402  # MỚI (P08-FX #16): workspace-salt pseudonym
from src.utils.registry_probe import OME_XML_MAX_BYTES, SourceRejected, probe_header  # noqa: E402  # SỬA (QC-01): + OME_XML_MAX_BYTES
from src.utils.slide_reader import (  # noqa: E402
    ChannelPolicy,  # MỚI (P09-FX OME): approved P05 policy v1, opt-in via --channel-policy
    ChannelPolicyUndefined,  # MỚI (P08-FX #3): policy status, not "corrupt"
    DecodeBudgetExceeded,  # MỚI (P09 run_002 F-06): resource limit, not "corrupt"
    MissingNativeDependency,  # MỚI (P09 run_002 F-06): missing codec, not "corrupt"
    PlaneSelectionRequired,  # MỚI (P08-FX #3)
    ReaderError,
    SlideReader,
    inspect_reader_source,
)

# Windows terminals default to the cp1252 codepage, not UTF-8. This script's
# printed messages include Vietnamese diacritics, which cp1252 cannot encode
# -- without this, a UnicodeEncodeError on the final summary print() would
# crash the script even after it had already finished its real work
# successfully (patches ingested, manifest written).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # pragma: no cover - very old Python / non-standard stream
        pass

# SỬA (P09): the decompression-bomb guard stays ON (removed the guard-off
# line the pre-P09 code had here; P08 finding, owner P09).  It matches
# slide_reader.py; large grid sources are decoded through bounded window/band
# reads (GridTissueMaskStream + SlideReader), never a full in-memory raster,
# so the guard is no longer a blocker for the large path.

# SỬA (P08-FX #16, PB-015): common project logger; identifiers in log text go
# through _log_alias (privacy pseudonym), artifacts keep the real IDs.
LOGGER = get_logger("ingest_prepped_patches")

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".btf"}  # SỬA (QC-02): + .btf
# MỚI (QC-02, 2026-11-10): `.btf` is the conventional BigTIFF extension (e.g. 10x Genomics microscope
# images). Same container family as .tif/.tiff: every TIFF-specific branch keys on this ONE set, so a
# `.btf` source gets the same validation verdicts, routes and pixels as the same bytes named `.tif`
# (the readers themselves already decide by magic bytes, never by extension).
_TIFF_EXTENSIONS = frozenset({".tif", ".tiff", ".btf"})

# MỚI (P08): manifest fields -- 8 required columns UNCHANGED (legacy DictReader
# 04 still reads them); additive provenance columns (pattern PATCH_MANIFEST_
# FIELDS_V2, P07). Additive columns are empty strings when a value would be
# fabricated (e.g. source_role is unknown on the legacy paths, which do not
# probe).
INGEST_MANIFEST_FIELDS = [
    "patch_id", "slide_id", "x", "y", "level", "size", "tissue_ratio", "path",
]
INGEST_MANIFEST_FIELDS_V2 = INGEST_MANIFEST_FIELDS + [
    "page", "source_role", "coord_space", "source_image", "generation_fp",
]
INGEST_STATUS_FIELDS = ["slide_id", "source_image", "status", "detail"]

# MỚI (P08): bounded-iteration + ID policy constants.
_SORTED_LIST_LIMIT = 65536  # <= limit: legacy sorted list; > limit: SQLite on-disk index
# SỬA (P08-FX #5): the feature-handoff contract (CONTRACT.md §4, stage 04
# _encode_patch_id) refuses patch_id > 100 UTF-8 bytes without truncation.
# Every 03b patch_id is "<slide_id>_<NNNN>[...]", so a slide_id longer than
# 100 - len("_0000") bytes can never yield a valid patch_id: reject it before
# any write instead of failing late in stage 04 (was 200, contract-inconsistent).
_MAX_PATCH_ID_BYTES = 100
_MAX_ID_BYTES = _MAX_PATCH_ID_BYTES - len("_0000")
_FORBIDDEN_ID_CHARS = set('<>:"/\\|?*')
# MỚI (P08-FX r2 W12): same reserved stems as stage 04 _safe_slide_filename.
_RESERVED_ID_STEMS = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)
# MỚI (P08-FX #11): pathlib's own ordering semantics on this platform
# (WindowsPath compares lower-cased parts; PosixPath compares code points).
_PATH_ORDER_CASEFOLD = PurePath("A") == PurePath("a")
# MỚI (P08-FX #6): sidecar generation contract version. Bumped 1 -> 2 so every
# generation committed by the pre-fix writer (non-atomic JPEGs, sidecar
# committed despite per-file write errors) is invalidated ONCE and re-extracted
# instead of being reused as owned.
# SỬA (P09 run_002 F-01, PB-009): bumped 2 -> 3. The windowed route used to
# decode associated-alpha RGBA TIFFs with premultiplied values and to read
# MINISBLACK+extra-sample TIFFs as fake RGB; JPEGs those generations may have
# published are wrong, and `generation_fp` carries no decoder identity, so
# without a bump a rerun would reuse them as owned. One-time re-extraction;
# valid outputs are byte-identical, so nothing else changes.
_INGEST_GENERATION_VERSION = 3
_RESIZE_KERNELS = {
    "nearest": Image.NEAREST,
    "bilinear": Image.BILINEAR,
    "bicubic": Image.BICUBIC,
    "lanczos": Image.LANCZOS,
}
_DECODE_BUDGET_BYTES = 512 * 1024 * 1024  # same default as SlideReader

# Statuses that make the run exit non-zero (terminal rejections/errors).
# skipped_* statuses are user-chosen policies, not failures; error_* (corrupt
# file, render failure) and error:slide are terminal failures.
_FAILED_STATUS_PREFIXES = ("rejected:", "error")
_FAILED_STATUSES = {"size_mismatch"}



# ---------------------------------------------------------------------------
# MỚI (P08): record types streamed by the ingest generators.
#
# Generators yield tagged records instead of materialising row lists, so a
# bad FILE/SOURCE cannot kill the cohort and memory stays bounded:
#   _Row       -> one manifest row (streamed into the manifest writer)
#   _Status    -> one terminal per-file/per-slide status (status CSV)
#   _SlideMeta -> per-slide sidecar payload (written after the slide drains)
# ---------------------------------------------------------------------------


@dataclass
class _Row:
    data: dict[str, Any]


@dataclass
class _Status:
    source_image: str
    status: str
    detail: str = ""


@dataclass
class _SlideMeta:
    payload: dict[str, Any]


@dataclass
class _SourceProvenance:
    """# MỚI (P09-FX OME): per-source channel-policy provenance, folded into the
    slide sidecar by _ingest_legacy_slide_impl (never a manifest row/status)."""

    source_image: str
    report: dict[str, Any]


def _classify_cell(width: int, height: int, size: int) -> str:
    """# MỚI (P08): policy matrix cell for (width, height) vs --size.

    Boundary inclusivity (explicit, never area- or one-dimension-only):
      EXACT      both dims == size
      SMALL      both dims <= size and at least one < size (1x1, 255x255, 256x128)
      LARGE      both dims >= size and at least one > size (257x257, 256x1024)
      MIXED_DIMS one dim < size AND the other > size (128x1024, 255x257)
    """
    if width == size and height == size:
        return "EXACT"
    small = width < size or height < size
    large = width > size or height > size
    if small and large:
        return "MIXED_DIMS"
    if large:
        return "LARGE"
    return "SMALL"


def _check_slide_id(slide_id: str, seen_casefold: set[str]) -> str | None:
    """# MỚI (P08): validate a slide_id BEFORE any write.

    Returns None when valid, otherwise the rejection reason code: "length"
    (UTF-8 byte length > _MAX_ID_BYTES, i.e. no patch_id of this slide could
    satisfy the 100-byte feature-handoff contract), "charset" (surrogates/
    control/filename-hostile characters) or "collision" (NFC-casefold
    duplicate of an earlier slide in the same cohort -- Windows paths are
    case-insensitive and canonically-equivalent names look identical).
    The slide_id itself is never rewritten (artifacts keep the real ID).
    """
    try:
        encoded = slide_id.encode("utf-8")
    except UnicodeEncodeError:
        return "charset"
    if len(encoded) > _MAX_ID_BYTES:
        return "length"
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in slide_id):
        return "charset"
    if any(ch in _FORBIDDEN_ID_CHARS for ch in slide_id):
        return "charset"
    # MỚI (P08-FX r2 W12): the stage-04 filename rule (_safe_slide_filename):
    # Windows device stems and trailing dot/space fail there after all the
    # 03b I/O -- refuse them here, before any write.
    if slide_id in (".", "..") or slide_id[-1] in " ." or slide_id.split(".")[0].upper() in _RESERVED_ID_STEMS:
        return "reserved"
    # SỬA (P08-FX #15 + r2 W6): collide on EITHER key -- NFC-casefold (P04
    # registry / stage 03, P07 I6) or plain casefold (stage 04 ManifestIndex
    # file_key). NFC-casefold alone splits some Greek sequences that plain
    # casefold (and stage 04) merge.
    keys = {slide_id.casefold(), unicodedata.normalize("NFC", slide_id).casefold()}
    if keys & seen_casefold:
        return "collision"
    seen_casefold.update(keys)
    return None


def _count_images(slide_dir: Path) -> int:
    """# MỚI (P08): bounded count pass (os.scandir, no path list materialized)."""
    count = 0
    with os.scandir(slide_dir) as entries:
        for entry in entries:
            if entry.is_file(follow_symlinks=True) and Path(entry.name).suffix.lower() in SUPPORTED_EXTENSIONS:
                count += 1
    return count


def _iter_image_paths(slide_dir: Path) -> Iterator[Path]:
    """# MỚI (P08): bounded, deterministic sorted iteration over sources.

    Ordering matches the legacy ``sorted(paths)``. Up to _SORTED_LIST_LIMIT
    entries the legacy in-memory sorted list is used; beyond that a temporary
    SQLite on-disk index streams the names, so multi-million-file folders
    never list paths into RAM.

    SỬA (P08-FX #11): the on-disk index orders by the SAME key pathlib uses
    for sibling paths on this platform (lower-cased name on Windows, raw name
    on POSIX) -- BINARY order of that key == Python str order of that key.
    Raw-name BINARY order diverged from ``sorted(Path)`` on Windows for
    mixed-case names (e.g. a.png, B.png, c.png). Names whose keys tie (only
    possible in a case-sensitive directory on Windows) fall back to raw-name
    order, a deterministic tie-break.
    """
    count = _count_images(slide_dir)
    if count <= _SORTED_LIST_LIMIT:
        yield from sorted(
            p for p in slide_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        return
    with tempfile.TemporaryDirectory(prefix="03b_index_") as tmp:
        db = sqlite3.connect(str(Path(tmp) / "index.sqlite"))
        try:
            db.execute("CREATE TABLE files (name TEXT PRIMARY KEY, k TEXT NOT NULL) WITHOUT ROWID")
            with os.scandir(slide_dir) as entries:
                for entry in entries:
                    if entry.is_file(follow_symlinks=True) and Path(entry.name).suffix.lower() in SUPPORTED_EXTENSIONS:
                        db.execute(
                            "INSERT OR IGNORE INTO files(name, k) VALUES (?, ?)",
                            (entry.name, _path_order_key(entry.name)),
                        )
            db.commit()
            for (name,) in db.execute("SELECT name FROM files ORDER BY k, name"):
                yield slide_dir / name
        finally:
            db.close()


def _path_order_key(name: str) -> str:
    """# MỚI (P08-FX #11): sibling-path sort key equal to pathlib's comparison."""
    return name.lower() if _PATH_ORDER_CASEFOLD else name


def _sources_digest(slide_dir: Path) -> str:
    """# MỚI (P08): streaming stat digest of the source layout.

    name/size/mtime_ns per source in sorted order, hashed incrementally --
    never a source list in RAM. Any add/remove/modify of a source changes
    the digest, which is part of the ingest generation fingerprint.
    """
    digest = hashlib.sha256()
    for path in _iter_image_paths(slide_dir):
        stat = path.stat()
        line = json.dumps(
            {"name": path.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns},
            sort_keys=True,
            separators=(",", ":"),
        )
        digest.update(line.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _probe_source(path: Path) -> dict[str, Any]:
    """# MỚI (P08): P04 contract probe -- metadata-only, never decodes pixels.

    Thin wrapper so tests can stub the probe; failures surface as
    SourceRejected -> per-file status.
    """
    return probe_header(path)


def _short_reason(exc: BaseException) -> str:
    """# MỚI (P08): bounded, sanitized status detail (no traceback, no egress)."""
    if isinstance(exc, _IsolatedSlideError):  # MỚI (PB-011): detail computed in the slide's own process
        return exc.detail
    return f"{type(exc).__name__}: {str(exc)[:200]}"


def _log_alias(slide_id: str) -> str:
    """# MỚI (P08-FX #16, PB-015): pseudonym of a slide identifier for LOG text.

    Same helper/salt as stages 02/03 (workspace-root salt, never the CWD), so
    aliases join across stages. Artifacts (manifest/status CSV) keep real IDs.
    """
    return mask_alias(slide_id)


def _patch_log_name(slide_id: str, patch_id: str) -> str:
    """# MỚI (P08-FX #16): patch file name for logs with the slide part pseudonymized."""
    suffix = patch_id[len(slide_id):] if patch_id.startswith(slide_id) else ""
    return f"{_log_alias(slide_id)}{suffix}.jpg"


def _source_error_status(exc: BaseException, default: str = "error_corrupt") -> str:
    """# MỚI (P08-FX #3/#8): terminal status for a per-source read failure.

    A missing plane/channel policy is a policy rejection, not a corrupt file
    (PB-012 taxonomy); a decompression-bomb refusal is a decode-budget limit.
    Every other reader/OS error keeps the existing ``default`` status.
    """
    if isinstance(exc, PlaneSelectionRequired):
        return "rejected:plane_selection"
    if isinstance(exc, ChannelPolicyUndefined):
        return "rejected:channel_policy"
    if isinstance(exc, Image.DecompressionBombError):
        return "error_decode_budget"
    return default


# MỚI (P09 run_002 F-06, PB-012): errno values of a full temp/output volume.
_DISK_FULL_ERRNOS = frozenset(
    code for code in (getattr(errno, "ENOSPC", None), getattr(errno, "EDQUOT", None)) if code is not None
)


def _grid_source_error_status(exc: BaseException, default: str = "error_corrupt") -> str:
    """# MỚI (P09 run_002 F-06, PB-012): status for a failure inside the bounded grid path.

    A reader memory-budget refusal, a missing codec library and a full temp
    volume (the on-disk mask staging file) are resource / environment
    conditions -- reporting them as ``error_corrupt`` makes a good source look
    damaged and invites replacing it. Every other failure keeps exactly the
    existing P08 mapping (``_source_error_status``), so genuine corruption is
    still ``error_corrupt``. All returned labels keep the ``error`` prefix, so
    the source still counts as failed (non-zero exit, no sidecar commit).
    The P08-only routes (resize / auto SMALL) keep ``_source_error_status``.
    """
    if isinstance(exc, DecodeBudgetExceeded):
        return "error_decode_budget"
    if isinstance(exc, MissingNativeDependency):
        return "error_dependency"
    if isinstance(exc, OSError) and exc.errno in _DISK_FULL_ERRNOS:
        return "error_write"
    return _source_error_status(exc, default)


def _cell_tissue_ratio(count: Any, size: int) -> float:
    """# MỚI (P09 run_002 F-05): legacy ``float(patch_mask.mean())`` from an exact count.

    ``count`` is the exact tissue-pixel count of one ``size`` x ``size`` cell
    (an ``np.int64`` from the streamed mask). ``count / (size * size)`` is the
    same correctly rounded float64 as the legacy ``mean()`` of the boolean cell
    (the sum is an exact integer); returning a *Python* float matters for the
    ``round(ratio, 4)`` that is serialized: ``round()`` of an ``np.float64``
    multiplies / rints / divides and differs from Python's correctly rounded
    ``round(float, 4)`` for some counts (e.g. size 200: 4417 of 40001 counts).
    The keep/drop decision uses the unrounded ratio and is unaffected.
    """
    return float(count) / (size * size)


def _decode_budget_reason(
    width: int, height: int, channels: Any, extra_bytes: int = 0, bit_depth: Any = None
) -> str | None:
    """# MỚI (P08-FX #8): header-dims budget check BEFORE any PIL full decode.

    Estimate per pixel = source bands x bytes-per-sample + 3 RGB bytes (the
    P09 grid estimate, which already counts 2 bytes for uint16), plus the
    32-bit intermediate PIL uses when converting >8-bit samples, plus any
    policy canvas. Returns the status detail when over budget, so a
    huge/hostile header becomes a per-file terminal status instead of a
    DecompressionBombError / OOM that kills the cohort. Never raises the guard.
    SỬA (P08-FX r2 W14): bytes per sample were ignored (16/32-bit sources).
    """
    bands = int(channels) if isinstance(channels, int) and channels > 0 else 3
    bits = int(bit_depth) if isinstance(bit_depth, int) and bit_depth > 0 else 8
    bytes_per_sample = (bits + 7) // 8
    per_pixel = bands * bytes_per_sample + 3 + (4 if bytes_per_sample > 1 else 0)
    est_bytes = int(width) * int(height) * per_pixel + int(extra_bytes)
    if est_bytes > _DECODE_BUDGET_BYTES:
        return (
            f"{width}x{height} bands={bands} ~{est_bytes >> 20} MiB exceeds decode budget "
            f"{_DECODE_BUDGET_BYTES >> 20} MiB"
        )
    return None


def _save_jpeg_atomic(image: Image.Image, target: Path) -> None:
    """# MỚI (P08-FX #6): atomic JPEG write -- encode -> decode-validate -> temp -> fsync -> os.replace.

    Same guarantees as stage 03 ``_atomic_save_jpeg`` (P07) and the same
    encoder call as the legacy ``image.save(<path>.jpg)`` (format JPEG, PIL
    defaults), so the published bytes are unchanged (A). The JPEG (tens of
    KB) is encoded and decode-validated in memory, then written ONCE to a
    unique exclusive-create temp file, fsynced and atomically replaced -- one
    file open per patch, like the legacy writer. A failure (disk full, kill)
    leaves the previous ``target`` untouched and never a truncated JPEG at the
    final path; only a temp file this call created is removed on error.
    SỬA (P09 JPEG-temp sweep): that cleanup is skipped by a hard kill
    (TerminateProcess / SIGKILL); the temp name ``.<target.name>.<16 hex>.tmp``
    is mirrored by ``_jpeg_tmp_name_pattern`` and swept once per slide by
    ``_sweep_stale_jpeg_temps`` -- change the three together (contract test:
    tests/test_03b_jpeg_tmp_sweep.py).
    """
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    data = buffer.getvalue()
    # Decode-validate: a truncated/corrupt JPEG never reaches the final path.
    with Image.open(io.BytesIO(data)) as check:
        check.load()
    tmp_path = target.with_name(f".{target.name}.{secrets.token_hex(8)}.tmp")
    created = False
    try:
        with tmp_path.open("xb") as handle:
            created = True
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        _retry_sharing(lambda: os.replace(tmp_path, target))
    except BaseException:
        if created:
            tmp_path.unlink(missing_ok=True)
        raise


# MỚI (P09 JPEG-temp sweep): every patch_id 03b writes is ``<slide_id>_<n>`` (resize, grid, auto one-patch
# route) or ``<slide_id>_<n>_<m>`` (auto dice route), ``n`` / ``m`` formatted ``:04d`` -- four digits, or
# five and more without a leading zero.
_PATCH_INDEX_PATTERN = r"(?:[0-9]{4}|[1-9][0-9]{4,})"
_JPEG_TMP_TOKEN_PATTERN = r"[0-9a-f]{16}"  # secrets.token_hex(8) in _save_jpeg_atomic


def _jpeg_tmp_name_pattern(slide_id: str) -> re.Pattern[str]:
    """# MỚI (P09 JPEG-temp sweep): whole-name pattern of ``_save_jpeg_atomic``'s temp file for one slide.

    ``.<patch_id>.jpg.<16 lower-case hex>.tmp`` with ``patch_id`` one of the shapes above. ``slide_id`` is
    matched literally (``re.escape``) and case-sensitively, exactly as it was written; use ``fullmatch``.
    """
    index = _PATCH_INDEX_PATTERN
    return re.compile(
        r"\." + re.escape(slide_id) + "_" + index + "(?:_" + index + r")?\.jpg\." + _JPEG_TMP_TOKEN_PATTERN + r"\.tmp"
    )


def _sweep_stale_jpeg_temps(patch_dir: Path, slide_id: str) -> int:
    """# MỚI (P09 JPEG-temp sweep): remove the JPEG temp files a hard-killed run left in ONE slide's patch dir.

    ``_save_jpeg_atomic`` unlinks its temp on every exception, but a TerminateProcess / SIGKILL / power loss
    while it writes skips that cleanup. The rerun publishes the right JPEG under a NEW random temp name, so the
    old ``.<patch_id>.jpg.<16 hex>.tmp`` was never reused, replaced or removed (the manifest / status temps are
    already swept by their own writers). Called once per slide, after its patch dir exists and before its first
    JPEG write.

    Invariants: only regular files directly inside ``patch_dir`` (no recursion, no symlink, no directory) whose
    WHOLE name matches ``_jpeg_tmp_name_pattern(slide_id)`` are removed. JPEGs, the generation sidecar, ``.txn-*``
    staging dirs, other slides' dirs and every other name are never touched, so outputs, row alignment, the
    ownership / resume gate and ``--append`` / ``--overwrite`` are unchanged. A temp that cannot be removed (held
    open elsewhere, no permission) is kept and counted in one WARNING; nothing here raises or changes a status or
    the exit code. Like the manifest / status temps it assumes one writer per slide patch dir (P15 / GUI output
    owners); on Windows a temp a live writer still holds open cannot be deleted, so it is left alone. Memory is
    bounded (a directory stream; only matching names are kept). Logs carry the slide alias and counts, never a
    file name (names embed the slide id, PB-015).

    Returns the number of temp files removed.
    """
    pattern = _jpeg_tmp_name_pattern(slide_id)
    stale: list[str] = []
    try:
        with os.scandir(patch_dir) as entries:
            for entry in entries:
                if not entry.name.endswith(".tmp") or pattern.fullmatch(entry.name) is None:
                    continue
                try:
                    if entry.is_file(follow_symlinks=False):
                        stale.append(entry.path)
                except OSError:
                    continue  # unreadable entry: not provably ours
    except FileNotFoundError:
        return 0  # no patch dir, nothing to sweep
    except OSError as exc:
        LOGGER.warning(
            "Slide %s: could not scan the patch directory for stale JPEG temp files (%s)",
            _log_alias(slide_id), type(exc).__name__,
        )
        return 0
    removed = kept = 0
    patient = True  # Windows sharing retry (~1 s) only until one temp proves unremovable
    for path in stale:
        try:
            if patient:
                _retry_sharing(lambda path=path: os.unlink(path))
            else:
                os.unlink(path)
            removed += 1
        except FileNotFoundError:
            continue  # already gone (its owner or a concurrent sweep removed it)
        except OSError:
            kept += 1
            patient = False
    if removed:
        LOGGER.info(
            "Slide %s: removed %d stale JPEG temp file(s) left by an interrupted run", _log_alias(slide_id), removed,
        )
    if kept:
        LOGGER.warning(
            "Slide %s: %d stale JPEG temp file(s) could not be removed and were kept", _log_alias(slide_id), kept,
        )
    return removed


def _parse_pad_color(value: str) -> tuple[int, int, int]:
    """# MỚI (P08): --pad-color accepts white|black|R,G,B."""
    lowered = value.strip().lower()
    if lowered == "white":
        return (255, 255, 255)
    if lowered == "black":
        return (0, 0, 0)
    parts = [p.strip() for p in value.split(",")]
    if len(parts) == 3:
        try:
            channels = tuple(int(p) for p in parts)
        except ValueError:
            channels = ()
        if len(channels) == 3 and all(0 <= c <= 255 for c in channels):
            return channels  # type: ignore[return-value]
    raise ValueError(f"--pad-color phải là white|black|R,G,B, nhận: {value!r}")


def _policy_resize(
    image: Image.Image, size: int, kernel: str, aspect: str, pad_color: str
) -> Image.Image:
    """# MỚI (P08, class-C policy): resize policy for auto/mixed routes ONLY.

    distort   = stretch to size x size with --resize-kernel (the legacy
                default kernel is BILINEAR, matching --mode resize).
    preserve  = fit by min-scale factor, remaining border padded (centered)
                with --pad-color.

    Never used on the legacy --mode resize path (that path stays byte-exact).
    """
    base = image.convert("RGB")
    kernel_filter = _RESIZE_KERNELS[kernel]
    if aspect == "distort":
        return base.resize((size, size), kernel_filter)
    scale = min(size / base.width, size / base.height)
    new_w = max(1, int(round(base.width * scale)))
    new_h = max(1, int(round(base.height * scale)))
    resized = base.resize((new_w, new_h), kernel_filter)
    canvas = Image.new("RGB", (size, size), _parse_pad_color(pad_color))
    canvas.paste(resized, ((size - new_w) // 2, (size - new_h) // 2))
    return canvas


def _policy_pad(image: Image.Image, size: int, pad_color: str) -> Image.Image:
    """# MỚI (P08, class-C policy): pure pad, scale=1, centered -- no upscale."""
    base = image.convert("RGB")
    if base.width > size or base.height > size:
        raise ValueError(
            f"--small-policy pad yêu cầu ảnh <= {size}x{size}, nhận {base.width}x{base.height}"
        )
    canvas = Image.new("RGB", (size, size), _parse_pad_color(pad_color))
    canvas.paste(base, ((size - base.width) // 2, (size - base.height) // 2))
    return canvas


def _policy_pad_to_multiple(image: Image.Image, size: int, pad_color: str) -> Image.Image:
    """# MỚI (P08, class-C policy): pad each dim up to the nearest multiple of
    --size (aspect preserved, centered) so the result can be grid-diced."""
    base = image.convert("RGB")
    canvas_w = ((base.width + size - 1) // size) * size
    canvas_h = ((base.height + size - 1) // size) * size
    canvas = Image.new("RGB", (canvas_w, canvas_h), _parse_pad_color(pad_color))
    canvas.paste(base, ((canvas_w - base.width) // 2, (canvas_h - base.height) // 2))
    return canvas


def _otsu_threshold(arr: np.ndarray) -> int:
    """Verbatim copy of 02_tissue_mask.py::create_tissue_mask's inner
    otsu_threshold, kept in sync by inspection since the original is a
    closure and cannot be imported directly."""
    hist, _ = np.histogram(arr, bins=256, range=(0, 256))
    total = arr.size
    sum_total = float(arr.sum())
    sum_foreground = 0.0
    weight_background = 0.0
    max_variance = 0.0
    threshold = 0

    for t in range(256):
        weight_background += hist[t]
        if weight_background == 0:
            continue
        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break
        sum_foreground += t * hist[t]
        mean_background = sum_foreground / weight_background
        mean_foreground = (sum_total - sum_foreground) / weight_foreground
        variance = weight_background * weight_foreground * (mean_background - mean_foreground) ** 2
        if variance > max_variance:
            max_variance = variance
            threshold = t
    return threshold


def _build_tissue_mask(image: Image.Image) -> np.ndarray:
    """Legacy oracle/fallback path: same Otsu + open/close pipeline as
    02_tissue_mask.py, returning a boolean array at the image's own resolution.

    P09 note: production grid/auto LARGE paths use ``GridTissueMaskStream``
    (byte-identical counts) instead of this in-memory formula.  This function
    is kept (a) as the parity oracle for the P09 test suites and (b) as the
    bounded in-memory path for *exotic* sources (non-8-bit / palette TIFF)
    that fit inside the PIL decode budget -- their pixels/formulas are
    exactly the legacy ones because this IS the legacy code.
    """
    width, height = image.size
    scale = 0.25
    resized = image.resize((max(1, int(width * scale)), max(1, int(height * scale))))
    gray = np.array(resized.convert("L"), dtype=np.uint8)
    blur = np.array(Image.fromarray(gray).filter(ImageFilter.GaussianBlur(radius=1)))

    threshold_value = _otsu_threshold(blur)
    # See 02_tissue_mask.py for why this must not use an area-majority
    # heuristic: H&E tissue is reliably darker than the background regardless
    # of what fraction of the frame it covers, which matters a lot here since
    # a pre-cut tile is often tissue-dominant (unlike a full WSI with a large
    # white border).
    binary = (blur <= threshold_value).astype(np.uint8) * 255

    mask_img = Image.fromarray(binary.astype(np.uint8))
    mask_img = mask_img.filter(ImageFilter.MinFilter(3))
    mask_img = mask_img.filter(ImageFilter.MaxFilter(3))
    cleaned = np.array(mask_img).astype(np.uint8)

    mask_resized = np.array(Image.fromarray(cleaned).resize((width, height), Image.NEAREST))
    return mask_resized > 0


# ---------------------------------------------------------------------------
# MỚI (P09): bounded grid sources -- streaming mask counts + window decode.
#
# A grid source exposes:
#   width / height                    (probe or decoded dims)
#   cell_counts(size)                 (nyc, nxc) int64 tissue-pixel counts,
#                                      byte-identical to the legacy
#                                      int(patch_mask.sum()) per cell
#   read_patch_rgb(x, y, size)        (size, size, 3) uint8, the exact legacy
#                                      np.array(convert("RGB")) cell slice
#   close()
#
# No implementation materializes a full-resolution mask or a second copy of
# the decoded frame beyond what the legacy algorithm already required (small
# in-budget PNG/JPEG are decoded once -- bounded by _DECODE_BUDGET_BYTES).
# ---------------------------------------------------------------------------

_GRID_BAND_BYTES = 64 * 1024 * 1024  # target bytes per streamed band

# MỚI (P09 F-09b): decoded bytes of one window read by the tile-streaming mask pass (a group of whole tile
# columns of ONE tile row; fewer reader calls than one call per tile, still far below the band budget).
_TILE_WINDOW_BYTES = 4 * 1024 * 1024

# MỚI (P09 F-09): tissue-mask engine of every streamed grid source.  Execution only: the
# blurred plane, Otsu threshold and counts are byte-identical for every engine (class A), so
# the choice is NOT part of the generation fingerprint.  Set once per process by _main().
_MASK_ENGINE: dict[str, Any] = {"engine": "auto", "backend": None}


def configure_mask_engine(engine: str = "auto", backend: Any = None) -> None:
    """``engine`` auto|python|cpp; ``backend`` = router from ``mask_backend_from_config``."""
    if engine not in ("auto", "python", "cpp"):
        raise ValueError(f"engine must be auto, python or cpp, got {engine!r}")
    _MASK_ENGINE.update(engine=engine, backend=backend)


def _mask_stream(width: int, height: int) -> GridTissueMaskStream:
    """MỚI (P09 F-09): the configured mask engine (default auto: numpy unless a reviewed
    native capability was supplied)."""
    return GridTissueMaskStream(width, height, engine=_MASK_ENGINE["engine"], backend=_MASK_ENGINE["backend"])


# MỚI (P09 run_002 F-02, PB-005): FIXED reader working-set cap for TIFF layouts
# whose segments are decoded whole (every tiled TIFF and every compressed
# stripped TIFF). The reader preflights output band + 2 x decoded segment +
# compressed segment (+ its offset-table reserve) before any decode, and that
# total must fit this cap whatever the image area; a layout that does not fit
# ends as a bounded `error_decode_budget` terminal status instead of an
# area-proportional allocation (the old 4*W*H*max(spp,4) + 128 MiB budget never
# tripped: a 12000x9000 single-strip LZW TIFF grew RSS by 1.5x the raster and
# re-decoded the strip 5x).
_WINDOWED_SEGMENT_BUDGET_BYTES = 512 * 1024 * 1024

# MỚI (P09 run_002 F-07, PB-005): peak bytes per source pixel of the in-memory
# routes, model: PIL raster 4 B/px (RGB/RGBA/CMYK), numpy RGB copy 3 B/px, legacy
# full-res mask ~3 B/px, 1 B/px slack. They replace the old (bands + 3) B/px
# estimate (6 B/px for RGB) that under-counted the measured peak of the old code
# (7000x6000, Python 3.10: PNG 12.9 B/px, JPEG-in-TIFF 10.2 B/px). Measured with
# the fix (7000x6000, worst of Python 3.10 / 3.14): PNG RGB 7.4, RGBA 11.5, L 8.4,
# JPEG-in-TIFF (legacy route) 10.4 B/px -- each stays below its estimate
# (8 / 12 / 9 / 11 B/px; the margin is only 4-8%, it is a heuristic, not a guarantee).
_PIL_RASTER_BYTES_PER_PIXEL = 4
_NUMPY_RGB_BYTES_PER_PIXEL = 3
_LEGACY_MASK_BYTES_PER_PIXEL = 3
_ESTIMATE_SLACK_BYTES_PER_PIXEL = 1
_DECODED_ROUTE_MIN_BYTES_PER_PIXEL = (
    _PIL_RASTER_BYTES_PER_PIXEL + _NUMPY_RGB_BYTES_PER_PIXEL + _ESTIMATE_SLACK_BYTES_PER_PIXEL
)


def _decoded_route_bytes_per_pixel(mode: str) -> int:
    """# MỚI (P09 run_002 F-07): peak B/px of the PNG/JPEG route for a PIL ``mode``.

    PIL raster of the source (1 B/px for 1/L/P, 2 for I;16*, else 4) + a second
    raster while a non-RGB source is converted + the numpy RGB copy + slack. An
    RGB source is used as is (``convert("RGB")`` would only copy it).
    """
    if mode in ("1", "L", "P"):
        raster = 1
    elif mode.startswith("I;16"):
        raster = 2
    else:
        raster = _PIL_RASTER_BYTES_PER_PIXEL
    convert_copy = 0 if mode == "RGB" else _PIL_RASTER_BYTES_PER_PIXEL
    return raster + convert_copy + _NUMPY_RGB_BYTES_PER_PIXEL + _ESTIMATE_SLACK_BYTES_PER_PIXEL


_RGB_STRIP_BYTES = 16 * 1024 * 1024  # transient PIL strip raster while copying an RGB image to numpy


def _rgb_image_to_array(rgb: Image.Image) -> np.ndarray:
    """# MỚI (P09 run_002 F-07): (H, W, 3) uint8 copy of an RGB PIL image, ONE 3 B/px allocation.

    ``np.asarray(image)`` goes through ``Image.tobytes()``, which keeps its chunk list next to
    the joined bytes (2 x 3 B/px transient on top of PIL's 4 B/px raster, measured 8.9 B/px
    peak vs the 7 B/px modelled). Copying fixed-height strips into a preallocated array yields
    the same bytes (``crop`` + ``tobytes`` of an RGB strip) with a bounded transient.
    """
    width, height = rgb.size
    pixels = np.empty((height, width, 3), np.uint8)
    rows = max(1, _RGB_STRIP_BYTES // max(1, width * _PIL_RASTER_BYTES_PER_PIXEL))
    for top in range(0, height, rows):
        bottom = min(height, top + rows)
        pixels[top:bottom] = np.frombuffer(
            rgb.crop((0, top, width, bottom)).tobytes(), dtype=np.uint8
        ).reshape(bottom - top, width, 3)
    return pixels


def _dtype_itemsize(dtype: str) -> int:
    """# MỚI (P09 run_002 F-07): bytes per sample of a probe dtype string (conservative 8 if unknown)."""
    try:
        return max(1, int(np.dtype(dtype).itemsize))
    except TypeError:
        return 8


def _legacy_route_bytes_per_pixel(samples: int, itemsize: int) -> int:
    """# MỚI (P09 run_002 F-07): peak B/px of the exotic-TIFF ``_LegacyGridSource`` route.

    PIL source raster (``samples * itemsize``, at least the 4 B/px RGB raster
    the conversion produces) + numpy RGB copy + the legacy full-resolution mask
    + slack; sources wider than 8 bit add the 32-bit intermediate PIL uses
    (same rule as ``_decode_budget_reason``, P08-FX r2 W14).
    """
    source = max(int(samples) * int(itemsize), _PIL_RASTER_BYTES_PER_PIXEL)
    wide_intermediate = _PIL_RASTER_BYTES_PER_PIXEL if itemsize > 1 else 0
    return (
        source + _NUMPY_RGB_BYTES_PER_PIXEL + _LEGACY_MASK_BYTES_PER_PIXEL
        + _ESTIMATE_SLACK_BYTES_PER_PIXEL + wide_intermediate
    )

# MỚI (P09-FX OME): explicit channel policy for OME channel stacks (--mode grid only).
# "reject" keeps the P08-FX behaviour (validation refuses the source).
# "ome_pseudocolor_subtractive" renders the stack with the P05 policy v1 the user
# approved on 2026-10-12 (class C; the same reader rendering stages 02/03 use).
_CHANNEL_POLICY_CHOICES = ("reject", "ome_pseudocolor_subtractive")
# MỚI (P09 run_002 F-03): page choice for a plain multi-page TIFF; ONE flag for every --mode.
# "first" = page 0 (default, legacy-engine parity); "reject" = refuse the source (never pick silently).
_TIFF_PAGE_POLICY_CHOICES = ("first", "reject")
# MỚI (QC-01, 2026-11-09): source-QC gate of --mode grid (_scan_source_qc / _grid_mask_qc).
# "warn" (CLI default) = qc_warning:* statuses only (rows/JPEGs/fingerprint unchanged);
# "reject" = also refuse low-resolution / CytAssist-format sources before any decode; "off" = legacy.
_SOURCE_QC_CHOICES = ("warn", "reject", "off")
_SOURCE_QC_VERSION = 1
_SOURCE_QC_DEFAULT_MAX_UM_PER_PX = 1.0
# 10x Visium CytAssist capture formats (height, width): slide-overview photos (~4.6 um/px), never WSIs.
_SOURCE_QC_OVERVIEW_SHAPES = frozenset({(3000, 3000), (3000, 3200), (3200, 3000)})
# A TIFF-tag "calibration" coarser than this is a print-DPI default (<= ~1270 dpi), not an optical one.
_SOURCE_QC_PRINT_DPI_UM_PER_PX = 20.0
# Length unit -> micrometres, for OME PhysicalSizeXUnit / ImageJ "unit=" calibrations.
_SOURCE_QC_UNIT_TO_UM = {
    "µm": 1.0, "μm": 1.0, "um": 1.0, "micron": 1.0, "microns": 1.0, "micrometer": 1.0,
    "nm": 1e-3, "mm": 1e3, "cm": 1e4, "m": 1e6,
}
# MỚI (QC-02, 2026-11-10): slide-folder advisory (_slide_dir_qc). Extensions the WSI registry
# (stage 01, src/utils/source_registry.py) admits but 03b never ingests; a contract test keeps this
# equal to source_registry.SUPPORTED_EXTENSIONS - SUPPORTED_EXTENSIONS.
_WSI_FLOW_ONLY_EXTENSIONS = frozenset({".svs", ".ndpi", ".mrxs", ".qptiff", ".bif", ".vms", ".vmu"})
# Other raster / microscopy containers 03b does not ingest. Sidecars (.csv, .json, .txt ...) are
# deliberately NOT listed: ignoring them loses no pixel, so they are never reported on their own.
_IMAGE_LIKE_IGNORED_EXTENSIONS = _WSI_FLOW_ONLY_EXTENSIONS | frozenset(
    {".scn", ".czi", ".dcm", ".svslide", ".bmp", ".gif", ".webp", ".jp2", ".j2k", ".jpx", ".jfif"}
)
_SLIDE_QC_NOISE_NAMES = frozenset({"thumbs.db", "desktop.ini"})  # OS shell housekeeping, never an input
_SLIDE_QC_MAX_SAMPLES = 5  # sample file names kept per status detail
_SLIDE_QC_MAX_EXTENSIONS = 8  # distinct extensions kept per status detail
_OME_COMPOSITE_BAND_BYTES = 64 * 1024 * 1024  # target composite working set per band
_OME_COMPOSITE_BYTES_PER_PIXEL = 56  # reader reserve of _composite_region (48 + 7 B/px, rounded up)
_OME_COMPOSITE_BUDGET_BYTES = 512 * 1024 * 1024  # FIXED working-set cap, independent of image area

# Windowed (tifffile) decode is byte-parity-proven for lossless TIFF classes.
# Compression tokens accepted on the windowed path; codecs other than NONE go
# through tifffile -> imagecodecs decoders, so they are only accepted when the
# runtime actually has imagecodecs (else: legacy in-budget PIL path).
try:
    import imagecodecs as _imagecodecs  # noqa: F401  # MỚI (P09): capability probe

    _WINDOWED_TIFF_TOKENS = ("NONE", "LZW", "DEFLATE", "ADOBE_DEFLATE", "PACKBITS")
except ImportError:
    _WINDOWED_TIFF_TOKENS = ("NONE",)
# MỚI (P09 run_002 F-04, PB-012): lossless codecs the windowed reader decodes through
# imagecodecs. A source using one of them while imagecodecs is not importable is blocked
# by the ENVIRONMENT, not by the file: the advice is "install the package", never "re-encode".
_IMAGECODECS_TIFF_TOKENS = ("LZW", "DEFLATE", "ADOBE_DEFLATE", "PACKBITS")

# FIX (P09): color-layout classes whose tifffile window decode differs from
# the legacy PIL path (miniswhite is NOT inverted by page.decode, planar-
# separate stores planes apart, CMYK needs a real conversion). Only plain
# minisblack/RGB chunky layouts route to the windowed path; everything else
# falls back to the legacy in-budget decode (or a terminal budget status).
# SỬA (P09 intake): match canonical tag names, independent of IntEnum.__str__.
_WINDOWED_TIFF_PHOTOMETRIC = ("MINISBLACK", "RGB")
_WINDOWED_TIFF_PLANARCONFIG = ("CONTIG", "NONE")
# MỚI (P09 run_002 F-01): ExtraSamples tuples whose 4th sample the windowed
# path may simply drop (0 = unspecified -> PIL "RGB"/RGBX, 2 = unassociated
# alpha -> PIL "RGBA" whose alpha ``convert("RGB")`` discards).
_WINDOWED_EXTRASAMPLES_DROPPED = ((0,), (2,))


def _windowed_sample_layout_ok(photometric: str, samples: int, extrasamples: tuple[int, ...]) -> bool:
    """# MỚI (P09 run_002 F-01, PB-006/PB-007 sibling classes): sample layouts whose
    native window decode followed by ``_WindowedGridSource._to_rgb`` (replicate
    gray / drop a 4th sample) equals PIL ``Image.open().convert("RGB")``:

      MINISBLACK x 1 sample                 PIL "L"
      RGB x 3 samples                       PIL "RGB"
      RGB x 4 samples, ExtraSamples (0,)|(2,)  PIL "RGB"/"RGBA", alpha dropped

    Everything else is refused here and falls back to the legacy PIL decode
    (in budget) or a terminal status: ExtraSamples (1,) is *associated*
    (premultiplied) alpha that PIL un-premultiplies, and MINISBLACK with extra
    samples is not identifiable by PIL at all -- reading its first three
    samples as RGB invents a colour meaning.
    """
    if photometric == "MINISBLACK":
        return samples == 1 and not extrasamples
    if photometric == "RGB":
        if samples == 3:
            return not extrasamples
        if samples == 4:
            return tuple(extrasamples) in _WINDOWED_EXTRASAMPLES_DROPPED
    return False


def _tiff_decode_layout(path: Path, page: int | None = None) -> dict[str, Any]:
    """# MỚI (P09 run_002 F-01/F-02): TIFF header facts the reader probe lacks (no pixels).

      extrasamples        ExtraSamples tag of the page (tuple of ints, () if absent)
      row_read_fast_path  True when the reader serves windows by reading only the requested
                          rows of an UNCOMPRESSED stripped page (the same predicate as
                          ``_TifffileBackend._decode_window``); every other layout decodes
                          each intersecting tile/strip whole.
      segment_rows        MỚI (P09 F-09): rows per decoded segment (tile length, or strip
                          height clipped to the image) -- the row period that band starts
                          are aligned to so no segment is decoded by two bands.
      segment_cols        MỚI (P09 F-09b): columns per decoded segment -- the tile width of a
                          TILED page, None for strips (a strip spans the whole width, so there is
                          nothing to stream column-wise).
    """
    import tifffile

    with tifffile.TiffFile(path) as handle:
        layout = handle.pages[0 if page is None else int(page)].keyframe
        itemsize = int(np.dtype(layout.dtype).itemsize)
        segment_rows = (
            int(layout.tilelength) if layout.is_tiled
            else min(int(layout.imagelength), max(1, int(layout.rowsperstrip)))
        )
        return {
            "segment_rows": segment_rows,
            "segment_cols": int(layout.tilewidth) if layout.is_tiled else None,  # MỚI (P09 F-09b)
            "extrasamples": tuple(int(e) for e in (layout.extrasamples or ())),
            "row_read_fast_path": bool(
                not layout.is_tiled
                and int(layout.compression) == 1
                and int(layout.predictor) == 1
                and int(layout.fillorder) == 1
                and int(layout.bitspersample) == 8 * itemsize
            ),
        }


def _tiff_tag_name(value: object, enum_name: str) -> str:
    """Preserve TIFF tag semantics across named and numeric enum strings."""
    # MỚI (P09 intake): probe metadata stays unchanged for other consumers.
    import tifffile

    text = str(value).upper()
    try:
        return getattr(tifffile, enum_name)(int(text)).name
    except ValueError:
        return text.removeprefix(f"{enum_name}.")


# ---------------------------------------------------------------------------
# MỚI (P09 run_002 F-04, pixel policy approved by the user 2026-10-19): bounded windowed route
# for JPEG-compressed TIFF above the PIL decode budget -- a VERSIONED DECODER-PARITY policy.
#
# Pixels of the route = ``TiffPage.decode`` (imagecodecs libjpeg-turbo) through the P05 reader
# window; they must be BYTE-EQUAL to the legacy oracle ``Image.open().convert("RGB")``
# (Pillow -> libtiff -> libjpeg-turbo). Equality is not assumed: it is proven on a matrix
# (tests/test_03b_grid_run002_fixes.py::TestF04JpegTiffWindowedRoute; evidence
# fix_runs/FX_*_f04_jpeg_tiff_route/logs/parity_matrix_*: 900/900 layouts byte-equal on two
# runtimes whose two libjpeg-turbo builds differ) and re-proven at run time by a decoder
# self-test (``_jpeg_tiff_decoder_parity``): if the installed decoder pair ever disagrees, the
# route is closed and the source stays BLOCKED with the reason. Files that the PIL route can
# already take (within budget) keep using it: their pixels are the oracle by construction.
# ---------------------------------------------------------------------------
_JPEG_TIFF_ROUTE_ID = "tiff_jpeg_windowed"
_JPEG_TIFF_ROUTE_VERSION = 1
_JPEG_PARITY_CACHE: tuple[bool, str] | None = None  # one self-test per process


def _jpeg_tiff_layout_ok(dtype: str, samples: int, compression: str, photometric: str, planarconfig: str) -> bool:
    """# MỚI (P09 run_002 F-04): JPEG-in-TIFF layouts the parity matrix covers.

    Compression JPEG (7) only -- not old-style JPEG, JPEG 2000/XL or lossless JPEG -- uint8, chunky
    planes, and either 3 samples tagged YCBCR (tifffile) or RGB (Pillow/libtiff, Aperio-style:
    the JPEG stream carries YCbCr, the TIFF tag says RGB) or 1 MINISBLACK sample (PIL "L").
    Anything else (CMYK/4 samples, 16-bit, planar-separate, ...) is not covered and stays BLOCKED.
    """
    if compression != "JPEG" or dtype != "uint8" or planarconfig not in _WINDOWED_TIFF_PLANARCONFIG:
        return False
    if samples == 3:
        return photometric in ("YCBCR", "RGB")
    return samples == 1 and photometric == "MINISBLACK"


def _jpeg_tiff_decoder_identity() -> dict[str, str]:
    """# MỚI (P09 run_002 F-04): versions of the components that PRODUCE the route's pixels.

    Goes into the generation payload (hence the fingerprint) of every slide that uses the route,
    so JPEGs written under one decoder pair are never reused under another. Pillow is not listed:
    it is the oracle the parity is checked against, not a producer of these pixels.
    """
    import tifffile

    identity = {"tifffile": str(tifffile.__version__)}
    try:
        import imagecodecs

        identity["imagecodecs"] = str(imagecodecs.__version__)
        identity["imagecodecs_libjpeg"] = str(imagecodecs.jpeg8_version())
    except Exception:  # noqa: BLE001 - identity must never raise; absence is itself information
        identity["imagecodecs"] = "unavailable"
    return identity


def _jpeg_tiff_parity_selftest() -> tuple[bool, str]:
    """# MỚI (P09 run_002 F-04): decode small synthetic JPEG-TIFFs with BOTH decoders and compare bytes.

    Cases cover chroma 4:2:0 / 4:2:2 / 4:4:4 (tifffile, YCbCr), Pillow/libtiff strips (tag RGB) and 1-sample
    gray, tiled and stripped, with sizes that are not multiples of the tile or the MCU, on noisy colour
    content. Returns ``(True, "ok")`` or ``(False, reason)`` -- never raises. Synthetic data only.
    """
    try:
        import imagecodecs  # noqa: F401
        import tifffile
    except ImportError:
        return False, "needs the 'imagecodecs' package (the file is fine)"
    width, height = 197, 133
    rng = np.random.default_rng(20261019)
    yy, xx = np.mgrid[0:height, 0:width]
    base = np.stack([xx * 255 // (width - 1), yy * 255 // (height - 1), (xx + yy) * 255 // (width + height - 2)], axis=2)
    rgb = np.clip(base + rng.normal(0.0, 25.0, base.shape), 0, 255).astype(np.uint8)
    gray = np.ascontiguousarray(rgb[:, :, 0])
    def jpeg() -> dict[str, Any]:
        # a FRESH dict per call: tifffile writes codec options back into ``compressionargs``
        return {"compression": "jpeg", "compressionargs": {"level": 90}, "metadata": None}

    cases: list[tuple[str, Callable[[Path], None], int]] = [
        ("ycbcr420_tiles", lambda p: tifffile.imwrite(p, rgb, photometric="rgb", subsampling=(2, 2), tile=(64, 64), **jpeg()), 3),
        ("ycbcr422_strips", lambda p: tifffile.imwrite(p, rgb, photometric="rgb", subsampling=(2, 1), rowsperstrip=16, **jpeg()), 3),
        ("ycbcr444_tiles", lambda p: tifffile.imwrite(p, rgb, photometric="rgb", subsampling=(1, 1), tile=(64, 64), **jpeg()), 3),
        ("pillow_strips", lambda p: Image.fromarray(rgb).save(p, compression="jpeg", quality=90), 3),
        ("gray_tiles", lambda p: tifffile.imwrite(p, gray, photometric="minisblack", tile=(64, 64), **jpeg()), 1),
    ]
    try:
        with tempfile.TemporaryDirectory(prefix="03b_jpegparity_") as tmp:
            path = Path(tmp) / "case.tif"
            for name, write, _samples in cases:
                write(path)
                with Image.open(path) as handle:
                    expected = np.asarray(handle.convert("RGB"))
                with SlideReader(path, max_decode_bytes=64 << 20, backend_priority=("tifffile",)) as reader:
                    got = _WindowedGridSource._to_rgb(reader.read_window(0, 0, width, height))
                if got.shape != expected.shape:
                    return False, f"{name}: window shape {got.shape} != PIL {expected.shape}"
                if not np.array_equal(got, expected):
                    worst = int(np.abs(got.astype(np.int16) - expected.astype(np.int16)).max())
                    return False, f"{name}: window decode differs from PIL convert('RGB') (max |diff| {worst})"
    except Exception as exc:  # noqa: BLE001 - the gate must close, not crash the cohort
        return False, f"decoder parity self-test could not run: {_short_reason(exc)}"
    return True, "ok"


def _jpeg_tiff_decoder_parity() -> tuple[bool, str]:
    """# MỚI (P09 run_002 F-04): cached result of ``_jpeg_tiff_parity_selftest`` (once per process)."""
    global _JPEG_PARITY_CACHE
    if _JPEG_PARITY_CACHE is None:
        _JPEG_PARITY_CACHE = _jpeg_tiff_parity_selftest()
    return _JPEG_PARITY_CACHE


def _jpeg_tiff_route_plan(path: Path, probe: dict[str, Any], page: int | None) -> tuple[str, Any]:
    """# MỚI (P09 run_002 F-04): may this over-budget TIFF use the JPEG windowed route?

    Returns ``("n/a", None)`` (not an eligible JPEG-in-TIFF), ``("blocked", reason)`` (eligible layout
    but the decoder-parity gate is closed) or ``("route", layout)`` (``_tiff_decode_layout`` facts).
    The caller owns the budget decision. May raise on an unreadable header (callers map it).
    """
    dtype = str(probe.get("dtype"))
    samples = int(probe.get("samples") or 1)
    compression = _tiff_tag_name(probe.get("compression") or "", "COMPRESSION")
    photometric = _tiff_tag_name(probe.get("photometric"), "PHOTOMETRIC")
    planarconfig = _tiff_tag_name(probe.get("planarconfig"), "PLANARCONFIG")
    if not _jpeg_tiff_layout_ok(dtype, samples, compression, photometric, planarconfig):
        return "n/a", None
    layout = _tiff_decode_layout(path, page)
    if layout["extrasamples"]:
        return "n/a", None  # extra samples have no JPEG meaning PIL would honour: keep BLOCKED
    ok, detail = _jpeg_tiff_decoder_parity()
    return ("route", layout) if ok else ("blocked", detail)


def _jpeg_tiff_route_sources(slide_dir: Path, skip: Container[str]) -> list[str]:
    """# MỚI (P09 run_002 F-04): names of the TIFF sources of ``slide_dir`` that will use the route.

    Metadata only (one header read per ``.tif``/``.tiff``/``.btf``). Decided BEFORE the generation fingerprint
    is computed, because the decoder identity must be part of it. Uses the same predicate as
    ``_open_grid_source`` (budget + ``_jpeg_tiff_route_plan``), so the payload and the routing agree.
    """
    names: list[str] = []
    for image_path in _iter_image_paths(slide_dir):
        if image_path.suffix.lower() not in _TIFF_EXTENSIONS or image_path.name in skip:  # SỬA (QC-02): + .btf
            continue
        try:
            probe = inspect_reader_source(image_path)
            if not probe.get("is_tiff"):
                continue
            samples = int(probe.get("samples") or 1)
            est_bytes = int(probe["width"]) * int(probe["height"]) * _legacy_route_bytes_per_pixel(
                samples, _dtype_itemsize(str(probe.get("dtype")))
            )
            if est_bytes <= _DECODE_BUDGET_BYTES:
                continue  # the PIL route takes it
            verdict, _info = _jpeg_tiff_route_plan(image_path, probe, None)
        except Exception:  # noqa: BLE001 - metadata scan; the open path reports the real status
            continue
        if verdict == "route":
            names.append(image_path.name)
    return sorted(names)


def _jpeg_tiff_route_payload(sources: list[str]) -> dict[str, Any]:
    """# MỚI (P09 run_002 F-04): the versioned policy descriptor stored in the payload / sidecar."""
    return {
        "policy_id": _JPEG_TIFF_ROUTE_ID,
        "version": _JPEG_TIFF_ROUTE_VERSION,
        "decoder": _jpeg_tiff_decoder_identity(),
        "sources": list(sources),
    }


def _tiff_plane_kind(path: Path) -> tuple[str, str]:
    """# MỚI (P08-FX r2 W2/W3/W4): logical-plane class of a TIFF, metadata only.

    Mirrors slide_reader ``_TifffileBackend._plane_analysis`` (P05 r2; parity
    is pinned by tests/test_03b_p08_fx.py) and splits its "ambiguous" class so
    the auto route's declared ``--tiff-page-policy first`` can be honoured
    only where it is a PAGE choice, never a channel/plane choice:

      single         one logical plane (incl. OME with strictly smaller
                     associated series, reduced/mask pages)
      ome_channels   OME SizeC >= 2 stored as planes (PB-006)
      declared_stack OME Z/T or comparable series, ImageJ hyperstack, or a
                     tifffile-shaped series declaring C/Z/T > 1
      multi_page     several full-resolution pages without declared axes
    """
    import tifffile

    with tifffile.TiffFile(path) as tf:
        if tf.is_ome and tf.series and tf.series[0].kind == "ome":
            s0 = tf.series[0]
            sizes = dict(zip(s0.axes, s0.shape))
            if len(tf.series) != 1:
                main_y, main_x = int(sizes.get("Y", 0)), int(sizes.get("X", 0))
                for other in tf.series[1:]:
                    other_sizes = dict(zip(other.axes, other.shape))
                    if not (int(other_sizes.get("Y", 0)) < main_y and int(other_sizes.get("X", 0)) < main_x):
                        return "declared_stack", f"OME file with {len(tf.series)} comparable series"
            sizec, sizez, sizet = sizes.get("C", 1), sizes.get("Z", 1), sizes.get("T", 1)
            if sizec == sizez == sizet == 1:
                return "single", "OME single plane"
            if sizec >= 2 and sizez == sizet == 1 and set(s0.axes) <= set("CYX"):
                return "ome_channels", f"OME SizeC={sizec}"
            return "declared_stack", f"OME axes {s0.axes} shape {tuple(s0.shape)}"
        if getattr(tf, "is_imagej", False) and tf.series:
            s0 = tf.series[0]
            if any(n > 1 for axis, n in zip(s0.axes, s0.shape) if axis not in "YXS"):
                return "declared_stack", f"ImageJ hyperstack axes {s0.axes}"
        if getattr(tf, "is_shaped", False) and tf.series:
            # Stricter than the reader: a tifffile-shaped series that DECLARES
            # channel/z/time axes is a plane stack, not a page sequence.
            s0 = tf.series[0]
            if any(n > 1 for axis, n in zip(s0.axes, s0.shape) if axis in "CZT"):
                return "declared_stack", f"shaped series axes {s0.axes}"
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
                    return "multi_page", "multiple full-resolution TIFF pages"
        return "single", "single full-resolution TIFF page"


class _GridSourceError(Exception):
    """Terminal per-source condition on the bounded grid path."""

    def __init__(self, status: str, detail: str) -> None:
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


def _stream_budget_bytes(width: int, height: int, samples: int) -> int:
    """# MỚI (P09): per-source decode budget for the windowed path.

    The windowed engine decodes the source plane once (mask pass) plus the
    kept patch windows; 4 B/px covers the RGBA window read on the openslide
    backend. A pathological strip layout (single giant strip) still trips
    DecodeBudgetExceeded -> bounded terminal per-file status, never OOM.
    Tests monkeypatch this function to prove that bound.

    SỬA (P09 run_002 F-02): this area-proportional figure is only an UPPER
    bound for the reader preflight of the uncompressed row-read fast path
    (which never decodes a whole segment; its measured RSS is the band, not
    the area). Layouts that decode whole segments are additionally capped at
    the fixed ``_WINDOWED_SEGMENT_BUDGET_BYTES`` in ``_WindowedGridSource``,
    so the preflighted working set of an accepted layout never exceeds that
    fixed cap, whatever the image area (the reader's tile/strip offset-table
    reserve is part of the capped total).
    """
    return 4 * width * height * max(samples, 4) + (128 << 20)


class _WindowedGridSource:
    """# MỚI (P09): TIFF source decoded through SlideReader windows.

    Only uint8 lossless TIFFs whose sample layout equals PIL ``convert("RGB")``
    (see ``_windowed_sample_layout_ok``) route here -- classes whose windowed
    decoding has proven byte parity against the legacy PIL path.
    SỬA (P09 run_002 F-02): layouts that decode whole segments (tiled, compressed
    strips) run under the FIXED ``_WINDOWED_SEGMENT_BUDGET_BYTES`` reader cap, so a
    pathological segment (e.g. one giant LZW strip) fails as a bounded terminal
    ``error_decode_budget`` BEFORE any decode instead of growing RSS with the
    image area; uncompressed strips are read row by row (working set = band).
    """

    def __init__(
        self, path: Path, width: int, height: int, samples: int, page: int | None = None,
        whole_segment_decode: bool = True, segment_rows: int | None = None,
        segment_cols: int | None = None,
    ) -> None:
        self._path = path
        self.width = width
        self.height = height
        self._samples = samples
        # MỚI (P09 F-09): rows per whole-decoded segment (None = unknown / rows are read directly).
        self._segment_rows = int(segment_rows) if segment_rows and whole_segment_decode else None
        # MỚI (P09 F-09b): columns per whole-decoded TILE (None = strips / unknown: nothing to stream by column).
        self._segment_cols = int(segment_cols) if segment_cols and self._segment_rows else None
        # P09: pin the tifffile backend for grid sources.  The openslide
        # generic-tiff driver cannot decode tifffile-written tiled TIFFs
        # ("Invalid tile byte count") and its RGBA premultiplication semantics
        # are not proof-gated against the legacy PIL path; tifffile is.
        budget = _stream_budget_bytes(width, height, samples)
        if whole_segment_decode:
            # SỬA (P09 run_002 F-02): every intersecting tile / compressed strip is
            # decoded whole, so the reader preflight (band + 2 x segment +
            # compressed segment) must fit a FIXED cap, not an area-proportional
            # one. ``min`` keeps a smaller (e.g. test-injected) budget in force.
            budget = min(budget, _WINDOWED_SEGMENT_BUDGET_BYTES)
        # SỬA (P08-FX #3): ``page`` is passed only by the auto route when the
        # declared --tiff-page-policy first selects page 0 of a multi-page
        # (non-OME) TIFF; None keeps the exact P09 reader selection.
        self._reader = SlideReader(path, max_decode_bytes=budget, backend_priority=("tifffile",), page=page)

    @staticmethod
    def _to_rgb(arr: Any) -> np.ndarray:
        """Normalize a window read to (h, w, 3) uint8, legacy convert("RGB")
        semantics for the gated classes (8-bit gray/RGB/RGBA)."""
        if isinstance(arr, np.ndarray):
            a = arr
            if a.ndim == 2:
                a = a[:, :, None]
            if a.shape[2] == 1:
                a = np.repeat(a, 3, axis=2)
            elif a.shape[2] == 4:
                a = np.ascontiguousarray(a[:, :, :3])
        else:
            a = np.asarray(arr)
        if a.shape[2] != 3 or a.dtype != np.uint8:
            raise _GridSourceError(
                "error_corrupt",
                f"window read returned shape={a.shape} dtype={a.dtype} (expected uint8 x3)",
            )
        return np.ascontiguousarray(a)

    def band_rows(self) -> int:
        """MỚI (P09 F-09): rows per streamed band, aligned to whole decoded segments.

        The unaligned size (``_GRID_BAND_BYTES`` worth of rows) cuts through tiles/strips,
        so the reader decoded the straddled segment row once per band (decode traffic up
        to ~1.5x for 512-row tiles, and ~Nx when the segment is taller than a band).
        Rounding DOWN to a multiple of the segment height makes every band start on a
        segment boundary: each tile/strip is decoded exactly once.  The band never gets
        larger than before (same memory); when one segment is taller than the budgeted
        band the legacy size is kept.  Band boundaries do not influence any output bit
        (the engine is band-partition invariant, see test_chunk_feeding_invariant).
        """
        rows = max(1, min(self.height, _GRID_BAND_BYTES // max(1, self.width * 3)))
        seg = self._segment_rows
        if seg and seg <= rows < self.height:
            rows = (rows // seg) * seg
        return rows

    def iter_bands(self) -> Iterator[np.ndarray]:
        band_rows = self.band_rows()
        for y0 in range(0, self.height, band_rows):
            h = min(band_rows, self.height - y0)
            yield self._to_rgb(self._reader.read_window(0, y0, self.width, h))

    def tile_stream_plan(self) -> tuple[int, int, int] | None:
        """MỚI (P09 F-09b): ``(tile_rows, tile_cols, window_cols)`` of the tile-streaming mask pass, or None.

        A full-width band holds ``_GRID_BAND_BYTES // (3 W)`` rows. When that is at least one tile row
        (``segment_rows``), ``band_rows()`` aligns the bands to it and every tile is decoded once. A source
        wider than ``_GRID_BAND_BYTES // (3 * segment_rows)`` px (~43 690 px for 512-row tiles, ~87 380 for
        256-row tiles) cannot: each band cuts through the tile row and its tiles were decoded 2-3x. Then the
        pass reads ONE TILE ROW at a time as windows of whole tile columns, left to right (every tile exactly
        once), and the engine resamples them horizontally on arrival (``feed_band_columns``), holding only the
        horizontally resized tile row (``rows x W/4 x 3`` B: a quarter of the raw band) plus one window of
        whole tile columns (<= ``_TILE_WINDOW_BYTES``) -- together inside the same ``_GRID_BAND_BYTES`` budget.
        None keeps the full-width bands: strips (a strip spans the whole width), sources whose aligned band (or
        the whole image) fits one band, and widths so large that the resized tile row plus one tile exceeds the
        budget (> ~4x the legacy limit). Output bits do not depend on this choice.
        """
        seg, cols = self._segment_rows, self._segment_cols
        if not seg or not cols:
            return None
        band = max(1, min(self.height, _GRID_BAND_BYTES // max(1, self.width * 3)))
        if band >= self.height or seg <= band:
            return None  # one band, or an aligned band fits: already decoded once
        rows = min(seg, self.height)
        resized = GridTissueMaskStream.band_columns_bytes(self.width, rows)  # held by the engine
        tile_bytes = rows * cols * 3                                       # one decoded tile (window floor)
        if resized + tile_bytes > _GRID_BAND_BYTES:
            return None  # the band budget cannot hold the resized tile row AND one decoded tile
        # window = whole tile columns of this tile row; resized tile row + window never exceed the band budget
        return rows, cols, cols * max(1, min(_TILE_WINDOW_BYTES, _GRID_BAND_BYTES - resized) // tile_bytes)

    def iter_tile_rows(self) -> Iterator[tuple[int, Iterator[np.ndarray]]]:
        """MỚI (P09 F-09b): ``(rows, windows)`` per tile row; ``windows`` yields (rows, w, 3) uint8 left to right."""
        plan = self.tile_stream_plan()
        if plan is None:
            raise RuntimeError("this source has no tile-streaming plan")
        rows, _cols, window_cols = plan
        for y0 in range(0, self.height, rows):
            h = min(rows, self.height - y0)
            yield h, self._tile_windows(y0, h, window_cols)

    def _tile_windows(self, y0: int, h: int, window_cols: int) -> Iterator[np.ndarray]:
        for x0 in range(0, self.width, window_cols):
            w = min(window_cols, self.width - x0)
            # no local name: a suspended generator must not keep the window alive while the engine works
            yield self._to_rgb(self._reader.read_window(x0, y0, w, h))

    def cell_counts(self, size: int) -> np.ndarray:
        with _mask_stream(self.width, self.height) as eng:  # SỬA (P09 F-09): configured engine
            if self.tile_stream_plan() is not None:  # MỚI (P09 F-09b): wide tiled source, tiles decoded once
                for h, windows in self.iter_tile_rows():
                    eng.feed_band_columns(h, windows)
            else:
                for band in self.iter_bands():
                    eng.feed_rows(band)
                    # MỚI (P09 F-09): release this band BEFORE the generator allocates the next
                    # one; otherwise two full bands (2 x _GRID_BAND_BYTES) are alive at the peak.
                    del band
            eng.finish()
            return eng.cell_counts(size)

    def read_patch_rgb(self, x: int, y: int, size: int) -> np.ndarray:
        return self._to_rgb(self._reader.read_window(x, y, size, size))

    def close(self) -> None:
        self._reader.close()


class _DecodedGridSource:
    """# MỚI (P09): in-memory source (decoded once), cell counts still streamed.

    Used for (a) PNG/JPEG rasters within the decode budget and (b) P08's
    padded canvas for auto|MIXED_D policy (array already exists by that
    policy's own math).  Pixels are the legacy PIL convert("RGB") bytes; the
    tissue mask is still computed by GridTissueMaskStream from fed row bands,
    so no full-resolution mask array is ever materialized.
    """

    def __init__(self, arr: np.ndarray) -> None:
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise ValueError(f"_DecodedGridSource expects (H, W, 3) uint8, got {arr.shape} {arr.dtype}")
        self._arr = arr
        self.height, self.width = int(arr.shape[0]), int(arr.shape[1])

    def iter_bands(self) -> Iterator[np.ndarray]:
        band_rows = max(1, min(self.height, _GRID_BAND_BYTES // max(1, self.width * 3)))
        for y0 in range(0, self.height, band_rows):
            yield self._arr[y0 : y0 + band_rows]

    def cell_counts(self, size: int) -> np.ndarray:
        with _mask_stream(self.width, self.height) as eng:  # SỬA (P09 F-09): configured engine
            for band in self.iter_bands():
                eng.feed_rows(band)
            eng.finish()
            return eng.cell_counts(size)

    def read_patch_rgb(self, x: int, y: int, size: int) -> np.ndarray:
        return self._arr[y : y + size, x : x + size]

    def close(self) -> None:
        self._arr = None  # type: ignore[assignment]


class _LegacyGridSource(_DecodedGridSource):
    """# MỚI (P09): exotic-but-in-budget source (e.g. 16-bit / palette TIFF).

    Pixel decode AND mask are produced by the untouched legacy code
    (Image.open().convert("RGB") + _build_tissue_mask), so the pixels are
    trivially class-A.  Memory is bounded by _DECODE_BUDGET_BYTES (checked
    before decode); larger exotic rasters get a terminal error status.
    """

    def __init__(self, image: Image.Image) -> None:
        self._image = image
        super().__init__(np.asarray(image))

    def cell_counts(self, size: int) -> np.ndarray:
        mask = _build_tissue_mask(self._image)  # legacy formula, in-memory
        nyc = (self.height - size) // size + 1 if self.height >= size else 0
        nxc = (self.width - size) // size + 1 if self.width >= size else 0
        if nyc == 0 or nxc == 0:
            return np.zeros((nyc, nxc), np.int64)
        return (
            mask[: nyc * size, : nxc * size]
            .reshape(nyc, size, nxc, size)
            .sum(axis=(1, 3), dtype=np.int64)
        )

    def close(self) -> None:
        super().close()
        try:
            self._image.close()
        except OSError:
            pass


def _channel_policy_payload(channel_policy: str) -> dict[str, Any]:
    """# MỚI (P09-FX OME): versioned identity of the opt-in policy.

    Goes into the ingest generation fingerprint and the slide sidecar only when
    the policy is enabled, so every default (``reject``) fingerprint is unchanged.
    """
    policy = ChannelPolicy()
    if channel_policy != policy.policy_id:
        raise ValueError(f"unknown channel policy {channel_policy!r}")
    return {
        "policy_id": policy.policy_id,
        "version": policy.version,
        "composition": policy.composition,
        "window_mode": policy.window_mode,
        "percentiles": list(policy.percentiles),
        "sample_pixels": int(policy.sample_pixels),
    }


class _OmeCompositeGridSource:
    """# MỚI (P09-FX OME): OME channel stack under the approved policy (opt-in).

    Bands and patches come from ``SlideReader.read_composite_window`` -- the same
    per-pixel rendering ``read_patch`` (stage 03) uses -- so native uint16 planes
    are never modified and no new colour/intensity rule is invented here. The
    03b mask math (GridTissueMaskStream), lattice, ids and JPEG encoder are
    unchanged (A) on the rendered RGB; the rendering is the declared class-C
    policy ``ome_pseudocolor_subtractive`` v1. Bands are sized for the reader's
    composite reserve and the reader budget is a FIXED working-set cap (not
    proportional to the image area), so a pathological plane layout ends as a
    bounded per-file terminal status.
    """

    def __init__(self, path: Path, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._reader = SlideReader(
            path, max_decode_bytes=_OME_COMPOSITE_BUDGET_BYTES,
            backend_priority=("tifffile",), channel_policy=ChannelPolicy(),
        )

    def iter_bands(self) -> Iterator[np.ndarray]:
        per_row = max(1, self.width * _OME_COMPOSITE_BYTES_PER_PIXEL)
        band_rows = max(1, min(self.height, _OME_COMPOSITE_BAND_BYTES // per_row))
        for y0 in range(0, self.height, band_rows):
            h = min(band_rows, self.height - y0)
            yield self._reader.read_composite_window(0, y0, self.width, h)

    def cell_counts(self, size: int) -> np.ndarray:
        with _mask_stream(self.width, self.height) as eng:  # SỬA (P09 F-09): configured engine
            for band in self.iter_bands():
                eng.feed_rows(band)
            eng.finish()
            return eng.cell_counts(size)

    def read_patch_rgb(self, x: int, y: int, size: int) -> np.ndarray:
        return self._reader.read_composite_window(x, y, size, size)

    def policy_report(self) -> dict[str, Any]:
        """Plane/policy provenance (windows resolved by the mask pass; no identifiers)."""
        return self._reader.capability_report()["channel_policy"]

    def close(self) -> None:
        self._reader.close()


def _open_grid_source(
    image_path: Path, *, page: int | None = None, channel_policy: str = "reject",
    page_policy: str | None = "first",  # MỚI (P09 run_002 F-03)
) -> "_WindowedGridSource | _DecodedGridSource | _LegacyGridSource | _OmeCompositeGridSource":
    """# MỚI (P09): resolve a grid source to a bounded decode strategy.

    SỬA (P08-FX #3): optional ``page`` (0 only) = explicit page of a
    multi-page TIFF under the auto route's declared ``first`` policy; the
    legacy PIL fallback opens frame 0, which is the same page.

    SỬA (P09 run_002 F-03): without an explicit ``page``, ``page_policy`` resolves a
    plain multi-page TIFF (``_tiff_plane_kind`` == ``multi_page``: several
    full-resolution pages, no declared axes). ``first`` reads page 0 on EVERY TIFF
    route -- explicit ``page=0`` for the windowed reader, frame 0 for the legacy PIL
    decode, i.e. the same pixels as the frozen pre-P09 engine -- and sets
    ``source.page_label = "0"`` (provenance of the choice). ``reject`` raises the
    terminal ``rejected:multi_page`` before any decode, for every codec. ``None``
    means the caller (auto route) already applied the policy: no re-detection.
    Channel / Z / T stacks are not a page choice and keep their own verdicts
    (``rejected:plane_selection`` / ``rejected:ome_*``).

    SỬA (P09-FX OME): ``channel_policy`` other than ``reject`` routes an OME
    channel stack (plane class ``ome_channels``) to _OmeCompositeGridSource;
    every other source keeps its exact routing.

    SỬA (P09 run_002 F-04, pixel policy approved by the user 2026-10-19): a JPEG-compressed
    TIFF of a covered layout (``_jpeg_tiff_layout_ok``) whose PIL decode exceeds the budget
    is served by the SAME bounded windowed source under the versioned decoder-parity policy
    ``tiff_jpeg_windowed`` v1 (``source.route_policy``); the route is closed -- BLOCKED with the
    reason -- when the decoder self-test ``_jpeg_tiff_decoder_parity`` fails. Within budget the
    PIL route is unchanged (the oracle by construction).

    Routing (deterministic, probe-based):
      * TIFF, uint8, lossless compression the runtime can decode, chunky
        MINISBLACK/RGB, with a sample layout equal to PIL ``convert("RGB")``
        (SỬA P09 run_002 F-01: see ``_windowed_sample_layout_ok``) -> windowed
        streaming (SlideReader read_window bands; the true "ảnh lớn" production
        path), under the fixed cap of ``_WINDOWED_SEGMENT_BUDGET_BYTES`` when
        segments are decoded whole (F-02).
      * PNG/JPEG within the PIL decode budget -> decode once, then stream the
        mask from row bands (no full-res mask array); exotic TIFF within the
        budget -> the untouched legacy PIL decode + legacy mask (``_LegacyGridSource``).
      * Anything else (vendor WSI magic that PIL never read, unknown magic)
        -> terminal per-file status; NEVER an unbounded full-raster attempt.
      * Anything over budget -> terminal ``error_decode_budget`` status.
    """
    if channel_policy not in _CHANNEL_POLICY_CHOICES:  # MỚI (P09-FX OME): contract bug, not input error
        raise ValueError(f"unknown channel policy {channel_policy!r}")
    if page_policy is not None and page_policy not in _TIFF_PAGE_POLICY_CHOICES:  # MỚI (P09 run_002 F-03)
        raise ValueError(f"unknown tiff page policy {page_policy!r}")
    try:
        probe = inspect_reader_source(image_path)
    except ReaderError as exc:
        raise _GridSourceError("error_corrupt", _short_reason(exc)) from exc
    except OSError as exc:
        raise _GridSourceError("error_corrupt", _short_reason(exc)) from exc

    if probe.get("is_tiff"):
        width = int(probe["width"])
        height = int(probe["height"])
        # MỚI (P09-FX OME): an OME channel stack is rendered ONLY under the explicit,
        # approved policy; without it the validation pass already refused it.
        if channel_policy != "reject" and probe.get("is_ome"):
            try:
                plane_kind, _plane_reason = _tiff_plane_kind(image_path)
            except Exception as exc:  # noqa: BLE001 - untrusted-header boundary
                raise _GridSourceError("error_corrupt", _short_reason(exc)) from exc
            if plane_kind == "ome_channels":
                return _OmeCompositeGridSource(image_path, width, height)
        # MỚI (P09 run_002 F-03): page choice of a plain multi-page TIFF (see docstring).
        page_label = ""
        if page is None and page_policy is not None and int(probe.get("pages") or 1) > 1:
            try:
                plane_kind, plane_reason = _tiff_plane_kind(image_path)
            except Exception as exc:  # noqa: BLE001 - untrusted-header boundary
                raise _GridSourceError("error_corrupt", _short_reason(exc)) from exc
            if plane_kind == "multi_page":
                if page_policy == "reject":
                    raise _GridSourceError(
                        "rejected:multi_page",
                        f"pages={probe.get('pages')} ({plane_reason}; --tiff-page-policy reject)",
                    )
                page, page_label = 0, "0"
        dtype = str(probe.get("dtype"))
        samples = int(probe.get("samples") or 1)
        # SỬA (P09 intake): numeric compression AND color-layout tags must
        # pass the same exact allowlists as their Python 3.10 enum names.
        compression = _tiff_tag_name(probe.get("compression") or "", "COMPRESSION")
        photometric = _tiff_tag_name(probe.get("photometric"), "PHOTOMETRIC")
        planarconfig = _tiff_tag_name(probe.get("planarconfig"), "PLANARCONFIG")
        lossless = compression in _WINDOWED_TIFF_TOKENS
        color_safe = (
            photometric in _WINDOWED_TIFF_PHOTOMETRIC
            and planarconfig in _WINDOWED_TIFF_PLANARCONFIG
        )
        # SỬA (P09 run_002 F-01/F-02/F-04): the windowed route is taken ONLY for the
        # classes proven equal to PIL ``convert("RGB")``. ``blockers`` records why a
        # source does not qualify so the terminal status can name the real cause.
        blockers: list[str] = []
        if dtype != "uint8":
            blockers.append(f"dtype={dtype}")
        if samples not in (1, 3, 4):
            blockers.append(f"samples={samples}")
        if not lossless:
            if compression in _IMAGECODECS_TIFF_TOKENS:
                blockers.append(f"compression={compression} needs the 'imagecodecs' package")
            else:
                blockers.append(f"compression={compression}")
        if photometric not in _WINDOWED_TIFF_PHOTOMETRIC:
            blockers.append(f"photometric={photometric}")
        if planarconfig not in _WINDOWED_TIFF_PLANARCONFIG:
            blockers.append(f"planarconfig={planarconfig}")
        if not blockers:
            try:
                layout = _tiff_decode_layout(image_path, page)
            except Exception as exc:  # noqa: BLE001 - untrusted-header boundary
                raise _GridSourceError("error_corrupt", _short_reason(exc)) from exc
            if _windowed_sample_layout_ok(photometric, samples, layout["extrasamples"]):
                source = _WindowedGridSource(
                    image_path, width, height, samples, page=page,
                    whole_segment_decode=not layout["row_read_fast_path"],
                    segment_rows=layout["segment_rows"],  # MỚI (P09 F-09): segment-aligned bands
                    segment_cols=layout.get("segment_cols"),  # MỚI (P09 F-09b): tile streaming of wide sources
                )
                source.page_label = page_label  # MỚI (P09 run_002 F-03): "0" only when the policy chose it
                return source
            blockers.append(f"samples={samples} extrasamples={list(layout['extrasamples'])}")
        # Exotic TIFF: fall back to the legacy decode only when bounded.
        # SỬA (P09 run_002 F-07): real bytes per sample (float32/uint32 were
        # counted as 1 B) and the measured peak of PIL raster + numpy copy +
        # the legacy full-resolution mask.
        est_bytes = width * height * _legacy_route_bytes_per_pixel(samples, _dtype_itemsize(dtype))
        if est_bytes > _DECODE_BUDGET_BYTES:
            # MỚI (P09 run_002 F-04, pixel policy approved 2026-10-19): a JPEG-in-TIFF that the PIL
            # route cannot take within budget is served by the bounded windowed reader under the
            # versioned decoder-parity policy; the parity gate (self-test) must be open.
            if compression == "JPEG":
                try:
                    verdict, info = _jpeg_tiff_route_plan(image_path, probe, page)
                except Exception as exc:  # noqa: BLE001 - untrusted-header boundary
                    raise _GridSourceError("error_corrupt", _short_reason(exc)) from exc
                if verdict == "route":
                    source = _WindowedGridSource(
                        image_path, width, height, samples, page=page,
                        whole_segment_decode=True,  # JPEG segments are always decoded whole
                        segment_rows=info["segment_rows"],
                        segment_cols=info.get("segment_cols"),  # MỚI (P09 F-09b)
                    )
                    source.page_label = page_label
                    source.route_policy = (_JPEG_TIFF_ROUTE_ID, _JPEG_TIFF_ROUTE_VERSION)
                    return source
                if verdict == "blocked":
                    blockers = [f"jpeg decoder parity: {info}"]
            # SỬA (P09 run_002 F-04): name the real blocker. The old advice
            # ("convert to a tiled 8-bit TIFF") was wrong for a file that already
            # is one (JPEG/YCbCr tiles are not an eligible windowed class), and a
            # codec that only lacks its library is fixed by installing it (PB-012).
            only_dependency = all("imagecodecs" in b for b in blockers)
            remedy = (
                "install the 'imagecodecs' package (the file is fine)"
                if only_dependency
                else f"re-encode as a tiled 8-bit chunky MINISBLACK/RGB TIFF with "
                     f"{'/'.join(_WINDOWED_TIFF_TOKENS)} compression"
            )
            raise _GridSourceError(
                "error_decode_budget",
                f"TIFF {width}x{height} samples={samples} dtype={dtype} compression={compression} "
                f"photometric={photometric}: ~{est_bytes >> 20} MiB exceeds decode budget "
                f"{_DECODE_BUDGET_BYTES >> 20} MiB and this layout has no bounded windowed route "
                f"(BLOCKED: {', '.join(blockers)}); {remedy}",
            )
        try:
            source = _LegacyGridSource(Image.open(image_path).convert("RGB"))
        except (OSError, ValueError) as exc:
            raise _GridSourceError("error_corrupt", _short_reason(exc)) from exc
        source.page_label = page_label  # MỚI (P09 run_002 F-03): PIL frame 0 == page 0
        return source

    magic = probe.get("magic")
    if magic in ("PNG", "JPEG"):
        # FIX (P09): budget-check from the probe dims BEFORE opening. A PNG
        # beyond PIL's decompression-bomb guard raises DecompressionBombError
        # (not OSError/ValueError) at open time; checking first keeps that
        # input class a bounded per-file terminal status instead of crashing
        # the cohort.
        # SỬA (P09 run_002 F-07): the pre-open guard uses the cheapest (RGB) peak
        # per pixel; the mode-exact estimate is re-checked right after the
        # header-only open, still before any pixel is decoded.
        width = int(probe["width"])
        height = int(probe["height"])
        est_bytes = width * height * _DECODED_ROUTE_MIN_BYTES_PER_PIXEL
        if est_bytes > _DECODE_BUDGET_BYTES:
            raise _GridSourceError(
                "error_decode_budget",
                f"{magic} {width}x{height} ~{est_bytes >> 20} MiB exceeds "
                f"decode budget {_DECODE_BUDGET_BYTES >> 20} MiB; provide a tiled TIFF",
            )
        try:
            with Image.open(image_path) as image:
                est_bytes = image.width * image.height * _decoded_route_bytes_per_pixel(image.mode)
                if est_bytes > _DECODE_BUDGET_BYTES:
                    raise _GridSourceError(
                        "error_decode_budget",
                        f"{magic} {image.width}x{image.height} mode={image.mode} ~{est_bytes >> 20} MiB "
                        f"exceeds decode budget {_DECODE_BUDGET_BYTES >> 20} MiB; provide a tiled TIFF",
                    )
                # An RGB source is used as is (convert("RGB") would only copy it) and is
                # copied to numpy strip by strip (_rgb_image_to_array): ONE 3 B/px array,
                # no tobytes()/np.array() transient copies; pixels identical.
                rgb = image if image.mode == "RGB" else image.convert("RGB")
                pixels = _rgb_image_to_array(rgb)
        except (OSError, ValueError) as exc:
            raise _GridSourceError("error_corrupt", _short_reason(exc)) from exc
        return _DecodedGridSource(pixels)
    raise _GridSourceError("error_corrupt", f"unsupported source magic={magic}")


class InputLayoutError(FileNotFoundError):
    """# MỚI (QA/SEC 2026-11-29, U-09): --input-dir cannot be ingested as a cohort (missing, or no slide folder).

    Still a FileNotFoundError carrying the previous message, so programmatic callers (``main``, tests) behave as
    before. The public script entry (``_cli``) reports it as one argument-error line (exit 2) without the raw
    path, like the GUI adapter (``src.gui.isolated_stage``: exception type only, exit 2).
    """

    cli_message = "--input-dir cannot be ingested"


class InputDirMissing(InputLayoutError):
    cli_message = "--input-dir does not exist"


class NoSlideFolders(InputLayoutError):
    cli_message = ("--input-dir holds no slide sub-folder; expected one folder per slide containing its "
                   "images (was --input-dir pointed at a single slide's folder?)")


def find_slide_dirs(input_dir: str | Path) -> list[Path]:
    """One subfolder per slide, e.g. input_dir/<slide_id>/*.png."""
    root = Path(input_dir).expanduser().resolve()
    if not root.exists():
        raise InputDirMissing(f"Input directory not found: {root}")  # SỬA (U-09): FileNotFoundError subclass
    return sorted(p for p in root.iterdir() if p.is_dir())


def ensure_patch_dir(base_dir: str | Path, slide_id: str) -> Path:
    patch_dir = Path(base_dir).expanduser().resolve() / slide_id
    patch_dir.mkdir(parents=True, exist_ok=True)
    return patch_dir


class PatchSizeMismatchError(ValueError):
    """Raised when the images in a slide folder don't match the chosen --mode."""


def validate_image_sizes(slide_dir: Path, slide_id: str, mode: str, size: int) -> None:
    """# SỬA (P08): legacy hard-stop behavior preserved for --mode resize|grid
    (see _collect_shape_statuses for the P08 per-slide contract)."""
    _, mismatch = _collect_shape_statuses(slide_dir, slide_id, mode, size)
    if mismatch is not None:
        raise PatchSizeMismatchError(mismatch)


def _collect_shape_statuses(
    slide_dir: Path, slide_id: str, mode: str, size: int
) -> tuple[list[_Status], str | None]:
    """# SỬA (P08): probe-based shape validation statuses (no raise).

    Legacy contract kept: a slide whose sources cannot satisfy the chosen
    --mode gets an explicit, detailed error message (identical text to the
    legacy PatchSizeMismatchError) instead of a confusing "0 patches".

    P08 change: the check is *reported* per slide (returned statuses +
    ``mismatch`` message) instead of aborting the whole cohort -- the caller
    records ``size_mismatch`` and continues with the independent slides.
    Validation is probe-first (PIL lazy header / P04 probe_header), never a
    raster decode. OME multi-channel/multi-page TIFF sources are rejected
    explicitly (FIX P08-4) instead of silently taking the first frame.

    SỬA (P08-FX #7/#17): thin list wrapper kept for API compatibility; the
    CLI path streams ``_scan_legacy_shapes`` (bounded memory).
    """
    statuses: list[_Status] = []
    scan = _scan_legacy_shapes(slide_dir, slide_id, mode, size)
    while True:
        try:
            statuses.append(next(scan))
        except StopIteration as stop:
            return statuses, stop.value


def _legacy_shape_probe(
    image_path: Path, channel_policy: str = "reject", tiff_page_policy: str = "first"
) -> tuple[int | None, int | None, _Status | None]:
    """# MỚI (P08-FX #7): metadata-only per-file shape/rejection check (legacy modes).

    Returns (width, height, rejection). Dimensions are reported even for a
    rejected OME source so it still counts in the --mode size check (the
    pre-P08 engine saw its first-page size there too).

    SỬA (P08-FX r2 W3): an OME is rejected only when it really holds several
    channels/planes (more than 3 channels, or the reader-equivalent plane
    class is ``ome_channels``/``declared_stack``). Single-plane OMEs -- one
    gray channel, or an RGB image with strictly smaller associated series --
    keep the legacy pixels (byte parity with the pre-P08 oracle), exactly
    as the P05 reader treats them as one plane.
    SỬA (P08-FX r2 W15): a decompression-bomb header is ``error_decode_budget``
    (same label as the auto route), not ``rejected:bad_header``.
    SỬA (P09-FX OME): under an explicit approved ``channel_policy`` an OME
    channel stack (``ome_channels``) is accepted -- it is rendered by the reader
    policy downstream; declared Z/T stacks and every other multi-channel layout
    stay rejected. Default ``reject`` keeps the exact previous verdicts.
    SỬA (P09 run_002 F-03): ``tiff_page_policy="reject"`` refuses a plain
    multi-page, non-OME TIFF (several full-resolution pages, no declared axes;
    ``_tiff_plane_kind`` == ``multi_page``) as ``rejected:multi_page`` -- the
    label the auto route already uses -- BEFORE any decode and for every codec.
    ``first`` (default) adds no verdict: such a source is read as page 0.
    Channel / Z / T stacks are not a page choice and are never covered.
    """
    try:
        if image_path.suffix.lower() in _TIFF_EXTENSIONS:  # SỬA (QC-02): + .btf (same OME / page verdicts)
            probe = _probe_source(image_path)
            width, height = int(probe["width"]), int(probe["height"])
            if probe.get("ome"):
                plane_kind, plane_reason = _tiff_plane_kind(image_path)
                if channel_policy != "reject" and plane_kind == "ome_channels":
                    return width, height, None  # MỚI (P09-FX OME)
                if probe.get("channels") not in (None, 1, 3) or plane_kind in ("ome_channels", "declared_stack"):
                    # FIX (P08-4): never silently take the first frame /
                    # pseudo-color an OME multi-channel or multi-plane source.
                    return width, height, _Status(
                        image_path.name,
                        "rejected:ome_multichannel",
                        f"channels={probe.get('channels')} pages={probe.get('pages')} ({plane_reason})",
                    )
            elif tiff_page_policy == "reject" and int(probe.get("pages") or 1) > 1:
                # MỚI (P09 run_002 F-03): strict page policy -- never pick a page silently.
                plane_kind, plane_reason = _tiff_plane_kind(image_path)
                if plane_kind == "multi_page":
                    return width, height, _Status(
                        image_path.name,
                        "rejected:multi_page",
                        f"pages={probe.get('pages')} ({plane_reason}; --tiff-page-policy reject)",
                    )
            return width, height, None
        with Image.open(image_path) as handle:
            width, height = handle.size
        return width, height, None
    except Image.DecompressionBombError as exc:
        return None, None, _Status(image_path.name, "error_decode_budget", _short_reason(exc))
    except Exception as exc:  # noqa: BLE001 - per-file terminal status
        return None, None, _Status(image_path.name, "rejected:bad_header", _short_reason(exc))


class _DiskSet:
    """# MỚI (P08-FX r2 W1): lazily created on-disk string set (bounded RAM).

    Carries the validation verdict ("this source was rejected and its status
    was emitted") forward to the ingest pass, so a source is never re-probed
    and a transient read error during ingest can never be mistaken for an
    already-reported rejection (it is then a normal per-file decode error).
    No file is created until the first ``add``.
    """

    def __init__(self) -> None:
        self._dir: tempfile.TemporaryDirectory | None = None
        self._db: sqlite3.Connection | None = None

    def add(self, key: str) -> None:
        if self._db is None:
            self._dir = tempfile.TemporaryDirectory(prefix="03b_set_")
            self._db = sqlite3.connect(str(Path(self._dir.name) / "set.sqlite"))
            self._db.execute("CREATE TABLE s (k TEXT PRIMARY KEY) WITHOUT ROWID")
        self._db.execute("INSERT OR IGNORE INTO s (k) VALUES (?)", (key,))

    def __contains__(self, key: object) -> bool:
        if self._db is None:
            return False
        return self._db.execute("SELECT 1 FROM s WHERE k = ?", (str(key),)).fetchone() is not None

    def close(self) -> None:
        try:
            if self._db is not None:
                self._db.close()
        finally:
            self._db = None
            if self._dir is not None:
                self._dir.cleanup()
                self._dir = None


def _scan_legacy_shapes(
    slide_dir: Path,
    slide_id: str,
    mode: str,
    size: int,
    rejected: _DiskSet | None = None,
    *,
    channel_policy: str = "reject",  # MỚI (P09-FX OME)
    tiff_page_policy: str = "first",  # MỚI (P09 run_002 F-03)
) -> Iterator[_Status]:
    """# MỚI (P08-FX #7/#17): streaming shape validation for --mode resize|grid.

    Yields one terminal status per rejected source (and the slide-level
    ``size_mismatch``); returns the legacy mismatch message (or None) as the
    generator value. Memory is bounded: counters + at most 5 sample names,
    never a per-file list. Status/message texts are the legacy ones.
    SỬA (P08-FX r2 W1): the names of rejected sources go to ``rejected`` (an
    on-disk set) so the ingest pass skips exactly those, without re-probing.
    """
    oversized_count = 0
    undersized_count = 0
    oversized: list[str] = []  # <= 5 samples
    undersized: list[str] = []  # <= 5 samples
    for image_path in _iter_image_paths(slide_dir):
        width, height, rejection = _legacy_shape_probe(  # SỬA (P09-FX OME; P09 run_002 F-03: page policy)
            image_path, channel_policy, tiff_page_policy
        )
        if rejection is not None:
            if rejected is not None:
                rejected.add(image_path.name)
            yield rejection
        if width is None or height is None:
            continue
        if mode == "resize" and (width > size or height > size):
            oversized_count += 1
            if len(oversized) < 5:
                oversized.append(f"{image_path.name} ({width}x{height})")
        elif mode == "grid" and (width < size or height < size):
            undersized_count += 1
            if len(undersized) < 5:
                undersized.append(f"{image_path.name} ({width}x{height})")

    if mode == "resize" and oversized_count:
        sample = ", ".join(oversized)
        more = f" (+{oversized_count - 5} ảnh khác)" if oversized_count > 5 else ""
        yield _Status("*", "size_mismatch", f"--mode resize: {oversized_count} ảnh lớn hơn {size}x{size}px: {sample}{more}")
        return (
            f"Slide '{slide_id}': --mode resize yêu cầu mọi ảnh nhỏ hơn hoặc bằng {size}x{size}px, "
            f"nhưng {oversized_count} ảnh lớn hơn: {sample}{more}. "
            f"Đây có thể là patch 'free size' (vd 10x Genomics tile) -- dùng --mode grid thay vào đó."
        )
    if mode == "grid" and undersized_count:
        sample = ", ".join(undersized)
        more = f" (+{undersized_count - 5} ảnh khác)" if undersized_count > 5 else ""
        yield _Status("*", "size_mismatch", f"--mode grid: {undersized_count} ảnh nhỏ hơn {size}x{size}px: {sample}{more}")
        return (
            f"Slide '{slide_id}': --mode grid yêu cầu mọi ảnh lớn hơn hoặc bằng {size}x{size}px, "
            f"nhưng {undersized_count} ảnh nhỏ hơn: {sample}{more}. "
            f"Đây có thể là patch đã cắt sẵn (vd Kaggle 224x224) -- dùng --mode resize thay vào đó."
        )
    return None


# ---------------------------------------------------------------------------
# MỚI (QC-01, 2026-11-09): source-QC gate of --mode grid.
#
# Why: 10x CytAssist slide-overview photos (3000x3000 / 3000x3200 px, ~4.6 um/px,
# fiducial frame + black background) were ingested as if they were microscope
# images; the unchanged Otsu mask then kept the frame/background or no cell at
# all, silently (docs/qc/2026-11-09_prepped_patches_large/QC_REPORT.md).
#
# Invariants (A): no formula changes -- Otsu, blur, min/max filter, tissue
# integral, tissue_ratio, dice-loop bounds, x_offset. The metadata gate never
# decodes pixels; the mask gate only READS the counts the grid pass already
# computed. Under "warn"/"off" rows, JPEG bytes, sidecar and fingerprint are
# identical to the legacy engine.
# ---------------------------------------------------------------------------


def _ome_pixel_size_um(description: str) -> float | None:
    """# MỚI (QC-01): first OME ``Pixels@PhysicalSizeX`` in micrometres (default unit um), else None."""
    if not description or len(description.encode("utf-8", "surrogatepass")) > OME_XML_MAX_BYTES:
        return None
    import xml.etree.ElementTree as ElementTree

    for element in ElementTree.fromstring(description).iter():
        if element.tag.rsplit("}", 1)[-1] != "Pixels":
            continue
        value = element.get("PhysicalSizeX")
        factor = _SOURCE_QC_UNIT_TO_UM.get(element.get("PhysicalSizeXUnit") or "µm")
        if value is None or factor is None:
            return None
        size = float(value) * factor
        return size if math.isfinite(size) and size > 0 else None
    return None


def _source_qc_probe(image_path: Path) -> dict[str, Any] | None:
    """# MỚI (QC-01): metadata-only facts for the source-QC gate; NEVER decodes pixels, never raises.

    Returns ``width``, ``height`` (level 0 / first page), ``samples``, ``bits`` and the
    physical pixel size ``um_per_px`` (None = not calibrated) with its ``um_source``.
    Calibration sources, in order: OME ``PhysicalSizeX`` (+unit), Aperio ``MPP``,
    ImageJ ``unit=`` + XResolution, TIFF XResolution with ResolutionUnit inch/cm.
    A TIFF-tag value coarser than ``_SOURCE_QC_PRINT_DPI_UM_PER_PX`` is a print-DPI
    default (72/96/300 dpi...) and is reported as not calibrated; PNG/JPEG DPI is
    print metadata and is never used. Any parse failure returns None (no verdict):
    unreadable sources already receive their terminal status from the validation pass.
    """
    try:
        if image_path.suffix.lower() not in _TIFF_EXTENSIONS:  # SỬA (QC-02): .btf carries TIFF calibration too
            with Image.open(image_path) as handle:
                width, height = handle.size
                mode = handle.mode
            samples = {"RGB": 3, "RGBA": 4, "L": 1, "LA": 2, "P": 1, "CMYK": 4}.get(mode)
            bits = 16 if mode.startswith("I;16") else (8 if mode in {"RGB", "RGBA", "L", "LA", "P", "CMYK"} else None)
            return {"width": int(width), "height": int(height), "samples": samples, "bits": bits,
                    "um_per_px": None, "um_source": "no calibration (PNG/JPEG)"}
        import tifffile

        with tifffile.TiffFile(image_path) as tif:
            page = tif.pages[0]
            facts: dict[str, Any] = {
                "width": int(page.imagewidth), "height": int(page.imagelength),
                "samples": int(page.samplesperpixel),
                "bits": page.bitspersample if isinstance(page.bitspersample, int) else None,
                "um_per_px": None, "um_source": "no calibration",
            }
            description = page.description or ""
            if tif.is_ome:
                um = _ome_pixel_size_um(description)
                if um is not None:
                    facts.update(um_per_px=um, um_source="OME PhysicalSizeX")
                    return facts
            if description.startswith("Aperio"):
                match = re.search(r"\|\s*MPP\s*=\s*([0-9.]+)", description)
                if match and float(match.group(1)) > 0:
                    facts.update(um_per_px=float(match.group(1)), um_source="Aperio MPP")
                    return facts
            tags = page.tags
            xres, unit = tags.get("XResolution"), tags.get("ResolutionUnit")
            if xres is None:
                return facts
            numerator, denominator = xres.value
            if not numerator or not denominator:
                return facts
            pixels_per_unit = numerator / denominator
            unit_value = int(unit.value) if unit is not None else 2  # TIFF default unit: inch
            if tif.is_imagej and unit_value == 1:
                factor = _SOURCE_QC_UNIT_TO_UM.get(str((tif.imagej_metadata or {}).get("unit", "")).strip())
                if factor is not None:
                    facts.update(um_per_px=factor / pixels_per_unit, um_source="ImageJ unit + XResolution")
                return facts
            if unit_value not in (2, 3):
                return facts  # ResolutionUnit NONE: a ratio, not a physical size
            um = (25400.0 if unit_value == 2 else 10000.0) / pixels_per_unit
            unit_name = "inch" if unit_value == 2 else "cm"
            if um > _SOURCE_QC_PRINT_DPI_UM_PER_PX:
                facts["um_source"] = f"TIFF XResolution/{unit_name} ignored (print DPI)"
                return facts
            facts.update(um_per_px=um, um_source=f"TIFF XResolution/{unit_name}")
            return facts
    except Exception:  # noqa: BLE001 - QC is advisory; never turns a readable source into an error
        return None


def _source_qc_verdict(facts: dict[str, Any] | None, max_um_per_px: float) -> tuple[str, str] | None:
    """# MỚI (QC-01): (kind, detail) of a source that is not a microscope image, else None.

    ``low_resolution``: calibrated pixel size coarser than ``max_um_per_px`` (hard evidence).
    ``overview_image``: uncalibrated 8-bit RGB(A) source in a 10x CytAssist capture format
    (3000x3000 / 3000x3200 / 3200x3000) -- a slide-overview photo, not a WSI. A calibrated
    source of that shape at microscope resolution is accepted.
    """
    if not facts:
        return None
    width, height = facts["width"], facts["height"]
    um = facts.get("um_per_px")
    if um is not None and um > max_um_per_px:
        return "low_resolution", (
            f"{um:.3f} um/px > {max_um_per_px:g} um/px ({facts.get('um_source')}); {width}x{height}: "
            "not a microscope image -- use the full-resolution microscope image"
        )
    if (um is None and facts.get("bits") == 8 and facts.get("samples") in (3, 4)
            and (height, width) in _SOURCE_QC_OVERVIEW_SHAPES):
        return "overview_image", (
            f"{width}x{height} 8-bit RGB = 10x CytAssist slide-overview format, pixel size not calibrated "
            f"({facts.get('um_source')}) -- use the full-resolution microscope image"
        )
    return None


def _scan_source_qc(
    slide_dir: Path,
    slide_id: str,
    rejected: _DiskSet,
    *,
    policy: str,
    max_um_per_px: float,
) -> Iterator[_Status]:
    """# MỚI (QC-01): metadata gate of --mode grid, run after the shape validation pass.

    One status per flagged source that is not already rejected: ``qc_warning:<kind>``
    under ``warn`` (not a failed status: rows, exit code and sidecar commit are
    unchanged) or ``rejected:qc_<kind>`` under ``reject`` -- the name joins ``rejected``
    so the grid pass skips it before any decode (no rows, no x_offset advance, exactly
    like every other rejected source). Log text carries only the slide pseudonym.
    """
    for image_path in _iter_image_paths(slide_dir):
        if image_path.name in rejected:
            continue  # already has its terminal validation status
        verdict = _source_qc_verdict(_source_qc_probe(image_path), max_um_per_px)
        if verdict is None:
            continue
        kind, detail = verdict
        if policy == "reject":
            rejected.add(image_path.name)
            status = f"rejected:qc_{kind}"
        else:
            status = f"qc_warning:{kind}"
        LOGGER.warning("Slide %s: source QC %s -- details in the ingest status CSV", _log_alias(slide_id), status)
        yield _Status(image_path.name, status, detail)


def _grid_mask_qc(
    source_image: str, counts: Any, width: int, height: int, size: int, tissue_ratio_threshold: float
) -> list[_Status]:
    """# MỚI (QC-01): read-only check of one source's grid mask counts (advisory statuses).

    Uses the dice loop's lattice ``range(0, dim - size + 1, size)`` and keep rule
    ``not (ratio < threshold)`` with ``ratio = count / (size * size)`` -- the same
    correctly rounded float64 division as ``_cell_tissue_ratio`` -- so the counted cells
    are exactly the cells the loop keeps. Nothing here feeds back into rows.

    ``qc_warning:no_tissue_cells``: no cell kept (the source yields 0 patches).
    ``qc_warning:mask_on_border``: on a lattice of at least 3x3 cells, the share of kept
    cells on the outer ring is >= max(0.5, 2 x the ring's share of the lattice) -- the
    mask most likely picked the slide frame / dark background instead of tissue.
    """
    nrows = len(range(0, height - size + 1, size))
    ncols = len(range(0, width - size + 1, size))
    if nrows <= 0 or ncols <= 0:
        return []
    ratios = np.asarray(counts)[:nrows, :ncols].astype(np.float64) / float(size * size)
    keep = ~(ratios < tissue_ratio_threshold)
    kept = int(keep.sum())
    total = nrows * ncols
    if kept == 0:
        return [_Status(
            source_image, "qc_warning:no_tissue_cells",
            f"0/{total} grid cells reach tissue_ratio >= {tissue_ratio_threshold:g}; this source yields no patch",
        )]
    if nrows >= 3 and ncols >= 3:
        ring = np.zeros((nrows, ncols), dtype=bool)
        ring[0, :] = ring[-1, :] = True
        ring[:, 0] = ring[:, -1] = True
        on_ring = int((keep & ring).sum())
        ring_share = float(ring.sum()) / total
        if on_ring / kept >= max(0.5, 2.0 * ring_share):
            return [_Status(
                source_image, "qc_warning:mask_on_border",
                f"{on_ring}/{kept} kept cells lie on the image border ring (ring = {ring_share:.2f} of the "
                "lattice): the tissue mask most likely selected the slide frame/background, not tissue",
            )]
    return []


def _slide_dir_qc(slide_dir: Path) -> list[_Status]:
    """# MỚI (QC-02, 2026-11-10): slide-folder advisory for inputs the ingest never reads (any --mode).

    Why: a source whose extension is not in ``SUPPORTED_EXTENSIONS`` is skipped by ``_iter_image_paths``
    without any status -- a folder holding only a ``.btf`` (before QC-02) or a ``.svs`` produced
    "0 patches, exit 0, empty status CSV".

    One bounded ``os.scandir`` pass: counters, the ``_SLIDE_QC_MAX_SAMPLES`` smallest file names and the
    ``_SLIDE_QC_MAX_EXTENSIONS`` smallest extensions per class (deterministic, never a file list). No
    pixel is read and no row changes. At most ONE status (slide-level, ``source_image`` ""):

    ``qc_warning:no_supported_images``: no file with a supported extension, so the slide yields no
    patch; the detail summarizes what was ignored (files of any extension; subfolders -- 03b never
    recurses).
    ``qc_warning:unsupported_files``: supported images AND image-like files that are not ingested
    (``_IMAGE_LIKE_IGNORED_EXTENSIONS``) sit together: part of the slide's pixels is left out.

    Not reported: sidecars (.csv/.json/...) next to supported images, dotfiles, Thumbs.db/desktop.ini.
    An unreadable folder returns no status (the ingest pass reports real I/O failures).
    """
    def bucket() -> dict[str, Any]:
        return {"count": 0, "names": [], "extensions": []}

    def note(target: dict[str, Any], name: str, suffix: str) -> None:
        target["count"] += 1
        target["names"] = sorted({*target["names"], name})[:_SLIDE_QC_MAX_SAMPLES]
        target["extensions"] = sorted({*target["extensions"], suffix or "(none)"})[:_SLIDE_QC_MAX_EXTENSIONS]

    def describe(target: dict[str, Any]) -> str:
        return f"[{', '.join(target['extensions'])}] e.g. {', '.join(target['names'])}"

    supported = subfolders = 0
    ignored, image_like = bucket(), bucket()
    wsi_format = False
    try:
        with os.scandir(slide_dir) as entries:
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=True):
                        subfolders += 1
                        continue
                    if not entry.is_file(follow_symlinks=True):
                        continue
                except OSError:
                    continue
                suffix = Path(entry.name).suffix.lower()
                if suffix in SUPPORTED_EXTENSIONS:
                    supported += 1
                    continue
                if entry.name.startswith(".") or entry.name.lower() in _SLIDE_QC_NOISE_NAMES:
                    continue
                note(ignored, entry.name, suffix)
                if suffix in _IMAGE_LIKE_IGNORED_EXTENSIONS:
                    note(image_like, entry.name, suffix)
                    wsi_format |= suffix in _WSI_FLOW_ONLY_EXTENSIONS
    except OSError:
        return []
    hint = " -- whole-slide formats go through the WSI flow (01 -> 02 -> 03)" if wsi_format else ""
    if supported == 0:
        parts = [f"no supported image ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) in this slide folder: "
                 "the slide yields no patch"]
        if ignored["count"]:
            parts.append(f"ignored: {ignored['count']} file(s) {describe(ignored)}")
        if subfolders:
            parts.append(f"{subfolders} subfolder(s) not inspected (03b does not recurse)")
        if not ignored["count"] and not subfolders:
            parts.append("the folder holds no input file")
        return [_Status("", "qc_warning:no_supported_images", "; ".join(parts) + hint)]
    if image_like["count"]:
        return [_Status(
            "", "qc_warning:unsupported_files",
            f"{image_like['count']} image-like file(s) ignored (extension not ingested by 03b) "
            f"{describe(image_like)}{hint}",
        )]
    return []


def ingest_resize_mode(
    slide_dir: Path,
    patch_dir: Path,
    slide_id: str,
    size: int,
    overwrite: bool,
    *,
    generation_fp: str = "",
    skip_source: Callable[[Path], bool] | None = None,
) -> Iterator[_Row | _Status]:
    """# SỬA (P08): --mode resize, streaming generator.

    Legacy pixels/coords/patch_id UNCHANGED (A): convert("RGB"), BILINEAR
    resize when needed, synthetic divmod grid over the sorted file order,
    patch_id = f"{slide_id}_{index:04d}", tissue_ratio = "" (no fake value --
    no mask is computed for a pre-cut patch). cols_per_row now comes from a
    bounded count pass instead of len(list). Each row carries the additive
    provenance columns; they are empty/derived honestly (source_role is
    unknown on the legacy path -- never fabricated).

    SỬA (P08-FX #6/#7/#8): ``skip_source`` drops sources already rejected by
    validation (their status was emitted there; the index slot is still
    consumed, so other patch_ids/coords do not shift); decode failures and
    write failures get distinct statuses; JPEGs are published atomically
    (same encoder bytes).
    """
    total = _count_images(slide_dir)
    cols_per_row = max(1, int(np.ceil(np.sqrt(max(1, total)))))

    for index, image_path in enumerate(_iter_image_paths(slide_dir)):
        if skip_source is not None and skip_source(image_path):
            continue
        patch_id = f"{slide_id}_{index:04d}"
        patch_path = patch_dir / f"{patch_id}.jpg"
        if patch_path.exists() and not overwrite:
            LOGGER.info("Patch already exists, skipping: %s", _patch_log_name(slide_id, patch_id))
        else:
            try:
                with Image.open(image_path) as handle:
                    image = handle.convert("RGB")
                if image.size != (size, size):
                    image = image.resize((size, size), Image.BILINEAR)
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                # MỚI (P08): one corrupt file -> per-file status, keep going.
                yield _Status(image_path.name, _source_error_status(exc), _short_reason(exc))
                continue
            try:
                _save_jpeg_atomic(image, patch_path)
            except OSError as exc:
                # SỬA (P08-FX #6): a disk/write failure is not a corrupt source.
                yield _Status(image_path.name, "error_write", _short_reason(exc))
                continue
        grid_row, grid_col = divmod(index, cols_per_row)
        yield _Row(
            {
                "patch_id": patch_id,
                "slide_id": slide_id,
                "x": grid_col * size,
                "y": grid_row * size,
                "level": 0,
                "size": size,
                "tissue_ratio": "",  # unknown -- no mask was computed for a pre-cut patch
                "path": str(patch_path),
                # MỚI (P08): additive provenance (empty = honestly unknown).
                "page": "",
                "source_role": "",
                "coord_space": "synthetic",
                "source_image": image_path.name,
                "generation_fp": generation_fp,
            }
        )


def ingest_grid_mode(
    slide_dir: Path,
    patch_dir: Path,
    slide_id: str,
    size: int,
    tissue_ratio_threshold: float,
    overwrite: bool,
    *,
    generation_fp: str = "",
    skip_source: Callable[[Path], bool] | None = None,
    channel_policy: str = "reject",  # MỚI (P09-FX OME)
    tiff_page_policy: str = "first",  # MỚI (P09 run_002 F-03)
    source_qc: str = "off",  # MỚI (QC-01): "off" (function default) == the legacy stream
) -> Iterator[_Row | _Status | _SourceProvenance]:
    """# SỬA (P08): --mode grid, streaming generator.

    SỬA (QC-01): ``source_qc`` other than ``off`` adds, after a source's mask pass and
    before its dice loop, the advisory statuses of ``_grid_mask_qc`` (read-only over
    ``counts``). Rows, JPEG bytes, patch counter and x_offset are unchanged (A).

    SỬA (P09-FX OME): ``channel_policy`` (default ``reject``) is forwarded to
    _open_grid_source; an OME channel stack rendered under the approved policy
    additionally yields one _SourceProvenance record (after its mask pass).

    SỬA (P09 run_002 F-03): ``tiff_page_policy`` (default ``first``) is forwarded to
    _open_grid_source. A plain multi-page TIFF is read as page 0 on every route (its
    rows record ``page`` "0"); under ``reject`` it is the terminal
    ``rejected:multi_page`` (no rows, no x_offset advance -- like any rejected
    source). Every other source and every field of its rows: unchanged (A).

    SỬA (P08-FX #3/#6/#7, shared with P09): ``skip_source`` drops sources
    rejected by validation (no x_offset advance, like a corrupt source); a
    missing plane/channel policy is reported as a policy rejection instead of
    ``error_corrupt``; JPEGs are published atomically (same encoder bytes).
    Otsu/mask/dice/x_offset math is untouched (A).

    UNCHANGED (A): Otsu+blur+min/max mask, dice loop bounds
    ``range(0, dim - size + 1, size)``, tissue integral ``mask.mean()``,
    patch counter reuse semantics, x_offset advanced by whole grid cells.
    Resume fix: an existing JPEG (no --overwrite) now still yields its row
    (recomputed deterministically) instead of silently dropping it -- the
    resume path can no longer export only the freshly written subset. One
    corrupt file -> per-file status, the file contributes no grid columns
    (x_offset unchanged, deterministic) and the cohort keeps going.
    """
    patch_counter = 0
    x_offset = 0  # running offset in whole grid cells, advanced after each source image

    for image_path in _iter_image_paths(slide_dir):
        if skip_source is not None and skip_source(image_path):
            continue  # SỬA (P08-FX #7): rejected at validation, status already emitted
        # SỬA (P09): bounded source routing replaces the full-raster decode.
        # Pixels are the legacy convert("RGB") bytes either way (window decode
        # parity is proof-gated per input class); the tissue mask is streamed
        # (GridTissueMaskStream) instead of built as a full-resolution array.
        try:
            source = _open_grid_source(  # SỬA (P09-FX OME; P09 run_002 F-03: page policy)
                image_path, channel_policy=channel_policy, page_policy=tiff_page_policy,
            )
        except _GridSourceError as exc:
            # Per-file terminal status; width may be unknowable, so the
            # x_offset lattice is not advanced (deterministic across reruns).
            yield _Status(image_path.name, exc.status, exc.detail)
            continue
        try:
            width, height = source.width, source.height
            # counts[iy, ix] == int(patch_mask.sum()) of the legacy mask (A);
            # tissue_ratio = count / (size*size) is bit-identical to the legacy
            # float(patch_mask.mean()).
            counts = source.cell_counts(size)
        except _GridSourceError as exc:
            # SỬA (P08-FX #10): a window-shape refusal inside the mask pass is
            # a per-file status too (it used to escape as a slide-level error).
            source.close()
            yield _Status(image_path.name, exc.status, exc.detail)
            continue
        except (ReaderError, OSError, ValueError) as exc:
            # Decode/budget failure during the streamed mask pass -> per-file
            # terminal status; the lattice (x_offset) is not advanced, so the
            # cohort stays deterministic (same as a corrupt P08 source).
            source.close()
            # SỬA (P08-FX #3): PlaneSelectionRequired/ChannelPolicyUndefined ->
            # policy rejection; every other failure keeps "error_corrupt".
            # SỬA (P09 run_002 F-06, PB-012): a reader budget refusal, a missing
            # codec and a full staging volume are resource/environment statuses,
            # not "error_corrupt" (see _grid_source_error_status).
            yield _Status(image_path.name, _grid_source_error_status(exc), _short_reason(exc))
            continue
        try:
            if isinstance(source, _OmeCompositeGridSource):
                # MỚI (P09-FX OME): policy provenance (windows now resolved) for the sidecar.
                yield _SourceProvenance(image_path.name, source.policy_report())
            if source_qc != "off":
                # MỚI (QC-01): advisory statuses from the counts already computed; no row changes.
                for qc_status in _grid_mask_qc(image_path.name, counts, width, height, size, tissue_ratio_threshold):
                    LOGGER.warning(
                        "Slide %s: source QC %s -- details in the ingest status CSV",
                        _log_alias(slide_id), qc_status.status,
                    )
                    yield qc_status

            for iy, y in enumerate(range(0, height - size + 1, size)):
                for ix, x in enumerate(range(0, width - size + 1, size)):
                    # SỬA (P09 run_002 F-05): Python float (see _cell_tissue_ratio) so
                    # the serialized round(ratio, 4) equals the legacy float round.
                    tissue_ratio = _cell_tissue_ratio(counts[iy, ix], size)
                    if tissue_ratio < tissue_ratio_threshold:
                        continue

                    patch_counter += 1
                    patch_id = f"{slide_id}_{patch_counter:04d}"
                    patch_path = patch_dir / f"{patch_id}.jpg"
                    if patch_path.exists() and not overwrite:
                        LOGGER.info("Patch already exists, skipping: %s", _patch_log_name(slide_id, patch_id))
                    else:
                        patch_image = source.read_patch_rgb(x, y, size)
                        if patch_image.shape[0] != size or patch_image.shape[1] != size:
                            continue
                        # SỬA (P08-FX #6): atomic publish, same encoder bytes (A).
                        _save_jpeg_atomic(Image.fromarray(patch_image), patch_path)
                    yield _Row(
                        {
                            "patch_id": patch_id,
                            "slide_id": slide_id,
                            # Coordinates are real within this source image, but this
                            # source image is itself an unplaced crop of the original
                            # slide -- offset by x_offset (whole --size cells) so
                            # patches from different source images in the same slide
                            # folder don't collide on the same (x, y). Using whole
                            # grid cells (not the raw pixel width) keeps every
                            # coordinate on one size-aligned lattice, which
                            # heatmap.py::infer_stride's gcd-based stride detection
                            # requires -- a raw-width offset breaks it whenever width
                            # isn't an exact multiple of size (confirmed: width=1000,
                            # size=256 made infer_stride return 8 instead of 256).
                            "x": x + x_offset,
                            "y": y,
                            "level": 0,
                            "size": size,
                            "tissue_ratio": round(tissue_ratio, 4),
                            "path": str(patch_path),
                            # MỚI (P08): additive provenance (empty = honestly unknown).
                            # SỬA (P09 run_002 F-03): "0" only when the page policy chose page 0
                            # of a multi-page TIFF; every other source keeps "" (unchanged).
                            "page": getattr(source, "page_label", ""),
                            "source_role": "",
                            "coord_space": "source_local",
                            "source_image": image_path.name,
                            "generation_fp": generation_fp,
                        }
                    )
        finally:
            source.close()

        # SỬA (P08, Draft_v2, CRITIC-02): corrected comment -- the x_offset
        # advance by whole grid cells ALREADY existed in the pre-P08 engine
        # (oracle 03b_before.py, sha256 matches benchmark_baseline.json) and
        # is preserved verbatim here (A); it is not a P08 bug fix. Whole grid
        # columns (not raw width) keep the lattice size-aligned for
        # heatmap.py::infer_stride's gcd, same reasoning as above.
        x_offset += ((width + size - 1) // size) * size


# ---------------------------------------------------------------------------
# MỚI (P08): generation fingerprint + sidecar + per-slide orchestration.
# ---------------------------------------------------------------------------


def _ingest_generation_fingerprint(payload: dict[str, Any]) -> str:
    """# MỚI (P08): deterministic fingerprint of one ingest generation.

    Covers mode/policies/size/threshold, the source layout stat-digest,
    image count and cols_per_row. Adding/removing/modifying a source or
    changing any policy changes the fingerprint -> downstream consumers can
    invalidate the synthetic geometry generation (sidecar lineage) instead
    of silently reusing stale coordinates.
    """
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_generation_fp(patch_dir: Path, slide_id: str) -> str | None:
    """# MỚI (P08): fp của generation hiện có trên đĩa (sidecar), nếu có.

    None = no committed sidecar (legacy outputs or fresh directory) -> the
    caller cannot prove ownership of existing JPEGs and must re-extract
    instead of silently reusing bytes it cannot attribute.
    """
    sidecar = patch_dir / f".{slide_id}_ingest_generation.json"
    if not sidecar.exists():
        return None
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    # SỬA (P08-FX #6): a pending/revoked sidecar ("" / null) owns nothing
    # (str(None) used to yield the truthy string "None").
    value = payload.get("generation_fp") if isinstance(payload, dict) else None
    return str(value) if value else None


def _revoke_ingest_generation(patch_dir: Path, slide_id: str, pending_fp: str) -> None:
    """# MỚI (P08-FX #6): revoke the committed ownership claim BEFORE re-extraction.

    Called when the committed sidecar does not match the generation about to
    be written. The JPEGs are about to be overwritten in place, so the old
    claim must not survive a crash/kill/write error of this run: the sidecar
    is atomically replaced (CAS) by a ``pending`` record that owns nothing
    (generation_fp ""). Only a run that finishes the slide without failed
    statuses commits the new fingerprint (see _orchestrate), so a reused JPEG
    is always one written atomically by a completed generation. Additive
    keys only; the sidecar is a P08 lineage artifact (not in schema.py).
    """
    sidecar = patch_dir / f".{slide_id}_ingest_generation.json"
    if not sidecar.exists():
        return
    try:
        current = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        current = {}
    if not isinstance(current, dict):
        current = {}
    if current.get("state") == "pending" and current.get("pending_generation_fp") == pending_fp:
        return
    payload = {
        "version": _INGEST_GENERATION_VERSION,
        "kind": "03b_ingest_generation",
        "slide_id": slide_id,
        "state": "pending",
        "generation_fp": "",
        "pending_generation_fp": pending_fp,
        "revoked_generation_fp": str(current.get("generation_fp") or ""),
    }
    atomic_write_json(sidecar, payload, expected_sha256=file_sha256(sidecar))


def _write_ingest_generation(patch_dir: Path, slide_id: str, payload: dict[str, Any]) -> Path:
    """# MỚI (P08): atomic per-slide sidecar ``.{slide_id}_ingest_generation.json``.

    Additive lineage artifact: records the generation fingerprint the manifest
    rows/JPEGs were produced with. Ownership is explicit: a sidecar whose
    fingerprint matches the current layout proves this stage owns the outputs
    of that layout; a different fingerprint means the previous generation is
    stale and must be re-extracted, never silently re-used.
    """
    sidecar = patch_dir / f".{slide_id}_ingest_generation.json"
    publication: dict[str, Any] = {}
    if sidecar.exists():
        # This stage owns its own sidecar; replacement is a CAS against the
        # committed bytes so a concurrent writer can never be clobbered.
        publication["expected_sha256"] = file_sha256(sidecar)
    atomic_write_json(sidecar, payload, **publication)
    return sidecar


def _one_patch_row(
    slide_id: str,
    patch_id: str,
    x: int,
    y: int,
    size: int,
    patch_path: Path,
    generation_fp: str,
    coord_space: str,
    source_image: str,
    source_role: str = "",
    page: Any = "",
) -> dict[str, Any]:
    """# MỚI (P08): one manifest row with honest additive provenance.

    tissue_ratio is ALWAYS "" on the one-patch routes (resize/pad/native):
    no mask is computed, so writing a fake value is forbidden.
    """
    return {
        "patch_id": patch_id,
        "slide_id": slide_id,
        "x": x,
        "y": y,
        "level": 0,
        "size": size,
        "tissue_ratio": "",
        "path": str(patch_path),
        "page": str(page) if page != "" else "",
        "source_role": source_role,
        "coord_space": coord_space,
        "source_image": source_image,
        "generation_fp": generation_fp,
    }


def _ingest_legacy_slide_impl(
    slide_dir: Path,
    patch_dir: Path,
    slide_id: str,
    *,
    mode: str,
    size: int,
    tissue_ratio_threshold: float,
    overwrite: bool,
    rejected: _DiskSet,
    channel_policy: str = "reject",  # MỚI (P09-FX OME)
    tiff_page_policy: str = "first",  # MỚI (P09 run_002 F-03)
    source_qc: str = "off",  # MỚI (QC-01): function default "off" == legacy; the CLI default is "warn"
    qc_max_um_per_px: float = _SOURCE_QC_DEFAULT_MAX_UM_PER_PX,  # MỚI (QC-01)
) -> Iterator[_Row | _Status | _SlideMeta]:
    """# MỚI (P08): per-slide orchestration for legacy --mode resize|grid.

    SỬA (QC-01): under --mode grid and ``source_qc`` != ``off`` the metadata gate
    ``_scan_source_qc`` runs right after the shape validation, before the payload and
    before any decode; the grid pass then adds the read-only mask statuses. Only
    ``reject`` changes rows (flagged sources are skipped like any rejected source), so
    only ``reject`` joins the generation payload/fingerprint -- absent key == warn/off,
    every legacy fingerprint and sidecar is byte-identical.

    FIX (P08-3): a size mismatch is a per-slide terminal status (recorded via
    _Status) -- the cohort continues with the independent slides instead of
    aborting. Validation happens BEFORE any patch is written for the slide.
    On success the slide's generation fingerprint is computed and yielded as
    _SlideMeta so main() can write the sidecar after the rows stream out.

    SỬA (P09-FX OME): an explicit ``channel_policy`` (grid only) is part of the
    generation payload/fingerprint; per-source policy provenance is folded into
    the same payload dict, which the orchestrator writes to the sidecar once
    the slide has drained. Default ``reject``: payload and stream unchanged.

    SỬA (P09 run_002 F-03): ``tiff_page_policy`` (shared with --mode auto|mixed, default
    ``first``) is applied by the validation pass (``reject`` -> ``rejected:multi_page``)
    and by the grid reader (``first`` -> page 0). It joins the generation payload -- hence
    the fingerprint that gates JPEG reuse -- only when it is not the default, so every
    default fingerprint is unchanged and a ``reject`` generation can never reuse (or be
    reused by) the JPEGs of a ``first`` generation, whose later patch_ids/x_offset differ.
    """
    if channel_policy != "reject" and mode != "grid":
        # MỚI (P09-FX OME): resize would decode a channel stack through PIL frame 0.
        raise ValueError("channel_policy applies to --mode grid only")
    if tiff_page_policy not in _TIFF_PAGE_POLICY_CHOICES:  # MỚI (P09 run_002 F-03): contract bug, not input error
        raise ValueError(f"unknown tiff page policy {tiff_page_policy!r}")
    if source_qc not in _SOURCE_QC_CHOICES:  # MỚI (QC-01): contract bug, not input error
        raise ValueError(f"unknown source_qc policy {source_qc!r}")
    if source_qc == "reject" and mode != "grid":  # MỚI (QC-01): never a silent no-op
        raise ValueError("source_qc reject applies to --mode grid only")
    # SỬA (P08-FX #7/#17): streamed validation (bounded), one status per source.
    mismatch = yield from _scan_legacy_shapes(  # SỬA (P08-FX r2 W1; P09-FX OME: channel_policy)
        slide_dir, slide_id, mode, size, rejected, channel_policy=channel_policy,
        tiff_page_policy=tiff_page_policy,  # MỚI (P09 run_002 F-03)
    )
    if mismatch is not None:
        # The detailed legacy message is preserved in the size_mismatch status
        # (artifact); the log carries only the slide pseudonym (PB-015). The
        # slide is skipped, the cohort is not.
        LOGGER.error(
            "Slide %s: size_mismatch for --mode %s -- details in the ingest status CSV",
            _log_alias(slide_id), mode,
        )
        return
    if mode == "grid" and source_qc != "off":
        # MỚI (QC-01): metadata-only gate (no decode); under "reject" flagged names join `rejected`.
        yield from _scan_source_qc(slide_dir, slide_id, rejected, policy=source_qc,
                                   max_um_per_px=float(qc_max_um_per_px))

    count = _count_images(slide_dir)
    cols_per_row = max(1, int(np.ceil(np.sqrt(max(1, count))))) if mode == "resize" else None
    payload: dict[str, Any] = {
        "version": _INGEST_GENERATION_VERSION,  # SỬA (P08-FX #6)
        "kind": "03b_ingest_generation",
        "slide_id": slide_id,
        "mode": mode,
        "size": size,
        "tissue_ratio_threshold": tissue_ratio_threshold if mode == "grid" else None,
        "count": count,
        "cols_per_row": cols_per_row,
        "sources_digest": _sources_digest(slide_dir),
    }
    if channel_policy != "reject":
        # MỚI (P09-FX OME): absent key == the previous payload, so default fingerprints are unchanged.
        payload["channel_policy"] = _channel_policy_payload(channel_policy)
    if tiff_page_policy != "first":
        # MỚI (P09 run_002 F-03): absent key == ``first``. ``reject`` drops multi-page sources, which
        # shifts every later patch_id / x_offset -- the fingerprint must differ or those ids would
        # claim the JPEGs of a different generation.
        payload["tiff_page_policy"] = tiff_page_policy
    if mode == "grid" and source_qc == "reject":
        # MỚI (QC-01): absent key == warn/off (rows identical to legacy). "reject" drops flagged sources,
        # shifting later patch_ids / x_offset -- the fingerprint must differ, like tiff_page_policy above.
        payload["source_qc"] = {
            "policy": "reject", "version": _SOURCE_QC_VERSION, "max_um_per_px": float(qc_max_um_per_px),
        }
    if mode == "grid":
        # MỚI (P09 run_002 F-04): a slide whose sources use the JPEG-in-TIFF windowed route carries the
        # versioned policy + decoder identity in its payload (hence its fingerprint); absent key == no
        # source of the slide uses the route, so every other fingerprint is unchanged.
        jpeg_route_sources = _jpeg_tiff_route_sources(slide_dir, rejected)
        if jpeg_route_sources:
            payload["jpeg_tiff_route"] = _jpeg_tiff_route_payload(jpeg_route_sources)
    generation_fp = _ingest_generation_fingerprint(payload)
    payload["generation_fp"] = generation_fp
    # MỚI (P08, Draft_v2, FIX CRITIC-01): ownership gate -- pre-existing JPEGs
    # are only reused when the committed sidecar proves this stage produced
    # them for THIS generation fingerprint. A missing/stale sidecar (layout
    # changed, legacy pre-P08 outputs) forces re-extraction of the current
    # layout instead of silently reusing bytes that cannot be attributed
    # (an index shift would otherwise pair old pixels with new source rows).
    owns_outputs = _read_generation_fp(patch_dir, slide_id) == generation_fp
    effective_overwrite = overwrite or not owns_outputs
    if not owns_outputs:
        # MỚI (P08-FX #6): revoke the old claim before any JPEG is replaced.
        _revoke_ingest_generation(patch_dir, slide_id, generation_fp)
        if any(patch_dir.glob("*.jpg")):
            LOGGER.info(
                "Slide %s: ingest generation changed (or sidecar missing) -- "
                "re-extracting patches instead of reusing unattributable JPEGs", _log_alias(slide_id),
            )
    yield _SlideMeta(payload)

    if mode == "resize":
        yield from ingest_resize_mode(
            slide_dir, patch_dir, slide_id, size=size, overwrite=effective_overwrite, generation_fp=generation_fp,
            skip_source=lambda path: path.name in rejected,  # SỬA (P08-FX #7, r2 W1: verdict carried forward)
        )
    elif channel_policy == "reject":
        yield from ingest_grid_mode(
            slide_dir, patch_dir, slide_id, size=size,
            tissue_ratio_threshold=tissue_ratio_threshold, overwrite=effective_overwrite,
            generation_fp=generation_fp,
            skip_source=lambda path: path.name in rejected,  # SỬA (P08-FX #7, r2 W1: verdict carried forward)
            tiff_page_policy=tiff_page_policy,  # MỚI (P09 run_002 F-03)
            source_qc=source_qc,  # MỚI (QC-01)
        )
    else:
        # MỚI (P09-FX OME): same grid stream; _SourceProvenance records go to the
        # sidecar payload (fingerprint already fixed above), never to the manifest.
        grid = ingest_grid_mode(
            slide_dir, patch_dir, slide_id, size=size,
            tissue_ratio_threshold=tissue_ratio_threshold, overwrite=effective_overwrite,
            generation_fp=generation_fp,
            skip_source=lambda path: path.name in rejected,
            channel_policy=channel_policy,
            tiff_page_policy=tiff_page_policy,  # MỚI (P09 run_002 F-03)
            source_qc=source_qc,  # MỚI (QC-01)
        )
        try:
            for record in grid:
                if isinstance(record, _SourceProvenance):
                    payload.setdefault("channel_policy_sources", {})[record.source_image] = record.report
                    continue
                yield record
        finally:
            grid.close()  # an aborted slide closes the open source like ``yield from`` would


def _ingest_legacy_slide(
    slide_dir: Path,
    patch_dir: Path,
    slide_id: str,
    *,
    mode: str,
    size: int,
    tissue_ratio_threshold: float,
    overwrite: bool,
    channel_policy: str = "reject",  # MỚI (P09-FX OME)
    tiff_page_policy: str = "first",  # MỚI (P09 run_002 F-03)
    source_qc: str = "off",  # MỚI (QC-01)
    qc_max_um_per_px: float = _SOURCE_QC_DEFAULT_MAX_UM_PER_PX,  # MỚI (QC-01)
) -> Iterator[_Row | _Status | _SlideMeta]:
    """# SỬA (P08-FX r2 W1): owns the per-slide rejected-source set (see _ingest_legacy_slide_impl).

    The set lives on disk only while the slide is processed and is removed
    even when the orchestrator aborts the slide (generator close).
    """
    rejected = _DiskSet()
    try:
        yield from _ingest_legacy_slide_impl(
            slide_dir, patch_dir, slide_id, mode=mode, size=size,
            tissue_ratio_threshold=tissue_ratio_threshold, overwrite=overwrite, rejected=rejected,
            channel_policy=channel_policy, tiff_page_policy=tiff_page_policy,  # SỬA (P09 run_002 F-03)
            source_qc=source_qc, qc_max_um_per_px=qc_max_um_per_px,  # MỚI (QC-01)
        )
    finally:
        rejected.close()


def _tiff_window_rgb(image_path: Path, width: int, height: int, page: int | None) -> Image.Image | None:
    """# MỚI (P08-FX r2 W9): tifffile decode for PIL-undecodable TIFF, safe classes only.

    Returns None when the source is not a TIFF of a parity-proven class
    (uint8, 1 or 3 samples, MINISBLACK/RGB, contiguous planes); the caller
    then re-raises the PIL error. Gray is replicated to RGB exactly like
    PIL ``convert("RGB")``.
    """
    if image_path.suffix.lower() not in _TIFF_EXTENSIONS:  # SỬA (QC-02): + .btf
        return None
    try:
        probe = inspect_reader_source(image_path)
    except (ReaderError, OSError, ValueError):
        return None
    if not probe.get("is_tiff"):
        return None
    samples = int(probe.get("samples") or 1)
    photometric = _tiff_tag_name(probe.get("photometric"), "PHOTOMETRIC")
    planarconfig = _tiff_tag_name(probe.get("planarconfig"), "PLANARCONFIG")
    if not (
        str(probe.get("dtype")) == "uint8"
        and samples in (1, 3)
        and photometric in _WINDOWED_TIFF_PHOTOMETRIC
        and planarconfig in _WINDOWED_TIFF_PLANARCONFIG
    ):
        return None
    # SỬA (P09 run_002 F-01, shared defect class): MINISBLACK with 3 samples (gray + two
    # extra samples) passed the allowlist above and was read as RGB although PIL cannot even
    # identify it. Same sample-layout gate as the grid windowed route; None -> the caller
    # re-raises the original PIL error (no invented colour meaning).
    try:
        layout = _tiff_decode_layout(image_path, page)
    except Exception:  # noqa: BLE001 - layout unknown == not a parity-proven class
        return None
    if not _windowed_sample_layout_ok(photometric, samples, layout["extrasamples"]):
        return None
    budget = _stream_budget_bytes(width, height, samples)
    with SlideReader(image_path, max_decode_bytes=budget, backend_priority=("tifffile",), page=page) as reader:
        window = reader.read_window(0, 0, width, height)
    try:
        return Image.fromarray(_WindowedGridSource._to_rgb(window))
    except _GridSourceError as exc:
        raise ValueError(exc.detail) from exc


def _render_small_patch(
    image_path: Path,
    width: int,
    height: int,
    size: int,
    policy: str,
    resize_kernel: str,
    resize_aspect: str,
    pad_color: str,
    page: int | None = None,
) -> Image.Image:
    """# MỚI (P08): render one SMALL/EXACT patch according to the chosen policy.

    * native : keep the source pixels 1:1 (no resize, no pad) -- e.g. a real
      224x224 PNG stays 224x224; the model/profile transform is decided at
      P10 and real-model acceptance is P25 (this gate's transform is a
      declared PIL stub).
    * resize : _policy_resize (declared class-C transform).
    * pad    : _policy_pad (declared class-C transform, scale=1, no upscale).

    SỬA (P08-FX #9, PB-007 class): every policy decodes with the legacy
    ``Image.open().convert("RGB")`` -- the exact pixel path of the legacy
    --mode resize EXACT case -- so native/EXACT keeps the legacy pixels for
    every photometric PIL supports (gray, MINISWHITE, CMYK, 16-bit, palette,
    RGBA). The previous SlideReader.read_window path returned raw native
    samples ((H,W,1) gray -> TypeError, CMYK read as RGBA -> wrong colours).
    Callers check the decode budget from the probe dims BEFORE this call;
    PIL's decompression-bomb guard stays on. A multi-page TIFF opens frame 0,
    i.e. the declared ``--tiff-page-policy first`` page.

    SỬA (P08-FX r2 W9): when PIL cannot decode a TIFF at all (codecs such as
    zstd, LERC, JPEG 2000/XL that only tifffile+imagecodecs read), the source
    is read through the tifffile window reader -- only for the P09
    parity-proven colour classes (uint8, 1 or 3 samples, MINISBLACK/RGB,
    chunky), where tifffile and PIL produce the same pixels. Other classes
    keep the PIL error (no colour conversion is invented). ``page`` is the
    declared page (multi-page under ``first``) for that reader.

    Raises OSError/ValueError/DecompressionBombError; callers convert to a
    per-file status.
    """
    try:
        with Image.open(image_path) as handle:
            image = handle.convert("RGB")
    except Image.DecompressionBombError:
        raise
    except (OSError, ValueError):
        image = _tiff_window_rgb(image_path, width, height, page)
        if image is None:
            raise
    if image.size != (width, height):
        raise ValueError(f"decoded size {image.size} != probe size {(width, height)}")
    if policy == "native":
        return image
    if policy == "resize":
        return _policy_resize(image, size, resize_kernel, resize_aspect, pad_color)
    if policy == "pad":
        return _policy_pad(image, size, pad_color)
    raise ValueError(f"unknown small policy: {policy}")


def ingest_auto_mode(
    slide_dir: Path,
    patch_dir: Path,
    slide_id: str,
    *,
    size: int,
    small_policy: str,
    mixed_dims_policy: str,
    resize_kernel: str,
    resize_aspect: str,
    pad_color: str,
    tiff_page_policy: str,
    tissue_ratio_threshold: float,
    overwrite: bool,
) -> Iterator[_Row | _Status | _SlideMeta]:
    """# MỚI (P08): --mode auto|mixed per-file policy routing.

    Route per source file, driven by the P04 metadata probe + policy matrix:
      wsi role          -> skipped_wsi_origin (synthetic coords NEVER on WSI)
      SMALL             -> --small-policy: resize | pad | native | reject
      EXACT             -> one native patch, pixels kept, synthetic coords
      LARGE             -> legacy grid dice (Otsu mask + tissue filter)
      MIXED_DIMS        -> --mixed-dims-policy: reject | resize | pad
    Every terminal outcome gets a status; independent files keep processing.
    Re-used JPEGs (no --overwrite) still yield their rows so the manifest is
    always the full set for the current layout (resume FIX).

    SỬA (P08-FX #3/#6/#8/#9):
      * probe failures of any kind (incl. DecompressionBombError raised by a
        hostile PNG/JPEG header) are per-file statuses, never a cohort crash;
      * OME sources with more than one plane (pages > 1) are rejected like
        OME multi-channel sources -- independent planes are never read as
        RGB/gray (PB-006); no colour/channel policy is invented here;
      * ``--tiff-page-policy first`` means page 0 on EVERY route (PIL frame 0
        for the one-patch routes, explicit ``page=0`` for the windowed LARGE
        route) and every auto row records page "0";
      * header-dims decode budget is checked before any PIL full decode;
      * render failures (error_render) and write failures (error_write) are
        distinct; JPEGs are published atomically.
    """
    count = _count_images(slide_dir)
    cols_per_row = max(1, int(np.ceil(np.sqrt(max(1, count)))))
    payload: dict[str, Any] = {
        "version": _INGEST_GENERATION_VERSION,  # SỬA (P08-FX #6)
        "kind": "03b_ingest_generation",
        "slide_id": slide_id,
        "mode": "auto",
        "size": size,
        "small_policy": small_policy,
        "mixed_dims_policy": mixed_dims_policy,
        "resize_kernel": resize_kernel,
        "resize_aspect": resize_aspect,
        "pad_color": pad_color,
        "tiff_page_policy": tiff_page_policy,
        "tissue_ratio_threshold": tissue_ratio_threshold,
        "count": count,
        "cols_per_row": cols_per_row,
        "sources_digest": _sources_digest(slide_dir),
    }
    jpeg_route_sources = _jpeg_tiff_route_sources(slide_dir, ())  # MỚI (P09 run_002 F-04): LARGE sources use _open_grid_source
    if jpeg_route_sources:
        payload["jpeg_tiff_route"] = _jpeg_tiff_route_payload(jpeg_route_sources)
    generation_fp = _ingest_generation_fingerprint(payload)
    payload["generation_fp"] = generation_fp
    # MỚI (P08, Draft_v2, FIX CRITIC-01): JPEG reuse only when the committed
    # sidecar proves ownership of THIS generation fingerprint (see legacy path).
    owns_outputs = _read_generation_fp(patch_dir, slide_id) == generation_fp
    effective_overwrite = overwrite or not owns_outputs
    if not owns_outputs:
        # MỚI (P08-FX #6): revoke the old claim before any JPEG is replaced.
        _revoke_ingest_generation(patch_dir, slide_id, generation_fp)
        if any(patch_dir.glob("*.jpg")):
            LOGGER.info(
                "Slide %s: ingest generation changed (or sidecar missing) -- "
                "re-extracting patches instead of reusing unattributable JPEGs", _log_alias(slide_id),
            )
    yield _SlideMeta(payload)

    for index, image_path in enumerate(_iter_image_paths(slide_dir)):
        name = image_path.name

        # --- metadata-only probe (P04 contract), before any decode ----------
        try:
            info = _probe_source(image_path)
        except SourceRejected as exc:
            yield _Status(name, "rejected:probe", str(exc))
            continue
        except Image.DecompressionBombError as exc:
            # SỬA (P08-FX #8): hostile/oversized header -> per-file status.
            yield _Status(name, "error_decode_budget", _short_reason(exc))
            continue
        except Exception as exc:  # noqa: BLE001 - SỬA (P08-FX #8): untrusted-header boundary
            yield _Status(name, "error_corrupt", _short_reason(exc))
            continue
        if info.get("source_role") == "wsi":
            # A vendor-detected WSI is never a prepped patch: never attach
            # synthetic coordinates to real WSI space.
            yield _Status(name, "skipped_wsi_origin", str(info.get("vendor", "")))
            continue
        pages = int(info.get("pages") or 1)
        channels = info.get("channels")
        # SỬA (P08-FX #3 + r2 W2/W4): classify LOGICAL planes like the P05
        # reader (metadata only) instead of counting IFDs. The declared
        # ``--tiff-page-policy first`` is a page choice; it never turns a
        # channel/plane stack into RGB (PB-006) and never rejects a single
        # logical plane that merely carries associated series/pyramid pages.
        plane_kind, plane_reason = "single", ""
        if info.get("magic") == "TIFF" and (pages > 1 or info.get("ome")):
            try:
                plane_kind, plane_reason = _tiff_plane_kind(image_path)
            except Exception as exc:  # noqa: BLE001 - untrusted-header boundary
                yield _Status(name, "error_corrupt", _short_reason(exc))
                continue
        elif pages > 1:
            plane_kind, plane_reason = "multi_page", f"pages={pages}"
        if info.get("ome") and (channels not in (None, 1, 3) or plane_kind == "ome_channels"):
            # FIX (P08-4) + SỬA (P08-FX #3, PB-006): no silent first-frame /
            # pseudo-color fallback; OME channels stored as planes (e.g. CYX
            # with SamplesPerPixel=1) are never read as one RGB/gray page.
            yield _Status(name, "rejected:ome_channels", f"channels={channels} pages={pages} {plane_reason}".rstrip())
            continue
        if plane_kind == "declared_stack":
            # ImageJ hyperstack / OME Z,T / declared C,Z,T axes: choosing a
            # plane is not a page policy -- same refusal as the P05 reader.
            yield _Status(name, "rejected:plane_selection", plane_reason)
            continue
        if plane_kind == "multi_page" and tiff_page_policy == "reject":
            yield _Status(name, "rejected:multi_page", f"pages={pages}")
            continue
        # SỬA (P08-FX #3): declared ``first`` == page 0, explicit on every route;
        # a single logical plane needs no page (the reader resolves it).
        page_index = 0 if plane_kind == "multi_page" else None
        width, height = int(info["width"]), int(info["height"])
        cell = _classify_cell(width, height, size)
        patch_prefix = f"{slide_id}_{index:04d}"

        if cell in ("SMALL", "EXACT"):
            policy = small_policy if cell == "SMALL" else "native"
            if policy == "reject":
                yield _Status(name, "skipped_small_reject")
                continue
            if policy == "native" and width != height:
                # The manifest ``size`` column must stay truthful; a
                # non-square native patch cannot be represented by one int.
                yield _Status(name, "rejected:native_nonsquare", f"{width}x{height}")
                continue
            patch_id = patch_prefix
            patch_path = patch_dir / f"{patch_id}.jpg"
            reuse = patch_path.exists() and not effective_overwrite
            if not reuse:
                budget_reason = _decode_budget_reason(width, height, channels, bit_depth=info.get("bit_depth"))
                if budget_reason is not None:
                    yield _Status(name, "error_decode_budget", budget_reason)
                    continue
                try:
                    patch_image = _render_small_patch(
                        image_path, width, height, size, policy,
                        resize_kernel, resize_aspect, pad_color,
                        page=page_index,  # MỚI (P08-FX r2 W9): fallback reader page
                    )
                except (OSError, ValueError, ReaderError, Image.DecompressionBombError) as exc:
                    yield _Status(name, _source_error_status(exc, "error_render"), _short_reason(exc))
                    continue
                try:
                    _save_jpeg_atomic(patch_image, patch_path)
                except OSError as exc:
                    # SỬA (P08-FX #6): a disk/write failure is not a render failure.
                    yield _Status(name, "error_write", _short_reason(exc))
                    continue
            grid_row, grid_col = divmod(index, cols_per_row)
            # Synthetic lattice always uses --size spacing; the row ``size``
            # column stays the true patch size (native width for EXACT/native).
            yield _Row(
                _one_patch_row(
                    slide_id, patch_id, grid_col * size, grid_row * size,
                    width if policy == "native" else size, patch_path,
                    generation_fp, "synthetic", name,
                    source_role=str(info.get("source_role") or ""),
                    page="0",  # SỬA (P08-FX #3): the page actually read (frame 0)
                )
            )
            continue

        yield from _ingest_auto_dice(
            slide_dir, patch_dir, slide_id, image_path, name, index, cell,
            width=width, height=height, size=size,
            cols_per_row=cols_per_row,
            small_mixed_policy=mixed_dims_policy,
            resize_kernel=resize_kernel, resize_aspect=resize_aspect,
            pad_color=pad_color, tissue_ratio_threshold=tissue_ratio_threshold,
            overwrite=effective_overwrite, generation_fp=generation_fp,
            source_role=str(info.get("source_role") or ""),
            page=page_index, channels=channels, bit_depth=info.get("bit_depth"),
        )


def _ingest_auto_dice(
    slide_dir: Path,
    patch_dir: Path,
    slide_id: str,
    image_path: Path,
    name: str,
    index: int,
    cell: str,
    *,
    width: int,
    height: int,
    size: int,
    cols_per_row: int,
    small_mixed_policy: str,
    resize_kernel: str,
    resize_aspect: str,
    pad_color: str,
    tissue_ratio_threshold: float,
    overwrite: bool,
    generation_fp: str,
    source_role: str,
    page: int | None = None,
    channels: Any = None,
    bit_depth: Any = None,
) -> Iterator[_Row | _Status]:
    """# MỚI (P08): LARGE / MIXED_DIMS routing for --mode auto|mixed.

    * LARGE       -> legacy grid dice on the source image itself
                     (coord_space=source_local; coords real within the
                     unplaced crop, same as --mode grid).
    * MIXED_DIMS  -> policy: reject | resize (one size x size patch,
                     coord_space=synthetic) | pad (pad each dim up to the
                     nearest multiple of --size, then legacy grid dice +
                     tissue filter, coord_space=padded_canvas).

    SỬA (P08-FX #10): opening the source and the streamed mask pass
    (``cell_counts``, where P09 moved the decode) are per-FILE terminal
    statuses -- the independent files of the slide keep processing, exactly
    like --mode grid. A failure after rows of this file were emitted (patch
    window read / JPEG write) still escapes as a slide-level error, and the
    orchestrator then drops the whole slide (no half-published slide).
    SỬA (P08-FX #3/#8): explicit ``page`` for the declared ``first`` policy;
    header-dims decode budget before any PIL full decode.
    """
    patch_prefix = f"{slide_id}_{index:04d}"
    if cell == "MIXED_DIMS" and small_mixed_policy == "reject":
        # Default-safe: no silent transform for ambiguous shapes.
        yield _Status(name, "skipped_mixed_reject", f"{width}x{height}")
        return
    if cell == "MIXED_DIMS" and small_mixed_policy == "resize":
        patch_id = patch_prefix
        patch_path = patch_dir / f"{patch_id}.jpg"
        reuse = patch_path.exists() and not overwrite
        if not reuse:
            budget_reason = _decode_budget_reason(width, height, channels, bit_depth=bit_depth)
            if budget_reason is not None:
                yield _Status(name, "error_decode_budget", budget_reason)
                return
            try:
                with Image.open(image_path) as handle:
                    base = handle.convert("RGB")
                if base.size != (width, height):
                    raise ValueError(f"decoded size {base.size} != probe size {(width, height)}")
                patch_image = _policy_resize(base, size, resize_kernel, resize_aspect, pad_color)
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                yield _Status(name, _source_error_status(exc, "error_render"), _short_reason(exc))
                return
            try:
                _save_jpeg_atomic(patch_image, patch_path)
            except OSError as exc:
                yield _Status(name, "error_write", _short_reason(exc))  # SỬA (P08-FX #6)
                return
        # SỬA (P08, Draft_v2, CRITIC-03): cols_per_row is hoisted from
        # ingest_auto_mode -- no per-file _count_images rescan (O(N^2) -> O(N)).
        grid_row, grid_col = divmod(index, cols_per_row)
        yield _Row(
            _one_patch_row(
                slide_id, patch_id, grid_col * size, grid_row * size,
                size, patch_path, generation_fp, "synthetic", name, source_role=source_role,
                page="0",  # SỬA (P08-FX #3): the page actually read (frame 0)
            )
        )
        return
    # LARGE, or MIXED_DIMS with the pad policy: dice with the legacy grid math.
    # SỬA (P09): bounded source routing + streamed mask counts; the dice
    # lattice, ratios, ids and JPEG encoding stay byte-identical (A).
    source: "_WindowedGridSource | _DecodedGridSource | _LegacyGridSource"
    try:
        if cell == "MIXED_DIMS":
            canvas_bytes = (
                ((width + size - 1) // size) * size * ((height + size - 1) // size) * size * 3
            )
            budget_reason = _decode_budget_reason(width, height, channels, canvas_bytes, bit_depth=bit_depth)
            if budget_reason is not None:
                yield _Status(name, "error_decode_budget", budget_reason)
                return
            with Image.open(image_path) as handle:
                base = handle.convert("RGB")
            if base.size != (width, height):
                raise ValueError(f"decoded size {base.size} != probe size {(width, height)}")
            image = _policy_pad_to_multiple(base, size, pad_color)
            coord_space = "padded_canvas"
            source = _DecodedGridSource(np.asarray(image))
        else:
            coord_space = "source_local"
            # SỬA (P09 run_002 F-03): ``page`` already carries this route's page choice
            # (ingest_auto_mode applied --tiff-page-policy); no second detection.
            source = _open_grid_source(image_path, page=page, page_policy=None)
    except _GridSourceError as exc:
        yield _Status(name, exc.status, exc.detail)
        return
    except (OSError, ValueError, ReaderError, Image.DecompressionBombError) as exc:
        yield _Status(name, _grid_source_error_status(exc), _short_reason(exc))  # SỬA (P09 run_002 F-06)
        return

    try:
        canvas_width, canvas_height = source.width, source.height
        # SỬA (P08-FX #10): the streamed mask pass decodes the whole source
        # (P09); its failure is a per-file status, not a slide abort.
        try:
            counts = source.cell_counts(size)
        except _GridSourceError as exc:
            yield _Status(name, exc.status, exc.detail)
            return
        except (ReaderError, OSError, ValueError) as exc:
            yield _Status(name, _grid_source_error_status(exc), _short_reason(exc))  # SỬA (P09 run_002 F-06)
            return
        cell_counter = 0

        # Same loop bounds as the legacy grid mode (A: dice math unchanged).
        for iy, y in enumerate(range(0, canvas_height - size + 1, size)):
            for ix, x in enumerate(range(0, canvas_width - size + 1, size)):
                tissue_ratio = _cell_tissue_ratio(counts[iy, ix], size)  # SỬA (P09 run_002 F-05)
                if tissue_ratio < tissue_ratio_threshold:
                    continue
                cell_counter += 1
                patch_id = f"{patch_prefix}_{cell_counter:04d}"
                patch_path = patch_dir / f"{patch_id}.jpg"
                if patch_path.exists() and not overwrite:
                    # Resume fix: keep the JPEG, still emit the row.
                    LOGGER.info("Patch already exists, skipping: %s", _patch_log_name(slide_id, patch_id))
                else:
                    patch_image = source.read_patch_rgb(x, y, size)
                    if patch_image.shape[0] != size or patch_image.shape[1] != size:
                        continue
                    # SỬA (P08-FX #6): atomic publish, same encoder bytes (A).
                    _save_jpeg_atomic(Image.fromarray(patch_image), patch_path)
                yield _Row(
                    {
                        "patch_id": patch_id,
                        "slide_id": slide_id,
                        "x": x,
                        "y": y,
                        "level": 0,
                        "size": size,
                        "tissue_ratio": round(tissue_ratio, 4),
                        "path": str(patch_path),
                        "page": "0",  # SỬA (P08-FX #3): the page actually read
                        "source_role": source_role,
                        "coord_space": coord_space,
                        "source_image": name,
                        "generation_fp": generation_fp,
                    }
                )
    finally:
        source.close()


class _IngestManifestWriter:
    """# MỚI (P08): disk-backed streaming manifest writer (copy of the P07
    _StreamingManifestWriter pattern, adapted for ingest).

    Bounded memory regardless of patch count; duplicate patch_id detection via
    an on-disk SQLite seen-set; atomic publication tmp -> fsync -> os.replace.
    """

    def __init__(self, final_path: Path, fieldnames: list[str], *, detect_duplicates: bool = True) -> None:
        self._final = Path(final_path)
        self._fieldnames = list(fieldnames)
        self._tmp = self._final.with_name(self._final.name + ".tmp")
        # SỬA (P08): clean a stray tmp of a crashed previous run first.
        self._tmp.unlink(missing_ok=True)
        # FIX (P09): also drop the killed previous run's stray dedupe DB and
        # its transaction journal.  Without this, a process killed between
        # tmp creation and commit left a valid .seen SQLite behind and the
        # next run crashed with sqlite3.OperationalError("table seen already
        # exists").  If the stale db is still open by a live process, unlink
        # raises PermissionError (Windows) and the run aborts loudly instead
        # of deleting another writer's live state.
        stale_seen = Path(str(self._tmp) + ".seen")
        stale_seen.unlink(missing_ok=True)
        Path(str(stale_seen) + "-journal").unlink(missing_ok=True)
        self._handle = self._tmp.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._handle, fieldnames=self._fieldnames)
        self._writer.writeheader()
        self._count = 0
        self._seen_db: sqlite3.Connection | None = None
        if detect_duplicates:
            self._seen_db = sqlite3.connect(str(self._tmp) + ".seen")
            self._seen_db.execute("CREATE TABLE seen (k TEXT PRIMARY KEY) WITHOUT ROWID")
            # MỚI (P08-FX #2): slides emitted by the run (on disk, bounded RAM).
            self._seen_db.execute("CREATE TABLE run_slides (s TEXT PRIMARY KEY) WITHOUT ROWID")
            # MỚI (P08-FX r2 W10): retained slides dropped for a patch_id collision.
            self._seen_db.execute("CREATE TABLE conflict_slides (s TEXT PRIMARY KEY) WITHOUT ROWID")

    def contains(self, patch_id: str) -> bool:
        if self._seen_db is None:
            return False
        row = self._seen_db.execute("SELECT 1 FROM seen WHERE k = ?", (str(patch_id),)).fetchone()
        return row is not None

    def note_run_slide(self, slide_id: str) -> None:
        """# MỚI (P08-FX #2): record that the run owns rows of ``slide_id``."""
        if self._seen_db is not None:
            self._seen_db.execute("INSERT OR IGNORE INTO run_slides (s) VALUES (?)", (str(slide_id),))

    def is_run_slide(self, slide_id: str) -> bool:
        if self._seen_db is None:
            return False
        row = self._seen_db.execute("SELECT 1 FROM run_slides WHERE s = ?", (str(slide_id),)).fetchone()
        return row is not None

    def note_conflict_slide(self, slide_id: str) -> None:
        """# MỚI (P08-FX r2 W10): mark a retained slide whose rows collide with the run."""
        if self._seen_db is not None:
            self._seen_db.execute("INSERT OR IGNORE INTO conflict_slides (s) VALUES (?)", (str(slide_id),))

    def is_conflict_slide(self, slide_id: str) -> bool:
        if self._seen_db is None:
            return False
        row = self._seen_db.execute("SELECT 1 FROM conflict_slides WHERE s = ?", (str(slide_id),)).fetchone()
        return row is not None

    def iter_conflict_slides(self) -> Iterator[str]:
        if self._seen_db is None:
            return
        for (slide,) in self._seen_db.execute("SELECT s FROM conflict_slides ORDER BY s"):
            yield slide

    def write_row(self, row: dict[str, Any], *, on_duplicate: str = "raise") -> bool:
        """Write one row; returns True if written, False when deduped/skipped.

        on_duplicate="raise" (default) aborts on a duplicate patch_id (bug);
        on_duplicate="skip" drops the duplicate (external-merge dedupe).
        """
        normalized = {field: row.get(field, "") for field in self._fieldnames}
        key = str(normalized.get("patch_id", ""))
        if self._seen_db is not None:
            cursor = self._seen_db.execute("INSERT OR IGNORE INTO seen (k) VALUES (?)", (key,))
            if cursor.rowcount == 0:
                if on_duplicate == "raise":
                    raise ValueError(f"Duplicate patch_id in manifest: {key}")
                return False
        self._writer.writerow(normalized)
        self._count += 1
        return True

    def commit(self) -> int:
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        os.replace(self._tmp, self._final)
        self._close_seen()
        return self._count

    def abort(self) -> None:
        try:
            self._handle.close()
        except OSError:
            pass
        self._tmp.unlink(missing_ok=True)
        self._close_seen()

    def _close_seen(self) -> None:
        if self._seen_db is not None:
            try:
                self._seen_db.close()
            finally:
                self._seen_db = None
                Path(str(self._tmp) + ".seen").unlink(missing_ok=True)

    @property
    def count(self) -> int:
        return self._count


def _iter_existing_manifest_rows(output_file: Path, fieldnames: list[str]) -> Iterator[dict[str, Any]]:
    """# MỚI (P08): stream existing manifest rows (bounded; no all_rows list)."""
    with output_file.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            yield {field: row.get(field, "") for field in fieldnames}


def _merge_manifest(
    output_path: str | Path,
    run_rows: Iterable[dict[str, Any]],
    *,
    append: bool,
    new_rows_win: bool,
    fieldnames: list[str],
    owned_slide: Callable[[str], bool] | None = None,
    on_conflict: Callable[[str], None] | None = None,
) -> int:
    """# MỚI (P08): external streaming merge -- replaces blind writerows.

    Ownership is explicit (Draft_v3, FIX CRITIC round-2): the RUN rows always
    own the current generation -- the ingest generators re-ingest every slide
    with the current layout and emit rows even for reused JPEGs, so run rows
    are always the complete, coherent set for the current generation
    fingerprint. They stream FIRST (on_duplicate="raise" -- a duplicate inside
    the run itself is a bug and aborts) and stale existing duplicates are
    dropped. --append keeps only the existing rows the run no longer emits
    (e.g. rows of slides removed from the input since the last run), streamed
    after the run rows so lineage order stays deterministic.

    SỬA (P08-FX #2): ownership is per SLIDE, not per patch_id. With
    new_rows_win, an existing row is kept on --append only when its slide is
    not owned by the run: owned = every slide the run attempted
    (``owned_slide``, passed by the CLI so slides that now emit zero rows are
    owned too) OR any slide present in the run rows (derived on disk, so the
    GUI merge gets the same guarantee). Removing/renaming sources inside a
    still-present slide therefore can no longer leave old-generation rows
    (row multiplication, mixed generation_fp, duplicate synthetic (x, y)).
    ``owned_slide`` is unused when new_rows_win is False (legacy API).

    SỬA (P08-FX r2 W10): a retained (not owned) slide is kept or dropped
    WHOLE. If any of its patch_ids was already written by the run, the whole
    retained slide is dropped and ``on_conflict(slide_id)`` is called (the
    CLI records a terminal status); a subset of a slide is never published.
    This needs a second streaming pass over the existing manifest (bounded
    RAM: the conflict set lives in the writer's on-disk SQLite).

    Atomic: everything lands in a tmp file that only replaces the final
    manifest after a successful fsync; a failure leaves the previous manifest
    untouched.
    """
    output_file = Path(output_path).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    writer = _IngestManifestWriter(output_file, fieldnames)
    try:
        existing: Iterator[dict[str, Any]] = iter(())
        has_existing = append and output_file.exists()
        if has_existing:
            existing = _iter_existing_manifest_rows(output_file, fieldnames)
        if new_rows_win:
            for row in run_rows:
                writer.write_row(row)
                writer.note_run_slide(str(row.get("slide_id", "")))

            def owned(slide: str) -> bool:
                return writer.is_run_slide(slide) or (owned_slide is not None and owned_slide(slide))

            if has_existing:
                # MỚI (P08-FX r2 W10): pass 1 -- retained slides colliding with run rows.
                for row in _iter_existing_manifest_rows(output_file, fieldnames):
                    slide = str(row.get("slide_id", ""))
                    if not owned(slide) and writer.contains(str(row.get("patch_id", ""))):
                        writer.note_conflict_slide(slide)
            for row in existing:
                slide = str(row.get("slide_id", ""))
                if owned(slide):
                    continue  # SỬA (P08-FX #2): stale row of a slide owned by this run
                if writer.is_conflict_slide(slide):
                    continue  # SỬA (P08-FX r2 W10): retained slide dropped whole
                writer.write_row(row, on_duplicate="skip")
            if on_conflict is not None:
                for slide in writer.iter_conflict_slides():
                    on_conflict(slide)
        else:
            for row in existing:
                writer.write_row(row, on_duplicate="skip")
            for row in run_rows:
                writer.write_row(row, on_duplicate="skip")
        return writer.commit()
    except BaseException:
        writer.abort()
        raise


def write_patch_manifest(output_path: str | Path, rows: Iterable[dict[str, Any]], append: bool) -> None:
    """# SỬA (P08): delegate to the streaming merge writer.

    Legacy signature/behaviour preserved for callers that pass a row list:
    the manifest is atomically replaced (tmp -> fsync -> os.replace) and the
    8 required columns keep their exact legacy DictWriter serialization;
    additive columns are filled from the rows ("" when absent).
    """
    _merge_manifest(
        output_path, rows, append=append, new_rows_win=False,
        fieldnames=INGEST_MANIFEST_FIELDS_V2,
    )


class _IngestStatusWriter:
    """# MỚI (P08): streaming per-file/per-slide status CSV (atomic commit)."""

    def __init__(self, final_path: Path) -> None:
        self._final = Path(final_path)
        self._tmp = self._final.with_name(self._final.name + ".tmp")
        self._tmp.unlink(missing_ok=True)
        self._handle = self._tmp.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._handle, fieldnames=INGEST_STATUS_FIELDS)
        self._writer.writeheader()
        self._count = 0

    def write(self, slide_id: str, source_image: str, status: str, detail: str = "") -> None:
        self._writer.writerow(
            {"slide_id": slide_id, "source_image": source_image, "status": status, "detail": detail}
        )
        self._count += 1

    def commit(self) -> int:
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        os.replace(self._tmp, self._final)
        return self._count

    def abort(self) -> None:
        try:
            self._handle.close()
        except OSError:
            pass
        self._tmp.unlink(missing_ok=True)


def write_ingest_statuses(path: str | Path, statuses: Iterable[tuple[str, str, str, str]]) -> int:
    """# MỚI (P08): atomically publish a status CSV (slide_id, source, status, detail)."""
    writer = _IngestStatusWriter(Path(path).expanduser().resolve())
    try:
        for slide_id, source_image, status, detail in statuses:
            writer.write(slide_id, source_image, status, detail)
        return writer.commit()
    except BaseException:
        writer.abort()
        raise


class _SlideRejected(Exception):
    """# MỚI (P08-FX #4/#5): terminal slide-level rejection raised by the orchestrator."""

    def __init__(self, status: str, detail: str) -> None:
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


class _RunRegistry:
    """# MỚI (P08-FX #2/#4/#5): run-wide on-disk registry (bounded RAM).

    * ``claim(patch_id, slide_id)``: cohort-wide patch_id uniqueness and the
      100-byte feature-handoff limit, checked as each row is produced and
      BEFORE it can reach the manifest; a violation rejects that slide only
      (the cohort continues) instead of a ValueError from the manifest merge
      that published nothing. The ID scheme itself is unchanged.
    * ``release(slide_id)``: drop the claims of a rejected/failed slide so
      later slides are not rejected against IDs that were never published.
    * ``own``/``owns``: slides attempted by this run (--append ownership).
    """

    def __init__(self) -> None:
        self._dir = tempfile.TemporaryDirectory(prefix="03b_run_")
        self._db = sqlite3.connect(str(Path(self._dir.name) / "registry.sqlite"))
        self._db.execute("CREATE TABLE claims (p TEXT PRIMARY KEY, s TEXT NOT NULL) WITHOUT ROWID")
        self._db.execute("CREATE INDEX claims_by_slide ON claims (s)")
        self._db.execute("CREATE TABLE owned (s TEXT PRIMARY KEY) WITHOUT ROWID")

    def claim(self, patch_id: str, slide_id: str) -> str | None:
        """None when accepted, else the rejection reason ("length"/"collision")."""
        try:
            encoded = patch_id.encode("utf-8")
        except UnicodeEncodeError:
            return "encoding"
        if not encoded or len(encoded) > _MAX_PATCH_ID_BYTES:
            return "length"
        cursor = self._db.execute("INSERT OR IGNORE INTO claims (p, s) VALUES (?, ?)", (patch_id, slide_id))
        # A patch_id already claimed (by another slide, or twice by one) is
        # never valid: the manifest/H5 key must be unique cohort-wide.
        return None if cursor.rowcount == 1 else "collision"

    def release(self, slide_id: str) -> None:
        self._db.execute("DELETE FROM claims WHERE s = ?", (slide_id,))

    def own(self, slide_id: str) -> None:
        self._db.execute("INSERT OR IGNORE INTO owned (s) VALUES (?)", (slide_id,))

    def owns(self, slide_id: str) -> bool:
        return self._db.execute("SELECT 1 FROM owned WHERE s = ?", (slide_id,)).fetchone() is not None

    def close(self) -> None:
        try:
            self._db.close()
        finally:
            self._dir.cleanup()


class _RowSpool:
    """# MỚI (P08-FX #4/#10): disk-spilling buffer of ONE slide's manifest rows.

    Rows reach the manifest only after the slide finished, so a slide that is
    rejected/aborted mid-way (patch_id collision, slide-level error) publishes
    no half set. JSON round-trip keeps every value (int/float/str) and thus
    the exact CSV serialization; row order is unchanged. RAM is bounded by
    ``max_size``; beyond it the spool lives in a temp file.
    """

    def __init__(self, max_size: int = 8 << 20) -> None:
        self._file = tempfile.SpooledTemporaryFile(max_size=max_size, mode="w+", encoding="utf-8", newline="\n")
        self.count = 0

    def write(self, row: dict[str, Any]) -> None:
        self._file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
        self._file.write("\n")
        self.count += 1

    def drain(self) -> Iterator[dict[str, Any]]:
        try:
            self._file.seek(0)
            for line in self._file:
                if line.strip():
                    yield json.loads(line)
        finally:
            self.close()

    def close(self) -> None:
        self._file.close()


# MỚI (P15): one common registry selector; legacy defaults remain available.
from src.kernel.job_selector import parse_stage_args, selected_job, selected_manifest_row, SelectorError

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest pre-cut patches (not a WSI) into the pipeline")
    parser.add_argument("--input-dir", required=True, help="Directory with one subfolder per slide (each holding patch images)")
    parser.add_argument("--patch-dir", default="data/patches", help="Directory to save patch images (same layout as 03_extract_patches.py)")
    parser.add_argument("--output", default="data/manifests/patches.csv", help="Path to the patch manifest CSV")
    # SỬA (P08): legacy modes unchanged; auto|mixed = opt-in per-file policy routing.
    parser.add_argument("--mode", required=True, choices=["resize", "grid", "auto", "mixed"],
                         help="resize = every input image is one patch, upsized to --size. "
                              "grid = every input image is diced into a --size grid with tissue filtering. "
                              "auto|mixed = per-file policy routing (policy matrix SMALL/EXACT/LARGE/"
                              "MIXED_DIMS + WSI skip); requires --small-policy and --mixed-dims-policy.")
    parser.add_argument("--size", type=int, default=256, help="Target patch size in pixels")
    parser.add_argument("--tissue-ratio-threshold", type=float, default=0.25,
                         help="--mode grid only: minimum tissue coverage to keep a patch (matches 03_extract_patches.py's default)")
    parser.add_argument("--append", action="store_true", help="Append to an existing patches.csv instead of overwriting it")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing patch image files if present")
    # MỚI (P08): explicit small/boundary policies -- no silent upscale/pad.
    parser.add_argument("--small-policy", choices=["resize", "pad", "native", "reject"], default=None,
                         help="--mode auto|mixed only: policy for SMALL sources (both dims <= size)")
    parser.add_argument("--mixed-dims-policy", choices=["reject", "resize", "pad"], default=None,
                         help="--mode auto|mixed only: policy for MIXED_DIMS sources (one dim < size, one > size)")
    parser.add_argument("--resize-kernel", choices=["nearest", "bilinear", "bicubic", "lanczos"], default="bilinear",
                         help="--mode auto|mixed only: kernel for policy resize (default bilinear, legacy)")
    parser.add_argument("--resize-aspect", choices=["distort", "preserve"], default="distort",
                         help="--mode auto|mixed only: distort = stretch; preserve = fit + pad")
    parser.add_argument("--pad-color", default="white",
                         help="--mode auto|mixed only: pad color white|black|R,G,B (default white)")
    # SỬA (P09 run_002 F-03): one flag for every --mode (was auto|mixed only; grid/resize ignored it).
    parser.add_argument("--tiff-page-policy", choices=_TIFF_PAGE_POLICY_CHOICES, default="first",
                         help="plain multi-page TIFF (several full-resolution pages, no declared channel/Z/T axes): "
                              "first (default) = read page 0 on every route; reject = refuse the source as "
                              "rejected:multi_page. Applies to --mode grid|resize|auto|mixed; recorded in the "
                              "generation fingerprint when not the default")
    # MỚI (P09-FX OME): explicit, approved channel policy for OME channel stacks.
    parser.add_argument("--channel-policy", choices=_CHANNEL_POLICY_CHOICES, default="reject",
                         help="--mode grid only: OME channel stacks (one plane per channel) -- reject (default) "
                              "or ome_pseudocolor_subtractive (P05 policy v1, approved; recorded in the sidecar)")
    # MỚI (P09 F-09): tissue-mask pass engine -- execution only, every engine is byte-identical.
    parser.add_argument("--engine", choices=["auto", "python", "cpp"], default="auto",
                         help="tissue-mask pass engine: auto (default) = the native mask_resample module when "
                              "--mask-native-config approves it, else the numpy block engine; python = numpy only; "
                              "cpp = native only (fails before any output when not approved/loadable)")
    parser.add_argument("--mask-native-config",
                         help="YAML with a reviewed mask_resample.native capability (lib_dir, sha256, evidence); "
                              "absent = closed native gate")
    # MỚI (QC-01): source-QC gate -- metadata check before any decode + read-only mask-count check.
    parser.add_argument("--source-qc", choices=_SOURCE_QC_CHOICES, default="warn",
                         help="--mode grid only: warn (default) = record qc_warning:* statuses for low-resolution "
                              "or uncalibrated 10x CytAssist-format slide-overview sources and for tissue masks "
                              "that keep no cell or mostly the image border; rows, JPEGs and fingerprints are "
                              "unchanged. reject = also refuse low-resolution / CytAssist-format sources as "
                              "rejected:qc_* before any decode (recorded in the generation fingerprint). "
                              "off = no check (legacy). Every --mode (warn|reject): one advisory status per "
                              "slide folder that holds no supported image, or image-like files that are not "
                              "ingested (e.g. .svs, .bmp)")
    parser.add_argument("--qc-max-um-per-px", type=float, default=_SOURCE_QC_DEFAULT_MAX_UM_PER_PX,
                         help="--mode grid only: coarsest calibrated pixel size (um/px) that --source-qc still "
                              "accepts as a microscope image (default 1.0)")
    # MỚI (PB-011): per-slide OS-process budgets of the script entry (same names/defaults as 02/03/04).
    parser.add_argument("--ram-budget-gb", type=float, default=8.0,
                        help="Per-slide process-tree RSS/commit budget in GB (default: %(default)s)")
    parser.add_argument("--job-timeout-seconds", type=float, default=3600.0,
                        help="Per-slide wall-clock limit in seconds (default: %(default)s)")
    parser.add_argument("--child-slide-sha256", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--child-report", default=None, help=argparse.SUPPRESS)
    args = parse_stage_args(parser, '03b')
    if args.mode in ("auto", "mixed") and (args.small_policy is None or args.mixed_dims_policy is None):
        parser.error(f"--mode {args.mode} là opt-in: phải khai --small-policy và --mixed-dims-policy tường minh")
    # MỚI (P08-FX #14): explicit values are validated before any job/IO, so a
    # typo is one parser error instead of a per-file error_render storm.
    # SỬA (P08-FX r2 W7): only where the value is consumed -- legacy
    # resize/grid invocations keep their accepted CLI surface (--pad-color is
    # unused there; legacy grid keeps its own threshold semantics).
    auto = args.mode in ("auto", "mixed")
    pad_color_used = auto and (
        "pad" in (args.small_policy, args.mixed_dims_policy)
        or (args.resize_aspect == "preserve" and "resize" in (args.small_policy, args.mixed_dims_policy))
    )
    if pad_color_used:
        try:
            _parse_pad_color(args.pad_color)
        except ValueError as exc:
            parser.error(str(exc))
    if args.size < 1:
        parser.error(f"--size phải >= 1, nhận {args.size}")
    threshold = args.tissue_ratio_threshold
    if auto and (not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0):
        parser.error(f"--tissue-ratio-threshold phải là số hữu hạn trong [0, 1], nhận {threshold!r}")
    if args.mode == "grid" and not math.isfinite(threshold):
        # MỚI (QA/SEC 2026-11-29, U-08): grid consumes the threshold (ratios < threshold). NaN let every cell
        # pass (background included), inf none; both crashed later on the provenance JSON after the slide process
        # had written JPEGs. Finite values keep the legacy grid acceptance (W7, e.g. -0.1).
        parser.error(f"--tissue-ratio-threshold phải là số hữu hạn với --mode grid, nhận {threshold!r}")
    if args.channel_policy != "reject" and args.mode != "grid":
        # MỚI (P09-FX OME): no silent no-op / no PIL frame-0 decode of a channel stack elsewhere.
        parser.error("--channel-policy chỉ áp dụng cho --mode grid")
    if args.source_qc == "reject" and args.mode != "grid":
        # MỚI (QC-01): a strict gate is never a silent no-op.
        parser.error("--source-qc reject chỉ áp dụng cho --mode grid")
    if args.mode == "grid" and (not math.isfinite(args.qc_max_um_per_px) or args.qc_max_um_per_px <= 0):
        parser.error(f"--qc-max-um-per-px phải là số hữu hạn > 0, nhận {args.qc_max_um_per_px!r}")  # MỚI (QC-01)
    return args


def _utf8_encodable(text: str) -> bool:
    """# MỚI (P08-FX r2 W11): True when ``text`` can be written as strict UTF-8."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _is_failed_status(status: str) -> bool:
    """# MỚI (P08): terminal rejections/errors vs user-chosen skips."""
    return status in _FAILED_STATUSES or status.startswith(_FAILED_STATUS_PREFIXES)


def _slide_generator(args: argparse.Namespace, slide_dir: Path, patch_dir: Path,
                     slide_id: str) -> Iterator[_Row | _Status | _SlideMeta]:
    """MỚI (PB-011): the per-slide record generator of ``_orchestrate_slides`` (moved verbatim).

    Shared by the in-process orchestration and the isolated slide process, so both build it
    with exactly the same arguments.
    """
    if args.mode in ("resize", "grid"):
        return _ingest_legacy_slide(
            slide_dir, patch_dir, slide_id, mode=args.mode, size=args.size,
            tissue_ratio_threshold=args.tissue_ratio_threshold, overwrite=args.overwrite,
            channel_policy=getattr(args, "channel_policy", "reject"),  # MỚI (P09-FX OME)
            tiff_page_policy=getattr(args, "tiff_page_policy", "first"),  # MỚI (P09 run_002 F-03)
            # MỚI (QC-01): a Namespace without the flag (programmatic caller) keeps the legacy stream.
            source_qc=getattr(args, "source_qc", "off"),
            qc_max_um_per_px=getattr(args, "qc_max_um_per_px", _SOURCE_QC_DEFAULT_MAX_UM_PER_PX),
        )
    return ingest_auto_mode(
        slide_dir, patch_dir, slide_id, size=args.size,
        small_policy=args.small_policy or "reject",
        mixed_dims_policy=args.mixed_dims_policy or "reject",
        resize_kernel=args.resize_kernel, resize_aspect=args.resize_aspect,
        pad_color=args.pad_color, tiff_page_policy=args.tiff_page_policy,
        tissue_ratio_threshold=args.tissue_ratio_threshold, overwrite=args.overwrite,
    )


def _orchestrate(
    args: argparse.Namespace,
    slide_dirs: Iterable[Path],
    status_writer: "_IngestStatusWriter",
    summary: dict[str, int],
    registry: "_RunRegistry | None" = None,
    *,
    slide_records: "Callable[[Path, Path, str], Iterator[Any]] | None" = None,  # MỚI (PB-011)
) -> Iterator[dict[str, Any]]:
    """# MỚI (P08): per-slide independent orchestration (FIX P08-3).

    One bad slide/file gets a terminal status; independent inputs keep
    processing. Rows stream straight through to the manifest merge; statuses
    stream to the status writer; per-slide sidecars are written after the
    slide's rows have drained (crash-safe ownership/lineage).

    SỬA (P08-FX #2/#4/#5/#6/#10):
      * every attempted slide is registered as owned (--append ownership);
      * each row's patch_id is claimed cohort-wide (unique, <= 100 bytes)
        before it can reach the manifest; a violation rejects only that
        slide (``rejected:patch_id_collision|length``), the cohort goes on;
      * a slide's rows are spooled and released only when the slide ends
        without a slide-level abort -- an aborted slide publishes nothing;
      * the generation sidecar (ownership claim reused by the next run) is
        committed only when the slide finished with NO failed status: a
        failed render/write leaves no claim that could make a later run
        reuse a stale or partial JPEG.
    """
    own_registry = registry is None
    if registry is None:
        registry = _RunRegistry()
    try:
        yield from _orchestrate_slides(args, slide_dirs, status_writer, summary, registry,
                                       slide_records=slide_records)  # SỬA (PB-011)
    finally:
        if own_registry:
            registry.close()


def _orchestrate_slides(
    args: argparse.Namespace,
    slide_dirs: Iterable[Path],
    status_writer: "_IngestStatusWriter",
    summary: dict[str, int],
    registry: "_RunRegistry",
    *,
    slide_records: "Callable[[Path, Path, str], Iterator[Any]] | None" = None,  # MỚI (PB-011)
) -> Iterator[dict[str, Any]]:
    """# MỚI (P08-FX): body of _orchestrate (see its docstring)."""

    def record_status(slide_id: str, source_image: str, status: str, detail: str = "") -> bool:
        status_writer.write(slide_id, source_image, status, detail)
        summary[status] = summary.get(status, 0) + 1
        return _is_failed_status(status)

    seen_casefold: set[str] = set()
    for slide_dir in slide_dirs:
        slide_id = slide_dir.name
        id_error = _check_slide_id(slide_id, seen_casefold)
        if not _utf8_encodable(slide_id):
            # MỚI (P08-FX r2 W11): a folder name with a lone surrogate cannot be
            # written to any UTF-8 artifact; record an encodable form of it and
            # keep the cohort going (it used to abort the whole run).
            record_status(slide_id.encode("utf-8", "backslashreplace").decode("utf-8"), "",
                          f"rejected:id_{id_error or 'charset'}")
            continue
        registry.own(slide_id)  # MỚI (P08-FX #2): attempted == owned by this run
        if id_error is not None:
            record_status(slide_id, "", f"rejected:id_{id_error}")
            continue

        try:
            patch_dir = ensure_patch_dir(args.patch_dir, slide_id)
        except OSError as exc:
            # SỬA (P08-FX #10): an unwritable patch dir is this slide's failure only.
            record_status(slide_id, "", "error:slide", _short_reason(exc))
            continue
        # MỚI (P09 JPEG-temp sweep): drop the JPEG temp files a hard-killed earlier run left in THIS slide's
        # patch dir, before the slide's first JPEG write (exact 03b temp names only; never raises).
        _sweep_stale_jpeg_temps(patch_dir, slide_id)
        if getattr(args, "source_qc", "off") != "off":
            # MỚI (QC-02): slide-folder advisory (inputs the ingest never reads); any --mode, never a
            # failed status, no row changes. A Namespace without the flag keeps the legacy stream.
            for qc_status in _slide_dir_qc(slide_dir):
                LOGGER.warning(
                    "Slide %s: source QC %s -- details in the ingest status CSV",
                    _log_alias(slide_id), qc_status.status,
                )
                record_status(slide_id, qc_status.source_image, qc_status.status, qc_status.detail)
        # SỬA (PB-011): the same generator, built by _slide_generator (moved verbatim); the isolated
        # CLI runs it in the slide's own OS process and replays its records here (slide_records).
        generator: Iterator[_Row | _Status | _SlideMeta] = (
            slide_records(slide_dir, patch_dir, slide_id) if slide_records is not None
            else _slide_generator(args, slide_dir, patch_dir, slide_id))

        spool = _RowSpool()
        meta_payload: dict[str, Any] | None = None
        slide_failed = False
        try:
            try:
                for record in generator:
                    if isinstance(record, _Row):
                        patch_id = str(record.data.get("patch_id", ""))
                        reason = registry.claim(patch_id, slide_id)
                        if reason is not None:
                            raise _SlideRejected(f"rejected:patch_id_{reason}", patch_id)
                        spool.write(record.data)
                    elif isinstance(record, _Status):
                        slide_failed |= record_status(slide_id, record.source_image, record.status, record.detail)
                    elif isinstance(record, _SlideMeta):
                        meta_payload = record.payload
            finally:
                generator.close()  # stop further JPEG writes of an aborted slide
        except _SlideRejected as exc:
            # MỚI (P08-FX #4/#5): this slide only; nothing of it is published.
            registry.release(slide_id)
            spool.close()
            record_status(slide_id, "", exc.status, exc.detail)
            continue
        except (OSError, ReaderError, ValueError, ArtifactConflict, Image.DecompressionBombError) as exc:
            # Slide-level fatal (e.g. patch dir not writable): terminal status,
            # the remaining slides continue. SỬA (P08-FX #10): the slide's
            # already-produced rows are dropped (no half-published slide).
            registry.release(slide_id)
            spool.close()
            record_status(slide_id, "", "error:slide", _short_reason(exc))
            continue
        slide_rows = spool.count
        yield from spool.drain()
        if meta_payload is not None and not slide_failed:
            try:
                _write_ingest_generation(patch_dir, slide_id, {**meta_payload, "row_count": slide_rows})
            except (OSError, ArtifactConflict) as exc:
                # MỚI (P08-FX #6): rows/JPEGs are complete; without a committed
                # claim the next run simply re-extracts. Surface it, keep going.
                record_status(slide_id, "", "error:sidecar", _short_reason(exc))


def _record_append_conflict(status_writer: "_IngestStatusWriter", summary: dict[str, int], slide_id: str) -> None:
    """# MỚI (P08-FX r2 W10): terminal status for a retained slide dropped by --append."""
    status = "rejected:append_patch_id_collision"
    status_writer.write(slide_id, "", status, "retained slide dropped whole: a patch_id collides with this run")
    summary[status] = summary.get(status, 0) + 1


def _configure_mask_engine_from_args(args: argparse.Namespace) -> None:
    """MỚI (P09 F-09): resolve --engine / --mask-native-config once, fail fast for ``cpp``.

    The probe builds a 4x4 engine: with ``cpp`` an unapproved/unloadable native module raises
    BackendUnavailable here, before any slide is read or any artifact is written.  The route
    is logged without identifiers (no paths beyond the reviewed binary generation digest).
    """
    engine = getattr(args, "engine", "auto") or "auto"
    backend = mask_backend_from_config(getattr(args, "mask_native_config", None))
    configure_mask_engine(engine, backend)
    route: dict[str, Any] = {}
    try:
        with GridTissueMaskStream(4, 4, engine=engine, backend=backend, report=route):
            pass
    except RuntimeError as exc:
        from src.utils.cpp_backend import BackendUnavailable

        if not isinstance(exc, BackendUnavailable):
            raise
        raise SystemExit(f"--engine {engine}: {exc} (use --engine auto|python, or a reviewed --mask-native-config)") from None
    LOGGER.info(
        "mask engine: requested=%s backend=%s kernel=%s reason=%s",
        engine, route.get("backend"), route.get("kernel"), route.get("reason", ""),
    )


def _main(args: argparse.Namespace, *,
          slide_records: "Callable[[Path, Path, str], Iterator[Any]] | None" = None) -> None:
    # MỚI (PB-011): ``slide_records`` = per-slide record source of the isolated CLI (None: in-process).
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    # MỚI (P08-FX r2 W13, PB-015): third-party TIFF parser messages embed the
    # source file name (which may carry an identifier); failures already reach
    # the status CSV, so keep tifffile below the console.
    logging.getLogger("tifffile").setLevel(logging.CRITICAL)
    _configure_mask_engine_from_args(args)  # MỚI (P09 F-09): before any input is touched

    selected = getattr(args, "job_record", None)
    if selected:
        source = Path(selected["source"]).resolve()
        expected = Path(args.input_dir).resolve() / selected["slide_id"]
        if source != expected or not source.is_dir() or source.is_symlink():
            raise SelectorError("Selector must match exactly one grouped prepped slide")
        slide_dirs = [source]
        if _count_images(source) == 0:
            raise SelectorError('NO_SUPPORTED_IMAGES')
    else:
        slide_dirs = find_slide_dirs(args.input_dir)
    if not slide_dirs:
        raise NoSlideFolders(f"No slide subfolders found under {args.input_dir}")  # SỬA (U-09): FileNotFoundError subclass

    output_file = Path(args.output).expanduser().resolve()
    status_path = output_file.with_name(output_file.stem + "_ingest_statuses.csv")
    # SỬA (P08-FX #13): legacy behaviour -- the manifest's parent directory is
    # created (the status writer opens its tmp there before the merge would).
    output_file.parent.mkdir(parents=True, exist_ok=True)
    # MỚI (P15 review F3 / P24 review F5): a selected job merges into a private candidate and
    # publishes the manifest only when the job succeeds; a rejected/empty job keeps its
    # status CSV as the diagnosis and leaves no (header-only) final manifest behind.
    manifest_target = output_file.with_name(f".{output_file.name}.p15-candidate") if selected else output_file
    summary: dict[str, int] = {}
    status_writer = _IngestStatusWriter(status_path)
    registry = _RunRegistry()  # MỚI (P08-FX #2/#4/#5): run-wide claims + slide ownership
    total_rows = 0
    try:
        # SỬA (P08, Draft_v3, FIX CRITIC round-2): run rows win in EVERY mode
        # -- the generators re-ingest every slide with the current layout and
        # emit rows even for reused JPEGs, so run rows are always the complete
        # coherent set for the current generation fingerprint. With --append
        # the existing rows the run no longer emits (slides removed from the
        # input) are still kept, streamed after the run rows. Previously
        # existing rows streamed FIRST on --append, which let a stale
        # old-generation row survive while its JPEG had been re-extracted for
        # the new layout (row/JPEG pairing broken, mixed fp in the manifest).
        total_rows = _merge_manifest(
            manifest_target, _orchestrate(args, slide_dirs, status_writer, summary, registry,
                                          slide_records=slide_records),  # SỬA (PB-011)
            append=args.append, new_rows_win=True,
            fieldnames=INGEST_MANIFEST_FIELDS_V2,
            owned_slide=registry.owns,  # SỬA (P08-FX #2): slide-level ownership
            on_conflict=lambda slide: _record_append_conflict(status_writer, summary, slide),  # MỚI (r2 W10)
        )
        status_writer.commit()
    except BaseException:
        status_writer.abort()
        if selected:
            manifest_target.unlink(missing_ok=True)  # MỚI (P15 review F3): never published
        raise
    finally:
        registry.close()

    print(f"Patches ingested: {total_rows} across {len(slide_dirs)} slide(s) (mode={args.mode})")
    for status, count in sorted(summary.items()):
        print(f"  {status}: {count}")
    if args.mode == "resize":
        print(
            "Lưu ý: toạ độ x/y là lưới giả (không phải vị trí thật trên slide gốc) -- "
            "heatmap không gian (07b/07d) sẽ không có ý nghĩa không gian thật cho các slide này."
        )
    elif args.mode in ("auto", "mixed"):
        print(
            "Lưu ý (P08): coords tổng hợp chỉ mang provenance synthetic/padded, không phải "
            "tọa độ WSI thật; transform PIL ở gate này là stub -- real-model acceptance ở P25."
        )
    qc_warnings = sum(count for status, count in summary.items() if status.startswith("qc_warning:"))
    if qc_warnings:
        # MỚI (QC-01; SỬA QC-02: + ignored inputs): advisory only (exit code unchanged).
        print(f"Cảnh báo QC nguồn: {qc_warnings} -- ảnh đầu vào có thể không phải ảnh hiển vi toàn lam, "
              f"tissue mask chọn sai vùng, hoặc có file đầu vào bị bỏ qua; xem {status_path}")
    failed = sum(count for status, count in summary.items() if _is_failed_status(status))
    if selected:
        # MỚI (P15 review F3): same outcomes/reasons as before; only a successful job
        # replaces the final manifest (atomic rename of the fsynced candidate).
        if failed or total_rows == 0:
            manifest_target.unlink(missing_ok=True)
            raise SelectorError('INPUT_REJECTED' if failed else 'NO_PATCHES')
        os.replace(manifest_target, output_file)
        return
    if failed:
        raise SystemExit(f"{failed} nguồn bị từ chối/lỗi -- xem {status_path}")



class _IsolatedSlideError(ValueError):
    """MỚI (PB-011): a slide whose own OS process failed or reported a slide-level error.

    A ValueError, so ``_orchestrate_slides`` handles it exactly like an in-process
    slide-level error (``error:slide``, the slide's rows dropped, the cohort continues);
    ``detail`` is the status detail (the child's ``_short_reason`` text, or the failure).
    """

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


def _slide_digest(slide_id: str) -> str:
    """MỚI (PB-011): command-line handle of one slide folder (never its raw name)."""
    return hashlib.sha256(slide_id.encode("utf-8", "surrogatepass")).hexdigest()


def _child_log(report: Path) -> Path:
    """MỚI (PB-011): private stderr file of one slide process, next to its report."""
    return report.with_suffix(".log")


def _child_records(report: Path) -> Path:
    """MỚI (PB-011): the slide process's record stream (JSON lines), next to its report."""
    return report.with_suffix(".records.jsonl")


def _redirect_child_stderr(report: Path) -> None:
    """MỚI (PB-011): this slide process's whole stderr goes to its run file (UTF-8, binary fd).

    The parent forwards the file after the process tree has ended, so the console shows the
    text the in-process run printed for that slide (03b logs use aliases, P08-FX #16).
    """
    sys.stderr.flush()
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    handle = os.open(_child_log(report), flags, 0o600)
    try:
        os.dup2(handle, 2)
    finally:
        os.close(handle)
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")


def _forward_child_stderr(report: Path) -> None:
    """MỚI (PB-011): bounded streaming copy of a finished slide process's stderr file.

    Removed once forwarded; kept in the run directory if forwarding fails.
    """
    import shutil
    path = _child_log(report)
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            if sys.stderr is not None:
                shutil.copyfileobj(handle, sys.stderr, 1 << 16)
                sys.stderr.flush()
    except FileNotFoundError:
        return  # the process never reached its redirection
    except (OSError, ValueError):
        return  # diagnostic only
    path.unlink(missing_ok=True)


def _write_child_report(path: Path, report: dict[str, Any]) -> None:
    """MỚI (PB-011): small typed report for the parent; never exception message text."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(dict(report, version=1)), encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        temporary.unlink(missing_ok=True)  # diagnostic only; the exit code still decides


def _read_child_report(path: Path) -> dict[str, Any]:
    """MỚI (PB-011): the parent accepts only a bounded, well-typed report of its own child."""
    try:
        if not path.is_file() or path.stat().st_size > 4096:
            return {}
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(report, dict) or report.get("version") != 1 or report.get("status") not in ("DONE", "FAILED"):
        return {}
    failure = report.get("failure_class")
    if failure is not None and not (isinstance(failure, str) and failure.isidentifier() and len(failure) <= 64):
        return {}
    return {"status": report["status"], "failure_class": failure}


def _stream_slide_records(args: argparse.Namespace, slide_dir: Path, patch_dir: Path, slide_id: str,
                          target: Path) -> int:
    """MỚI (PB-011): run one slide's unchanged generator and write its records in order.

    Rows/statuses/the sidecar payload go out as JSON lines (the round-trip ``_RowSpool``
    already applies to every row). Within-slide patch_id claims stop the generator at the
    row where the in-process orchestrator would reject the slide; a slide-level error of the
    kinds ``_orchestrate_slides`` handles is sent as its ``_short_reason`` detail.
    """
    registry = _RunRegistry()  # this slide only; the parent holds the cohort-wide claims
    rows = 0
    try:
        with target.open("x", encoding="utf-8", newline="\n") as handle:
            def put(record: dict[str, Any]) -> None:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")

            try:
                generator = _slide_generator(args, slide_dir, patch_dir, slide_id)
                try:
                    for record in generator:
                        if isinstance(record, _Row):
                            put({"row": record.data})
                            rows += 1
                            if registry.claim(str(record.data.get("patch_id", "")), slide_id) is not None:
                                break  # the orchestrator rejects the slide at this very row
                        elif isinstance(record, _Status):
                            put({"status": [record.source_image, record.status, record.detail]})
                        elif isinstance(record, _SlideMeta):
                            put({"meta": record.payload})
                finally:
                    generator.close()  # stop further JPEG writes, as in-process
            except (OSError, ReaderError, ValueError, ArtifactConflict, Image.DecompressionBombError) as exc:
                put({"error": _short_reason(exc)})
            put({"end": True})
    finally:
        registry.close()
    return rows


def _replay_slide_records(target: Path, failure: str | None) -> Iterator[_Row | _Status | _SlideMeta]:
    """MỚI (PB-011): the records of one finished slide process, in its generator order."""
    complete = False
    if target.is_file():
        with target.open("r", encoding="utf-8", newline="\n") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except ValueError:
                    break  # the process ended inside this line
                if "row" in record:
                    yield _Row(record["row"])
                elif "status" in record:
                    yield _Status(*record["status"])
                elif "meta" in record:
                    yield _SlideMeta(record["meta"])
                elif "error" in record:
                    raise _IsolatedSlideError(str(record["error"]))
                elif "end" in record:
                    complete = True
                    break
    if failure is not None or not complete:
        raise _IsolatedSlideError(f"Isolated process failed: {failure or 'CHILD_RESULT_MISSING'}")


def _run_slide_child(args: argparse.Namespace) -> None:
    """MỚI (PB-011): one slide group of the isolated cohort run, in its own OS process."""
    report = Path(args.child_report)
    try:
        _redirect_child_stderr(report)
        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
        logging.getLogger("tifffile").setLevel(logging.CRITICAL)  # as _main (P08-FX r2 W13)
        # The parent already validated --engine (fail-fast probe); configure it silently here.
        configure_mask_engine(getattr(args, "engine", "auto") or "auto",
                              mask_backend_from_config(getattr(args, "mask_native_config", None)))
        matches = [path for path in find_slide_dirs(args.input_dir)
                   if _slide_digest(path.name) == args.child_slide_sha256]
        if len(matches) != 1:
            raise ValueError("Slide folder changed during the isolated cohort run")
        slide_dir = matches[0]
        patch_dir = Path(args.patch_dir).expanduser().resolve() / slide_dir.name
        count = _stream_slide_records(args, slide_dir, patch_dir, slide_dir.name, _child_records(report))
    except BaseException as exc:
        _write_child_report(report, {"status": "FAILED", "failure_class": type(exc).__name__[:64]})
        raise
    _write_child_report(report, {"status": "DONE", "count": count})


def _run_isolated_cohort(args: argparse.Namespace, argv: list[str]) -> None:
    """MỚI (PB-011): the public 03b script runs each slide group's generator in its own OS process.

    ``_main`` and ``_orchestrate_slides`` stay in this parent unchanged: slide discovery, the
    NFC-casefold ID check, cohort-wide patch_id claims, --append ownership/conflicts, the
    status CSV, the manifest merge (accepted rows are published even when a slide failed, as
    before), the printed summary and the exit status. Only the per-slide generator (decode,
    tissue mask, JPEG writes) runs in a supervised child (Job Object, RSS/commit budget,
    timeout) whose records are replayed here. A crash, timeout or budget kill of that child
    becomes ``error:slide`` for that slide only. States go to this run's TaskLedger under
    ``<output parent>/.stage03b_runs``.
    """
    from src.kernel import task_ledger
    from src.kernel.process_supervisor import supervise
    if (not math.isfinite(args.ram_budget_gb) or args.ram_budget_gb <= 0
            or not math.isfinite(args.job_timeout_seconds) or args.job_timeout_seconds <= 0):
        raise ValueError("Invalid per-slide resource limits")
    if args.child_slide_sha256 is not None:
        raise ValueError("Internal isolated-child options require --child-report")
    rss_limit = int(args.ram_budget_gb * 1024**3)
    base = [sys.executable, "-B", str(Path(__file__).resolve()), *argv]
    state: dict[str, Any] = {"run": None, "started": 0, "succeeded": 0, "failed": 0}

    def run_dir() -> Path:
        if state["run"] is None:  # created at the first slide: cohort-level errors leave nothing
            runs = Path(args.output).expanduser().resolve().parent / ".stage03b_runs"
            runs.mkdir(parents=True, exist_ok=True)
            state["run"] = Path(tempfile.mkdtemp(prefix="run-", dir=runs))
        return state["run"]

    def slide_records(slide_dir: Path, patch_dir: Path, slide_id: str) -> Iterator[_Row | _Status | _SlideMeta]:
        number, run = state["started"], run_dir()
        state["started"] += 1
        report, ledger = run / f"slide-{number:09d}.json", run / "task_ledger.jsonl"
        key = task_ledger.make_task_key(str(slide_dir), "03b", {"slide": number, "run": run.name})
        failure: str | None = None
        try:
            task_ledger.record(key, "PENDING", ledger, stage="03b")
            task_ledger.record(key, "RUNNING", ledger, stage="03b")
            try:
                result = supervise([*base, "--child-slide-sha256", _slide_digest(slide_id), "--child-report",
                                    str(report)], rss_limit=rss_limit, timeout=args.job_timeout_seconds, cwd=Path.cwd())
            finally:
                _forward_child_stderr(report)
            result.pop("stdout_tail", None)
            result.pop("stderr_tail", None)
            child = _read_child_report(report)
            if result["error"] is None and child.get("status") == "DONE":
                task_ledger.record(key, "DONE", ledger, stage="03b", **result)
            else:
                failure = child.get("failure_class") or result["error"] or "CHILD_RESULT_MISSING"
                task_ledger.record(key, "FAILED", ledger, stage="03b", **dict(result, error=failure))
        except Exception as exc:  # supervisor/ledger infrastructure: this slide only
            failure = type(exc).__name__
            task_ledger.record(key, "FAILED", ledger, stage="03b", error=failure)
        state["failed" if failure else "succeeded"] += 1
        records = _child_records(report)
        try:
            yield from _replay_slide_records(records, failure)
        finally:
            records.unlink(missing_ok=True)  # the rows now live only in the run's spool/manifest

    try:
        _main(args, slide_records=slide_records)
    finally:
        if state["run"] is not None:
            summary = dict(version=1, slides_started=state["started"], succeeded=state["succeeded"],
                           failed=state["failed"], rss_limit_bytes=rss_limit,
                           timeout_s=float(args.job_timeout_seconds))
            temporary = state["run"] / "run_summary.json.tmp"
            temporary.write_text(json.dumps(summary, sort_keys=True), encoding="utf-8")
            os.replace(temporary, state["run"] / "run_summary.json")


def main() -> None:
    """# MỚI: selected child owns exactly one job, including loader lifetime.

    SỬA (PB-011): in-process orchestration (every slide in this process) -- kept for
    programmatic callers and the P08/P09 contract tests that patch module internals. The
    public script entry is ``_cli``, which isolates each slide group.
    """
    args = parse_args()
    with selected_job(args):
        _main(args)


def _cli() -> None:
    """MỚI (PB-011): public script entry; without a selector each slide runs in its own OS process."""
    args = parse_args()
    if getattr(args, "job_record", None) is None:
        if args.child_report is None:
            try:
                _run_isolated_cohort(args, sys.argv[1:])
            except InputLayoutError as exc:  # MỚI (QA/SEC 2026-11-29, U-09): an input error, not a crash
                print(f"{Path(sys.argv[0]).name}: error: {exc.cli_message}", file=sys.stderr)
                raise SystemExit(2) from None
        else:
            _run_slide_child(args)
        return
    with selected_job(args):
        _main(args)

if __name__ == "__main__":
    _cli()  # SỬA (PB-011): was main(); see _cli / main
