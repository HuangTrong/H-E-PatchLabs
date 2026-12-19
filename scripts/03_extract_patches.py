"""Extract tissue-containing patches from slide images using their masks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import logging
import math
import os
import sqlite3
import sys
import time  # MỚI P07 Draft_v3 (re-review RC-02): unique tombstone names
import unicodedata  # MỚI P07 Draft_v3 (review I6): case/Unicode-insensitive collision keys
from collections import deque
from collections.abc import Sequence  # MỚI P20
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.slide_reader import SlideReader
from src.utils.artifact_transactions import (
    ArtifactConflict,
    _retry_sharing,  # MỚI P07 Draft_v3 (review I7): P03 bounded Windows sharing retry
    atomic_write_csv,
    atomic_write_json,
    file_sha256,
)
# MỚI (P06 R2): shared mask-bundle contract (fingerprint/IHDR/RGB-policy/alias).
from src.utils.mask_contract import (
    compute_source_fingerprint,
    has_conversion_policy,
    mask_alias,
    probe_png_ihdr,
    probe_png_storage_bytes_per_pixel,
    redacted_errors,
    rgb_policy_identity,
)
from src.utils.io import iter_read_csv
from src.utils.cpp_backend import BackendRouter  # MỚI P20
from src.utils.spatial_pruning import backend_from_config, iter_grid_candidates, iter_python_candidates

LOGGER = logging.getLogger("extract_patches")

PATCH_MANIFEST_FIELDS = ["patch_id", "slide_id", "x", "y", "level", "size", "tissue_ratio", "path"]

# MỚI: additive sidecar attrs so 04b doesn't guess crop size from stride.
# Legacy readers that only know the original 8 columns are unaffected.
PATCH_MANIFEST_FIELDS_V2 = PATCH_MANIFEST_FIELDS + [
    "page", "source_role", "generation_fp",
]


# MỚI (P06): geometry contract giữa 02 và 03.
#
# Bug đã xác định: pre-fix 02 ghi mask PNG NEAREST-upsampled FULL-resolution
# nhưng sidecar vẫn khai mask_shape = thumbnail dims -> thumbnail path của 03
# index mảng full-res bằng toạ độ thumbnail (mapping sai ngầm: mọi query rơi
# vào góc trên-trái thumb_w x thumb_h của mask full-res; slide có mô nửa phải
# trả về 0 patch và tissue_ratio sai).
#
# FIX: 02 (mask_space v2) giờ ghi mask PNG đúng mask_shape sidecar. 03 kiểm
# tra PNG header VÀ sidecar TRƯỚC mọi decode/np.array/SAT:
#   * header-only probe (PIL lazy `.size`, không decode pixel) -- KHÔNG
#     allocate full mask để nhận diện legacy.
#   * sidecar thiếu mask_shape/mask_downsample hoặc zero/NaN/âm -> fail rõ.
#   * PNG shape == mask_shape -> thumbnail space (mask_space v2 hoặc v1
#     nhất quán hình học) -> bool thumbnail + SAT int đúng bounds.
#   * PNG shape == slide dims trong khi mask_shape khác -> legacy full-res
#     PNG + thumbnail sidecar (output lỗi đã biết của pre-fix 02):
#       - default (`error`): fail rõ, KHÔNG quay lại silent wrong mapping;
#       - `convert`: bounded conversion có chứng minh -- chỉ khi ds nguyên
#         chính xác cả 2 trục và slide chia hết cho mask dims; block-ANY
#         reduction (NEAREST block hằng số -> recovered == thumbnail gốc),
#         budget-guarded trước decode;
#       - `regenerate`: gọi lại 02 create_tissue_mask (mask_space v2).
#   * PNG shape khớp cả hai cái trên -> fail rõ (geometry lạ).
class MaskGeometryError(RuntimeError):
    """Mask PNG header / sidecar geometry are inconsistent, malformed or unusable."""


# Budget decode mask (SỬA R2, F12): peak thật = L-decode (1 byte/px) + int64
# mask (8 byte/px) + int64 SAT (8 byte/px) ≈ 17 byte/px (đo tracemalloc ~16
# byte/px trên mask 3000²; bool tạm thời chỉ sống trước khi SAT được cấp phát).
# 512 MiB default -> mask ≤ ~31.6M px (thumbnail 2048² = 4.2M px dư dả).
_MASK_DECODE_BUDGET_BYTES = 512 * 1024 * 1024
_THUMBNAIL_MASK_BYTES_PER_PX = 17


@dataclass
class _MaskGeometry:
    """Kết quả resolve geometry mask trước khi truy vấn."""

    mode: str  # "thumbnail" | "thumbnail_converted" | "legacy_full"
    mask_array: np.ndarray  # int64 0/1, shape (mask_h, mask_w) đúng mask_shape
    downsample: tuple[float, float]
    mask_w: int
    mask_h: int
    # MỚI (P07): True khi regeneration đã GHI ĐÈ mask content trên đĩa trong
    # run này -> fingerprint phải tính lại (mask_sha256 mới) để gen sidecar/
    # rows/provenance phản ánh đúng generation đã dùng.
    regenerated: bool = False


@dataclass(frozen=True)
class _MaskPreflight:
    """# MỚI (Draft_v3 review): preflight result -- mask digest + header class."""

    mask_sha256: str
    mask_class: str  # "no_sidecar" | "thumbnail" | "legacy_full_res"


# ---------------------------------------------------------------------------
# MỚI (P07): provenance fingerprint + atomic JPEG + streaming manifest
# ---------------------------------------------------------------------------

def _pillow_version() -> str:
    """# MỚI (P07): Pillow version — thành phần encoding của fingerprint.

    JPEG bytes cho cùng input có thể khác nhau giữa các version libjpeg/Pillow;
    package upgrade phải invalidate cache (fp đổi) thay vì reuse stale bytes.
    """
    try:
        from importlib.metadata import version

        return version("Pillow")
    except Exception:
        return "unknown"


def _patch_generation_fingerprint(
    slide_path: Path,
    mask_path: Path,
    size: int,
    tissue_ratio_threshold: float,
    patch_id_mode: str,
    legacy_mask_policy: str = "error",
    source_sha256: str | None = None,
    mask_sha256: str | None = None,
) -> str:
    """# SỬA (P07): deterministic SHA256 over ALL inputs that affect patch pixels.

    # SỬA (P06 R2, S5): ``mask_sha256`` precomputed by the mask preflight so the
    mask PNG is not hashed twice; the canonical JSON content is byte-identical.

    Fingerprint bắt buộc bao (theo P07): source identity/content (path + size +
    SHA256 nội dung WSI — đổi bytes cùng path/size phải đổi fp), page/level,
    crop size + grid policy (nonoverlap stride), mask/config (mask PNG +
    sidecar), threshold, patch_id_mode, legacy_mask_policy (đổi policy đổi tập
    patch), encoding (format + quality + Pillow version).
    ``source_sha256`` precomputed (tính một lần mỗi run) để không hash lại WSI.
    """
    if source_sha256 is None:
        source_sha256 = file_sha256(slide_path)
    mask_meta_path = mask_path.with_name(
        mask_path.stem + "_mask_meta.json"
    )
    parts = {
        # Source identity/content: đổi bytes cùng path/size -> fp đổi.
        "source_path": str(slide_path),
        "source_size": slide_path.stat().st_size,
        "source_sha256": source_sha256,
        # Mask/config.
        "mask_sha256": mask_sha256 if mask_sha256 is not None else file_sha256(mask_path),
        "mask_meta_sha256": file_sha256(mask_meta_path) if mask_meta_path.exists() else "none",
        # Page/level.
        "page": "",
        "level": 0,
        # Crop size + grid policy (nonoverlapping stride == size).
        "size": size,
        "grid_policy": "nonoverlap",
        "grid_stride": size,
        # Threshold + id mode + legacy mask policy (policy đổi -> tập patch đổi).
        "tissue_ratio_threshold": str(tissue_ratio_threshold),
        "patch_id_mode": patch_id_mode,
        "legacy_mask_policy": legacy_mask_policy,
        # Encoding (format tường minh + quality contract + thư viện encode).
        "encoding": "JPEG",
        "jpeg_quality": 75,
        "pillow_version": _pillow_version(),
    }
    canonical = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _atomic_save_jpeg(image: Image.Image, target: Path) -> None:
    """# MỚI (P07): atomic JPEG write — temp -> fsync -> decode-validate -> os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".jpg.tmp")
    try:
        with tmp_path.open("wb") as handle:
            image.save(handle, format="JPEG")
            handle.flush()
            os.fsync(handle.fileno())
        # Decode-validate: truncated/corrupt JPEG never reaches final path.
        with Image.open(tmp_path) as check:
            check.load()
        _retry_sharing(lambda: os.replace(tmp_path, target))  # SỬA P07 Draft_v3 (review I7)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _jpeg_header_ok(path: Path) -> bool:
    """# MỚI (P07): lightweight JPEG sanity check for resume (no full decode)."""
    try:
        with Image.open(path) as img:
            return img.size[0] > 0 and img.size[1] > 0
    except Exception:
        return False


# MỚI (P07): per-patch provenance sidecar — "chứng cứ mapping" cho reuse.
#
# Bất biến: một JPEG chỉ được REUSE khi sidecar provenance của nó tồn tại và
# khớp generation_fp + patch_id/x/y/level/size của row hiện tại. JPEG tồn tại
# trên đĩa NHƯNG không có sidecar (legacy pre-P07, hoặc crash giữa JPEG và
# sidecar) là KHÔNG CÓ CHỨNG CỨ -> re-extract, KHÔNG reuse bytes cũ. Sidecar
# được ghi CHỈ SAU khi JPEG final đã decode-validate (atomic pair); crash giữa
# JPEG và sidecar -> patch đó bị re-extract ở run sau (an toàn, chỉ tốn I/O).
#
# Điều này sửa stale counter JPEG: đổi mask (fp đổi) -> sidecar cũ khai fp cũ
# -> mismatch -> re-extract + overwrite, KHÔNG reuse coords mới với bytes cũ.

def _provenance_path(patch_path: Path) -> Path:
    """# MỚI (P07): đường dẫn sidecar provenance cho một patch JPEG."""
    return patch_path.with_suffix(".prov.json")


def _write_patch_provenance(patch_path: Path, record: dict[str, Any]) -> None:
    """# MỚI (P07): atomic sidecar write — tmp -> fsync -> os.replace.

    Gọi CHỈ SAU khi JPEG final đã được `_atomic_save_jpeg` decode-validate.
    Sidecar là file mới ADDITIVE; không đụng required keys của manifest.
    """
    prov = _provenance_path(patch_path)
    tmp_path = prov.with_suffix(".json.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(record, handle, sort_keys=True, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        _retry_sharing(lambda: os.replace(tmp_path, prov))  # SỬA P07 Draft_v3 (review I7)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _read_patch_provenance(patch_path: Path) -> dict[str, Any] | None:
    """# MỚI (P07): đọc sidecar provenance; thiếu/corrupt -> None (không chứng cứ)."""
    prov = _provenance_path(patch_path)
    if not prov.is_file():
        return None
    try:
        record = json.loads(prov.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    if not isinstance(record, dict):
        return None
    return record


def _prov_record(row: dict[str, Any], patch_path: Path) -> dict[str, Any]:
    """# MỚI (P07): record provenance cho một patch — mapping + digest bytes."""
    patch_stat = patch_path.stat()
    return {
        "patch_id": row["patch_id"],
        "slide_id": row["slide_id"],
        "x": row["x"],
        "y": row["y"],
        "level": row["level"],
        "size": row["size"],
        "generation_fp": row["generation_fp"],
        "jpeg_sha256": file_sha256(patch_path),
        # SỬA P07: bind the proof to file metadata after validated publication.
        # Same-size edits also invalidate reuse without decoding intact JPEGs.
        "jpeg_bytes": patch_stat.st_size,
        "jpeg_mtime_ns": patch_stat.st_mtime_ns,
        "jpeg_ctime_ns": patch_stat.st_ctime_ns,
    }


# MỚI P07: shared proof gate for both manifest fast-path and per-patch reuse.
def _patch_provenance_matches(patch_path: Path, expected: dict[str, Any]) -> bool:
    """Check mapping and file stat proof; no pixel decode or full-file read.

    Old proofs without stat tokens fail closed. This assumes a single output
    owner; it is not a lock against concurrent writes or hostile stat restoration.
    """
    record = _read_patch_provenance(patch_path)
    if record is None:
        return False
    for key in ("generation_fp", "patch_id", "slide_id", "x", "y", "level", "size"):
        if record.get(key) != expected.get(key):
            return False
    try:
        patch_stat = patch_path.stat()
    except OSError:
        return False
    return (
        record.get("jpeg_bytes") == patch_stat.st_size
        and record.get("jpeg_mtime_ns") == patch_stat.st_mtime_ns
        and record.get("jpeg_ctime_ns") == patch_stat.st_ctime_ns
    )


def _reusable_jpeg(
    patch_path: Path,
    expected: dict[str, Any],
    overwrite: bool,
    validate_cache: bool,
) -> bool:
    """# MỚI (P07): provenance gate TRƯỚC reuse — không chỉ exists + header ok.

    JPEG reusable khi và chỉ khi:
      * ``overwrite`` là False (overwrite=True luôn re-extract),
      * sidecar provenance tồn tại và khớp generation_fp + patch_id/x/y/level/
        size của row hiện tại (chứng cứ: patch này được ghi dưới cùng generation
        tại đúng toạ độ này),
      * file size/mtime/ctime match the proof recorded after JPEG validation,
      * JPEG tồn tại và header ok (gross header corruption bị loại),
      * ``validate_cache``: full decode thêm (bitstream corruption bị loại).
    JPEG không có chứng cứ (legacy) -> False -> regenerate, KHÔNG reuse.
    """
    if overwrite or not _patch_provenance_matches(patch_path, expected):
        return False
    if not _jpeg_header_ok(patch_path):
        return False
    if validate_cache:
        try:
            with Image.open(patch_path) as img:
                img.load()
        except Exception:
            return False
    return True


# MỚI P07 Draft_v3 (review I13): source_role tường minh theo container của nguồn.
_RASTER_IMAGE_MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")


def _source_role(slide_path: Path) -> str:
    """PNG/JPEG containers have no WSI origin: their level-0 pixels are a raster image.

    Rule = container magic only: PNG/JPEG -> ``raster_image_level0`` (the ``raster_image``
    word of ``registry_probe``); every TIFF-family/other container keeps the historical
    ``wsi_level0`` value, even a flat single-page RGB TIFF that the registry probe calls
    ``raster_image`` (that classification needs a contract decision, not made here).
    Derived from source bytes that the generation fingerprint already covers, so it never
    changes generation identity or pixels.
    """
    with slide_path.open("rb") as handle:
        magic = handle.read(8)
    return "raster_image_level0" if magic.startswith(_RASTER_IMAGE_MAGIC) else "wsi_level0"


# MỚI P07 Draft_v3 (review I1/I9, prompt item 2): JPEG không có chứng cứ được giữ lại,
# KHÔNG xóa; generation mới ghi vào đường dẫn chuẩn kèm provenance.
_UNPROVEN_DIR = ".unproven_patches"


_PROOF_MAPPING_KEYS = ("generation_fp", "patch_id", "slide_id", "x", "y", "level", "size")


def _proof_names_tuple(patch_path: Path, row: dict[str, Any]) -> bool:
    """# MỚI P07 Draft_v3 (re-review RC-03): the existing proof records this row's tuple.

    Rewriting such a path produces the bytes of the SAME tuple (generation_fp covers the
    encoder), so manifests that reference it stay consistent and need no invalidation.
    """
    record = _read_patch_provenance(patch_path)
    return record is not None and all(record.get(key) == row.get(key) for key in _PROOF_MAPPING_KEYS)


def _proof_attests_bytes(patch_path: Path) -> bool:
    """# MỚI P07 Draft_v3 (re-review RC-05): a readable proof vouches for the current bytes.

    Stat tokens are the cheap check; otherwise the recorded ``jpeg_sha256`` must equal the
    file digest (proofs without stat tokens, or a touched but unchanged file).
    """
    record = _read_patch_provenance(patch_path)
    if record is None:
        return False
    try:
        patch_stat = patch_path.stat()
    except OSError:
        return False
    if (record.get("jpeg_bytes") == patch_stat.st_size
            and record.get("jpeg_mtime_ns") == patch_stat.st_mtime_ns
            and record.get("jpeg_ctime_ns") == patch_stat.st_ctime_ns):
        return True
    return record.get("jpeg_sha256") == file_sha256(patch_path)


def _preserve_unproven_jpeg(patch_path: Path) -> bool:
    """Move an existing JPEG whose bytes no proof vouches for aside before regeneration.

    SỬA P07 Draft_v3 (re-review RC-05): "unproven" = no proof, an unreadable proof, or a
    proof that does not attest the current bytes (legacy, externally modified, damaged,
    or a write interrupted between the JPEG and its proof). Returns True when such a JPEG
    was found. Its bytes are kept as ``<patch_dir>/.unproven_patches/<patch_id>.<sha16>.jpg``
    (identical bytes already kept are not duplicated); nothing is deleted. JPEGs attested
    by their proof (P07 output of some generation) are replaced in place.
    """
    if not patch_path.is_file() or _proof_attests_bytes(patch_path):
        return False
    keep_dir = patch_path.parent / _UNPROVEN_DIR
    keep_dir.mkdir(exist_ok=True)
    kept = keep_dir / f"{patch_path.stem}.{file_sha256(patch_path)[:16]}.jpg"
    if not kept.exists():
        _retry_sharing(lambda: os.replace(patch_path, kept))
    return True


# MỚI P07 Draft_v3 (re-review RC-01/RK-01): per-slide registry of manifests that published
# this slide's rows, so a later run with another --output still invalidates them.
# SỬA (round 3, RC2-01/02/03/06): the record is anchored to its own directory (a registry
# copied or moved with a project tree is ignored, never used to rename the source tree's
# files); entries must be absolute patch-manifest CSVs; ``_main`` keeps a mirror next to
# the per-slide partial so deleting the patch directory does not lose the record.
def _publication_registry(directory: Path, slide_id: str) -> Path:
    return directory / f".{slide_id}_published_manifests.json"


_MANIFEST_HEADERS = frozenset({",".join(PATCH_MANIFEST_FIELDS), ",".join(PATCH_MANIFEST_FIELDS_V2)})


def _manifest_entry_ok(path: Path) -> bool:
    """An absolute ``.csv`` that is absent (nothing to rename) or starts with a patch header."""
    if not path.is_absolute() or path.suffix.lower() != ".csv":
        return False
    if not path.exists():
        return True
    if not path.is_file():
        return False
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            header = handle.readline(4096).rstrip("\r\n")
    except (OSError, UnicodeDecodeError):
        return False
    return header in _MANIFEST_HEADERS


def _unique_paths(paths: Iterable[Path]) -> tuple[Path, ...]:
    """Order-preserving, case-insensitive on Windows (os.path.normcase)."""
    unique: dict[str, Path] = {}
    for path in paths:
        unique.setdefault(os.path.normcase(str(path)), path)
    return tuple(unique.values())


def _read_publication_registry(registry: Path, alias: str) -> tuple[Path, ...]:
    """Existing manifests recorded by this registry; untrusted content is ignored with a WARNING."""
    if not registry.exists():
        return ()
    record = _read_json_object(registry) if registry.is_file() else None
    paths = record.get("manifests") if record is not None else None
    anchor = record.get("anchor") if record is not None else None
    if (not isinstance(paths, list) or not isinstance(anchor, str)
            or os.path.normcase(anchor) != os.path.normcase(str(registry.parent.resolve()))):
        LOGGER.warning(
            "Slide %s: publication registry is unreadable, copied or moved; its entries are ignored "
            "(manifests it listed are not tracked by this run).", alias,
        )
        return ()
    kept: list[Path] = []
    rejected = 0
    for value in paths:
        path = Path(value) if isinstance(value, str) and value else None
        if path is None or not _manifest_entry_ok(path):
            rejected += 1
        elif path.is_file():
            kept.append(path)
    if rejected:
        LOGGER.warning("Slide %s: %d publication registry entr(y/ies) ignored (not an absolute patch "
                       "manifest CSV).", alias, rejected)
    return _unique_paths(kept)


def _write_publication_registry(registry: Path, slide_id: str, manifests: Iterable[Path], alias: str) -> None:
    """Record manifests BEFORE the caller publishes them; no write when unchanged.

    Only absolute patch-manifest paths are kept; entries whose file no longer exists drop
    out (bounded growth) unless they are being published by this run.
    """
    if registry.exists() and not registry.is_file():
        LOGGER.warning("Slide %s: publication registry path is not a file; publications are not "
                       "recorded.", alias)
        return
    entries = sorted(str(path) for path in _unique_paths(manifests) if _manifest_entry_ok(path))
    record = {"slide_id": slide_id, "anchor": str(registry.parent.resolve()), "manifests": entries}
    if (_read_json_object(registry) if registry.is_file() else None) == record:
        return
    expected = file_sha256(registry) if registry.is_file() else None
    atomic_write_json(registry, record, expected_sha256=expected)


def _invalidate_published_manifests(paths: Sequence[Path], alias: str) -> None:
    """# MỚI P07 Draft_v3 (review I1): fail-closed before referenced JPEG bytes change.

    Each committed manifest that may reference this slide's JPEGs is renamed to
    ``<name>.<UTC>.invalidated`` (never deleted; SỬA re-review RC-02: a unique name never
    replaces an earlier tombstone), so no consumer pairs its old rows with regenerated
    bytes. A run that completes republishes current manifests.
    """
    renamed = 0
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for path in paths:
        if path.is_file():
            tombstone, attempt = path.with_name(f"{path.name}.{stamp}.invalidated"), 0
            while tombstone.exists():
                attempt += 1
                tombstone = path.with_name(f"{path.name}.{stamp}-{attempt}.invalidated")
            _retry_sharing(lambda: os.replace(path, tombstone))
            renamed += 1
    if renamed:
        LOGGER.warning(
            "Slide %s: %d committed manifest(s) renamed to *.<UTC>.invalidated before rewriting patches "
            "they may reference; a completed run republishes them.", alias, renamed,
        )


def _slide_id_key(value: str) -> str:
    """# MỚI P07 Draft_v3 (review I6): collision key, as the P04 registry (NFC + casefold)."""
    return unicodedata.normalize("NFC", value).casefold()


class _StreamingManifestWriter:
    """# MỚI (P07): disk-backed row accumulator; bounded memory regardless of patch count.

    # SỬA (P07): collision output — duplicate patch_id detection disk-backed
    (SQLite temp, INSERT PRIMARY KEY) nên bounded memory bất kể số row; default
    ON (không 'an toàn' bằng flag default OFF). Row thiếu patch_id hoặc trùng
    patch_id -> raise, writer abort (tmp cleaned), manifest KHÔNG commit.
    """

    def __init__(self, final_path: Path, fieldnames: list[str],
                 detect_duplicates: bool = True) -> None:
        self._final = final_path
        self._tmp = final_path.with_suffix(".csv.tmp")
        self._seen_tmp = final_path.with_suffix(".csv.seen.tmp")
        self._final.parent.mkdir(parents=True, exist_ok=True)
        # SỬA (P07): dọn stray tmp của run crash trước đó (hard kill không chạy
        # abort); open("w") tự truncate nhưng file seen cũ phải xóa sạch.
        self._seen_tmp.unlink(missing_ok=True)
        self._handle = self._tmp.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._handle, fieldnames=fieldnames)
        self._writer.writeheader()
        self._count = 0
        self._seen_db: sqlite3.Connection | None = None
        if detect_duplicates and "patch_id" in fieldnames:
            self._seen_db = sqlite3.connect(str(self._seen_tmp))
            self._seen_db.execute(
                "CREATE TABLE seen (k TEXT PRIMARY KEY) WITHOUT ROWID"
            )
            self._seen_db.commit()

    def write_row(self, row: dict[str, Any]) -> None:
        if self._seen_db is not None:
            key = row.get("patch_id")
            if key is None:
                raise ValueError("Patch manifest row missing patch_id for duplicate detection")
            try:
                # SỬA P07 Draft_v3 (review I6): NFC-casefold key -- IDs differing only by
                # case/normalization collide on case-insensitive file systems (NTFS).
                self._seen_db.execute("INSERT INTO seen (k) VALUES (?)", (_slide_id_key(str(key)),))
            except sqlite3.IntegrityError as exc:
                self._seen_db.rollback()
                # SỬA (review I8): alias only, never the raw identifier.
                raise ValueError(
                    f"Duplicate patch_id in manifest (case/Unicode-insensitive): {mask_alias(key)}"
                ) from exc
        self._writer.writerow(row)
        self._count += 1

    def commit(self) -> int:
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        _retry_sharing(lambda: os.replace(self._tmp, self._final))  # SỬA P07 Draft_v3 (review I7)
        self._close_seen()
        return self._count

    def abort(self) -> None:
        self._handle.close()
        self._tmp.unlink(missing_ok=True)
        self._close_seen()

    def _close_seen(self) -> None:
        if self._seen_db is not None:
            try:
                self._seen_db.close()
            finally:
                self._seen_db = None
                self._seen_tmp.unlink(missing_ok=True)

    @property
    def count(self) -> int:
        return self._count


class _RowStream(Iterator[dict[str, Any]]):
    """# MỚI (P07): disk-backed patch-row iterator — KHÔNG materialize toàn bộ rows.

    Đọc trực tiếp từ partial CSV trên đĩa theo CHUNK (byte-offset seek giữa các
    chunk — partial CSV là append-only và bất biến sau commit nên offset ổn
    định); file handle CHỈ mở trong lúc đọc một chunk rồi đóng ngay, nên KHÔNG
    giữ file lock giữa các lần next() — os.replace của run sau không bị chặn
    trên Windows (open handle khoá delete/replace của target).
    ``__len__`` trả số row đã commit (ghi sẵn bởi writer) mà không đọc file.
    Kiểu giá trị trả về GIỐNG HỆT hợp đồng lịch sử của extract_patches (x/y/
    level/size là int, tissue_ratio là float, còn lại là str) — CSV round-trip
    được coerce về kiểu native; không đổi CSV formatting trên đĩa (strings).
    Single-pass: iterate lần thứ hai trả về rỗng (giống generator).

    Giả định đã ghi rõ: các field là single-line (không newline/quote trong
    giá trị) — đúng theo cấu trúc row của pipeline (ints, path, fp hex); CSV
    readline-based chunk parsing dựa trên giả định này.
    """

    _CHUNK_ROWS = 512
    _INT_FIELDS = ("x", "y", "level", "size")

    def __init__(self, csv_path: Path, count: int) -> None:
        self._path = csv_path
        self._count = count
        self._offset = 0
        self._buffer: deque = deque()
        self._fields: list[str] | None = None
        self._eof = False

    def _load_next_chunk(self) -> None:
        with self._path.open("r", encoding="utf-8", newline="") as handle:
            if self._offset:
                handle.seek(self._offset)
            lines: list[str] = []
            for _ in range(self._CHUNK_ROWS):
                line = handle.readline()
                if not line:
                    self._eof = True
                    break
                lines.append(line)
            self._offset = handle.tell()
        if self._fields is None:
            if not lines:
                self._eof = True
                return
            header = next(csv.reader([lines[0]]))
            self._fields = header
            lines = lines[1:]
        for row in csv.DictReader(lines, fieldnames=self._fields):
            self._buffer.append(self._coerce(row))

    def _coerce(self, row: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in row.items():
            if key in self._INT_FIELDS:
                try:
                    out[key] = int(value)
                except (TypeError, ValueError):
                    out[key] = value
            elif key == "tissue_ratio":
                try:
                    out[key] = float(value)
                except (TypeError, ValueError):
                    out[key] = value
            else:
                out[key] = value
        return out

    def __iter__(self) -> "_RowStream":
        return self

    def __next__(self) -> dict[str, Any]:
        while not self._buffer:
            if self._eof:
                raise StopIteration
            self._load_next_chunk()
        return self._buffer.popleft()

    def __len__(self) -> int:
        return self._count


def _probe_png_size(mask_path: Path) -> tuple[int, int]:
    """MỚI: header-only probe -- kích thước PNG KHÔNG decode pixel.

    SỬA (P06 R2, F01): PNG dims come from the IHDR chunk (33 bytes, no Pillow
    decompression-bomb check), so a legacy full-res mask of any size reaches the
    ``legacy_mask_policy`` dispatch; the bomb guard still applies to every real
    decode. Non-PNG files keep the Pillow lazy-header path. Messages use an alias (F09).
    """
    alias = mask_alias(mask_path.stem)
    try:
        dims = probe_png_ihdr(mask_path)
    except ValueError as exc:
        raise MaskGeometryError(f"Mask PNG header malformed for {alias}: {exc}") from None
    except OSError as exc:
        raise MaskGeometryError(f"Mask PNG header unreadable for {alias} ({type(exc).__name__})") from None
    if dims is not None:
        return dims
    try:
        with Image.open(mask_path) as probe:
            width, height = probe.size
    except Image.DecompressionBombError as exc:
        raise MaskGeometryError(
            f"Mask image for {alias} exceeds the Pillow decompression-bomb guard; "
            "regenerate the mask at thumbnail space (02_tissue_mask.py, mask_space v2)"
        ) from None
    except (OSError, ValueError) as exc:
        raise MaskGeometryError(f"Mask image header unreadable for {alias} ({type(exc).__name__})") from None
    if width <= 0 or height <= 0:
        raise MaskGeometryError(f"Mask PNG header reports non-positive dims {width}x{height}")
    return int(width), int(height)


def _validate_mask_meta(meta: dict[str, Any]) -> tuple[tuple[int, int], tuple[float, float]]:
    """MỚI: kiểm sidecar TRƯỚC decode. Thiếu/sai/zero/NaN downsample fail rõ."""
    mask_shape = meta.get("mask_shape")
    if not isinstance(mask_shape, (list, tuple)) or len(mask_shape) != 2:
        raise MaskGeometryError(f"Sidecar mask_shape missing or malformed: {mask_shape!r}")
    try:
        mask_w, mask_h = int(mask_shape[0]), int(mask_shape[1])
    except (TypeError, ValueError, OverflowError) as exc:
        raise MaskGeometryError(f"Sidecar mask_shape not integer: {mask_shape!r}") from exc
    # SỬA P06: never silently truncate a fractional dimension or accept bool.
    if any(isinstance(v, bool) or v != n for v, n in zip(mask_shape, (mask_w, mask_h))):
        raise MaskGeometryError(f"Sidecar mask_shape not integer: {mask_shape!r}")
    if mask_w <= 0 or mask_h <= 0:
        raise MaskGeometryError(f"Sidecar mask_shape must be positive: {mask_shape!r}")

    ds = meta.get("mask_downsample")
    if not isinstance(ds, (list, tuple)) or len(ds) != 2:
        raise MaskGeometryError(f"Sidecar mask_downsample missing or malformed: {ds!r}")
    try:
        ds_x, ds_y = float(ds[0]), float(ds[1])
    except (TypeError, ValueError, OverflowError) as exc:
        raise MaskGeometryError(f"Sidecar mask_downsample not numeric: {ds!r}") from exc
    if any(isinstance(v, bool) for v in ds) or not (math.isfinite(ds_x) and math.isfinite(ds_y)) or ds_x <= 0 or ds_y <= 0:
        raise MaskGeometryError(
            f"Sidecar mask_downsample must be finite and > 0 (zero/NaN/inf/negative rejected): {ds!r}"
        )
    return (mask_w, mask_h), (ds_x, ds_y)


def _validate_level0_geometry(meta: dict[str, Any], slide_w: int, slide_h: int,
                              mask_w: int, mask_h: int,
                              downsample: tuple[float, float]) -> None:
    """MỚI: validate mapping before decode; preserve exact/six-decimal legacy math."""
    expected = (slide_w / mask_w, slide_h / mask_h)
    if any(actual not in (ratio, round(ratio, 6))
           for actual, ratio in zip(downsample, expected)):
        raise MaskGeometryError("Sidecar mask_downsample inconsistent with level-0/mask dimensions")
    if "slide_shape" in meta and meta["slide_shape"] != [slide_w, slide_h]:
        raise MaskGeometryError("Sidecar slide_shape inconsistent with actual level-0 dimensions")
    for key, value in (("mask_space", "thumbnail"), ("mask_shape_order", "width,height")):
        if key in meta and meta[key] != value:
            raise MaskGeometryError(f"Unsupported sidecar {key}")
    if "mask_space_version" in meta and (
        type(meta["mask_space_version"]) is not int or meta["mask_space_version"] != 2
    ):
        raise MaskGeometryError("Unsupported sidecar mask_space_version")
    bounds = {"x0": 0, "y0": 0, "width": slide_w, "height": slide_h}
    if "level0_bounds" in meta and meta["level0_bounds"] != bounds:
        raise MaskGeometryError("Sidecar level0_bounds inconsistent with actual level-0 dimensions")


def _check_thumbnail_budget(width: int, height: int, budget_bytes: int, extra_bytes: int = 0) -> None:
    """# MỚI (P06 R2, F12): thumbnail decode + int64 mask + int64 SAT must fit the budget.

    ``extra_bytes``: encoded PNG bytes held in memory when decoding from a verified buffer.
    """
    needed = width * height * _THUMBNAIL_MASK_BYTES_PER_PX + extra_bytes
    if needed > budget_bytes:
        raise MaskGeometryError(
            f"Mask decode needs ~{needed} bytes (budget {budget_bytes}); "
            "regenerate the mask at a smaller thumbnail space"
        )


def _read_verified_bytes(path: Path, expected_sha256: str) -> bytes:
    """# MỚI (Draft_v3 review ATOM-03): read once; the decoded bytes are the validated bytes."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise MaskGeometryError(
            f"Mask PNG for {mask_alias(path.stem)} changed after validation (digest mismatch); "
            "rerun extraction once the concurrent mask writer has finished"
        )
    return data


def _load_thumbnail_mask(mask_path: Path, width: int, height: int,
                         budget_bytes: int = _MASK_DECODE_BUDGET_BYTES, *,
                         expected_sha256: str | None = None) -> np.ndarray:
    """MỚI: decode bool thumbnail mask đúng bounds, budget-guarded.

    SỬA (P06 R2, F12): budget charges 17 B/px (decode + int64 mask + int64 SAT
    built by the caller); a truncated/corrupt PNG body fails as MaskGeometryError.
    Values returned are unchanged (int64 0/1).
    SỬA (Draft_v3 review ATOM-03): with ``expected_sha256`` the PNG is read once,
    its digest checked, and decoded from that same buffer (no TOCTOU with the
    digest used by the P07 fingerprint).
    """
    if expected_sha256 is None:
        _check_thumbnail_budget(width, height, budget_bytes)
        source: Any = mask_path
    else:
        _check_thumbnail_budget(width, height, budget_bytes, mask_path.stat().st_size)
        source = io.BytesIO(_read_verified_bytes(mask_path, expected_sha256))
    try:
        with Image.open(source) as mask_img:
            gray = np.array(mask_img.convert("L"))
    except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        raise MaskGeometryError(
            f"Mask PNG pixel data could not be decoded ({type(exc).__name__}); regenerate the mask"
        ) from None
    return (gray > 0).astype(np.int64)


def _check_convertible(slide_w: int, slide_h: int, mask_w: int, mask_h: int,
                       downsample: tuple[float, float],
                       budget_bytes: int = _MASK_DECODE_BUDGET_BYTES) -> None:
    """# MỚI (P06 R2, S5): preconditions of the bounded legacy conversion, no decode.

    Extracted verbatim from ``_convert_full_res_mask`` so the mask preflight can
    reject an unconvertible legacy mask before the full-WSI SHA-256.
    """
    if mask_w <= 0 or mask_h <= 0 or slide_w % mask_w or slide_h % mask_h:
        raise MaskGeometryError(
            f"Bounded conversion requires an exact integer downsample on both axes "
            f"({slide_w}/{mask_w}, {slide_h}/{mask_h}); regenerate the mask instead "
            "(02_tissue_mask.py, mask_space v2, or --legacy-mask-policy regenerate)"
        )
    block_x, block_y = slide_w // mask_w, slide_h // mask_h
    ds_x, ds_y = downsample
    if abs(ds_x - block_x) > 1e-3 * block_x or abs(ds_y - block_y) > 1e-3 * block_y:
        raise MaskGeometryError(
            f"Sidecar mask_downsample {downsample!r} is inconsistent with the block size "
            f"({block_x}, {block_y}); regenerate the mask instead"
        )
    needed = slide_w * slide_h * 9
    if needed > budget_bytes:
        raise MaskGeometryError(
            f"Bounded conversion needs ~{needed} bytes (budget {budget_bytes}); "
            "regenerate the mask instead"
        )


def _convert_full_res_mask(mask_path: Path, slide_w: int, slide_h: int,
                           mask_w: int, mask_h: int, downsample: tuple[float, float],
                           budget_bytes: int = _MASK_DECODE_BUDGET_BYTES, *,
                           expected_sha256: str | None = None,
                           sidecar_png_sha256: str | None = None) -> _MaskGeometry:
    """MỚI: bounded conversion full-res mask -> thumbnail space, CÓ CHỨNG MINH.

    Chỉ cho phép khi ds nguyên chính xác cả 2 trục (slide chia hết cho mask
    dims); block-ANY reduction: với mask legacy NEAREST (mỗi block hằng số),
    recovered thumbnail == thumbnail gốc chính xác. Budget check TRƯỚC decode;
    geometry non-integer/không chia hết -> fail rõ (yêu cầu regeneration),
    KHÔNG âm thầm làm tròn.

    SỬA (Draft_v3 review SPEC-01/ATOM-03): decodes the verified bytes when
    ``expected_sha256`` is given; when the sidecar carries ``mask_png_sha256``
    (an R2 generation next to a full-res PNG), the recovered thumbnail must
    re-encode (same Pillow PNG encoder as 02) to exactly that digest, otherwise
    the bundle is mixed/unproven and MaskGeometryError is raised.
    """
    # SỬA R2: preconditions shared with the preflight (same checks, same messages).
    _check_convertible(slide_w, slide_h, mask_w, mask_h, downsample, budget_bytes)
    block_x, block_y = slide_w // mask_w, slide_h // mask_h
    source: Any = mask_path if expected_sha256 is None else io.BytesIO(
        _read_verified_bytes(mask_path, expected_sha256))
    try:
        with Image.open(source) as mask_img:
            full = np.array(mask_img.convert("L"))
    except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        raise MaskGeometryError(
            f"Legacy mask PNG pixel data could not be decoded ({type(exc).__name__}); "
            "regenerate the mask instead"
        ) from None
    full_bool = (full > 0).astype(bool)
    # Block-ANY reduction (chứng minh: mask legacy = NEAREST(thumb) có block
    # hằng số, nên block-ANY khôi phục đúng thumbnail gốc).
    trimmed = full_bool[: block_y * mask_h, : block_x * mask_w]
    blocks = trimmed.reshape(mask_h, block_y, mask_w, block_x)
    thumb = blocks.any(axis=(1, 3))
    if sidecar_png_sha256 is not None:
        with io.BytesIO() as encoded:
            Image.fromarray(thumb.astype(np.uint8) * 255).save(encoded, format="PNG")
            reproduced = hashlib.sha256(encoded.getbuffer()).hexdigest() == sidecar_png_sha256
        if not reproduced:
            raise MaskGeometryError(
                f"Legacy full-res mask for {mask_alias(mask_path.stem)} does not reproduce the "
                "sidecar mask_png_sha256 (mixed or interrupted mask bundle): conversion is unproven; "
                "regenerate with 02_tissue_mask.py --overwrite or --legacy-mask-policy regenerate"
            )
    return _MaskGeometry("thumbnail_converted", thumb.astype(np.int64), downsample, mask_w, mask_h)


_LEGACY_FIXED_MARGIN_BYTES = 4 * 1024 * 1024  # MỚI (review MP-01): measured ~2 MB fixed overhead


def _legacy_full_res_bytes(slide_w: int, slide_h: int, png_w: int, png_h: int,
                           decode_bytes_per_px: int = 1) -> int:
    """# MỚI (P06 R2, S3): peak bytes of the no-sidecar legacy path, estimated BEFORE resize.

    3 B per slide pixel (PIL NEAREST resize buffer L + ``np.array`` uint8 + bool)
    plus, per mask pixel, the decoded storage (``decode_bytes_per_px``) and the
    ``convert("L")`` copy (1 B), plus a fixed margin.
    SỬA (Draft_v3 review MP-01): the decoded storage depends on the PNG mode
    (RGB/RGBA/LA are 4 B/px in Pillow), no longer assumed to be 1 B/px.
    """
    return (3 * slide_w * slide_h + (decode_bytes_per_px + 1) * png_w * png_h
            + _LEGACY_FIXED_MARGIN_BYTES)


def _mask_decode_bytes_per_px(mask_path: Path) -> int:
    """# MỚI (Draft_v3 review MP-01): storage bytes/pixel of the mask decode, header only."""
    bpp = probe_png_storage_bytes_per_pixel(mask_path)
    if bpp is not None:
        return bpp
    try:
        with Image.open(mask_path) as probe:  # lazy header; non-PNG masks
            return 1 if probe.mode in ("1", "L", "P") else 4
    except (OSError, ValueError, Image.DecompressionBombError):
        return 4


def _check_decodable(png_w: int, png_h: int, alias: str) -> None:
    """# MỚI (Draft_v3 review MP-02/SPEC-06): Pillow refuses decodes above 2*MAX_IMAGE_PIXELS."""
    bomb_limit = Image.MAX_IMAGE_PIXELS
    if bomb_limit and png_w * png_h > 2 * bomb_limit:
        raise MaskGeometryError(
            f"Mask {alias} ({png_w}x{png_h} px) exceeds the Pillow decompression-bomb guard and "
            "cannot be decoded; regenerate it with 02_tissue_mask.py (mask_space v2)"
        )


def _legacy_mismatch_message(png_w: int, png_h: int, mask_w: int, mask_h: int,
                             slide_w: int, slide_h: int) -> str:
    """# MỚI (P06 R2): legacy full-res + thumbnail-sidecar message (shared by preflight/resolver)."""
    return (
        f"Mask PNG is full-resolution {png_w}x{png_h} but the sidecar claims thumbnail "
        f"mask_shape {mask_w}x{mask_h} for slide {slide_w}x{slide_h}: this is the known-bad "
        "pre-fix 02_tissue_mask.py output (NEAREST-upsampled PNG + thumbnail sidecar) which "
        "mis-maps level-0 coords to the wrong mask region. Regenerate the mask "
        "(02_tissue_mask.py, mask_space v2) or rerun with --legacy-mask-policy "
        "convert|regenerate."
    )


def _neither_geometry_message(png_w: int, png_h: int, mask_w: int, mask_h: int,
                              slide_w: int, slide_h: int) -> str:
    """# MỚI (P06 R2): PNG header matches neither the sidecar nor level-0 dims."""
    return (
        f"Mask PNG header {png_w}x{png_h} matches neither the sidecar mask_shape "
        f"{mask_w}x{mask_h} nor the level-0 dims {slide_w}x{slide_h}"
    )


def _mark_downstream_stale(mask_path: Path, reason: str, *, mask_sha256: str | None = None) -> None:
    """MỚI: ghi stale marker khi regeneration thay mask content (P06).

    02 tự ghi marker khi contracted geometry đổi; regeneration từ legacy
    full-res PNG giữ contracted geometry (mask_shape/ds) nên 02 không ghi --
    nhưng prior output (từ pre-fix 03, mapping sai) là SAI, nên 03 ghi marker
    trung thực. KHÔNG xóa old features.

    SỬA (P06 R2, S6/F05/F09): also used by the ``convert`` policy; the marker
    carries the generation identity (``marker_revision=2``, ``mask_sha256`` of the
    mask whose interpretation is now current). Logs alias.
    SỬA (Draft_v3 review SPEC-08/ATOM-04/05): a marker that already names this
    mask digest is kept as is; a marker naming another generation is replaced by
    CAS with the previous marker embedded (``previous_marker`` +
    ``previous_marker_sha256``, nothing lost or deleted); failing to publish is a
    MaskGeometryError, never a silent success.
    """
    stale_path = mask_path.with_name(mask_path.stem + "_downstream_stale.json")
    digest = mask_sha256 if mask_sha256 is not None else file_sha256(mask_path)
    previous = _read_json_object(stale_path) if stale_path.is_file() else None
    if previous is not None and previous.get("mask_sha256") == digest:
        return
    stale = {
        "status": "stale",
        "reason": reason,
        "downstream_artifacts": [
            "patches", "features", "scores", "embeddings", "clustering", "report",
        ],
        "note": (
            "Artifacts derived from the previous mask generation (pre-fix output with "
            "silent wrong mapping) are stale; re-run 03/04+ to refresh. Old artifacts "
            "are not deleted here."
        ),
        # MỚI R2 (S6, additive): generation identity; superseded generation unknown here.
        "marker_revision": 2,
        "mask_sha256": digest,
        "superseded_mask_sha256": None,
        "superseded_source_fingerprint": None,
        "superseded_location": None,
    }
    expected = None
    if stale_path.is_file():
        expected = file_sha256(stale_path)
        stale["previous_marker"] = (
            {key: value for key, value in previous.items() if key != "previous_marker"}
            if previous is not None else None)
        stale["previous_marker_sha256"] = expected
    try:
        atomic_write_json(stale_path, stale, expected_sha256=expected)
    except ArtifactConflict:
        current = _read_json_object(stale_path) if stale_path.is_file() else None
        if current is not None and current.get("mask_sha256") == digest:
            return  # a concurrent writer published the same generation
        raise MaskGeometryError(
            f"Downstream stale marker for mask {mask_alias(mask_path.stem)} could not be published "
            "(concurrent marker writer); rerun"
        ) from None
    LOGGER.warning(
        "Downstream lineage stale for mask %s (%s): artifacts from the previous "
        "interpretation are marked stale, not deleted.", mask_alias(mask_path.stem), reason,
    )


def _regenerate_thumbnail_mask(slide_path: Path, mask_path: Path,
                               mask_w: int, mask_h: int, *,
                               expected_mask_sha256: str | None = None) -> bool:
    """MỚI: regeneration sang generation mới (mask_space v2) qua 02.

    SỬA (Draft_v3 review ATOM-06): ``expected_mask_sha256`` (digest of the legacy PNG
    inspected by the preflight) makes 02 replace only that bundle (ArtifactConflict otherwise).
    """
    module_path = Path(__file__).resolve().parent / "02_tissue_mask.py"
    spec = importlib.util.spec_from_file_location("tissue_mask_02_regenerate", module_path)
    if spec is None or spec.loader is None:
        raise MaskGeometryError(f"Cannot load 02_tissue_mask.py for regeneration: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    thumb_out = mask_path.with_name(mask_path.stem + "_thumb.png")
    created = bool(module.create_tissue_mask(
        slide_path, mask_path, thumb_out,
        overwrite=True, thumb_max_size=max(mask_w, mask_h),
        expected_mask_sha256=expected_mask_sha256,
    ))
    if created:
        _mark_downstream_stale(
            mask_path,
            "mask regenerated from legacy full-res PNG + thumbnail sidecar (mask_space v2)",
        )
    return created


def _resolve_mask_geometry(mask_path: Path, meta: dict[str, Any],
                           slide_w: int, slide_h: int, slide_path: Path,
                           legacy_mask_policy: str = "error",
                           budget_bytes: int = _MASK_DECODE_BUDGET_BYTES,
                           mask_sha256: str | None = None) -> _MaskGeometry:
    """MỚI: kiểm PNG header + sidecar TRƯỚC decode/np.array/SAT (P06 gate).

    Trả về geometry nhất quán hoặc raise MaskGeometryError. KHÔNG allocate
    full mask để nhận diện legacy (probe header-only).

    SỬA (P06 R2): IHDR probe (F01); ``convert`` writes the stale marker before
    returning (F05; ``mask_sha256`` = digest of the legacy PNG, reused from the
    preflight when given); a regenerated bundle must satisfy its digest binding.
    """
    png_w, png_h = _probe_png_size(mask_path)
    (mask_w, mask_h), (ds_x, ds_y) = _validate_mask_meta(meta)
    _validate_level0_geometry(meta, slide_w, slide_h, mask_w, mask_h, (ds_x, ds_y))

    if (png_w, png_h) == (mask_w, mask_h):
        # Thumbnail space nhất quán (v2, hoặc v1 với PNG đúng shape khai).
        mask_array = _load_thumbnail_mask(mask_path, png_w, png_h, budget_bytes,
                                          expected_sha256=mask_sha256)  # SỬA (ATOM-03)
        return _MaskGeometry("thumbnail", mask_array, (ds_x, ds_y), mask_w, mask_h)

    if (png_w, png_h) == (slide_w, slide_h):
        # Legacy full-res PNG + thumbnail sidecar: output lỗi đã biết của pre-fix 02.
        if legacy_mask_policy == "regenerate":
            if _regenerate_thumbnail_mask(slide_path, mask_path, mask_w, mask_h,
                                          expected_mask_sha256=mask_sha256):  # SỬA (ATOM-06)
                new_meta = _load_mask_meta(mask_path)
                if new_meta is None:
                    raise MaskGeometryError("Regeneration did not write a mask metadata sidecar")
                png_w2, png_h2 = _probe_png_size(mask_path)
                (mw2, mh2), (dx2, dy2) = _validate_mask_meta(new_meta)
                _validate_level0_geometry(new_meta, slide_w, slide_h, mw2, mh2, (dx2, dy2))
                if (png_w2, png_h2) != (mw2, mh2):
                    raise MaskGeometryError(
                        f"Regenerated mask PNG {png_w2}x{png_h2} still inconsistent with "
                        f"sidecar mask_shape {mw2}x{mh2}"
                    )
                # MỚI R2 (S2): the regenerated bundle must satisfy its own digest binding
                # (SỬA review ATOM-03: verified and decoded from the same bytes).
                recorded = new_meta.get("mask_png_sha256")
                if recorded is not None and not isinstance(recorded, str):
                    raise MaskGeometryError("Regenerated sidecar mask_png_sha256 is malformed")
                mask_array = _load_thumbnail_mask(mask_path, png_w2, png_h2, budget_bytes,
                                                  expected_sha256=recorded)
                return _MaskGeometry("thumbnail", mask_array, (dx2, dy2), mw2, mh2,
                                     regenerated=True)
            raise MaskGeometryError("Mask regeneration failed (create_tissue_mask returned False)")
        if legacy_mask_policy == "convert":
            recorded = meta.get("mask_png_sha256")
            geometry = _convert_full_res_mask(
                mask_path, slide_w, slide_h, mask_w, mask_h, (ds_x, ds_y), budget_bytes,
                expected_sha256=mask_sha256,  # SỬA review ATOM-03
                sidecar_png_sha256=recorded if isinstance(recorded, str) else None,  # SỬA SPEC-01
            )
            # MỚI R2 (F05): the converted patch set supersedes the pre-fix interpretation.
            _mark_downstream_stale(
                mask_path, "converted legacy full-res mask (bounded block-ANY conversion)",
                mask_sha256=mask_sha256,
            )
            return geometry
        raise MaskGeometryError(_legacy_mismatch_message(png_w, png_h, mask_w, mask_h, slide_w, slide_h))

    raise MaskGeometryError(_neither_geometry_message(png_w, png_h, mask_w, mask_h, slide_w, slide_h))


def _read_json_object(path: Path) -> dict[str, Any] | None:
    """# MỚI (P06 R2): small JSON object or None (absent/corrupt/not an object)."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    return value if isinstance(value, dict) else None


def _warn_if_downstream_stale(mask_path: Path, *, generation_fp: str | None = None,
                              gen_sidecar: Path | None = None,
                              mask_sha256: str | None = None) -> None:
    """MỚI: mark downstream lineage stale khi mask geometry/tập patch đổi.

    Chỉ WARN + trỏ tới marker file; KHÔNG xóa old features/patches, KHÔNG
    báo equivalence với output sai.

    SỬA (P06 R2, S6/F10/F09): when the current generation is known, the warning
    is suppressed only if the marker names the current mask digest AND the P07
    generation sidecar already records ``generation_fp`` (outputs were refreshed
    for this generation). Without that information the marker always warns.
    """
    stale_path = mask_path.with_name(mask_path.stem + "_downstream_stale.json")
    if not stale_path.is_file():
        return
    if generation_fp is not None and gen_sidecar is not None and mask_sha256 is not None:
        marker = _read_json_object(stale_path)
        generation = _read_json_object(gen_sidecar) if gen_sidecar.is_file() else None
        if (marker is not None and marker.get("mask_sha256") == mask_sha256
                and generation is not None and generation.get("generation_fp") == generation_fp):
            return
    LOGGER.warning(
        "Downstream lineage stale for mask %s: its marker flags patches/features derived from a "
        "previous mask generation as superseded. Old artifacts are not deleted; re-run 03/04+ "
        "for refreshed outputs.", mask_alias(mask_path.stem),
    )


def load_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Load slide metadata from a manifest CSV file."""
    manifest_file = Path(manifest_path).expanduser().resolve()
    if not manifest_file.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_file}")

    with manifest_file.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def ensure_patch_dir(base_dir: str | Path, slide_id: str) -> Path:
    """Create the patch output directory for a slide."""
    patch_dir = Path(base_dir).expanduser().resolve() / slide_id
    patch_dir.mkdir(parents=True, exist_ok=True)
    return patch_dir


def _load_mask_meta(mask_path: Path) -> dict[str, Any] | None:
    """Read the <slide_id>_mask_meta.json sidecar written by 02_tissue_mask.py, if present.

    SỬA (P06): a sidecar that EXISTS but is malformed/unreadable fails clearly
    (MaskGeometryError) instead of silently falling back to the legacy
    full-res resize (that silent fallback is the wrong-mapping hazard). A
    MISSING sidecar still returns None -> documented legacy path.
    """
    meta_path = mask_path.with_name(mask_path.stem + "_mask_meta.json")
    if not meta_path.exists():
        return None
    alias = mask_alias(mask_path.stem)  # SỬA R2 (F09): no raw path/identifier in errors
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise MaskGeometryError(
            f"Mask metadata sidecar for {alias} exists but is unreadable ({type(exc).__name__}); "
            "regenerate the mask with 02_tissue_mask.py or remove the sidecar to use "
            "the legacy full-res path"
        ) from None
    if not isinstance(meta, dict):
        raise MaskGeometryError(
            f"Mask metadata sidecar for {alias} must be a JSON object, got {type(meta).__name__}"
        )
    return meta


def _preflight_mask_contract(
    mask_path: Path,
    meta: dict[str, Any] | None,
    slide_w: int,
    slide_h: int,
    slide_path: Path,
    channel_report: dict[str, Any] | None,
    *,
    legacy_mask_policy: str = "error",
    budget_bytes: int = _MASK_DECODE_BUDGET_BYTES,
) -> _MaskPreflight:
    """# MỚI (P06 R2, S1-S5): validate the mask bundle WITHOUT decoding pixels.

    Runs before ``file_sha256(slide)``, the P07 generation fingerprint and the
    patch-cache fast path, so a wrong/stale bundle is rejected before the WSI is
    streamed through SHA-256. Checks, in order: PNG IHDR; no sidecar -> legacy
    budget (S3, then WARNING); sidecar geometry + level-0; ``source_fingerprint``
    (S1); ``rgb_policy`` identity vs the reader (S4/C4); then by header class:
    thumbnail space -> decode budget + ``mask_png_sha256`` (S2); legacy full-res
    -> policy ``error`` rejected / ``convert`` preconditions; otherwise rejected.
    Keys absent from a pre-R2 sidecar are accepted with one WARNING, except a
    multichannel-policy source without ``rgb_policy`` (C4). Returns sha256 of
    the mask PNG bytes (reused by the P07 fingerprint; never hashed twice) and
    the header class.
    SỬA (Draft_v3 review SPEC-05/06): a multichannel-policy source never takes the
    no-sidecar path; a no-sidecar PNG above Pillow's decompression-bomb limit is
    rejected here (before the WSI hash) instead of failing later in decode.
    """
    alias = mask_alias(mask_path.stem)
    png_w, png_h = _probe_png_size(mask_path)
    if meta is None:
        if has_conversion_policy(channel_report):
            raise MaskGeometryError(
                f"Mask {alias} has no geometry sidecar but the source pixels depend on a "
                "multichannel RGB policy; regenerate it with 02_tissue_mask.py (mask_space v2)"
            )
        _check_decodable(png_w, png_h, alias)
        needed = _legacy_full_res_bytes(slide_w, slide_h, png_w, png_h,
                                        _mask_decode_bytes_per_px(mask_path))  # SỬA (review MP-01)
        if needed > budget_bytes:
            raise MaskGeometryError(
                f"Mask {alias} has no geometry sidecar and the legacy full-resolution path needs "
                f"~{needed} bytes (budget {budget_bytes}); regenerate it with 02_tissue_mask.py "
                "(mask_space v2)"
            )
        LOGGER.warning(
            "Mask %s has no geometry sidecar: using the legacy full-resolution path without a "
            "geometry contract (within budget).", alias,
        )
        return _MaskPreflight(file_sha256(mask_path), "no_sidecar")

    (mask_w, mask_h), downsample = _validate_mask_meta(meta)
    _validate_level0_geometry(meta, slide_w, slide_h, mask_w, mask_h, downsample)

    if "source_fingerprint" in meta:
        recorded_fp = meta["source_fingerprint"]
        if not isinstance(recorded_fp, str) or recorded_fp != compute_source_fingerprint(slide_path):
            raise MaskGeometryError(
                f"Mask {alias}: sidecar source_fingerprint does not match the current source "
                "(source replaced or rescanned); regenerate with 02_tissue_mask.py --overwrite"
            )
    if "rgb_policy" in meta:
        try:
            same_policy = rgb_policy_identity(meta["rgb_policy"]) == rgb_policy_identity(channel_report)
        except (TypeError, ValueError):
            same_policy = False
        if not same_policy:
            raise MaskGeometryError(
                f"Mask {alias}: sidecar rgb_policy differs from the reader's channel/RGB policy; "
                "regenerate the mask under the current policy (02_tissue_mask.py --overwrite)"
            )
    elif has_conversion_policy(channel_report):
        raise MaskGeometryError(
            f"Mask {alias}: source pixels depend on a multichannel RGB policy but the sidecar "
            "records none; regenerate with 02_tissue_mask.py --overwrite"
        )
    missing = [key for key in ("source_fingerprint", "mask_png_sha256", "rgb_policy") if key not in meta]
    if missing:
        LOGGER.warning(
            "Mask %s sidecar predates contract R2 (missing: %s); accepted without these checks.",
            alias, ", ".join(missing),
        )

    if (png_w, png_h) == (mask_w, mask_h):
        _check_thumbnail_budget(png_w, png_h, budget_bytes)
        mask_sha256 = file_sha256(mask_path)
        if "mask_png_sha256" in meta and meta["mask_png_sha256"] != mask_sha256:
            raise MaskGeometryError(
                f"Mask {alias}: PNG bytes do not match the sidecar mask_png_sha256 (incomplete or "
                "mixed mask bundle); regenerate with 02_tissue_mask.py --overwrite"
            )
        return _MaskPreflight(mask_sha256, "thumbnail")
    if (png_w, png_h) == (slide_w, slide_h):
        if legacy_mask_policy == "error":
            raise MaskGeometryError(_legacy_mismatch_message(png_w, png_h, mask_w, mask_h, slide_w, slide_h))
        if legacy_mask_policy == "convert":
            _check_convertible(slide_w, slide_h, mask_w, mask_h, downsample, budget_bytes)
            _check_decodable(png_w, png_h, alias)  # MỚI (review MP-02)
        elif legacy_mask_policy == "regenerate":
            # MỚI (review MP-03): the regenerated thumbnail (mask_shape) must be decodable
            # within budget BEFORE the WSI hash and before 02 replaces anything.
            _check_thumbnail_budget(mask_w, mask_h, budget_bytes)
        return _MaskPreflight(file_sha256(mask_path), "legacy_full_res")
    raise MaskGeometryError(_neither_geometry_message(png_w, png_h, mask_w, mask_h, slide_w, slide_h))


def _build_integral_image(mask_array: np.ndarray) -> np.ndarray:
    """Summed-area table with a leading zero row/col, so I[y, x] = sum over rows<y, cols<x.

    I has shape (H+1, W+1). Standard integral-image padding: this lets every
    patch-sum query use the same 4-term formula with no edge-casing at y=0/x=0.
    """
    integral = np.zeros((mask_array.shape[0] + 1, mask_array.shape[1] + 1), dtype=np.int64)
    np.cumsum(mask_array, axis=0, out=integral[1:, 1:], dtype=np.int64)
    np.cumsum(integral[1:, 1:], axis=1, out=integral[1:, 1:])
    return integral


def _patch_sum(integral: np.ndarray, y0: int, x0: int, y1: int, x1: int) -> int:
    """Sum of mask_array[y0:y1, x0:x1] via the integral image (O(1) per query)."""
    return int(integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0])


# MỚI: PHIÊN 2 -- tissue-aware spatial pruning (QuadTree trên chỉ số lưới)
#
# Bất biến: các hàm dưới đây KHÔNG tính tissue_ratio và KHÔNG quyết định
# patch nào được giữ. Chúng chỉ trả về một tập hợp ứng viên (x, y) mức
# level-0 để `extract_patches` quét qua, thay vì quét toàn bộ `rows x cols`.
# Công thức tissue_ratio thực tế (integral 4-term / patch_mask.mean()) và
# ngưỡng `tissue_ratio_threshold` vẫn được tính lại y hệt như cũ cho mỗi ứng
# viên, ở đúng nơi cũ trong extract_patches -- quadtree không thay thế phép
# tính đó, chỉ giảm số ô lưới cần chạm tới.
#
# An toàn của phép loại bỏ (pruning criterion): một khối ô lưới bị loại khi
# và chỉ khi block_sum == 0 (tổng pixel mô trong TOÀN BỘ vùng pixel bao
# khối đó bằng 0 tuyệt đối). Vì mask là 0/1 không âm, block_sum == 0 kéo
# theo mọi ô con bên trong khối cũng có tissue_sum == 0 -> tissue_ratio ==
# 0.0 cho mọi ô đó. Điều này CHỈ an toàn bỏ qua nếu ngưỡng > 0 (0.0 <
# threshold => bị loại đúng như logic gốc). Nếu tissue_ratio_threshold <= 0,
# ô có tissue_ratio == 0.0 vẫn được giữ theo logic gốc (`0.0 < 0` là False)
# -- trường hợp này pruning bị TẮT hoàn toàn (xem `use_spatial_pruning`
# trong extract_patches), quét lại toàn bộ rows x cols như hành vi cũ.


@dataclass
class _QuadNode:
    """Một node quadtree trên KHÔNG GIAN CHỈ SỐ LƯỚI (index vào rows/cols),
    không phải toạ độ pixel."""

    r0: int  # chỉ số hàng lưới, inclusive
    r1: int  # chỉ số hàng lưới, exclusive
    c0: int  # chỉ số cột lưới, inclusive
    c1: int  # chỉ số cột lưới, exclusive


def _split_range(a0: int, a1: int) -> list[tuple[int, int]]:
    """Chia [a0, a1) làm đôi; nếu chỉ còn 1 phần tử thì không chia được nữa."""
    if a1 - a0 <= 1:
        return [(a0, a1)]
    mid = a0 + (a1 - a0) // 2
    return [(a0, mid), (mid, a1)]


def _build_tissue_quadtree_candidates(
    rows: list[int],
    cols: list[int],
    size: int,
    block_has_tissue: Callable[[int, int, int, int], bool],
    leaf_cells: int = 16,
) -> set[tuple[int, int]]:
    """Đệ quy quadtree (4 nhánh: chia cả 2 chiều hàng/cột) để loại các khối ô
    lưới toàn nền trắng mà KHÔNG cần kiểm tra riêng từng ô trong khối đó.

    ``block_has_tissue(x0, y0, x1, y1) -> bool`` nhận một hộp pixel mức
    level-0 (bao trọn một khối ô lưới) và trả True nếu khối đó CÓ THỂ chứa
    >=1 pixel mô (tổng > 0), False nếu chắc chắn toàn nền trắng (tổng == 0).
    Caller tự chọn cách kiểm tra rẻ nhất cho mask của mình:
      * thumbnail path: ``_patch_sum(integral, ...) > 0`` (mask nhỏ, integral
        image nhỏ, an toàn RAM).
      * legacy path: ``mask_array[y0:y1, x0:x1].any()`` trực tiếp trên mảng
        mask đã có sẵn (KHÔNG build thêm integral image ở độ phân giải full
        slide -- một mask gigapixel có thể khiến integral int64 tốn hàng GB,
        vi phạm bất biến chống OOM của dự án).

    Trả về tập (x, y) mức level-0 (góc trên-trái mỗi ô lưới, trùng giá trị
    trong ``rows``/``cols``) là ứng viên CÓ THỂ có mô. Ô nằm trong một khối
    đã xác định là toàn nền trắng sẽ không xuất hiện trong tập trả về.
    """
    n_rows, n_cols = len(rows), len(cols)
    if n_rows == 0 or n_cols == 0:
        return set()

    candidates: set[tuple[int, int]] = set()
    stack: list[_QuadNode] = [_QuadNode(0, n_rows, 0, n_cols)]

    while stack:
        node = stack.pop()
        if node.r1 <= node.r0 or node.c1 <= node.c0:
            continue

        # Hộp pixel level-0 bao trọn khối ô lưới [r0,r1) x [c0,c1) này.
        x0, y0 = cols[node.c0], rows[node.r0]
        x1, y1 = cols[node.c1 - 1] + size, rows[node.r1 - 1] + size

        if not block_has_tissue(x0, y0, x1, y1):
            continue  # toàn khối là nền trắng -- loại thẳng, không đệ quy tiếp

        n_cells = (node.r1 - node.r0) * (node.c1 - node.c0)
        if n_cells <= leaf_cells:
            # Khối đủ nhỏ và có >=1 pixel mô đâu đó bên trong: liệt kê từng ô
            # làm ứng viên. tissue_ratio chính xác của mỗi ô để lại cho
            # extract_patches tính (không tính lại ở đây).
            for ri in range(node.r0, node.r1):
                for ci in range(node.c0, node.c1):
                    candidates.add((cols[ci], rows[ri]))
            continue

        for r_lo, r_hi in _split_range(node.r0, node.r1):
            for c_lo, c_hi in _split_range(node.c0, node.c1):
                stack.append(_QuadNode(r_lo, r_hi, c_lo, c_hi))

    return candidates


# ---------------------------------------------------------------------------
# SỬA (P20): giữ partition band P07, duyệt từng hàng bằng stack logarithmic.
# Không gom set/sorted cả band: memory không còn tăng theo số cột.
#
# Pruning criterion giữ nguyên: `_build_tissue_quadtree_candidates` chỉ loại
# khối block_sum == 0; tissue_ratio + ngưỡng vẫn được tính lại y hệt cho mỗi
# ứng viên trong extract_patches. Kept-cell set của quadtree band-local là
# superset của quadtree toàn slide (prune yếu hơn tại biên band) nhưng tập
# PATCH CUỐI (sau ngưỡng tissue_ratio) GIỐNG HỆT no-pruning — an toàn.
# ---------------------------------------------------------------------------

_SCAN_BAND_ROWS = 64


def _iter_scan_cells(
    rows: Sequence[int],
    cols: Sequence[int],
    size: int,
    block_has_tissue: Callable[[int, int, int, int], bool] | None,
    use_pruning: bool,
    leaf_cells: int = 16,
) -> Iterator[tuple[int, int]]:
    """# SỬA (P20): ordered scan without band-wide candidate materialization.

    ``block_has_tissue`` None => không pruning (quét toàn bộ ô trong band, y
    hệt hành vi cũ). ``size`` chỉ dùng bởi callback quadtree (hộp pixel).
    """
    if use_pruning and block_has_tissue is not None:
        yield from iter_python_candidates(rows, cols, size, block_has_tissue,
                                          leaf_cells, _SCAN_BAND_ROWS)
    else:
        for y in rows:
            for x in cols:
                yield (x, y)


def extract_patches(
    slide_path: str | Path,
    mask_path: str | Path,
    patch_dir: str | Path,
    slide_id: str,
    size: int = 256,
    tissue_ratio_threshold: float = 0.25,
    overwrite: bool = False,
    patch_id_mode: str = "counter",
    use_spatial_pruning: bool = False,
    quadtree_leaf_cells: int = 16,
    legacy_mask_policy: str = "error",
    validate_cache: bool = False,
    *,
    engine: str = "auto",
    spatial_backend: BackendRouter | None = None,
    spatial_page_cells: int = 4096,
    spatial_report: dict[str, Any] | None = None,
    mask_budget_bytes: int | None = None,
    published_manifests: Sequence[str | Path] = (),  # MỚI P07 Draft_v3 (review I1)
    prior_publications: Sequence[str | Path] = (),  # MỚI Draft_v3 round 3 (RC2-02/04)
) -> list[dict[str, Any]]:
    """Extract tissue patches from an image using a tissue mask.

    Reads the slide through SlideReader (OpenSlide when available, falling
    back to PIL) so only one patch's worth of pixels is in RAM at a time,
    instead of the whole WSI (a real slide can be 500M+ pixels, ~1.6 GB just
    for the RGB array).

    Mask handling has three paths (SỬA P06 -- geometry resolved BEFORE any
    decode/np.array/SAT via PNG header + sidecar checks):

    * **Thumbnail path** (preferred): if ``<mask>_mask_meta.json`` exists and
      the PNG header shape equals the sidecar ``mask_shape`` (mask_space v2
      written by the fixed 02_tissue_mask.py), the mask PNG is read at its
      native thumbnail resolution -- never resized to the full slide size.
      Tissue-ratio per patch is computed with an integral image (summed-area
      table) over the thumbnail mask, mapping each patch's level-0 pixel
      bounds to thumbnail-mask coordinates via the recorded downsample
      factor with the documented rounding convention
      (``int(round(v / ds))``, clamped to mask bounds).
    * **Legacy mismatch** (known-bad combination): if the PNG header is
      full-resolution while the sidecar claims a thumbnail ``mask_shape``,
      the pre-fix 02 output is detected and -- by default -- raises
      ``MaskGeometryError`` instead of silently mis-mapping. Opt-in
      ``legacy_mask_policy="convert"`` performs a bounded, provable
      block-ANY conversion (exact integer downsample only); ``"regenerate"``
      re-runs 02 (mask_space v2). Detection is header-only: the full mask is
      never allocated just to identify it.
    * **Legacy path** (backward compatible): if no sidecar metadata is found
      (masks produced by an older 02_tissue_mask.py, or a mask supplied by
      hand), the mask is resized to the full slide resolution exactly as
      before, so nothing already on disk breaks. SỬA (P06 R2, S3): only when
      the estimated peak (``_legacy_full_res_bytes``) fits ``mask_budget_bytes``
      (default ``_MASK_DECODE_BUDGET_BYTES``); otherwise ``MaskGeometryError``
      before any resize. A WARNING records that no geometry contract applies.

    SỬA (P06 R2, S5/F08): the whole mask contract (IHDR, sidecar, level-0,
    source fingerprint, PNG digest, RGB policy, budgets) is checked by
    ``_preflight_mask_contract`` BEFORE ``file_sha256(slide)``, the P07
    generation fingerprint and the cache fast path; nothing is decoded first.

    Downstream lineage: if a ``<stem>_downstream_stale.json`` marker exists
    next to the mask (written by 02 when contracted geometry changed), a
    warning is logged; old artifacts are never deleted. SỬA (P06 R2, S6): the
    warning stops once this slide's outputs were refreshed for the marker's
    mask generation.

    ``patch_id_mode``:
      * ``"counter"`` (default): ``{slide_id}_{counter:04d}`` -- identical to
        every prior version of this script.
      * ``"coords"``: ``{slide_id}_x{x:09d}_y{y:09d}`` -- deterministic,
        collision-free across reruns/parallel workers, and directly
        recoverable to a slide position. Opt-in only.

    ``legacy_mask_policy``: ``"error"`` (default -- no silent wrong
    mapping), ``"convert"``, or ``"regenerate"``; see above.

    ``use_spatial_pruning`` (default ``False`` -- opt-in, old behavior is
    default): when ``True`` and ``tissue_ratio_threshold > 0``, a QuadTree
    over the grid-index space is used to discard whole blocks of grid cells
    whose underlying mask region has zero tissue pixels, before the
    per-cell ``tissue_ratio`` check runs. This changes *which cells are
    visited*, never the ``tissue_ratio`` formula or the threshold
    comparison itself -- see ``_build_tissue_quadtree_candidates`` for the
    safety argument. Disabled automatically (falls back to scanning every
    grid cell, identical to prior versions) when
    ``tissue_ratio_threshold <= 0``, since a 0-tissue cell can still pass
    that threshold and the zero-sum pruning criterion is not safe there.
    ``quadtree_leaf_cells`` bounds recursion depth (stop subdividing once a
    non-empty block has this many cells or fewer).

    ``published_manifests`` (MỚI P07 Draft_v3, review I1): committed manifests that may
    reference this slide's JPEGs (the caller's per-slide partial and cohort output).
    Before the first JPEG of a slide with committed state (generation sidecar/partial)
    or an existing target JPEG/proof is (re)written, each one is renamed to
    ``<name>.invalidated``; nothing is deleted. A JPEG without a provenance file is
    moved to ``.unproven_patches/`` (kept, reported) before its regeneration.
    Invariant: no committed manifest row points to bytes of a different tuple.
    ``prior_publications`` (SỬA round 3): manifests already known to hold THIS slide's rows
    (the caller's per-slide partial, a registry mirror kept outside the patch directory).
    Their existence -- like the generation sidecar, the internal partial or an entry of the
    anchored per-slide registry -- marks committed state; a merely existing cohort output
    does not (a fresh slide never takes a valid cohort output offline). All of them, plus
    ``published_manifests``, are registered and invalidated together.
    """
    # MỚI P20: runtime diagnostics never affect scientific generation identity.
    if engine not in {"auto", "python", "cpp"}:
        raise ValueError("engine must be auto, python, or cpp")
    if size < 1 or quadtree_leaf_cells < 1 or not 1 <= spatial_page_cells <= 65536:
        raise ValueError("invalid patch size or spatial page/leaf limit")
    execution = spatial_report if spatial_report is not None else {}
    execution.clear()
    execution.update(backend="not-invoked", reason="pruning disabled or threshold not positive",
                     native_calls=0, native_pages=0, candidate_cells=0, page_high_water=0)
    if patch_id_mode not in ("counter", "coords"):
        raise ValueError(f"patch_id_mode must be 'counter' or 'coords', got {patch_id_mode!r}")
    # MỚI P07 Draft_v3 (re-review RC-07): one path is not a sequence of manifests.
    for manifests in (published_manifests, prior_publications):
        if isinstance(manifests, (str, bytes, os.PathLike)):
            raise TypeError("published_manifests/prior_publications must be sequences of paths, "
                            "not a single path")
    if legacy_mask_policy not in ("error", "convert", "regenerate"):
        raise ValueError(
            f"legacy_mask_policy must be 'error', 'convert' or 'regenerate', got {legacy_mask_policy!r}"
        )
    # MỚI R2 (S3): one decode budget for the thumbnail, convert and no-sidecar paths.
    mask_budget = _MASK_DECODE_BUDGET_BYTES if mask_budget_bytes is None else mask_budget_bytes
    if isinstance(mask_budget, bool) or not isinstance(mask_budget, int) or mask_budget <= 0:
        raise ValueError("mask_budget_bytes must be a positive int")

    slide_file = Path(slide_path).expanduser().resolve()
    mask_file = Path(mask_path).expanduser().resolve()
    patch_output_dir = Path(patch_dir).expanduser().resolve()

    # MỚI (Draft_v3 review IP-02/03): no raw path/identifier leaves the mask-contract section.
    mask_contract_errors = (mask_alias(mask_file.stem), slide_file, mask_file, slide_id)
    with redacted_errors(*mask_contract_errors, trusted=(MaskGeometryError,)):
        if not slide_file.exists():
            raise FileNotFoundError(f"Slide not found: {slide_file}")
        if not mask_file.exists():
            # SỬA R2 (S2/F09): an incomplete bundle (sidecar without PNG) fails here; alias only.
            raise FileNotFoundError(f"Mask not found for {mask_alias(mask_file.stem)}")

        # SỬA R2 (S5/F08): mask contract preflight (header/metadata only, no pixel
        # decode) BEFORE the full-WSI SHA-256, the P07 fingerprint and the fast path.
        with SlideReader(slide_file) as preflight_reader:
            slide_w, slide_h = preflight_reader.width, preflight_reader.height
            channel_report = preflight_reader.capability_report().get("channel_policy")
        mask_meta = _load_mask_meta(mask_file)
        preflight = _preflight_mask_contract(
            mask_file, mask_meta, slide_w, slide_h, slide_file, channel_report,
            legacy_mask_policy=legacy_mask_policy, budget_bytes=mask_budget,
        )
        mask_sha256 = preflight.mask_sha256
        # SỬA (Draft_v3 review SPEC-07): a pre-fix legacy pair converted by an older 03 may
        # be a validated cache hit; record the convert marker before the fast path. An R2
        # sidecar next to a full-res PNG is first proven by the conversion itself.
        if (preflight.mask_class == "legacy_full_res" and legacy_mask_policy == "convert"
                and "mask_png_sha256" not in mask_meta):
            _mark_downstream_stale(mask_file, "converted legacy full-res mask (bounded block-ANY conversion)",
                                   mask_sha256=mask_sha256)
        source_role = _source_role(slide_file)  # MỚI P07 Draft_v3 (review I13)

    alias = mask_alias(slide_id)  # MỚI P07 Draft_v3 (review I8): no raw slide_id in logs
    published = _unique_paths(Path(path).expanduser().resolve() for path in published_manifests)
    # MỚI (re-review RC-01/RK-01): manifests published by earlier runs (any --output).
    registry = _publication_registry(patch_output_dir, slide_id)
    registered = _read_publication_registry(registry, alias)
    prior = _unique_paths(path for path in (Path(item).expanduser().resolve() for item in prior_publications)
                          if _manifest_entry_ok(path))
    slide_publications = _unique_paths((*registered, *prior))  # known to hold this slide's rows
    invalidation_targets = _unique_paths((*published, *slide_publications))
    to_register = _unique_paths((*slide_publications, *published))
    gen_sidecar = patch_output_dir / f".{slide_id}_patch_generation.json"
    partial_csv = patch_output_dir / f".{slide_id}_partial.csv"

    # SỬA P07: provenance fingerprint — bao source identity/content (SHA256 nội
    # dung WSI: đổi bytes cùng path/size phải đổi fp), mask/config, page/level,
    # crop size + grid policy, encoding + pillow version. Source hash tính MỘT
    # lần mỗi run và truyền vào fingerprint để không hash lại WSI hai lần.
    source_sha256 = file_sha256(slide_file)
    pre_fp = _patch_generation_fingerprint(
        slide_file, mask_file, size, tissue_ratio_threshold, patch_id_mode,
        legacy_mask_policy=legacy_mask_policy, source_sha256=source_sha256,
        mask_sha256=mask_sha256,  # SỬA R2 (S5): digest from the preflight, same JSON content
    )
    # SỬA R2 (S6): warn only while outputs are not yet refreshed for this generation.
    _warn_if_downstream_stale(mask_file, generation_fp=pre_fp, gen_sidecar=gen_sidecar,
                              mask_sha256=mask_sha256)

    # Fast-path: generation fingerprint matches AND partial CSV exists AND
    # integrity verified — return cached rows without re-extracting.
    # SỬA P07: fast-path CHỈ khi validate_cache=False (validate_cache=True phải
    # full-decode từng JPEG cached, không được short-circuit qua sidecar);
    # SỬA P07: row count is not an integrity proof. Bind the partial bytes to
    # the generation, then check each row's mapping and JPEG stat proof without
    # decoding unchanged patches. Older sidecars fall through to revalidation.
    if not overwrite and not validate_cache and gen_sidecar.exists() and partial_csv.exists():
        try:
            with gen_sidecar.open("r", encoding="utf-8") as fh:
                prev = json.load(fh)
            if (isinstance(prev, dict) and prev.get("generation_fp") == pre_fp
                    and prev.get("partial_sha256") == file_sha256(partial_csv)):
                expected_count = prev.get("patch_count")
                n_rows = 0
                integrity_ok = True
                try:
                    for row in _RowStream(partial_csv, 0):
                        # SỬA P07 Draft_v3 (review I3/PB-004): a cached row must name this job's
                        # own <patch_dir>/<patch_id>.jpg, as a fresh run would; (I13) and carry
                        # the current source_role. Otherwise the proof-gated slow path refreshes.
                        own_path = patch_output_dir / f"{row['patch_id']}.jpg"
                        if (row.get("generation_fp") != pre_fp
                                or row.get("slide_id") != slide_id
                                or row.get("source_role") != source_role
                                or os.path.normcase(row["path"]) != os.path.normcase(str(own_path))
                                or not _patch_provenance_matches(Path(row["path"]), row)):
                            integrity_ok = False
                            break
                        n_rows += 1
                except (csv.Error, OSError, UnicodeDecodeError, ValueError, KeyError, TypeError):
                    integrity_ok = False
                if integrity_ok and type(expected_count) is int and n_rows == expected_count:
                    execution.update(backend="not-invoked", reason="validated patch cache hit")
                    if published or prior:  # MỚI (RC-01; round 3: anchored registry)
                        _write_publication_registry(registry, slide_id, to_register, alias)
                    LOGGER.info(
                        "Slide %s: generation fingerprint unchanged (%s…), reusing cached patches",
                        alias, pre_fp[:12],
                    )
                    return _RowStream(partial_csv, n_rows)
                LOGGER.warning(
                    "Slide %s: cached partial manifest not reusable (%s row(s) verified vs %s recorded), "
                    "revalidating", alias, n_rows, expected_count,
                )
        except (json.JSONDecodeError, OSError) as exc:
            LOGGER.warning(
                "Slide %s: corrupt generation sidecar (%s), re-extracting", alias, type(exc).__name__,
            )
    elif not overwrite and gen_sidecar.exists():
        # Sidecar exists but fingerprint changed — warn and re-extract.
        LOGGER.info(
            "Slide %s: generation fingerprint changed, re-extracting all patches",
            alias,
        )

    # MỚI P07 Draft_v3 (review I1): committed state of this slide before any write.
    # SỬA (re-review RC-01/RK-01): an existing manifest known to hold this slide's rows also
    # counts, even when the patch directory (and its dot-files) was deleted externally.
    prior_state = (gen_sidecar.exists() or partial_csv.exists()
                   or any(path.is_file() for path in slide_publications))  # SỬA round 3 (RC2-04)
    progress = {"reused": 0, "written": 0, "unproven": 0, "invalidated": False}

    # SỬA P07: streaming manifest writer — bounded memory, one row at a time.
    writer = _StreamingManifestWriter(partial_csv, PATCH_MANIFEST_FIELDS_V2)

    def _emit_patch(row: dict[str, Any], patch_path: Path, reader: SlideReader, x: int, y: int) -> None:
        """# SỬA P07 Draft_v3: one reuse/write path for the thumbnail and legacy branches.

        Order per patch is unchanged (proof gate -> read -> atomic JPEG -> proof -> row);
        new: invalidate committed manifests before the first rewrite (I1), keep a JPEG
        without proof (I1/I9) and count instead of logging each patch (I8).
        """
        # SỬA P07: provenance gate TRƯỚC reuse — JPEG chỉ reuse khi sidecar provenance
        # khớp generation_fp + patch_id/x/y/level/size và stat proof; JPEG không có
        # chứng cứ -> regenerate, KHÔNG reuse bytes cũ.
        if _reusable_jpeg(patch_path, row, overwrite, validate_cache):
            writer.write_row(row)
            progress["reused"] += 1
            return
        # SỬA (re-review RC-03): a proof naming this exact tuple means the rewrite yields the
        # same tuple's bytes; manifests referencing the path stay consistent.
        if not progress["invalidated"] and not _proof_names_tuple(patch_path, row) and (
                prior_state or patch_path.exists() or _provenance_path(patch_path).exists()):
            _invalidate_published_manifests(invalidation_targets, alias)
            progress["invalidated"] = True
        if _preserve_unproven_jpeg(patch_path):
            progress["unproven"] += 1
        patch_image_pil = reader.read_patch(x, y, size)
        _atomic_save_jpeg(patch_image_pil, patch_path)
        # MỚI P07: sidecar provenance ghi CHỈ SAU khi JPEG final đã decode-validate
        # (atomic pair); crash giữa JPEG và sidecar -> patch re-extract ở run sau.
        _write_patch_provenance(patch_path, _prov_record(row, patch_path))
        writer.write_row(row)
        progress["written"] += 1

    try:
      with SlideReader(slide_file) as reader:
        slide_w, slide_h = reader.width, reader.height

        # SỬA P20: axes are constant-space ranges, including empty grids.
        rows = range(0, slide_h - size + 1, size)
        cols = range(0, slide_w - size + 1, size)

        patch_counter = 0

        # SỬA P07: generation_fp mặc định = pre_fp (mask file không đổi trong
        # run); nhánh thumbnail tính lại CHỈ khi regeneration đã ghi đè mask.
        generation_fp = pre_fp

        if mask_meta is not None:
            # --- thumbnail path: geometry resolved BEFORE decode (P06) ---
            # SỬA: PNG header + sidecar đã được kiểm qua _resolve_mask_geometry
            # TRƯỚC decode/np.array/SAT. mask_array giờ có shape ĐÚNG mask_shape
            # sidecar (thumbnail space), nên mapping level-0 -> mask coords
            # qua downsample là đúng (trước FIX, mảng full-res bị index bằng
            # toạ độ thumbnail -> silent wrong mapping).
            with redacted_errors(*mask_contract_errors, trusted=(MaskGeometryError,)):  # MỚI (review IP-03)
                geom = _resolve_mask_geometry(
                    mask_file, mask_meta, slide_w, slide_h, slide_file,
                    legacy_mask_policy=legacy_mask_policy,
                    budget_bytes=mask_budget, mask_sha256=mask_sha256,  # SỬA R2 (S3/F05)
                )
            mask_array = geom.mask_array
            mask_h, mask_w = geom.mask_h, geom.mask_w
            downsample_x, downsample_y = geom.downsample
            integral = _build_integral_image(mask_array)

            # SỬA P07: regeneration GHI ĐÈ mask content trên đĩa -> fingerprint
            # phải tính lại (mask_sha256 mới) để gen sidecar/rows/provenance
            # phản ánh đúng generation thực sự dùng. convert/không-regen giữ
            # pre_fp (mask file không đổi).
            if geom.regenerated:
                generation_fp = _patch_generation_fingerprint(
                    slide_file, mask_file, size, tissue_ratio_threshold,
                    patch_id_mode, legacy_mask_policy=legacy_mask_policy,
                    source_sha256=source_sha256,
                )

            # MỚI: quadtree pre-filter (chỉ đổi TẬP ô được quét, không đổi
            # công thức tissue_ratio bên trong vòng lặp bên dưới). Mask ở
            # đây đã ở độ phân giải thumbnail (nhỏ) nên dùng lại `integral`
            # đã build sẵn -- không tốn thêm RAM đáng kể.
            if use_spatial_pruning and tissue_ratio_threshold > 0:

                def _thumb_block_has_tissue(
                    x0: int, y0: int, x1: int, y1: int,
                    _dx: float = downsample_x, _dy: float = downsample_y,
                ) -> bool:
                    mx0 = max(0, int(round(x0 / _dx)))
                    my0 = max(0, int(round(y0 / _dy)))
                    mx1 = min(mask_w, int(round(x1 / _dx)))
                    my1 = min(mask_h, int(round(y1 / _dy)))
                    if mx1 <= mx0 or my1 <= my0:
                        return False
                    return _patch_sum(integral, my0, mx0, my1, mx1) > 0

                # SỬA P07: generator band-chunked — KHÔNG materialize toàn bộ
                # ô lưới/candidates vào RAM (trước đây: sorted(set) materialize).
                scan_cells = iter_grid_candidates(
                    rows, cols, size, _thumb_block_has_tissue,
                    integral=integral, downsample=(downsample_x, downsample_y),
                    leaf_cells=quadtree_leaf_cells, band_rows=_SCAN_BAND_ROWS,
                    page_cells=spatial_page_cells, engine=engine,
                    backend=spatial_backend, report=execution,
                )
                LOGGER.info(
                    "Slide %s (thumbnail path): quadtree pruning enabled "
                    "(band-chunked %d row(s)/band, bounded memory)",
                    alias, _SCAN_BAND_ROWS,  # SỬA Draft_v3 (review I8)
                )
            else:
                # SỬA P07: generator thay list comprehension — streaming, thứ tự
                # row-major GIỐNG HỆT cũ nên patch_id counter không đổi.
                scan_cells = _iter_scan_cells(rows, cols, size, None, use_pruning=False)

            for x, y in scan_cells:
                # Map this level-0 patch's bounds onto the thumbnail-mask lattice.
                mx0 = int(round(x / downsample_x))
                my0 = int(round(y / downsample_y))
                mx1 = int(round((x + size) / downsample_x))
                my1 = int(round((y + size) / downsample_y))
                mx0, my0 = max(0, mx0), max(0, my0)
                mx1, my1 = min(mask_w, mx1), min(mask_h, my1)
                if mx1 <= mx0 or my1 <= my0:
                    continue

                cell_pixels = (mx1 - mx0) * (my1 - my0)
                tissue_sum = _patch_sum(integral, my0, mx0, my1, mx1)
                tissue_ratio = tissue_sum / cell_pixels if cell_pixels else 0.0
                if tissue_ratio < tissue_ratio_threshold:
                    continue

                patch_counter += 1
                patch_id = (
                    f"{slide_id}_{patch_counter:04d}" if patch_id_mode == "counter"
                    else f"{slide_id}_x{x:09d}_y{y:09d}"
                )
                patch_path = patch_output_dir / f"{patch_id}.jpg"

                _row = {
                    "patch_id": patch_id, "slide_id": slide_id, "x": x, "y": y,
                    "level": 0, "size": size, "tissue_ratio": round(tissue_ratio, 4),
                    "path": str(patch_path),
                    "page": "", "source_role": source_role,  # SỬA Draft_v3 (review I13)
                    "generation_fp": generation_fp,
                }
                _emit_patch(_row, patch_path, reader, x, y)  # SỬA P07 Draft_v3
        else:
            # --- legacy path: resize mask to full slide resolution (backward compatible) ---
            try:  # SỬA (Draft_v3 review SPEC-06): clear error instead of a raw decode traceback
                mask = Image.open(mask_file).convert("L")
            except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
                raise MaskGeometryError(
                    f"Mask PNG for {mask_alias(mask_file.stem)} could not be decoded "
                    f"({type(exc).__name__}); regenerate it with 02_tissue_mask.py (mask_space v2)"
                ) from None
            mask_w, mask_h = mask.size
            if (slide_w, slide_h) != (mask_w, mask_h):
                mask = mask.resize((slide_w, slide_h), Image.NEAREST)
            mask_array = np.array(mask) > 0
            mask.close()

            # MỚI: quadtree pre-filter cho legacy path. KHÔNG build integral
            # image ở độ phân giải full-slide (có thể tốn hàng GB cho một
            # WSI gigapixel) -- dùng `.any()` trực tiếp trên view (không
            # copy) của `mask_array` đã có sẵn trong RAM.
            if use_spatial_pruning and tissue_ratio_threshold > 0:

                def _legacy_block_has_tissue(
                    x0: int, y0: int, x1: int, y1: int,
                    _mh: int = mask_array.shape[0], _mw: int = mask_array.shape[1],
                ) -> bool:
                    yy0, yy1 = max(0, y0), min(_mh, y1)
                    xx0, xx1 = max(0, x0), min(_mw, x1)
                    if yy1 <= yy0 or xx1 <= xx0:
                        return False
                    return bool(mask_array[yy0:yy1, xx0:xx1].any())

                # SỬA P07: generator band-chunked — KHÔNG materialize toàn bộ
                # ô lưới/candidates vào RAM (trước đây: sorted(set) materialize).
                scan_cells = iter_grid_candidates(
                    rows, cols, size, _legacy_block_has_tissue,
                    leaf_cells=quadtree_leaf_cells, band_rows=_SCAN_BAND_ROWS,
                    page_cells=spatial_page_cells, engine=engine,
                    backend=spatial_backend, report=execution,
                )
                LOGGER.info(
                    "Slide %s (legacy path): quadtree pruning enabled "
                    "(band-chunked %d row(s)/band, bounded memory)",
                    alias, _SCAN_BAND_ROWS,  # SỬA Draft_v3 (review I8)
                )
            else:
                # SỬA P07: generator thay list comprehension — streaming, thứ tự
                # row-major GIỐNG HỆT cũ nên patch_id counter không đổi.
                scan_cells = _iter_scan_cells(rows, cols, size, None, use_pruning=False)

            for x, y in scan_cells:
                patch_mask = mask_array[y : y + size, x : x + size]
                if patch_mask.shape[0] != size or patch_mask.shape[1] != size:
                    continue

                tissue_ratio = float(patch_mask.mean())
                if tissue_ratio < tissue_ratio_threshold:
                    continue

                patch_counter += 1
                patch_id = (
                    f"{slide_id}_{patch_counter:04d}" if patch_id_mode == "counter"
                    else f"{slide_id}_x{x:09d}_y{y:09d}"
                )
                patch_path = patch_output_dir / f"{patch_id}.jpg"

                _row = {
                    "patch_id": patch_id, "slide_id": slide_id, "x": x, "y": y,
                    "level": 0, "size": size, "tissue_ratio": round(tissue_ratio, 4),
                    "path": str(patch_path),
                    "page": "", "source_role": source_role,  # SỬA Draft_v3 (review I13)
                    "generation_fp": generation_fp,
                }
                _emit_patch(_row, patch_path, reader, x, y)  # SỬA P07 Draft_v3

      # end of `with SlideReader`
      writer.commit()
    except BaseException:
        writer.abort()
        raise

    # SỬA P07: write generation sidecar atomically so future runs can
    # detect stale cache.
    _gen_expected = file_sha256(gen_sidecar) if gen_sidecar.exists() else None
    atomic_write_json(gen_sidecar, {
        "slide_id": slide_id,
        "generation_fp": generation_fp,
        "patch_count": writer.count,
        # MỚI P07: optional proof for exact committed row bytes and order.
        "partial_sha256": file_sha256(partial_csv),
        "spatial_execution": execution,  # MỚI P20: optional runtime provenance.
    }, expected_sha256=_gen_expected)
    if published or prior:  # MỚI (re-review RC-01; round 3: anchored registry)
        _write_publication_registry(registry, slide_id, to_register, alias)
    # SỬA P07 Draft_v3 (review I8/I9): one aggregated record per slide, alias only.
    if progress["unproven"]:
        LOGGER.warning(
            "Slide %s: %d existing JPEG(s) had no provenance proof for their current bytes (legacy, "
            "modified, damaged or an interrupted write); kept under %s/ (not deleted) and regenerated "
            "with provenance for generation %s…", alias, progress["unproven"],
            _UNPROVEN_DIR, generation_fp[:12],
        )
    LOGGER.info(
        "Slide %s: %d patch(es) (%d reused with matching provenance, %d written), generation_fp=%s…",
        alias, writer.count, progress["reused"], progress["written"], generation_fp[:12],
    )
    # SỬA P07: trả disk-backed row stream (một row trong RAM), KHÔNG
    # materialize toàn bộ patch rows vào list như trước đây.
    return _RowStream(partial_csv, writer.count)


def write_patch_manifest(output_path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write patch metadata to a CSV manifest (atomic, bounded memory).

    # SỬA (P07): ghi qua `_StreamingManifestWriter` nội bộ — buffer một row tại
    một thời điểm, duplicate patch_id detection default ON, manifest chỉ commit
    khi mọi row valid; exception -> abort (tmp cleaned), không partial committed.
    Nhận Iterable (iterator/disk-backed stream được).
    """
    output_file = Path(output_path).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    writer = _StreamingManifestWriter(output_file, PATCH_MANIFEST_FIELDS_V2)
    try:
        for row in rows:
            writer.write_row(row)
        writer.commit()
    except BaseException:
        writer.abort()
        raise


def _check_slide_id_collisions(slide_ids: Iterable[str]) -> None:
    """# MỚI P07 Draft_v3 (review I6): distinct IDs must not share one output name."""
    seen: set[str] = set()
    for slide_id in slide_ids:
        key = _slide_id_key(slide_id)
        if key in seen:
            raise ValueError(
                f"slide_id collision for {mask_alias(slide_id)}: two cohort slides map to the same "
                "patch directory/partial manifest (case/Unicode-insensitive)"
            )
        seen.add(key)


def _cohort_slide_ids(rows: Iterable[dict[str, Any]]) -> list[str]:
    """# MỚI P07 Draft_v3 (review I4/I6): ordered unique cohort of processable rows.

    Rows without slide_id/wsi_path are skipped exactly as ``_main`` skips them. Two rows
    whose slide_id differ only by case/Unicode normalization, or one slide_id with two
    sources, would silently overwrite each other's patches/partial -> ValueError before
    any slide is processed. Exact duplicate rows keep legacy behaviour.
    """
    sources: dict[str, tuple[str, str]] = {}
    ordered: list[str] = []
    for row in rows:
        slide_id, wsi_path = row.get("slide_id"), row.get("wsi_path")
        if not slide_id or not wsi_path:
            continue
        key = _slide_id_key(slide_id)
        # SỬA (re-review RC-04): one source spelled two ways (relative/absolute, / vs \) is the
        # same file for extract_patches, which resolves the path the same way.
        source = os.path.normcase(str(Path(wsi_path).expanduser().resolve()))
        prior = sources.get(key)
        if prior is None:
            sources[key] = (slide_id, source)
            ordered.append(slide_id)
        elif prior != (slide_id, source):
            raise ValueError(
                f"slide_id collision for {mask_alias(slide_id)}: another manifest row maps to the same "
                "patch directory/partial manifest (case/Unicode-insensitive or a different source)"
            )
    return ordered


def merge_partial_manifests(partial_dir: str | Path, output_path: str | Path,
                            slide_ids: Iterable[str] | None = None) -> int:
    """Merge every data/manifests/patches_by_slide/<slide_id>.csv into the final manifest.

    SỬA P07: streaming merge — one row at a time via iter_read_csv + atomic_write_csv.
    Replaces the old all_rows.extend(list(...)) pattern that loaded every row into RAM.
    Returns the number of rows written.

    SỬA P07 Draft_v3 (review I4/PB-010): ``slide_ids`` scopes the merge to the run's cohort:
    only ``<partial_dir>/<slide_id>.csv`` of those slides, in the legacy order (sorted partial
    paths, as the original glob merge); a missing partial or a row of another slide fails
    before publication. ``None`` keeps the legacy unscoped merge (WARNING).
    SỬA (review I2): publication is the P03 compare-and-swap over the existing output
    (create-only when absent), so a complete rerun replaces it instead of failing.
    Row bytes/order and CSV formatting are unchanged for the same cohort partials.
    """
    base = Path(partial_dir).expanduser().resolve()
    count = 0
    if slide_ids is None:
        LOGGER.warning("Merging every partial manifest without a cohort scope (legacy behaviour)")
        sources: list[tuple[Path, str | None]] = (
            [(path, None) for path in sorted(base.glob("*.csv"))] if base.exists() else [])
    else:
        cohort = list(dict.fromkeys(slide_ids))
        _check_slide_id_collisions(cohort)
        sources = sorted(((base / f"{slide_id}.csv", slide_id) for slide_id in cohort),
                         key=lambda item: item[0])
        missing = [slide for path, slide in sources if not path.is_file()]
        if missing:
            shown = ", ".join(mask_alias(slide) for slide in missing[:5])  # SỬA (re-review RK-07)
            raise FileNotFoundError(
                f"Partial manifest missing for {len(missing)} cohort slide(s) ({shown}"
                f"{', …' if len(missing) > 5 else ''}); rerun stage 03 for them")

    def _stream_all() -> Iterator[dict[str, Any]]:
        nonlocal count
        for csv_path, expected in sources:
            for row in iter_read_csv(csv_path):
                if expected is not None and row.get("slide_id") != expected:
                    raise ValueError(
                        f"Partial manifest of {mask_alias(expected)} contains rows of another slide")
                count += 1
                yield row

    out = Path(output_path).expanduser().resolve()
    # SỬA (re-review RC-09/RK-07): an empty cohort never replaces an existing output.
    if slide_ids is not None and not sources and out.is_file():
        raise ValueError("Empty cohort: refusing to replace the existing patch manifest with a header-only file")
    out.parent.mkdir(parents=True, exist_ok=True)
    current = file_sha256(out) if out.is_file() else None  # SỬA Draft_v3 (review I2): CAS revision
    atomic_write_csv(out, _stream_all(), fieldnames=PATCH_MANIFEST_FIELDS_V2, expected_sha256=current)
    return count


# MỚI (P15): one common registry selector; legacy defaults remain available.
from src.kernel.job_selector import parse_stage_args, selected_job, selected_manifest_row, SelectorError

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Extract tissue patches from slides")
    parser.add_argument("--manifest", default="data/manifests/slides.csv", help="Path to slide manifest")
    parser.add_argument("--patch-dir", default="data/patches", help="Directory to save patch images")
    parser.add_argument("--output", default="data/manifests/patches.csv", help="Path to output patch manifest")
    parser.add_argument("--mask-dir", default="data/masks", help="Directory containing masks")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N slides")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing patches if present")
    parser.add_argument(
        "--partial-manifest-dir", default="data/manifests/patches_by_slide",
        help="Per-slide manifest CSVs, written as each slide finishes so a mid-run crash cannot lose "
             "already-completed slides (default: %(default)s)",
    )
    parser.add_argument(
        "--patch-id-mode", choices=["counter", "coords"], default="counter",
        help="'counter' (default): {slide_id}_{NNNN}, identical to prior versions. "
             "'coords': {slide_id}_x{X:09d}_y{Y:09d}, deterministic and collision-free across reruns.",
    )
    parser.add_argument(
        "--spatial-pruning", action="store_true",
        help="Opt-in (default off, identical output to prior versions when unset): use a QuadTree over "
             "the tissue mask to skip whole blocks of grid cells with zero tissue before checking each "
             "cell individually. No-op when the slide's tissue_ratio_threshold is <= 0.",
    )
    parser.add_argument(
        "--quadtree-leaf-cells", type=int, default=16,
        help="--spatial-pruning only: stop subdividing a non-empty QuadTree block once it has this many "
             "grid cells or fewer (default: %(default)s).",
    )
    parser.add_argument(
        "--legacy-mask-policy", choices=["error", "convert", "regenerate"], default="error",
        help="What to do when a mask PNG is full-resolution while its sidecar claims a thumbnail "
             "mask_shape (known-bad pre-fix 02 output). 'error' (default): fail clearly -- no silent "
             "wrong mapping. 'convert': bounded, provable block-ANY conversion (exact integer downsample "
             "only). 'regenerate': re-run 02_tissue_mask.py (mask_space v2) for that slide.",
    )
    # MỚI P07: full decode validation of cached JPEGs (expensive).
    parser.add_argument(
        "--validate-cache", action="store_true",
        help="Full-decode every cached JPEG before trusting it (expensive). "
             "By default only a lightweight header check is performed; this flag adds "
             "Image.open().load() to catch bitstream corruption.",
    )
    # MỚI P20: an explicit capability configuration connects CLI to the hot path.
    parser.add_argument("--engine", choices=["auto", "python", "cpp"], default="auto")
    parser.add_argument("--spatial-config", help="YAML with reviewed spatial_pruning.native capability")
    parser.add_argument("--spatial-page-cells", type=int, default=4096)
    # MỚI (Draft_v3 review IP-07): explicit override of the mask decode budget (default unchanged).
    parser.add_argument("--mask-budget-bytes", type=int, default=None,
                        help="Mask decode budget in bytes (default 512 MiB); applies to the thumbnail, "
                             "convert and no-sidecar legacy paths.")
    # MỚI (PB-011): per-slide OS-process budgets of the cohort CLI (same names/defaults as 02/04).
    parser.add_argument("--ram-budget-gb", type=float, default=8.0,
                        help="Per-slide (and cohort-merge) process-tree RSS/commit budget in GB "
                             "(default: %(default)s)")
    parser.add_argument("--job-timeout-seconds", type=float, default=3600.0,
                        help="Per-slide (and cohort-merge) wall-clock limit in seconds (default: %(default)s)")
    parser.add_argument("--child-row", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--child-row-sha256", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--child-cohort-sha256", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--child-report", default=None, help=argparse.SUPPRESS)
    return parse_stage_args(parser, '03')


def _main(args: argparse.Namespace) -> int | None:
    """Extract patches for all slides in the manifest.

    MỚI (PB-011): an isolated-cohort child (``--child-row``) runs only the row its parent
    admitted, publishes no cohort manifest, prints nothing and returns its row count.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    selected = getattr(args, "job_record", None)
    rows = [selected_manifest_row(args)] if selected else load_manifest(args.manifest)
    if args.limit is not None:
        rows = rows[: args.limit]
    child_row = None if selected else getattr(args, "child_row", None)
    if child_row is not None:
        # MỚI (PB-011): an isolated-cohort child owns exactly the row its parent admitted.
        if not 0 <= child_row < len(rows) or _row_digest(rows[child_row]) != args.child_row_sha256:
            raise ValueError("Manifest changed during the isolated cohort run")
        rows = [rows[child_row]]
    # MỚI P07 Draft_v3 (review I4/I6): the run's cohort, collisions rejected before any work.
    cohort = _cohort_slide_ids(rows)

    partial_dir = Path(args.partial_manifest_dir).expanduser().resolve()
    partial_dir.mkdir(parents=True, exist_ok=True)
    output_path = Path(args.output).expanduser().resolve()  # MỚI Draft_v3 (review I1)

    total_new_rows = 0
    spatial_backend = backend_from_config(getattr(args, "spatial_config", None))
    for row in rows:
        slide_id = row.get("slide_id")
        wsi_path = row.get("wsi_path")
        if not slide_id or not wsi_path:
            continue

        mask_path = Path(args.mask_dir) / f"{slide_id}.png"
        slide_partial = partial_dir / f"{slide_id}.csv"
        # SỬA P07 Draft_v3 (re-review RC-08/RK-02, PB-015): errors of this slide (OS paths in
        # PermissionError/FileExistsError, ...) leave the CLI with the alias only.
        with redacted_errors(mask_alias(slide_id), slide_id, Path(wsi_path), mask_path, slide_partial):
            # MỚI round 3 (RC2-02): registry mirror next to the per-slide partial survives a
            # deleted patch directory; it is anchored to partial_dir like the primary one.
            mirror = _publication_registry(partial_dir, slide_id)
            mirrored = _read_publication_registry(mirror, mask_alias(slide_id))
            patch_dir = ensure_patch_dir(args.patch_dir, slide_id)
            patch_rows = extract_patches(
                slide_path=wsi_path,
                mask_path=mask_path,
                patch_dir=patch_dir,
                slide_id=slide_id,
                overwrite=args.overwrite,
                patch_id_mode=args.patch_id_mode,
                use_spatial_pruning=args.spatial_pruning,
                quadtree_leaf_cells=args.quadtree_leaf_cells,
                legacy_mask_policy=args.legacy_mask_policy,
                validate_cache=args.validate_cache,
                engine=getattr(args, "engine", "auto"), spatial_backend=spatial_backend,
                spatial_page_cells=getattr(args, "spatial_page_cells", 4096),
                mask_budget_bytes=getattr(args, "mask_budget_bytes", None),  # MỚI (review IP-07)
                # MỚI P07 Draft_v3 (review I1): invalidated before referenced JPEGs are rewritten.
                published_manifests=(slide_partial, output_path),
                prior_publications=(slide_partial, *mirrored),  # SỬA round 3 (RC2-02/04)
            )
            # Recorded before publication (round 3); no write when unchanged.
            _write_publication_registry(mirror, slide_id, (*mirrored, slide_partial, output_path),
                                        mask_alias(slide_id))
            # Written immediately after this slide finishes, not accumulated in
            # memory for a single end-of-run write -- a crash on slide N+1 cannot
            # lose slide N's already-completed patch rows.
            write_patch_manifest(slide_partial, patch_rows)
        total_new_rows += len(patch_rows)
        LOGGER.info("Slide %s: %d patch row(s) written to partial manifest",
                    mask_alias(slide_id), len(patch_rows))  # SỬA Draft_v3 (review I8)

    # SỬA (P15): selected child never merges foreign slide partials.
    if selected:
        write_patch_manifest(args.output, iter_read_csv(partial_dir / f"{selected['slide_id']}.csv"))
        merged_count = total_new_rows
    elif child_row is not None:
        # MỚI (PB-011): an isolated-cohort child never publishes the cohort manifest; the parent
        # runs the unchanged cohort merge as its own job, only when every slide succeeded.
        return total_new_rows
    else:
        # SỬA P07 Draft_v3 (review I2/I4, PB-010): only this run's cohort, CAS publication.
        merged_count = merge_partial_manifests(partial_dir, args.output, slide_ids=cohort)
    print(f"Patches created this run: {total_new_rows}")
    print(f"Patches in merged manifest ({args.output}): {merged_count}")



def _row_digest(row: dict[str, Any]) -> str:
    """MỚI (PB-011): order-preserving digest of one legacy manifest row (same as stage 02)."""
    return hashlib.sha256(json.dumps([[key, value] for key, value in row.items()],
                                     ensure_ascii=True, default=str).encode("utf-8")).hexdigest()


def _cohort_file(report: Path) -> Path:
    """MỚI (PB-011): the cohort the parent admitted (ordered slide IDs), next to the merge report."""
    return report.with_name(f"{report.stem}_cohort.json")


def _child_log(report: Path) -> Path:
    """MỚI (PB-011): private stderr file of one isolated child, next to its report."""
    return report.with_suffix(".log")


def _redirect_child_stderr(report: Path) -> None:
    """MỚI (PB-011): this child's whole stderr (log records, traceback) goes to its run file.

    UTF-8 on a binary descriptor (no CRT newline translation); the parent forwards the file
    after the child's process tree has ended.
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
    """MỚI (PB-011): bounded streaming copy of a finished child's stderr file to this stderr.

    Stage-03 log records and slide errors are alias-only by the P07 contract
    (``redacted_errors`` around each slide, aliased LOGGER calls): this is the text the
    legacy loop printed for that slide. Removed once forwarded; kept if forwarding fails.
    """
    import shutil
    path = _child_log(report)
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            if sys.stderr is not None:
                shutil.copyfileobj(handle, sys.stderr, 1 << 16)
                sys.stderr.flush()
    except FileNotFoundError:
        return  # the child never reached its redirection
    except (OSError, ValueError):
        return  # diagnostic only; the file stays in the run directory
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
    count = report.get("count", 0)
    return {"status": report["status"], "failure_class": failure,
            "count": count if type(count) is int and count >= 0 else 0}


def _merge_cohort_child(args: argparse.Namespace) -> int:
    """MỚI (PB-011): the cohort-merge job runs the unchanged merge call of ``_main``.

    The cohort is the ``_cohort_slide_ids`` list the parent computed before any work (the
    legacy loop also fixed it at start), read from the run directory and bound by its digest,
    so the merged bytes equal the legacy end-of-run merge of the same partials.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    descriptor = _cohort_file(Path(args.child_report)).read_bytes()
    if hashlib.sha256(descriptor).hexdigest() != args.child_cohort_sha256:
        raise ValueError("Cohort descriptor changed during the isolated cohort run")
    cohort = json.loads(descriptor.decode("utf-8"))
    if not isinstance(cohort, list) or not all(isinstance(slide_id, str) for slide_id in cohort):
        raise ValueError("Invalid cohort descriptor")
    partial_dir = Path(args.partial_manifest_dir).expanduser().resolve()
    return merge_partial_manifests(partial_dir, args.output, slide_ids=cohort)


def _run_child(args: argparse.Namespace) -> None:
    """MỚI (PB-011): one job of the isolated cohort run, inside its own OS process.

    ``--child-row``: the unchanged ``_main`` on one admitted row (per-slide outputs only);
    ``--child-cohort-sha256``: the cohort merge. Both re-parse the parent's own argv, so
    every stage option equals the legacy single-process run.
    """
    report = Path(args.child_report)
    try:
        _redirect_child_stderr(report)
        if args.child_cohort_sha256 is not None:
            count = _merge_cohort_child(args)
        elif args.child_row is not None:
            count = _main(args)
        else:
            raise ValueError("An isolated child job needs a row or a cohort digest")
    except BaseException as exc:
        _write_child_report(report, {"status": "FAILED", "failure_class": type(exc).__name__[:64]})
        raise
    _write_child_report(report, {"status": "DONE", "count": int(count)})


def _supervised_job(command: list[str], report: Path, key: str, ledger: Path, *,
                    rss_limit: int, timeout: float) -> dict[str, Any]:
    """MỚI (PB-011): one child job in its own Job Object tree, recorded in the TaskLedger.

    PENDING -> RUNNING -> DONE / FAILED (the child's typed failure class, else the
    supervisor reason). Raw stdout/stderr tails are dropped; the child's stderr file is
    forwarded once its process tree has ended.
    """
    from src.kernel import task_ledger
    from src.kernel.process_supervisor import supervise
    task_ledger.record(key, "PENDING", ledger, stage="03")
    task_ledger.record(key, "RUNNING", ledger, stage="03")
    try:
        result = supervise(command, rss_limit=rss_limit, timeout=timeout, cwd=Path.cwd())
    finally:
        _forward_child_stderr(report)
    result.pop("stdout_tail", None)
    result.pop("stderr_tail", None)
    child = _read_child_report(report)
    if result["error"] is None and child.get("status") == "DONE":
        task_ledger.record(key, "DONE", ledger, stage="03", **result)
        return child
    reason = child.get("failure_class") or result["error"] or "CHILD_RESULT_MISSING"
    task_ledger.record(key, "FAILED", ledger, stage="03", **dict(result, error=reason))
    return {"status": "FAILED", "failure_class": reason}


def _run_isolated_cohort(args: argparse.Namespace, argv: Sequence[str]) -> int:
    """MỚI (PB-011): the public cohort CLI runs every slide in a fresh OS process.

    Before any work, exactly as the legacy loop: manifest rows, ``--limit``, the
    ``_cohort_slide_ids`` collision check, the partial directory and the spatial config.
    Then one supervised child per processable row (same order and skip rule), re-parsing
    this run's ``argv`` and running the unchanged ``_main`` on that row only (JPEGs, IDs,
    partial rows unchanged). Publication follows the GUI isolated-stage rule: the unchanged
    ``merge_partial_manifests(partial_dir, output, slide_ids=cohort)`` runs as its own job
    only when every attempted slide succeeded; otherwise no cohort manifest is written (an
    existing one stays, apart from the P07 invalidation a rewriting slide already applies)
    and successful per-slide partials stay for a rerun. States go to this run's TaskLedger
    under ``<partial dir parent>/.stage03_runs``; parent lines carry aliases only.
    Exit 0 = every slide and the merge succeeded, 1 otherwise.
    """
    import tempfile
    from src.kernel import task_ledger
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if (not math.isfinite(args.ram_budget_gb) or args.ram_budget_gb <= 0
            or not math.isfinite(args.job_timeout_seconds) or args.job_timeout_seconds <= 0):
        raise ValueError("Invalid per-slide resource limits")
    if any(value is not None for value in (args.child_row, args.child_row_sha256, args.child_cohort_sha256)):
        raise ValueError("Internal isolated-child options require --child-report")
    rows = load_manifest(args.manifest)
    if args.limit is not None:
        rows = rows[: args.limit]
    cohort = _cohort_slide_ids(rows)  # legacy collision check, before any work
    partial_dir = Path(args.partial_manifest_dir).expanduser().resolve()
    partial_dir.mkdir(parents=True, exist_ok=True)
    backend_from_config(getattr(args, "spatial_config", None))  # legacy config check, before any work
    runs = partial_dir.parent / ".stage03_runs"
    runs.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=runs))
    ledger = run_dir / "task_ledger.jsonl"
    rss_limit = int(args.ram_budget_gb * 1024**3)
    base = [sys.executable, "-B", str(Path(__file__).resolve()), *argv]
    created = succeeded = failed = attempted = 0
    for number, row in enumerate(rows):
        slide_id, wsi_path = row.get("slide_id"), row.get("wsi_path")
        if not slide_id or not wsi_path:
            continue  # legacy skip rule
        attempted += 1
        key = task_ledger.make_task_key(str(wsi_path), "03", {"row": number, "run": run_dir.name})
        report = run_dir / f"child-{number:09d}.json"
        command = [*base, "--child-row", str(number), "--child-row-sha256", _row_digest(row),
                   "--child-report", str(report)]
        try:
            child = _supervised_job(command, report, key, ledger, rss_limit=rss_limit,
                                    timeout=args.job_timeout_seconds)
        except Exception as exc:  # supervisor/ledger infrastructure: this slide only
            task_ledger.record(key, "FAILED", ledger, stage="03", error=type(exc).__name__)
            child = {"status": "FAILED", "failure_class": type(exc).__name__}
        if child["status"] == "DONE":
            succeeded += 1
            created += child["count"]
        else:
            failed += 1
            LOGGER.error("Slide %s failed: %s", mask_alias(slide_id), child["failure_class"])
    merge, merged = "SKIPPED", None
    if not failed:
        key = task_ledger.make_task_key("03", "merge", {"run": run_dir.name})
        report = run_dir / "merge.json"
        try:
            descriptor = json.dumps(cohort, ensure_ascii=True).encode("ascii")
            temporary = run_dir / "merge_cohort.json.tmp"
            temporary.write_bytes(descriptor)
            os.replace(temporary, _cohort_file(report))
            command = [*base, "--child-cohort-sha256", hashlib.sha256(descriptor).hexdigest(),
                       "--child-report", str(report)]
            child = _supervised_job(command, report, key, ledger, rss_limit=rss_limit,
                                    timeout=args.job_timeout_seconds)
        except Exception as exc:  # descriptor/supervisor/ledger infrastructure
            task_ledger.record(key, "FAILED", ledger, stage="03", error=type(exc).__name__)
            child = {"status": "FAILED", "failure_class": type(exc).__name__}
        finally:
            _cohort_file(report).unlink(missing_ok=True)  # slide IDs stay only in the stage outputs
        merge = child["status"]
        if merge == "DONE":
            merged = child["count"]
        else:
            LOGGER.error("Cohort manifest merge failed: %s", child["failure_class"])
    summary = dict(version=1, rows_after_limit=len(rows), cohort_slides=len(cohort), attempted=attempted,
                   succeeded=succeeded, failed=failed, merge=merge, merged_rows=merged,
                   rss_limit_bytes=rss_limit, timeout_s=float(args.job_timeout_seconds))
    temporary = run_dir / "run_summary.json.tmp"
    temporary.write_text(json.dumps(summary, sort_keys=True), encoding="utf-8")
    os.replace(temporary, run_dir / "run_summary.json")
    print(f"Patches created this run: {created}")
    if merge == "DONE":
        print(f"Patches in merged manifest ({args.output}): {merged}")
        return 0
    if failed:
        LOGGER.error("Slides failed: %d of %d; cohort manifest not published (run TaskLedger: %s)",
                     failed, attempted, run_dir.name)
    return 1


def main() -> None:
    """# MỚI: selected child owns exactly one job, including loader lifetime.

    SỬA (PB-011): without a selector the public cohort CLI no longer loops all slides in one
    process; ``_run_isolated_cohort`` gives each slide, and the cohort merge, its own OS process.
    """
    args = parse_args()
    if getattr(args, "job_record", None) is None:
        if args.child_report is None:
            raise SystemExit(_run_isolated_cohort(args, sys.argv[1:]))
        _run_child(args)
        return
    with selected_job(args):
        _main(args)

if __name__ == "__main__":
    main()
