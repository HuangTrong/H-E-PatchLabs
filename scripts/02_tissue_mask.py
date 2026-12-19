"""Generate tissue masks from WSI-like images using grayscale Otsu thresholding."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.slide_reader import SlideReader
# SỬA (P06 R2, S2/S8): bundle owner + private staging/CAS publication from P03.
from src.utils.artifact_transactions import (
    ArtifactConflict,
    OutputOwner,
    atomic_output,
    atomic_write_json,
    file_sha256,
)
# SỬA (P06 R2): compute_source_fingerprint moved verbatim to src/utils/mask_contract.py
# and re-exported here (``create_tissue_mask`` callers and tests keep the old name).
from src.utils.mask_contract import (
    compute_source_fingerprint,
    json_normalized,
    mask_alias,
    probe_png_ihdr,
    redacted_errors,
    rgb_policy_identity,
)

# MỚI: geometry contract version cho sidecar. v1 = sidecar legacy không có
# mask_space (mask PNG full-res + sidecar thumbnail: mapping sai ngầm).
# v2 = mask PNG đúng mask_shape sidecar (thumbnail space).
MASK_SPACE_VERSION = 2

# Pillow decompression-bomb guard: giữ nguyên default (89,478,485 px).
# SỬA: bỏ `Image.MAX_IMAGE_PIXELS = None` -- sau FIX, đường mask không còn
# allocate full-res (mask PNG ghi ở thumbnail space), và SlideReader (P05)
# tự quản DecodeBudget nội bộ khi đọc WSI. Guard toàn cục được trả lại
# theo bất biến P05 ("MAX_IMAGE_PIXELS never set to None").

LOGGER = logging.getLogger("tissue_mask")

DEFAULT_THUMB_MAX_SIZE = 2048

# MỚI (P06 R2): QC preview geometry checked when an existing bundle is verified.
PREVIEW_THUMB_SHAPE = (512, 512)
_READ_CURRENT: Any = object()  # sentinel: CAS against the file present at publish time


class MaskGenerationMismatch(RuntimeError):
    """# MỚI (P06 R2, S1/PB-009): an existing mask bundle is not the requested generation.

    Raised by ``create_tissue_mask(overwrite=False)`` instead of silently skipping
    when the bundle cannot be verified (PNG digest, source fingerprint, thumbnail
    parameter, reader backend/RGB policy, preview). Nothing is written.
    """


def load_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Load slide metadata from a manifest CSV file."""
    manifest_file = Path(manifest_path).expanduser().resolve()
    if not manifest_file.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_file}")

    with manifest_file.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _encode_png(image: Image.Image) -> bytes:
    """# MỚI (P06 R2, S2): Pillow PNG encoding in memory -- same encoder/params as a file save.

    Bounded: only thumbnail-space masks and the 512x512 preview are encoded here.
    """
    with io.BytesIO() as encoded:
        image.save(encoded, format="PNG")
        return encoded.getvalue()


def _atomic_save_png(image: Image.Image, target: Path, *, data: bytes | None = None,
                     expected_sha256: Any = _READ_CURRENT) -> str:
    """SỬA (P06 R2, S8/F13): publish PNG bytes through P03 ``atomic_output``.

    Private staging dir + per-target owner lock + SHA-256 compare-and-swap
    (``expected_sha256``: digest of the file being replaced, ``None`` =
    create-only; default reads the current file). Never unlinks a path this
    writer did not create: a foreign ``<target>.tmp`` is left untouched. The
    validator checks the IHDR dims and that the staged bytes hash to the digest
    of ``data`` (the digest recorded in the sidecar). Returns that digest.
    """
    payload = _encode_png(image) if data is None else data
    digest = hashlib.sha256(payload).hexdigest()
    expected_dims = (int(image.size[0]), int(image.size[1]))
    if expected_sha256 is _READ_CURRENT:
        expected_sha256 = file_sha256(target) if target.is_file() else None

    def validate(candidate: Path) -> bool:
        written_shape = probe_png_ihdr(candidate)
        if written_shape != expected_dims:
            raise ValueError(f"PNG header mismatch after write: {written_shape} != {image.size}")
        return file_sha256(candidate) == digest

    with atomic_output(target, validate, expected_sha256=expected_sha256) as candidate:
        with candidate.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    return digest


def _atomic_write_sidecar(meta_path: Path, meta: dict[str, Any]) -> None:
    """MỚI: sidecar JSON atomic qua P03 atomic_write_json (no NaN/partial).

    Replacement yêu cầu SHA256 CAS theo contract P03: đọc sha của sidecar cũ
    (nếu có) làm expected; create-only khi chưa có file.
    """
    expected = file_sha256(meta_path) if meta_path.is_file() else None
    atomic_write_json(meta_path, meta, expected_sha256=expected)


def _read_existing_mask_meta(meta_path: Path) -> dict[str, Any] | None:
    """SỬA P06: retain all prior lineage fields; shape alone is insufficient."""
    if not meta_path.is_file():
        return None
    try:
        old = json.loads(meta_path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    return old if isinstance(old, dict) else None


def _png_dims(path: Path) -> tuple[int, int] | None:
    """# MỚI (P06 R2): IHDR dims or None (absent/non-PNG/corrupt header); never decodes."""
    try:
        return probe_png_ihdr(path)
    except (OSError, ValueError):
        return None


_UNCOMPARABLE: Any = object()  # sentinel: never equal to any identity


def _safe_identity(value: Any) -> Any:
    """# MỚI (Draft_v3 review SPEC-09): identity, or a never-equal sentinel for corrupt values (NaN...)."""
    try:
        return rgb_policy_identity(value)
    except (TypeError, ValueError):
        return _UNCOMPARABLE


def _is_legacy_full_res(mask_path: Path, meta: dict[str, Any]) -> bool:
    """# MỚI (P06 R2, S9): PNG at level-0 dims while the sidecar claims a smaller mask_shape."""
    dims = _png_dims(mask_path)
    return (dims is not None and list(dims) == meta.get("slide_shape")
            and list(dims) != meta.get("mask_shape"))


def _preserve_superseded_legacy(mask_path: Path, meta_path: Path, png_sha256: str, *,
                                copy_sidecar: bool = True) -> str:
    """# MỚI (P06 R2, S9/PB-002): stream-copy a legacy bundle before it is replaced.

    Destination ``<mask_dir>/.superseded/<stem>-<sha256[:12]>/`` is create-only
    (P03 ``atomic_output``; no decode, 1 MiB copy blocks). An identical copy left by
    an interrupted earlier attempt is accepted. Nothing is ever deleted. Returns the
    relative location.

    SỬA (Draft_v3 review ATOM-01/SPEC-02): ``copy_sidecar=False`` when the sidecar
    on disk belongs to an interrupted, unpublished generation (the legacy sidecar was
    copied by the first attempt); a different sidecar for the same legacy PNG is kept
    under ``<name>.<sha256[:12]>`` instead of conflicting, so a resume never wedges.
    """
    location = Path(".superseded") / f"{mask_path.stem}-{png_sha256[:12]}"
    sources = [(mask_path, png_sha256, mask_path.name)]
    if copy_sidecar and meta_path.is_file():
        meta_sha256 = file_sha256(meta_path)
        name = meta_path.name
        existing = mask_path.parent / location / name
        if existing.is_file() and file_sha256(existing) != meta_sha256:
            name = f"{meta_path.name}.{meta_sha256[:12]}"
        sources.append((meta_path, meta_sha256, name))
    for source, expected, name in sources:
        target = mask_path.parent / location / name
        if target.is_file() and file_sha256(target) == expected:
            continue

        def validate(candidate: Path, _expected: str = expected) -> bool:
            return file_sha256(candidate) == _expected

        with atomic_output(target, validate) as candidate:
            with source.open("rb") as src, candidate.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
                dst.flush()
                os.fsync(dst.fileno())
    return location.as_posix()


def _verify_existing_bundle(input_file: Path, mask_path: Path, thumb_path: Path,
                            meta_path: Path, thumb_max_size: int) -> list[str]:
    """# MỚI (P06 R2, S1/PB-009): contract fields of an existing bundle that do not match.

    An empty list means the bundle on disk is provably the requested generation:
    sidecar v2 with ``mask_shape`` == PNG IHDR, ``mask_png_sha256`` == sha256(PNG),
    ``source_fingerprint`` == current source, same ``thumb_max_size``, same reader
    backend and RGB-policy identity, and a 512x512 preview. Read-only; the reader
    is opened for header/policy metadata only (no thumbnail decode).
    """
    meta = _read_existing_mask_meta(meta_path)
    if meta is None:
        return ["mask_meta_sidecar"]
    mismatched: list[str] = []
    version = meta.get("mask_space_version")
    if type(version) is not int or version != MASK_SPACE_VERSION:
        mismatched.append("mask_space_version")
    dims = _png_dims(mask_path)
    if dims is None or list(dims) != meta.get("mask_shape"):
        mismatched.append("mask_shape")
    if meta.get("mask_png_sha256") != file_sha256(mask_path):
        mismatched.append("mask_png_sha256")
    if meta.get("source_fingerprint") != compute_source_fingerprint(input_file):
        mismatched.append("source_fingerprint")
    recorded_size = meta.get("thumb_max_size")
    if type(recorded_size) is not int or recorded_size != thumb_max_size:
        mismatched.append("thumb_max_size")
    with SlideReader(input_file) as reader:
        backend = reader.backend
        report = reader.capability_report().get("channel_policy")
    if meta.get("reader_backend") != backend:
        mismatched.append("reader_backend")
    if "rgb_policy" not in meta or _safe_identity(meta["rgb_policy"]) != _safe_identity(report):
        mismatched.append("rgb_policy")
    preview = meta.get("preview_thumb")
    preview_digest = preview.get("png_sha256") if isinstance(preview, dict) else None
    if (_png_dims(thumb_path) != PREVIEW_THUMB_SHAPE
            or preview_digest is None or preview_digest != file_sha256(thumb_path)):
        mismatched.append("preview_thumb")
    return mismatched


def otsu_threshold(arr: np.ndarray) -> int:
    """Otsu's method: vectorized over the 256-bin histogram.

    Kept as a module-level function (was a closure inside create_tissue_mask)
    so 03b_ingest_prepped_patches.py's independent copy can eventually be
    replaced by a direct import; not changed here to stay in scope for this
    session (see docstring note in 03b).
    """
    hist, _ = np.histogram(arr, bins=256, range=(0, 256))
    hist = hist.astype(np.float64)
    total = float(arr.size)
    sum_total = float(arr.sum())

    weight_background = np.cumsum(hist)
    sum_foreground = np.cumsum(np.arange(256) * hist)
    weight_foreground = total - weight_background

    valid = (weight_background > 0) & (weight_foreground > 0)
    if not np.any(valid):
        return 0

    with np.errstate(divide="ignore", invalid="ignore"):
        mean_background = np.where(valid, sum_foreground / np.where(weight_background == 0, 1, weight_background), 0.0)
        mean_foreground = np.where(
            valid, (sum_total - sum_foreground) / np.where(weight_foreground == 0, 1, weight_foreground), 0.0
        )
    variance = np.where(valid, weight_background * weight_foreground * (mean_background - mean_foreground) ** 2, -1.0)

    best_t = int(np.argmax(variance))
    return best_t if variance[best_t] > 0.0 else 0


def create_tissue_mask(
    input_path: str | Path,
    output_mask: str | Path,
    output_thumb: str | Path,
    overwrite: bool = False,
    thumb_max_size: int = DEFAULT_THUMB_MAX_SIZE,
    *,
    expected_mask_sha256: str | None = None,
) -> bool:
    """Create a tissue mask from a slide and save both mask and thumbnail outputs.

    The Otsu threshold and binary mask are computed on a bounded-size
    thumbnail (``thumb_max_size`` on the longest side) read via
    ``SlideReader.get_thumbnail`` -- for a real WSI this is read from a
    downsampled pyramid level (OpenSlide) or decode-time-downscaled (PIL
    draft), never the full-resolution image.

    SỬA (P06 geometry FIX): the cleaned mask PNG is written at **thumbnail
    resolution** -- the PNG header shape equals the sidecar ``mask_shape``.
    The previous behaviour wrote a NEAREST-upsampled full-resolution PNG
    while the sidecar still claimed the thumbnail shape, so 03's thumbnail
    path indexed the full-res mask with thumbnail coordinates (silent wrong
    mapping: queries landed in the top-left corner; a tissue-right-half
    slide yielded 0 patches and wrong tissue_ratio values). Consumers now
    read the mask at the resolution the sidecar actually describes.

    The sidecar additionally records an additive geometry contract:
    ``mask_space``/``mask_space_version``, ``mask_shape_order``,
    ``level0_bounds``, ``rounding_convention``, ``source_fingerprint`` and
    ``preview_thumb`` (the 512x512 preview is a QC-only artifact with a
    deliberately distorted aspect ratio -- QC resize is not computational
    geometry). Before an overwrite changes geometry, source fingerprint or
    mask PNG bytes, a ``<stem>_downstream_stale.json`` marker is written.
    Existing downstream artifacts are never deleted.

    SỬA (P06 R2): one ``OutputOwner`` (``.<stem>.mask_bundle.owner.lock``) is
    held for the whole call. ``overwrite=False`` skips only a bundle that
    ``_verify_existing_bundle`` proves to be the requested generation; any
    mismatch raises ``MaskGenerationMismatch`` and writes nothing (S1/PB-009).
    Publication order (S2): superseded legacy copy (S9) -> stale marker ->
    sidecar (with ``mask_png_sha256`` of the exact PNG bytes) -> PNG -> preview,
    so a crash can never leave a PNG whose sidecar describes other bytes
    without the digest exposing it. Sidecar adds ``reader_backend``,
    ``rgb_policy`` and ``thumb_max_size`` (S4). Messages use a pseudonym (F09).

    SỬA (Draft_v3 review): ``overwrite=False`` verification is read-only and takes
    no lock (a mismatch creates no file, SPEC-10); ``expected_mask_sha256``
    (kw-only, additive) makes the replacement a compare-and-swap against the PNG
    the caller inspected (ATOM-06); exceptions leaving this function never carry
    raw paths/identifiers (``redacted_errors``, IP-01/02).
    """
    input_file = Path(input_path).expanduser().resolve()
    output_mask_path = Path(output_mask).expanduser().resolve()
    output_thumb_path = Path(output_thumb).expanduser().resolve()
    meta_path = output_mask_path.with_name(output_mask_path.stem + "_mask_meta.json")
    alias = mask_alias(output_mask_path.stem)  # MỚI R2 (F09): no raw identifier/path in logs

    with redacted_errors(alias, input_file, output_mask_path, output_thumb_path, meta_path,
                         trusted=(MaskGenerationMismatch,)):
        # SỬA R2 (S1/PB-009): a missing source is an error even when a mask already exists.
        if not input_file.exists():
            raise FileNotFoundError(f"Input image not found for mask {alias}")
        if output_mask_path.exists() and not overwrite:
            return _skip_verified_bundle(input_file, output_mask_path, output_thumb_path,
                                         meta_path, thumb_max_size, alias)
        # MỚI R2 (S2): one cooperative writer per mask bundle; the lock anchor is never deleted.
        bundle_lock = output_mask_path.with_name(f".{output_mask_path.stem}.mask_bundle.owner.lock")
        with OutputOwner(bundle_lock):
            return _create_tissue_mask_owned(input_file, output_mask_path, output_thumb_path,
                                             meta_path, overwrite, thumb_max_size, alias,
                                             expected_mask_sha256)


def _skip_verified_bundle(input_file: Path, mask_path: Path, thumb_path: Path, meta_path: Path,
                          thumb_max_size: int, alias: str) -> bool:
    """# MỚI (P06 R2, S1): skip a provably current bundle, otherwise MaskGenerationMismatch.

    Digest-based and read-only, so it needs no lock: a concurrent publication can
    only produce a (safe) mismatch, never a false 'verified'.
    """
    mismatched = _verify_existing_bundle(input_file, mask_path, thumb_path, meta_path, thumb_max_size)
    if not mismatched:
        LOGGER.info("Mask bundle verified for %s (current generation), skipping", alias)
        return False
    raise MaskGenerationMismatch(
        f"Existing mask bundle for {alias} is not the requested generation "
        f"(mismatched: {', '.join(mismatched)}); rerun with --overwrite to replace it"
    )


def _create_tissue_mask_owned(input_file: Path, output_mask_path: Path, output_thumb_path: Path,
                              meta_path: Path, overwrite: bool, thumb_max_size: int,
                              alias: str, expected_mask_sha256: str | None = None) -> bool:
    """# SỬA (P06 R2): body of ``create_tissue_mask``; caller holds the bundle owner.

    Compute (A, unchanged): reader thumbnail, grayscale L, GaussianBlur(1),
    256-bin Otsu, polarity ``blur <= t``, MinFilter(3)/MaxFilter(3).
    """
    if output_mask_path.exists() and not overwrite:  # created meanwhile by another writer
        return _skip_verified_bundle(input_file, output_mask_path, output_thumb_path,
                                     meta_path, thumb_max_size, alias)
    if expected_mask_sha256 is not None:
        current = file_sha256(output_mask_path) if output_mask_path.is_file() else None
        if current != expected_mask_sha256:
            raise ArtifactConflict("Mask bundle changed since it was inspected; nothing replaced")

    with SlideReader(input_file) as reader:
        slide_w, slide_h = reader.width, reader.height
        thumb = reader.get_thumbnail(max_size=thumb_max_size)
        # MỚI R2 (S4): reader provenance, captured after get_thumbnail (windows computed).
        reader_backend = reader.backend
        rgb_policy = json_normalized(reader.capability_report().get("channel_policy"))

    thumb_w, thumb_h = thumb.size
    gray = np.array(thumb.convert("L"), dtype=np.uint8)
    blur = np.array(Image.fromarray(gray).filter(ImageFilter.GaussianBlur(radius=1)))

    threshold_value = otsu_threshold(blur)
    # H&E-stained tissue is reliably darker than the slide's white background,
    # regardless of what fraction of the image it covers -- a fixed property
    # of the stain, not of image composition. So the tissue mask is always
    # "darker than the Otsu threshold", never inferred from which side has
    # more pixels (that heuristic silently inverts the mask whenever tissue
    # covers more than half the frame, e.g. a tissue-dominant crop/tile
    # rather than a full WSI with a large white border).
    binary = (blur <= threshold_value).astype(np.uint8) * 255

    def morphology_open_close(arr: np.ndarray) -> np.ndarray:
        mask = Image.fromarray(arr.astype(np.uint8))
        mask = mask.filter(ImageFilter.MinFilter(3))
        mask = mask.filter(ImageFilter.MaxFilter(3))
        return np.array(mask).astype(np.uint8)

    cleaned = morphology_open_close(binary)

    downsample_x = slide_w / float(thumb_w) if thumb_w else 1.0
    downsample_y = slide_h / float(thumb_h) if thumb_h else 1.0
    tissue_fraction = float((cleaned > 0).mean())

    # SỬA P06: capture old lineage BEFORE any output replacement.
    old_meta = _read_existing_mask_meta(meta_path)
    old_geometry = old_meta.get("mask_shape") if old_meta else None

    # MỚI R2 (S2): encode once; the sidecar digest binds to exactly these PNG bytes.
    mask_image = Image.fromarray(cleaned)
    png_bytes = _encode_png(mask_image)
    new_png_sha256 = hashlib.sha256(png_bytes).hexdigest()
    # MỚI R2 (S2/PB-009): the QC preview is encoded before the sidecar too, so a crash
    # at the last publish step cannot leave an older preview that verifies as current.
    thumb_out = thumb.resize((512, 512))
    preview_bytes = _encode_png(thumb_out)

    meta = {
        "mask_space": "thumbnail",
        "mask_space_version": MASK_SPACE_VERSION,
        "slide_shape": [int(slide_w), int(slide_h)],
        "level0_bounds": {"x0": 0, "y0": 0, "width": int(slide_w), "height": int(slide_h)},
        "mask_shape_order": "width,height",
        "mask_shape": [int(thumb_w), int(thumb_h)],
        "mask_downsample": [round(downsample_x, 6), round(downsample_y, 6)],
        "rounding_convention": (
            "level0_to_mask: int(round(v / ds)) (round-half-even), "
            "clamped to [0, mask_dim); mask_downsample recorded rounded to 6 decimals"
        ),
        "source_fingerprint": compute_source_fingerprint(input_file),
        "tissue_fraction": round(tissue_fraction, 6),
        "threshold_method": "otsu",
        "threshold_value": int(threshold_value),
        "preview_thumb": {
            "shape": [512, 512],
            "aspect_distorted": True,
            "policy": "qc_preview_only",
            "png_sha256": hashlib.sha256(preview_bytes).hexdigest(),  # MỚI R2 (additive)
        },
        # MỚI R2 (S2/S4, additive): bundle digest binding + reader provenance.
        "mask_png_sha256": new_png_sha256,
        "reader_backend": reader_backend,
        "rgb_policy": rgb_policy,
        "thumb_max_size": int(thumb_max_size),
    }
    # MỚI: hash the bounded thumbnail encoding; stream the old PNG digest
    # without decoding a potentially full-resolution legacy mask.
    # SỬA R2 (S4): lineage also covers reader_backend and the rgb_policy identity
    # (``provenance_changed`` below).
    lineage_keys = ("mask_shape", "slide_shape", "mask_downsample", "mask_space",
                    "mask_space_version", "level0_bounds", "mask_shape_order",
                    "rounding_convention", "source_fingerprint")
    old_png_exists = output_mask_path.exists()
    old_png_sha256 = file_sha256(output_mask_path) if old_png_exists else None
    stale_path = output_mask_path.with_name(output_mask_path.stem + "_downstream_stale.json")
    lineage_changed = False
    reason = "mask geometry, source fingerprint or PNG content changed on overwrite"
    # SỬA R2 (F06): an old sidecar is compared even when the old PNG is absent;
    # only the PNG digest comparison needs the old PNG.
    if old_meta is not None or old_png_exists:
        content_changed = (
            old_meta is None
            or any(old_meta.get(key) != meta[key] for key in lineage_keys)
            or (old_png_exists and old_png_sha256 != new_png_sha256)
        )
        provenance_changed = old_meta is not None and (
            old_meta.get("reader_backend") != reader_backend
            or _safe_identity(old_meta.get("rgb_policy")) != _safe_identity(rgb_policy)
        )
        lineage_changed = content_changed or provenance_changed
        if not content_changed and provenance_changed:
            # SỬA (Draft_v3 review IP-04): truthful reason for the R2 migration case.
            first_time = any(key not in old_meta for key in ("reader_backend", "rgb_policy"))
            reason = ("mask provenance (reader backend / RGB policy) recorded for the first time; "
                      "mask PNG, geometry and source fingerprint unchanged" if first_time
                      else "reader backend or RGB policy changed; mask PNG and geometry unchanged")

    # MỚI (Draft_v3 review ATOM-01/02, SPEC-02/04): an attempt that stopped after
    # publishing its sidecar leaves that sidecar next to the PNG it was replacing; the
    # marker it published first still names the generation really superseded (only that
    # marker proves an interrupted attempt; a digest mismatch alone may be a legacy pair).
    interrupted = (old_meta is not None and old_png_exists and "mask_png_sha256" in old_meta
                   and old_meta["mask_png_sha256"] != old_png_sha256)
    old_marker = _read_existing_mask_meta(stale_path) if interrupted else None
    resumed = (old_marker if old_marker is not None and old_marker.get("marker_revision") == 2
               and old_marker.get("mask_sha256") == old_meta.get("mask_png_sha256")
               and old_marker.get("superseded_mask_sha256") == old_png_sha256 else None)

    # MỚI R2 (S9/PB-002): keep the replaced legacy bundle for comparison/rollback.
    superseded_location = resumed.get("superseded_location") if resumed else None
    if old_png_exists and old_meta is not None and _is_legacy_full_res(output_mask_path, old_meta):
        superseded_location = _preserve_superseded_legacy(output_mask_path, meta_path, old_png_sha256,
                                                          copy_sidecar=resumed is None)
        LOGGER.warning("Legacy full-resolution mask bundle for %s copied to .superseded before "
                       "replacement (not deleted)", alias)

    # Publish invalidation first: a failed marker must not expose changed
    # bytes with the old lineage. A later output failure leaves a safe stale marker.
    if lineage_changed:
        stale = {
            "status": "stale",
            "reason": resumed.get("reason", reason) if resumed else reason,
            "supersedes_mask_shape": resumed.get("supersedes_mask_shape") if resumed else old_geometry,
            "mask_shape": [int(thumb_w), int(thumb_h)],
            "slide_shape": [int(slide_w), int(slide_h)],
            "source_fingerprint": meta["source_fingerprint"],
            "downstream_artifacts": [
                "patches", "features", "scores", "embeddings", "clustering", "report",
            ],
            "note": (
                "Artifacts derived from the previous mask generation are stale; "
                "re-run 03/04+ to refresh. Old artifacts are not deleted here."
            ),
            # MỚI R2 (S6, additive): generation identity of the marker.
            "marker_revision": 2,
            "mask_sha256": new_png_sha256,
            "superseded_mask_sha256": old_png_sha256,
            "superseded_source_fingerprint": (
                resumed.get("superseded_source_fingerprint") if resumed
                else old_meta.get("source_fingerprint") if old_meta else None),
            "superseded_location": superseded_location,
        }
        _atomic_write_sidecar(stale_path, stale)

    # SỬA R2 (S2): sidecar (digest of the exact PNG bytes) BEFORE the PNG, then preview.
    # Pixels and encoding unchanged (same Pillow encoder); PNG publication is CAS (S8).
    output_mask_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_sidecar(meta_path, meta)
    _atomic_save_png(mask_image, output_mask_path, data=png_bytes, expected_sha256=old_png_sha256)
    _atomic_save_png(thumb_out, output_thumb_path, data=preview_bytes)

    LOGGER.info("Created mask for %s (thumbnail %dx%d, downsample %.2fx%.2f)", alias, thumb_w, thumb_h, downsample_x, downsample_y)
    return True


# MỚI (P15): one common registry selector; legacy defaults remain available.
from src.kernel.job_selector import parse_stage_args, selected_job, selected_manifest_row, SelectorError

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Create tissue masks for slides")
    parser.add_argument("--manifest", default="data/manifests/slides.csv", help="Path to slide manifest")
    parser.add_argument("--mask-dir", default="data/masks", help="Directory to save generated masks")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing masks if present")
    parser.add_argument(
        "--thumb-max-size", type=int, default=DEFAULT_THUMB_MAX_SIZE,
        help="Longest-side cap (px) for the thumbnail used to compute the Otsu threshold and mask "
             "(default: %(default)s). Larger values give a finer mask at the cost of more RAM/CPU.",
    )
    # MỚI (PB-011): per-slide OS-process budgets of the cohort CLI (same names/defaults as 04).
    parser.add_argument("--ram-budget-gb", type=float, default=8.0,
                        help="Per-slide process-tree RSS/commit budget in GB (default: %(default)s)")
    parser.add_argument("--job-timeout-seconds", type=float, default=3600.0,
                        help="Per-slide wall-clock limit in seconds (default: %(default)s)")
    parser.add_argument("--child-row", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--child-row-sha256", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--child-report", default=None, help=argparse.SUPPRESS)
    return parse_stage_args(parser, '02')


def _main(args: argparse.Namespace) -> None:
    """Generate tissue masks for all slides in the manifest."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    selected = getattr(args, "job_record", None)
    rows = [selected_manifest_row(args)] if selected else load_manifest(args.manifest)
    child_row = getattr(args, "child_row", None)
    if child_row is not None:
        # MỚI (PB-011): an isolated-cohort child owns exactly the row its parent admitted.
        if not 0 <= child_row < len(rows) or _row_digest(rows[child_row]) != args.child_row_sha256:
            raise ValueError("Manifest changed during the isolated cohort run")
        rows = [rows[child_row]]
    created = 0

    for row in rows:
        slide_id = row.get("slide_id")
        wsi_path = row.get("wsi_path")
        if not slide_id or not wsi_path:
            continue

        mask_path = Path(args.mask_dir) / f"{slide_id}.png"
        thumb_path = Path(args.mask_dir) / f"{slide_id}_thumb.png"
        if selected and mask_path.exists() and not args.overwrite:
            raise SelectorError("Existing mask requires explicit revision")
        if create_tissue_mask(wsi_path, mask_path, thumb_path, overwrite=args.overwrite, thumb_max_size=args.thumb_max_size):
            created += 1

    print(f"Masks created: {created}")
    return created  # MỚI (PB-011): count for the isolated-cohort parent; output unchanged



def _row_digest(row: dict[str, Any]) -> str:
    """MỚI (PB-011): order-preserving digest of one legacy manifest row (keys may be None)."""
    return hashlib.sha256(json.dumps([[key, value] for key, value in row.items()],
                                     ensure_ascii=True, default=str).encode("utf-8")).hexdigest()


def _write_child_report(path: str, report: dict[str, Any]) -> None:
    """MỚI (PB-011): small typed report for the parent; never exception message text."""
    target = Path(path)
    temporary = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(dict(report, version=1)), encoding="utf-8")
        os.replace(temporary, target)
    except OSError:
        temporary.unlink(missing_ok=True)  # diagnostic only; the exit code still decides


def _read_child_report(path: Path) -> dict[str, Any]:
    """MỚI (PB-011): parent accepts only a bounded, well-typed report of its own child."""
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
    created = report.get("created", 0)
    hint = report.get("hint")  # MỚI (P24 review F1): allowlisted category only
    return {"status": report["status"], "failure_class": failure,
            "created": created if type(created) is int and created >= 0 else 0,
            "hint": hint if hint in _FAILURE_HINTS else None}


# MỚI (P24 review F1): the WSI route needs a pyramid when level 0 alone exceeds the thumbnail
# decode budget (guard kept, no new downsampling policy); the run says what to do instead.
_FAILURE_HINTS = {
    "PYRAMID_REQUIRED": ("single-level image whose thumbnail does not fit the decode budget; the WSI route "
                         "needs a pyramid: convert RGB .btf/.tif with scripts/00b_convert_btf_to_tif.py, "
                         "or ingest it with 03b --mode grid"),
}


def _failure_hint(args: argparse.Namespace, exc: BaseException) -> str | None:
    """MỚI (P24 review F1): bounded category for the parent; probes the header only, never pixels."""
    if type(exc).__name__ != "DecodeBudgetExceeded" or args.child_row is None:
        return None
    try:
        source = load_manifest(args.manifest)[args.child_row]["wsi_path"]
        with SlideReader(source) as reader:
            return "PYRAMID_REQUIRED" if len(reader.level_downsamples) == 1 else None
    except Exception:  # noqa: BLE001 - a hint must never mask the original failure
        return None


def _run_child_slide(args: argparse.Namespace) -> None:
    """MỚI (PB-011): child of the isolated cohort run; unchanged ``_main`` on one row."""
    try:
        created = _main(args)
    except BaseException as exc:
        _write_child_report(args.child_report, {"status": "FAILED", "failure_class": type(exc).__name__[:64],
                                                "hint": _failure_hint(args, exc)})
        raise
    _write_child_report(args.child_report, {"status": "DONE", "created": int(created)})


def _run_isolated_cohort(args: argparse.Namespace) -> int:
    """MỚI (PB-011): the public cohort CLI runs every slide in a fresh OS process.

    Same manifest rows, order and skip rule as the legacy loop; each child runs the
    unchanged ``_main`` on exactly one admitted row (Otsu/mask code and outputs are
    byte-identical). A failing, crashing or over-budget slide ends only its own Job
    Object tree; later slides still run. States go to this run's TaskLedger under
    ``<mask_dir parent>/.stage02_runs`` (outside the mask namespace); logs use
    aliases. Exit 0 = every attempted slide succeeded, 1 = at least one failed.
    """
    from src.kernel import task_ledger
    from src.kernel.process_supervisor import supervise
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if (not np.isfinite(args.ram_budget_gb) or args.ram_budget_gb <= 0
            or not np.isfinite(args.job_timeout_seconds) or args.job_timeout_seconds <= 0):
        raise ValueError("Invalid per-slide resource limits")
    rows = load_manifest(args.manifest)
    mask_dir = Path(args.mask_dir)
    mask_dir.mkdir(parents=True, exist_ok=True)
    runs = mask_dir.resolve().parent / ".stage02_runs"
    runs.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=runs))
    ledger = run_dir / "task_ledger.jsonl"
    rss_limit = int(args.ram_budget_gb * 1024**3)
    script = str(Path(__file__).resolve())
    created = succeeded = failed = attempted = 0
    for number, row in enumerate(rows):
        slide_id, wsi_path = row.get("slide_id"), row.get("wsi_path")
        if not slide_id or not wsi_path:
            continue  # legacy skip rule
        attempted += 1
        alias = mask_alias(slide_id)
        key = task_ledger.make_task_key(str(wsi_path), "02", {"row": number, "run": run_dir.name})
        report = run_dir / f"child-{number:09d}.json"
        command = [sys.executable, "-B", script, "--manifest", str(args.manifest), "--mask-dir", str(args.mask_dir),
                   "--thumb-max-size", str(args.thumb_max_size), "--child-row", str(number),
                   "--child-row-sha256", _row_digest(row), "--child-report", str(report)]
        if args.overwrite:
            command.append("--overwrite")
        try:
            task_ledger.record(key, "PENDING", ledger, stage="02")
            task_ledger.record(key, "RUNNING", ledger, stage="02")
            result = supervise(command, rss_limit=rss_limit, timeout=args.job_timeout_seconds, cwd=Path.cwd())
            result.pop("stdout_tail", None)
            result.pop("stderr_tail", None)  # raw text may carry identifiers
            child = _read_child_report(report)
            if result["error"] is None and child.get("status") == "DONE":
                succeeded += 1
                created += child["created"]
                task_ledger.record(key, "DONE", ledger, stage="02", **result)
            else:
                failed += 1
                reason = child.get("failure_class") or result["error"] or "CHILD_RESULT_MISSING"
                hint = child.get("hint")
                task_ledger.record(key, "FAILED", ledger, stage="02", **dict(result, error=reason, hint=hint))
                LOGGER.error("Slide %s failed: %s%s", alias, reason,
                             f" ({_FAILURE_HINTS[hint]})" if hint else "")
        except Exception as exc:  # supervisor/ledger infrastructure: this slide only
            failed += 1
            task_ledger.record(key, "FAILED", ledger, stage="02", error=type(exc).__name__)
            LOGGER.error("Slide %s failed: %s", alias, type(exc).__name__)
    summary = dict(version=1, slides_in_manifest=len(rows), attempted=attempted, succeeded=succeeded,
                   failed=failed, rss_limit_bytes=rss_limit, timeout_s=float(args.job_timeout_seconds))
    temporary = run_dir / "run_summary.json.tmp"
    temporary.write_text(json.dumps(summary, sort_keys=True), encoding="utf-8")
    os.replace(temporary, run_dir / "run_summary.json")
    print(f"Masks created: {created}")
    if failed:
        LOGGER.error("Slides failed: %d of %d (run TaskLedger: %s)", failed, attempted, run_dir.name)
        return 1
    return 0


def main() -> None:
    """# MỚI: selected child owns exactly one job, including loader lifetime.

    SỬA (PB-011): without a selector the public cohort CLI no longer loops all slides
    in one process; ``_run_isolated_cohort`` gives each slide its own OS process.
    """
    args = parse_args()
    if getattr(args, "job_record", None) is None:
        if args.child_report is None:
            raise SystemExit(_run_isolated_cohort(args))
        _run_child_slide(args)
        return
    with selected_job(args):
        _main(args)

if __name__ == "__main__":
    main()
