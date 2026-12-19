"""# MỚI (P06 R2): shared mask-bundle contract helpers for stage 02 and stage 03.

Additive module; no compute formula lives here. Invariants:

* ``compute_source_fingerprint`` is moved verbatim from ``02_tissue_mask.py``
  (sha256 over ``size`` + first/last ``probe_bytes``); its output is unchanged.
* ``probe_png_ihdr`` reads only the first 33 bytes (signature + IHDR chunk) and
  never decodes pixels, so a legacy full-resolution mask is identified without
  allocation and without the Pillow decompression-bomb check (that guard still
  applies to every real decode).
* ``rgb_policy_identity`` drops only data-derived fields (percentile windows and
  their sampling details); the policy formula itself is owned by P05.
* ``mask_alias`` pseudonymizes identifiers for logs/errors (CLAUDE.md §5).
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import struct
import zlib
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from . import privacy

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_HEADER_BYTES = 33  # 8 signature + 4 length + 4 type + 13 IHDR data + 4 CRC
_PNG_MAX_DIM = 0x7FFFFFFF
# Data-derived members of the P05 channel_policy report: identical policy, different data.
RGB_POLICY_DERIVED_KEYS = frozenset({"windows", "sample_stride", "sample_pixels_per_channel"})
_SALT_ROOT = Path(__file__).resolve().parents[2]


def compute_source_fingerprint(path: str | Path, probe_bytes: int = 1 << 20) -> str:
    """MỚI: fingerprint nguồn bounded-read cho geometry contract.

    sha256 over: ``size:<bytes>\\n`` + first ``probe_bytes`` + last
    ``probe_bytes`` của file nguồn. Bounded (≤2 MiB đọc) nên rẻ và deterministic
    cho file WSI >6GB; không đọc toàn file. Cùng nội dung -> cùng fingerprint;
    đổi size hoặc đầu/cuối file -> fingerprint khác.
    """
    source_file = Path(path)
    size = source_file.stat().st_size
    digest = hashlib.sha256()
    digest.update(f"size:{size}\n".encode("utf-8"))
    with source_file.open("rb") as handle:
        digest.update(handle.read(probe_bytes))
        if size > 2 * probe_bytes:
            handle.seek(-probe_bytes, os.SEEK_END)
        digest.update(handle.read(probe_bytes))
    return digest.hexdigest()


def probe_png_ihdr(path: str | Path) -> tuple[int, int] | None:
    """Return PNG ``(width, height)`` from the IHDR chunk without decoding pixels.

    Returns ``None`` when the file does not start with the PNG signature (the
    caller keeps its Pillow lazy-header path for other formats). Raises
    ``ValueError`` for a truncated/corrupt header, a first chunk that is not a
    13-byte IHDR, a CRC mismatch or a zero/out-of-range dimension.
    """
    with Path(path).open("rb") as handle:
        head = handle.read(_PNG_HEADER_BYTES)
    if not head.startswith(PNG_SIGNATURE):
        return None
    if len(head) < _PNG_HEADER_BYTES:
        raise ValueError("truncated PNG header")
    length, chunk_type = struct.unpack(">I4s", head[8:16])
    if chunk_type != b"IHDR" or length != 13:
        raise ValueError("first PNG chunk is not a 13-byte IHDR")
    (crc,) = struct.unpack(">I", head[29:33])
    if zlib.crc32(head[12:29]) & 0xFFFFFFFF != crc:
        raise ValueError("PNG IHDR CRC mismatch")
    width, height = struct.unpack(">II", head[16:24])
    if not (0 < width <= _PNG_MAX_DIM and 0 < height <= _PNG_MAX_DIM):
        raise ValueError(f"PNG IHDR reports invalid dims {width}x{height}")
    return int(width), int(height)


def probe_png_storage_bytes_per_pixel(path: str | Path) -> int | None:
    """# MỚI (Draft_v3 review MP-01): bytes/pixel Pillow allocates when decoding this PNG.

    From IHDR bit depth / colour type only (no decode): grayscale <= 8 bit and
    palette -> 1; everything else (16-bit gray, RGB, gray+alpha, RGBA) -> 4
    (Pillow stores multi-band images 4 bytes/pixel; conservative for 16-bit gray).
    ``None`` for a non-PNG file. Header validity is checked by ``probe_png_ihdr``.
    """
    if probe_png_ihdr(path) is None:
        return None
    with Path(path).open("rb") as handle:
        head = handle.read(_PNG_HEADER_BYTES)
    bit_depth, color_type = head[24], head[25]
    if color_type == 3 or (color_type == 0 and bit_depth <= 8):
        return 1
    return 4


def json_normalized(value: Any) -> Any:
    """JSON round trip (tuples -> lists, finite numbers only) for stable comparison."""
    return json.loads(json.dumps(value, allow_nan=False, sort_keys=True))


def rgb_policy_identity(report: Any) -> Any:
    """Comparable identity of a ``SlideReader.capability_report()['channel_policy']``.

    ``None`` stays ``None``. Data-derived members of the nested ``policy`` object
    (percentile windows and sampling details) are dropped; every other member is
    kept, so an unknown future policy field compares strictly (fail-closed).
    SỬA (Draft_v3 review IP-05): with ``window_mode == "fixed"`` the windows are a
    configured parameter, not data-derived, and stay part of the identity.
    """
    if report is None:
        return None
    identity = json_normalized(report)
    if isinstance(identity, dict) and isinstance(identity.get("policy"), dict):
        policy = identity["policy"]
        derived = (RGB_POLICY_DERIVED_KEYS - {"windows"} if policy.get("window_mode") == "fixed"
                   else RGB_POLICY_DERIVED_KEYS)
        identity["policy"] = {key: value for key, value in policy.items() if key not in derived}
    return identity


def has_conversion_policy(report: Any) -> bool:
    """True when mask pixels depend on a multichannel -> RGB conversion policy (P05 C-class)."""
    return isinstance(report, dict) and (
        report.get("plane_kind") == "ome_channels" or report.get("policy") is not None
    )


@functools.lru_cache(maxsize=1)
def _alias_salt() -> bytes:
    """# SỬA (Draft_v3 review IP-06): resolve the workspace salt once per process.

    Keeps aliases stable within a run even when the salt file cannot be persisted.
    """
    return privacy.get_salt(_SALT_ROOT)


def mask_alias(value: Any) -> str:
    """Pseudonym for a slide/mask identifier in logs and error messages.

    ``SLIDE-…`` prefix with the salt of the workspace root (never the CWD); aliases
    join with other stages only when they resolve the same salt. Fail-safe: never
    returns the raw value.
    """
    try:
        return privacy.pseudonymize(str(value), salt=_alias_salt(), prefix="SLIDE")
    except Exception:  # noqa: BLE001 - logging must never leak or crash
        return "<redacted>"


_MIN_REDACT_TOKEN = 4  # shorter tokens would corrupt unrelated text


def _redaction_tokens(values: tuple[Any, ...]) -> list[str]:
    tokens: set[str] = set()
    for value in values:
        if value is None:
            continue
        if isinstance(value, Path):
            tokens.update({str(value), value.name, value.stem})
        else:
            tokens.add(str(value))
    return sorted((t for t in tokens if len(t) >= _MIN_REDACT_TOKEN), key=len, reverse=True)


def _exception_texts(exc: BaseException) -> Iterator[str]:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(seen) < 8:
        seen.add(id(current))
        yield str(current)
        for attr in ("filename", "filename2"):
            extra = getattr(current, attr, None)
            if extra is not None:
                yield str(extra)
        current = current.__cause__ or current.__context__


def _clone_exception(exc: BaseException, message: str) -> BaseException:
    cls = type(exc)
    try:
        if isinstance(exc, OSError) and exc.errno is not None:
            return cls(exc.errno, message)
        return cls(message)
    except Exception:  # noqa: BLE001 - constructor with a different signature
        return RuntimeError(f"{cls.__name__}: {message}")


@contextmanager
def redacted_errors(alias: str, *raw: Any,
                    trusted: tuple[type[BaseException], ...] = ()) -> Iterator[None]:
    """# MỚI (Draft_v3 review IP-01/02/03): no raw identifier escapes a P06 boundary.

    An exception whose text, OS filenames or cause/context chain mentions one of
    ``raw`` (paths: full path, file name and stem; other values verbatim, tokens of
    at least 4 characters) is re-raised as the same type with the tokens replaced
    by ``alias`` and ``from None`` (the identifying chain is dropped; the original
    type name stays in the message of wrapped errors). Other exceptions propagate
    untouched; control-flow exceptions are never wrapped. ``trusted`` types carry
    messages already built from the alias: their text is kept verbatim and only an
    identifying cause/context chain is dropped (short stems never corrupt words).
    """
    tokens = _redaction_tokens(raw)
    try:
        yield
    except (KeyboardInterrupt, SystemExit, GeneratorExit):
        raise
    except BaseException as exc:
        if not tokens or not any(token in text for text in _exception_texts(exc) for token in tokens):
            raise
        if isinstance(exc, trusted):
            chain = exc.__cause__ or exc.__context__
            if chain is None or not any(token in text for text in _exception_texts(chain) for token in tokens):
                raise  # own aliased message; any token match there is incidental text
            raise _clone_exception(exc, str(exc)) from None  # keep the message, drop the chain
        source =exc.strerror if isinstance(exc, OSError) and exc.errno is not None and exc.strerror else str(exc)
        message = source
        for token in tokens:
            message = message.replace(token, alias)
        if message == source:  # identifier only in OS filenames or the cause chain
            message = f"{message} (identifier redacted: {alias})"
        raise _clone_exception(exc, message) from None
