"""# MỚI: Bounded, metadata-only source inspection in a fresh OS process.

No raster is decoded or converted; headers do not certify pixel decodability.
Companion contents, including non-image files, participate in the source hash.
"""
from __future__ import annotations

import configparser
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
import time
from typing import Any, Iterator

try:  # MỚI (QA/SEC 2026-11-28, SEC-10): tifffile names the source file in its warnings; mask it first.
    from src.utils.logger import redact_library_logs
except ImportError:  # loaded by file path outside the repository package
    pass
else:
    redact_library_logs()


class SourceRejected(ValueError):
    """A fixed, identifier-free reason suitable for a local status stream."""


def local_path(value: str | Path, base: Path | None = None) -> Path:
    """Keep lexical paths until every ancestor has passed the no-link policy."""
    path = Path(value).expanduser()
    return Path(os.path.abspath((base / path) if base and not path.is_absolute() else path))


def safe_stat(path: Path) -> os.stat_result:
    """Reject symlinks/reparse points, including ancestors, before opening."""
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise SourceRejected("LINK_OR_REPARSE")
    return info


def canonical_path(path: Path, info: os.stat_result) -> Path:
    """# MỚI (P04-F5): legacy ``Path.resolve()`` spelling of an admitted lexical path.

    Call only with the ``safe_stat(path)`` result, i.e. after every ancestor was
    proven not to be a link/reparse point. Resolution can then only change letter
    case, 8.3 short names or a drive mapping, as the legacy builder's
    ``Path(raw_dir).resolve()`` did. The new spelling must name the same physical
    file (dev+ino); without an inode number the lexical spelling is kept.
    """
    resolved = Path(os.path.realpath(path))
    if str(resolved) == str(path) or not info.st_ino:
        return path
    again = safe_stat(resolved)
    if (again.st_dev, again.st_ino) != (info.st_dev, info.st_ino):
        raise SourceRejected("SOURCE_CHANGED")
    return resolved


def identity(path: Path, info: os.stat_result | None = None) -> str:
    """Physical identity deduplicates hardlinks; paths do not imply patients."""
    info = info or safe_stat(path)
    return (f"inode:{info.st_dev}:{info.st_ino}" if info.st_ino
            else "path:" + os.path.normcase(str(path)))


def stat_record(info: os.stat_result) -> dict[str, int]:
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns,
            "dev": info.st_dev, "ino": info.st_ino}


def _same_file_version(left: dict[str, int], right: dict[str, int]) -> bool:
    """# MỚI (P04-F2): fields that path stat and handle stat report alike.

    Windows CPython 3.12+ fills path-stat ``st_ctime`` with the creation time but
    ``os.fstat`` with the change time, so ctime is compared only within one API.
    """
    return all(left[key] == right[key] for key in ("size", "mtime_ns", "dev", "ino"))


def stable_digest(path: Path, stable_seconds: float = 0.05,
                  block_bytes: int = 1024 * 1024) -> dict[str, Any]:
    """Full SHA256 plus before/after fstat and path stat; never a stat-only hash.

    # SỬA (P04-F2): ctime stays in both same-API comparisons (handle before/after
    the read, path before/after the stable interval); the cross-API check that the
    opened handle is the stat'ed file version uses size/mtime/dev/ino only.
    """
    before = safe_stat(path)
    if not stat.S_ISREG(before.st_mode):
        raise SourceRejected("NOT_REGULAR_FILE")
    started = time.monotonic()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        opened = stat_record(os.fstat(handle.fileno()))
        if not _same_file_version(opened, stat_record(before)):
            raise SourceRejected("SOURCE_CHANGED")
        for block in iter(lambda: handle.read(block_bytes), b""):
            digest.update(block)
        if stat_record(os.fstat(handle.fileno())) != opened:
            raise SourceRejected("SOURCE_CHANGED")
    remaining = stable_seconds - (time.monotonic() - started)
    if remaining > 0:
        time.sleep(remaining)
    if stat_record(safe_stat(path)) != stat_record(before):
        raise SourceRejected("SOURCE_CHANGED")
    return {"sha256": digest.hexdigest(), "stat": stat_record(before), "identity": identity(path, before)}


def _ini(path: Path, limit: int) -> configparser.ConfigParser:
    safe_stat(path)
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise SourceRejected("METADATA_LIMIT")
    parser = configparser.ConfigParser(interpolation=None, strict=True)
    try:
        parser.read_string(data.decode("utf-8-sig"))
    except (UnicodeError, configparser.Error) as exc:
        raise SourceRejected("MALFORMED_COMPANION_INDEX") from exc
    return parser


def _relative_dependency(base: Path, value: str) -> Path:
    value = value.strip().strip('"').replace("\\", os.sep)
    if "\x00" in value:  # MỚI (P04 Draft_v3 review AP-3): per-input rejection, not a ValueError abort
        raise SourceRejected("MALFORMED_COMPANION_INDEX")
    path = local_path(value, base)
    if not value or not path.is_relative_to(base):
        raise SourceRejected("COMPANION_OUTSIDE_ROOT")
    return path


def declared_companions(path: Path, limit: int = 1024 * 1024) -> Iterator[Path]:
    """Yield declared files, including missing ones; MRXS tree is added by scanner.

    OpenSlide format contracts: openslide.org/formats/{mirax,hamamatsu}/.
    Non-UTF8/oversize indexes require a future explicit parser policy.
    """
    suffix = path.suffix.lower()
    if suffix == ".mrxs":
        base = path.with_suffix("")
        ini_path = base / "Slidedat.ini"
        yield ini_path
        parser = _ini(ini_path, limit)
        if not parser.has_option("HIERARCHICAL", "INDEXFILE") or not parser.has_section("DATAFILE"):
            raise SourceRejected("MALFORMED_COMPANION_INDEX")
        # SỬA (P04-F1): only FILE_<n> keys name data files. FILE_COUNT, mandatory in
        # OpenSlide's MIRAX reader, is a count; when present it must cover FILE_0..n-1.
        data = [value for key, value in parser.items("DATAFILE") if re.fullmatch(r"file_[0-9]+", key)]
        if parser.has_option("DATAFILE", "FILE_COUNT"):
            count = parser.get("DATAFILE", "FILE_COUNT").strip()
            # Bounded digits: int() of >4300 digits raises ValueError on CPython 3.10.7+.
            if (not re.fullmatch(r"[0-9]{1,9}", count) or not 0 < int(count) <= len(data)
                    or not all(parser.has_option("DATAFILE", f"FILE_{index}") for index in range(int(count)))):
                raise SourceRejected("MALFORMED_COMPANION_INDEX")
        yield _relative_dependency(base, parser.get("HIERARCHICAL", "INDEXFILE"))
        for value in data:
            yield _relative_dependency(base, value)
        if not data:
            raise SourceRejected("MISSING_COMPANIONS")
    elif suffix in {".vms", ".vmu"}:
        parser = _ini(path, limit)
        section = "Virtual Microscope Specimen" if suffix == ".vms" else "Uncompressed Virtual Microscope Specimen"
        if not parser.has_section(section):
            raise SourceRejected("MALFORMED_COMPANION_INDEX")
        images = maps = 0
        for key, value in parser.items(section):
            if key == "imagefile" or key.startswith("imagefile("):
                images += 1
            elif key == "mapfile":
                maps += 1
            elif key not in {"optimisationfile", "macroimage"}:
                continue
            yield _relative_dependency(path.parent, value)
        if not images or not maps:
            raise SourceRejected("MISSING_COMPANIONS")


def process_token() -> dict[str, Any]:
    """# MỚI: PID plus creation time; Windows reuses PIDs after a child exits.

    The pair (pid, pid_created_ns) identifies one process instance, so a reused
    PID never collapses two distinct probe invocations into one. POSIX stores the
    raw /proc/self/stat starttime clock ticks (unique within one boot); a platform
    without either source reports None and callers must not claim instance proof.
    """
    created: int | None = None
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            kernel32 = ctypes.windll.kernel32
            # Pseudo-handles are pointer-sized; a 32-bit default loses the -1 handle.
            kernel32.GetProcessTimes.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.FILETIME),
                                                 ctypes.POINTER(wintypes.FILETIME),
                                                 ctypes.POINTER(wintypes.FILETIME),
                                                 ctypes.POINTER(wintypes.FILETIME))
            kernel32.GetProcessTimes.restype = wintypes.BOOL
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            creation, exit_time = wintypes.FILETIME(), wintypes.FILETIME()
            kernel_time, user_time = wintypes.FILETIME(), wintypes.FILETIME()
            if kernel32.GetProcessTimes(kernel32.GetCurrentProcess(), ctypes.byref(creation),
                                        ctypes.byref(exit_time), ctypes.byref(kernel_time),
                                        ctypes.byref(user_time)):
                created = (creation.dwHighDateTime << 32 | creation.dwLowDateTime) * 100
        except (AttributeError, OSError, ValueError):
            created = None
    else:
        try:
            fields = Path("/proc/self/stat").read_text(encoding="ascii").rsplit(")", 1)[1].split()
            created = int(fields[19])  # starttime, clock ticks since boot
        except (IndexError, OSError, ValueError):
            created = None
    return {"pid": os.getpid(), "pid_created_ns": created}


OME_XML_MAX_BYTES = 4 * 1024 * 1024


def _ome_size_c(handle: Any) -> int | None:
    """# MỚI (P04-F6): largest OME ``Pixels@SizeC``; None when absent, oversized or unparseable.

    Reads only the already-parsed first-page ImageDescription (bounded); no pixels.
    """
    try:
        if not handle.is_ome:
            return None
        text = handle.pages.first.description
        if not text or len(text.encode("utf-8", "surrogatepass")) > OME_XML_MAX_BYTES:
            return None
        import xml.etree.ElementTree as ElementTree
        sizes = [element.get("SizeC") for element in ElementTree.fromstring(text).iter()
                 if element.tag.rsplit("}", 1)[-1] == "Pixels"]
        values = [int(size) for size in sizes if size and re.fullmatch(r"[0-9]{1,6}", size)]
        return max(values) if values and len(values) == len(sizes) else None
    except Exception:  # noqa: BLE001 - metadata hint only; unknown stays explicit None
        return None


def probe_header(path: Path, max_pages: int = 4096) -> dict[str, Any]:
    """Describe one logical entrypoint; never promote IFDs to independent slides."""
    with path.open("rb") as handle:
        magic = handle.read(16)
    result: dict[str, Any] = {
        "width": None, "height": None, "pages": None, "pyramid": None,
        "tiled": None, "stripped": None, "channels": None, "bit_depth": None,
        "source_role": "metadata_only", "backend": None, "magic": None,
        "pixel_validation": "not_decoded", "modality": None,
    }
    tiff = magic[:4] in {b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"}
    if tiff:
        import tifffile
        result.update(magic="TIFF", backend="tifffile")
        # Cap counts and release cached pages; do not inspect series/OME arrays.
        with tifffile.TiffFile(path) as handle:
            handle.pages.cache = False
            count = 0
            result.update(tiled=False, stripped=False, pyramid=False)
            first = None
            mixed = False
            for page in handle.pages:
                count += 1
                if count > max_pages:
                    raise SourceRejected("PAGE_LIMIT")
                current = (int(page.imagewidth), int(page.imagelength), int(page.samplesperpixel),
                           int(page.bitspersample))
                if first is None:
                    first = current
                mixed |= current[2:] != first[2:]
                result["pyramid"] |= bool(page.subifds) or bool(page.is_reduced)
                result["tiled"] |= bool(page.is_tiled)
                result["stripped"] |= not bool(page.is_tiled)
            if first is None:
                raise SourceRejected("MALFORMED_HEADER")
            # SỬA (P04-F6): planar OME stores one channel per IFD (SamplesPerPixel=1), so
            # 'channels' is the larger of SamplesPerPixel and OME Pixels@SizeC; it never
            # under-counts and is never lower than the Draft_v2 value. Raw facts additive.
            size_c = _ome_size_c(handle)
            result.update(width=first[0], height=first[1], pages=count,
                          channels=None if mixed else max(first[2], size_c or 0),
                          samples_per_pixel=None if mixed else first[2], ome_size_c=size_c,
                          bit_depth=None if mixed else first[3],
                          mixed_page_layout=mixed, ome=bool(handle.is_ome),
                          page_count_scope="top_level_IFDs", subifd_policy="metadata_only")
            if not mixed and first[2:] == (3, 8) and count == 1 and not result["pyramid"]:
                result["source_role"] = "raster_image"
    elif magic.startswith(b"\x89PNG\r\n\x1a\n") or magic.startswith(b"\xff\xd8\xff"):
        from PIL import Image
        with Image.open(path) as handle:
            expected = "PNG" if magic.startswith(b"\x89PNG") else "JPEG"
            if handle.format != expected:
                raise SourceRejected("HEADER_BACKEND_MISMATCH")
            result.update(width=handle.width, height=handle.height, pages=1, pyramid=False,
                          channels=len(handle.getbands()), backend="Pillow", magic=expected,
                          source_role="raster_image" if handle.mode == "RGB" else "metadata_only",
                          bit_depth=16 if handle.mode.startswith("I;16") else (8 if handle.mode in {"RGB", "RGBA", "L", "P", "CMYK"} else None))
    elif path.suffix.lower() in {".mrxs", ".vms", ".vmu"}:
        result["magic"] = "MIRAX_ENTRYPOINT" if path.suffix.lower() == ".mrxs" else "INI"
    else:
        raise SourceRejected("MALFORMED_HEADER")
    # A successful vendor probe, not an extension, is the WSI classification.
    if tiff or path.suffix.lower() in {".mrxs", ".vms", ".vmu"}:
        try:
            import openslide
            vendor = openslide.OpenSlide.detect_format(str(path))
            if vendor:
                with openslide.OpenSlide(str(path)) as slide:
                    result.update(width=int(slide.dimensions[0]), height=int(slide.dimensions[1]),
                                  level_count=int(slide.level_count), vendor=vendor,
                                  pyramid=bool(result["pyramid"]) or slide.level_count > 1)
                    result["backend"] = "openslide" if not tiff else "tifffile+openslide"
                    if vendor != "generic-tiff":
                        result["source_role"] = "wsi"
        except (ImportError, OSError):
            result["vendor_probe"] = "unavailable_or_failed"
    if result["width"] is None or result["height"] is None:
        raise SourceRejected("BACKEND_UNAVAILABLE_OR_UNSUPPORTED")
    if result["width"] <= 0 or result["height"] <= 0:
        raise SourceRejected("MALFORMED_HEADER")
    return result


def worker(request_file: Path) -> None:
    """One source per invocation; input/output streams remain bounded on disk."""
    request = json.loads(request_file.read_text(encoding="utf-8"))
    out = request_file.parent
    policy = request["policy"]
    database = sqlite3.connect(Path(request["database"]).as_uri() + "?mode=ro", uri=True)
    database.execute("PRAGMA cache_size=-2048")
    database.execute("PRAGMA mmap_size=0")
    digest = hashlib.sha256()
    try:
        with (out / "fingerprints.jsonl").open("w", encoding="utf-8") as handle:
            for (locator,) in database.execute("SELECT locator FROM dependencies WHERE source_id=? ORDER BY locator", (request["source_id"],)):
                proof = stable_digest(Path(locator), policy["stable_seconds"], policy["hash_block_bytes"])
                record = {"locator": locator, **proof}
                line = json.dumps(record, sort_keys=True, ensure_ascii=False)
                handle.write(line + "\n")
                digest.update((line + "\n").encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        metadata = probe_header(Path(request["locator"]), policy["max_pages"])
        # Detect changes occurring during backend header parsing as well.
        with (out / "fingerprints.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                item = json.loads(line)
                if stat_record(safe_stat(Path(item["locator"]))) != item["stat"]:
                    raise SourceRejected("SOURCE_CHANGED")
        token = process_token()
        result = {"status": "OK", "metadata": metadata, "content_set_sha256": digest.hexdigest(), **token}
    except Exception as exc:
        reason = str(exc) if isinstance(exc, SourceRejected) else type(exc).__name__
        result = {"status": "REJECTED", "reason": reason, **process_token()}
    finally:
        database.close()
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
