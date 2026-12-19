"""# MỚI (INPUT-IMPORT, 2026-11-26): đưa file input từ ngoài vào ``data/raw`` theo đúng layout các stage đọc.

Ba route (người dùng quyết định; ``probe_unit`` chỉ gợi ý theo cùng quy tắc mà GUI hiển thị):

* ``wsi``         → ``<slides root>/<tên>/<file gốc>`` (+ companion): 01 ``--raw-dir <root> --recursive`` → 02 → 03 → 04.
* ``patch_small`` → ``<small root>/<tên>/…``: patch đã cắt, cả hai cạnh ≤ ``small_max`` (224 px): 03b ``--mode resize`` → 04.
* ``patch_large`` → ``<large root>/<tên>/…``: ảnh/patch lớn hơn 224 px: 03b ``--mode grid`` → 04.

Bất biến:

* Chỉ copy byte-identical theo chunk; không giải mã pixel; file nguồn không bao giờ bị sửa, đổi tên hay xoá.
* Mỗi input là MỘT thư mục đích ``<root>/<tên>``: ``<tên>`` = tên file bỏ phần mở rộng (``.ome.tif``/``.ome.tiff``/
  ``.ome.btf`` bỏ cả hai phần) hoặc tên thư mục nguồn. Companion của định dạng nhiều file giữ nguyên vị trí tương
  đối (MIRAX ``<stem>/``, file do index VMS/VMU khai báo, các instance DICOM cùng thư mục). Đây đúng là layout mà
  03b đọc (mỗi thư mục con của ``--input-dir`` là một slide) và 01 đọc khi quét đệ quy.
* Atomic: copy vào ``<root>/../.import_staging/<tên>.<pid>-<hex>/`` (cùng volume, ngoài mọi root mà 01/03b quét),
  kiểm tra kích thước (và SHA-256 khi ``verify``), rồi đổi tên thư mục MỘT lần. Stage đọc input không bao giờ thấy
  thư mục dở dang. Không ghi đè: thư mục đích đã có với nội dung khác bị từ chối; cùng tên file và kích thước là
  ``present`` (chạy lại/resume idempotent).
* Phân loại chỉ đọc header bằng ``registry_probe.probe_header`` (hợp đồng P04 mà 01 và 03b dùng).
* Log và ledger chỉ dùng pseudonym (``privacy.pseudonymize``); kế hoạch JSON (``plan_payload``) có đường dẫn thô và
  chỉ dành cho GUI cục bộ.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import stat
import time
from typing import Any, Callable, Iterable, Iterator, Mapping

from src.utils import privacy

ROOT = Path(__file__).resolve().parents[2]
ROUTES = ("wsi", "patch_small", "patch_large")
DEFAULT_ROOTS = {"wsi": "data/raw/slides", "patch_small": "data/raw/prepped_patches_small",
                 "patch_large": "data/raw/prepped_patches_large"}
SMALL_MAX_PX = 224
PLAN_VERSION = 1
OME_SUFFIXES = (".ome.tiff", ".ome.tif", ".ome.btf")
RASTER_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg"})
TIFF_EXTENSIONS = frozenset({".tif", ".tiff", ".btf"})
# Vendor whole-slide formats that stage 01 admits (subset of source_registry.SUPPORTED_EXTENSIONS).
VENDOR_WSI_EXTENSIONS = frozenset({".svs", ".ndpi", ".mrxs", ".qptiff", ".bif", ".vms", ".vmu"})
# WSI formats accepted for copying only: no stage of this repository reads them yet.
UNSUPPORTED_WSI_EXTENSIONS = frozenset({".isyntax", ".czi", ".dcm", ".scn", ".svslide"})
# == scripts/03b_ingest_prepped_patches.py SUPPORTED_EXTENSIONS (contract test keeps them equal).
PREPPED_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".btf"})
# == src/utils/source_registry.py SUPPORTED_EXTENSIONS (contract test keeps them equal).
WSI_FLOW_EXTENSIONS = frozenset({".tif", ".tiff", ".btf", ".svs", ".ndpi", ".mrxs", ".qptiff",
                                 ".bif", ".vms", ".vmu", ".png", ".jpg", ".jpeg"})
IMPORTABLE_EXTENSIONS = RASTER_EXTENSIONS | TIFF_EXTENSIONS | VENDOR_WSI_EXTENSIONS | UNSUPPORTED_WSI_EXTENSIONS
STAGING_DIR_NAME = ".import_staging"
CHUNK_BYTES = 8 * 1024 * 1024
MAX_FOLDER_ENTRIES = 100_000
MAX_UNIT_FILES = 100_000
MAX_PROBE_PER_FOLDER = 64
MAX_SOURCES = 10_000
RENAME_RETRIES = 12
_REPARSE = 0x400
_NAME_SURROGATE = 0x20000000  # symlinks and junctions; cloud placeholders are not name surrogates
_BAD_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = frozenset({"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))})


class ImportFailed(RuntimeError):
    """One input could not be imported; ``code`` is a fixed, identifier-free reason."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Member:
    """One source file and its path inside the destination folder."""

    source: Path
    relative: PurePosixPath
    size: int
    mtime_ns: int


@dataclass
class ImportUnit:
    """One input → one destination folder ``<root>/<name>``."""

    source: Path
    origin: str  # "file" | "folder"
    name: str
    ext: str
    family: str  # wsi | wsi_unsupported | raster | tiff | patch_set | dicom | unknown
    members: list[Member] = field(default_factory=list)
    entry: Path | None = None
    ignored: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    probe: dict[str, Any] | None = None
    probed: int = 0
    dims_min: tuple[int, int] | None = None
    dims_max: tuple[int, int] | None = None
    suggested: str | None = None
    allowed: tuple[str, ...] = ()

    @property
    def bytes(self) -> int:
        return sum(member.size for member in self.members)

    @property
    def unsupported(self) -> bool:
        return self.family in {"wsi_unsupported", "dicom"}


# --------------------------------------------------------------------------- names and links
def alias(name: str) -> str:
    """Pseudonym of a unit name (workspace salt): the same alias the GUI shows for that slide id."""
    try:
        return privacy.pseudonymize(name, salt=privacy.get_salt(ROOT), prefix="SLIDE")
    except Exception:  # noqa: BLE001 - never fall back to the raw value
        return "SLIDE-REDACTED"


def compound_suffix(filename: str) -> str:
    """Lower-case extension; OME-TIFF double extensions count as one."""
    lowered = filename.lower()
    for suffix in OME_SUFFIXES:
        if lowered.endswith(suffix):
            return suffix
    return Path(lowered).suffix


def _base_ext(ext: str) -> str:
    """``.ome.tiff`` → ``.tiff``; every other extension unchanged."""
    return "." + ext.rsplit(".", 1)[-1] if ext.startswith(".ome.") else ext


def safe_unit_name(raw: str) -> str | None:
    """Folder name usable on Windows and POSIX, never hidden, never a device name."""
    name = str(raw).rstrip(" .")
    if (not name or name in {".", ".."} or name.startswith(".") or _BAD_NAME.search(name)
            or name.split(".")[0].upper() in _RESERVED or len(name.encode("utf-8")) > 150):
        return None
    return name


def is_link(info: os.stat_result) -> bool:
    """Symlink or junction (name-surrogate reparse point). Cloud placeholders are ordinary files.

    Windows ``lstat`` opens name surrogates itself and reports their tag; other reparse points are
    resolved by the OS like ``stat`` (tag 0), so they are read as the file they stand for.
    """
    if stat.S_ISLNK(info.st_mode):
        return True
    if getattr(info, "st_file_attributes", 0) & _REPARSE:
        return bool((getattr(info, "st_reparse_tag", 0) or 0) & _NAME_SURROGATE)
    return False


def is_reparse(info: os.stat_result) -> bool:
    """Any link or reparse point (destination policy of the pipeline: never written through)."""
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & _REPARSE)


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except OSError:
        return None


def absolute(path: str | Path, base: Path = ROOT) -> Path:
    """Lexical absolute path; relative values are taken from the workspace root."""
    candidate = Path(str(path)).expanduser()
    return Path(os.path.abspath(candidate if candidate.is_absolute() else base / candidate))


# --------------------------------------------------------------------------- unit resolution
def _member(path: Path, relative: PurePosixPath) -> Member:
    info = os.lstat(path)
    if is_link(info):
        raise ImportFailed("LINK_OR_REPARSE")
    if not stat.S_ISREG(info.st_mode):
        raise ImportFailed("NOT_REGULAR_FILE")
    return Member(path, relative, int(info.st_size), int(info.st_mtime_ns))


def _walk_tree(base: Path, prefix: PurePosixPath) -> Iterator[Member]:
    """Every regular file under ``base`` (MIRAX data folder); links are refused, the count is bounded."""
    pending = [(base, prefix)]
    count = 0
    while pending:
        folder, rel = pending.pop()
        with os.scandir(folder) as entries:
            for entry in sorted(entries, key=lambda item: item.name):
                info = entry.stat(follow_symlinks=False)
                if is_link(info):
                    raise ImportFailed("LINK_OR_REPARSE")
                if stat.S_ISDIR(info.st_mode):
                    pending.append((Path(entry.path), rel / entry.name))
                    continue
                count += 1
                if count > MAX_UNIT_FILES:
                    raise ImportFailed("TOO_MANY_FILES")
                yield Member(Path(entry.path), rel / entry.name, int(info.st_size), int(info.st_mtime_ns))


def _reject_linked_folders(base: Path, target: Path) -> None:
    """# MỚI (QA/SEC 2026-11-28, SEC-05): every folder between ``base`` and ``target`` is a plain folder.

    ``_member`` only lstat-s the companion file itself; a junction/symlink folder declared by a VMS/VMU index
    (``ImageFile=j\\img.jpg``) would otherwise be followed and copy files from outside the source folder.
    Same rule as the source policy: symlinks/junctions (name surrogates) are refused, cloud placeholders are not.
    """
    current = target.parent
    while current != base and base in current.parents:
        info = _lstat(current)
        if info is not None and is_link(info):
            raise ImportFailed("LINK_OR_REPARSE")
        current = current.parent


def _companions(unit: ImportUnit, path: Path) -> None:
    """Append the files a multi-file format needs next to its entrypoint."""
    ext = unit.ext
    if ext == ".mrxs":
        data = path.with_suffix("")
        info = _lstat(data)
        if info is None or not stat.S_ISDIR(info.st_mode):
            raise ImportFailed("MISSING_MIRAX_DATA_FOLDER")
        if is_link(info):
            raise ImportFailed("LINK_OR_REPARSE")
        if not (data / "Slidedat.ini").is_file():
            raise ImportFailed("MISSING_MIRAX_SLIDEDAT")
        unit.members.extend(_walk_tree(data, PurePosixPath(data.name)))
    elif ext in {".vms", ".vmu"}:
        from src.utils.registry_probe import SourceRejected, declared_companions
        try:
            for companion in declared_companions(path):
                relative = PurePosixPath(*companion.relative_to(path.parent).parts)
                _reject_linked_folders(path.parent, companion)  # MỚI (QA/SEC 2026-11-28, SEC-05)
                if not companion.is_file():
                    raise ImportFailed("MISSING_COMPANION")
                unit.members.append(_member(companion, relative))
        except SourceRejected as exc:
            raise ImportFailed(str(exc)) from exc
    elif ext == ".dcm":
        siblings = 0
        with os.scandir(path.parent) as entries:
            for entry in sorted(entries, key=lambda item: item.name):
                if entry.name == path.name or not entry.name.lower().endswith(".dcm"):
                    continue
                siblings += 1
                if siblings > MAX_UNIT_FILES:
                    raise ImportFailed("TOO_MANY_FILES")
                info = entry.stat(follow_symlinks=False)
                if not is_link(info) and stat.S_ISREG(info.st_mode):
                    unit.members.append(Member(Path(entry.path), PurePosixPath(entry.name), int(info.st_size),
                                               int(info.st_mtime_ns)))


def _file_unit(path: Path) -> ImportUnit:
    ext = compound_suffix(path.name)
    stem = path.name[: len(path.name) - len(ext)] if ext else path.name
    name = safe_unit_name(stem)
    if ext in UNSUPPORTED_WSI_EXTENSIONS:
        family = "dicom" if ext == ".dcm" else "wsi_unsupported"
    elif ext in VENDOR_WSI_EXTENSIONS:
        family = "wsi"
    elif _base_ext(ext) in TIFF_EXTENSIONS:
        family = "tiff"
    elif ext in RASTER_EXTENSIONS:
        family = "raster"
    else:
        family = "unknown"
    unit = ImportUnit(source=path, origin="file", name=name or "", ext=ext, family=family, entry=path)
    if family == "unknown":
        unit.errors.append("UNSUPPORTED_EXTENSION")
        return unit
    if name is None:
        unit.errors.append("INVALID_NAME")
    try:
        unit.members.append(_member(path, PurePosixPath(path.name)))
        _companions(unit, path)
    except ImportFailed as exc:
        unit.errors.append(exc.code)
    except OSError as exc:
        unit.errors.append(type(exc).__name__)
    return unit


def _folder_unit(path: Path) -> ImportUnit:
    """A folder is ONE patch set (images directly inside) or ONE DICOM series; WSI files inside are not taken."""
    name = safe_unit_name(path.name)
    unit = ImportUnit(source=path, origin="folder", name=name or "", ext="", family="patch_set")
    if name is None:
        unit.errors.append("INVALID_NAME")
    images: list[Member] = []
    dicom: list[Member] = []
    ignored = {"wsi": 0, "other": 0, "folders": 0, "links": 0, "hidden": 0}
    try:
        with os.scandir(path) as entries:
            for count, entry in enumerate(sorted(entries, key=lambda item: item.name)):
                if count >= MAX_FOLDER_ENTRIES:
                    unit.errors.append("TOO_MANY_FILES")
                    break
                if entry.name.startswith("."):
                    ignored["hidden"] += 1
                    continue
                info = entry.stat(follow_symlinks=False)
                if is_link(info):
                    ignored["links"] += 1
                    continue
                if stat.S_ISDIR(info.st_mode):
                    ignored["folders"] += 1
                    continue
                if not stat.S_ISREG(info.st_mode):
                    ignored["other"] += 1
                    continue
                ext = compound_suffix(entry.name)
                member = Member(Path(entry.path), PurePosixPath(entry.name), int(info.st_size), int(info.st_mtime_ns))
                if _base_ext(ext) in PREPPED_EXTENSIONS:
                    images.append(member)
                elif ext == ".dcm":
                    dicom.append(member)
                elif ext in VENDOR_WSI_EXTENSIONS or ext in UNSUPPORTED_WSI_EXTENSIONS:
                    ignored["wsi"] += 1
                else:
                    ignored["other"] += 1
    except OSError as exc:
        unit.errors.append(type(exc).__name__)
        return unit
    if images:
        unit.members = images
        unit.entry = images[0].source
        unit.ext = compound_suffix(images[0].source.name)
        ignored["other"] += len(dicom)
    elif dicom:
        unit.family, unit.ext, unit.members, unit.entry = "dicom", ".dcm", dicom, dicom[0].source
    else:
        unit.errors.append("NO_SUPPORTED_FILES")
    unit.ignored = {key: value for key, value in ignored.items() if value}
    if unit.ignored.get("wsi"):
        unit.warnings.append("FOLDER_WSI_NOT_TAKEN")
    return unit


def _would_be_name(path: Path) -> str:
    """# MỚI: folder name an input would get, also when it cannot be read (keeps its alias stable)."""
    ext = compound_suffix(path.name)
    return safe_unit_name(path.name[: len(path.name) - len(ext)] if ext else path.name) or ""


def resolve_unit(source: str | Path) -> ImportUnit:
    """File or folder → one unit; never follows symlinks/junctions."""
    path = absolute(source)
    info = _lstat(path)
    if info is None:
        unit = ImportUnit(source=path, origin="file", name=_would_be_name(path), ext=compound_suffix(path.name),
                          family="unknown")
        unit.errors.append("NOT_FOUND")
        return unit
    if is_link(info):
        unit = ImportUnit(source=path, origin="file", name=_would_be_name(path), ext=compound_suffix(path.name),
                          family="unknown")
        unit.errors.append("LINK_OR_REPARSE")
        return unit
    if stat.S_ISDIR(info.st_mode):
        return _folder_unit(path)
    return _file_unit(path)


def read_sources_file(path: str | Path) -> list[str]:
    """One path per UTF-8 line; blank lines and ``#`` comments skipped; bounded."""
    out: list[str] = []
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            value = line.strip()
            if not value or value.startswith("#"):
                continue
            if len(value) > 4096 or "\x00" in value:
                raise ValueError("a source line is too long or contains NUL")
            out.append(value)
            if len(out) > MAX_SOURCES:
                raise ValueError(f"more than {MAX_SOURCES} sources")
    return out


def collect_units(sources: Iterable[str | Path]) -> list[ImportUnit]:
    """Resolve, deduplicate (same path / same DICOM folder) and flag duplicate destination names."""
    units: list[ImportUnit] = []
    seen: set[str] = set()
    names: set[str] = set()
    for value in sources:
        path = absolute(value)
        key = os.path.normcase(str(path))
        unit = resolve_unit(path)
        if unit.family == "dicom":  # one DICOM series = one folder, however it was selected
            key = "dicom:" + os.path.normcase(str(path if unit.origin == "folder" else path.parent))
        if key in seen:
            continue
        seen.add(key)
        if unit.name:
            folded = unit.name.casefold()
            if folded in names:
                unit.errors.append("DUPLICATE_NAME")
            names.add(folded)
        units.append(unit)
        if len(units) > MAX_SOURCES:
            raise ValueError(f"more than {MAX_SOURCES} sources")
    return units


# --------------------------------------------------------------------------- classification (header only)
def _probe(path: Path) -> dict[str, Any]:
    from src.utils.registry_probe import probe_header
    return probe_header(path)


def _dims(info: Mapping[str, Any]) -> tuple[int, int] | None:
    width, height = info.get("width"), info.get("height")
    if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
        return width, height
    return None


def _route_for(dims: tuple[int, int], small_max: int) -> str:
    return "patch_small" if max(dims) <= small_max else "patch_large"


def _channel_stack(info: Mapping[str, Any]) -> bool:
    size_c = info.get("ome_size_c")
    planar = isinstance(size_c, int) and size_c > 1 and info.get("samples_per_pixel") == 1
    depth = info.get("bit_depth")
    return planar or (isinstance(depth, int) and depth != 8)


def probe_unit(unit: ImportUnit, small_max: int = SMALL_MAX_PX,
               prober: Callable[[Path], dict[str, Any]] = _probe) -> None:
    """Fill dims/suggested/allowed/warnings from header metadata only (no pixel decode)."""
    if unit.errors and not unit.members:
        return
    if unit.family in {"wsi_unsupported", "dicom"}:
        unit.allowed, unit.suggested = ("wsi",), "wsi"
        unit.warnings.append("FORMAT_NOT_READ_BY_PIPELINE")
        return
    if unit.family == "wsi":
        unit.allowed, unit.suggested = ("wsi",), "wsi"
    elif unit.family == "raster":
        unit.allowed = ("patch_small", "patch_large")
    elif unit.family == "tiff":
        unit.allowed = ("wsi", "patch_small", "patch_large")
    else:  # patch set
        unit.allowed = ("patch_small", "patch_large")
    targets = [unit.entry] if unit.origin == "file" else [member.source for member in unit.members[:MAX_PROBE_PER_FOLDER]]
    failures: list[str] = []
    seen: list[tuple[int, int]] = []
    wsi_like = stack = single = False
    for target in targets:
        if target is None:
            continue
        try:
            info = prober(target)
        except Exception as exc:  # noqa: BLE001 - a probe verdict is advisory; the code names it
            failures.append(str(exc) if type(exc).__name__ == "SourceRejected" else type(exc).__name__)
            continue
        unit.probed += 1
        if unit.probe is None:
            unit.probe = {key: info.get(key) for key in ("width", "height", "pages", "pyramid", "tiled", "channels",
                                                         "samples_per_pixel", "ome_size_c", "bit_depth", "source_role",
                                                         "backend", "magic", "vendor", "level_count", "ome")}
        dims = _dims(info)
        if dims:
            seen.append(dims)
        role_wsi = info.get("source_role") == "wsi" or bool(info.get("pyramid")) or (info.get("level_count") or 1) > 1
        wsi_like |= role_wsi
        stack |= _channel_stack(info)
        single |= not role_wsi
    if seen:
        unit.dims_min = (min(w for w, _ in seen), min(h for _, h in seen))
        unit.dims_max = (max(w for w, _ in seen), max(h for _, h in seen))
    if failures:
        unit.warnings.append("PROBE_FAILED:" + failures[0][:40])
    if unit.family == "wsi":
        return
    if unit.family == "tiff" and (wsi_like or stack):
        unit.suggested = "wsi"
        unit.warnings.append("MULTICHANNEL_NOT_HE" if stack else "PYRAMID_TIFF")
        return
    if unit.family == "patch_set" and wsi_like:
        unit.warnings.append("FOLDER_HAS_PYRAMID_TIFF")
    if unit.family == "patch_set" and stack:
        unit.warnings.append("MULTICHANNEL_NOT_HE")
    if not seen:
        unit.suggested = None
        return
    small = [dims for dims in seen if max(dims) <= small_max]
    if small and len(small) != len(seen):
        unit.suggested = "patch_large"
        unit.warnings.append("MIXED_SIZES")
    else:
        unit.suggested = _route_for(unit.dims_max or seen[0], small_max)
    if unit.family == "tiff" and single and unit.suggested == "patch_large":
        unit.warnings.append("SINGLE_LEVEL_TIFF")
    if unit.origin == "folder" and unit.probed < len(unit.members):
        unit.warnings.append("SAMPLED_SIZES")


# --------------------------------------------------------------------------- destinations
def route_roots(slides_root: str | Path, small_root: str | Path, large_root: str | Path) -> dict[str, Path]:
    return {"wsi": absolute(slides_root), "patch_small": absolute(small_root), "patch_large": absolute(large_root)}


def _existing_anchor(path: Path) -> Path:
    for candidate in (path, *path.parents):
        if candidate.exists():
            return candidate
    return Path(path.anchor or ".")


def free_bytes(path: Path) -> int | None:
    try:
        return int(shutil.disk_usage(_existing_anchor(path)).free)
    except OSError:
        return None


def flat_stems(root: Path, limit: int = MAX_FOLDER_ENTRIES) -> set[str]:
    """Casefolded stems of WSI-flow files directly inside ``root`` (01 slide ids that a new folder could repeat)."""
    stems: set[str] = set()
    try:
        with os.scandir(root) as entries:
            for count, entry in enumerate(entries):
                if count >= limit:
                    break
                if entry.is_file(follow_symlinks=False) and Path(entry.name).suffix.lower() in WSI_FLOW_EXTENSIONS:
                    stems.add(Path(entry.name).stem.casefold())
    except OSError:
        pass
    return stems


def destination_state(unit: ImportUnit, root: Path, route: str,
                      stems: set[str] | None = None) -> tuple[str, str | None]:
    """``new`` | ``present`` (same files, same sizes) | ``conflict`` with a code. Read-only."""
    if not unit.name:
        return "conflict", "INVALID_NAME"
    root_info = _lstat(root)
    if root_info is not None and (is_reparse(root_info) or not stat.S_ISDIR(root_info.st_mode)):
        return "conflict", "ROOT_NOT_PLAIN_FOLDER"
    final = root / unit.name
    info = _lstat(final)
    if info is None:
        if route == "wsi" and unit.entry is not None:
            entry_stem = Path(unit.entry.name).stem.casefold()
            if entry_stem in (stems if stems is not None else flat_stems(root)):
                return "conflict", "SLIDE_ID_COLLISION"
        return "new", None
    if is_reparse(info):
        return "conflict", "DEST_IS_LINK"
    if not stat.S_ISDIR(info.st_mode):
        return "conflict", "DEST_EXISTS"
    for member in unit.members:
        target = _lstat(final.joinpath(*member.relative.parts))
        if target is None or not stat.S_ISREG(target.st_mode) or target.st_size != member.size:
            return "conflict", "DEST_EXISTS"
    return "present", None


def route_allowed(unit: ImportUnit, route: str, allow_unsupported: bool) -> str | None:
    """None when ``route`` is acceptable for this unit, else a fixed reason code."""
    if route not in ROUTES:
        return "UNKNOWN_ROUTE"
    if unit.unsupported:
        if route != "wsi":
            return "ROUTE_NOT_ALLOWED"
        return None if allow_unsupported else "FORMAT_NOT_READ_BY_PIPELINE"
    allowed = unit.allowed or {
        "wsi": ("wsi",), "raster": ("patch_small", "patch_large"), "tiff": ROUTES,
        "patch_set": ("patch_small", "patch_large"),
    }.get(unit.family, ())
    return None if route in allowed else "ROUTE_NOT_ALLOWED"


# --------------------------------------------------------------------------- plan (dry run)
def plan_record(index: int, unit: ImportUnit, roots: Mapping[str, Path],
                stems: Mapping[str, set[str]] | None = None) -> dict[str, Any]:
    """JSON record of one unit (contains the raw source path: local GUI use only)."""
    probe = unit.probe or {}
    destinations = {}
    for route in (unit.allowed or ()):
        state, code = destination_state(unit, roots[route], route, (stems or {}).get(route))
        destinations[route] = {"state": state, "code": code}
    return {
        "index": index, "source": str(unit.source), "origin": unit.origin, "name": unit.name, "ext": unit.ext,
        "family": unit.family, "files": len(unit.members), "bytes": unit.bytes, "ignored": dict(unit.ignored),
        "width": probe.get("width"), "height": probe.get("height"), "levels": probe.get("level_count"),
        "pyramid": probe.get("pyramid"), "channels": probe.get("channels"), "bit_depth": probe.get("bit_depth"),
        "vendor": probe.get("vendor"), "ome": probe.get("ome"), "probed": unit.probed,
        "dims_min": list(unit.dims_min) if unit.dims_min else None,
        "dims_max": list(unit.dims_max) if unit.dims_max else None,
        "suggested": unit.suggested, "allowed": list(unit.allowed), "unsupported": unit.unsupported,
        "warnings": list(unit.warnings), "errors": list(unit.errors), "destinations": destinations,
    }


def plan_header(roots: Mapping[str, Path], small_max: int) -> dict[str, Any]:
    return {"version": PLAN_VERSION, "small_max_px": small_max,
            "roots": {route: {"path": str(path), "exists": path.is_dir(), "free_bytes": free_bytes(path)}
                      for route, path in roots.items()}}


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


# --------------------------------------------------------------------------- copy
def _remove_tree(path: Path) -> None:
    """Delete a staging tree this module created; never follows links or reparse points."""
    info = _lstat(path)
    if info is None:
        return
    if is_reparse(info) or not stat.S_ISDIR(info.st_mode):
        os.unlink(path)
        return
    with os.scandir(path) as entries:
        children = list(entries)
    for entry in children:
        child = Path(entry.path)
        child_info = entry.stat(follow_symlinks=False)
        if stat.S_ISDIR(child_info.st_mode):
            if is_reparse(child_info):
                os.rmdir(child)  # removes the junction itself, never its target
            else:
                _remove_tree(child)
        elif stat.S_ISLNK(child_info.st_mode) or is_reparse(child_info):
            os.unlink(child)
        else:
            os.chmod(child, stat.S_IWRITE | stat.S_IREAD)
            os.unlink(child)
    os.rmdir(path)


def _pid_alive(pid: int) -> bool:
    try:
        import psutil
    except ImportError:
        return False
    return pid != os.getpid() and psutil.pid_exists(pid)


def cleanup_stale_staging(staging_root: Path, name: str) -> int:
    """Remove leftovers of a crashed/cancelled import of ``name`` (exact pattern, dead owner only)."""
    pattern = re.compile(re.escape(name) + r"\.(\d{1,10})-[0-9a-f]{8}")
    removed = 0
    try:
        entries = list(os.scandir(staging_root))
    except OSError:
        return 0
    for entry in entries:
        match = pattern.fullmatch(entry.name)
        if match and not _pid_alive(int(match.group(1))):
            _remove_tree(Path(entry.path))
            removed += 1
    return removed


_ANY_STAGING = re.compile(r".+\.(\d{1,10})-[0-9a-f]{8}")


def _tree_bytes(path: Path, limit: int = MAX_UNIT_FILES) -> int:
    total, pending, seen = 0, [path], 0
    while pending:
        try:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    seen += 1
                    if seen > limit:
                        return total
                    info = entry.stat(follow_symlinks=False)
                    if stat.S_ISDIR(info.st_mode) and not is_reparse(info):
                        pending.append(Path(entry.path))
                    elif stat.S_ISREG(info.st_mode):
                        total += info.st_size
        except OSError:
            continue
    return total


def cleanup_dead_staging(staging_root: Path) -> tuple[int, int]:
    """# MỚI: remove every leftover copy whose owning import process is gone; returns (folders, bytes).

    Only direct children named ``<name>.<pid>-<8 hex>`` (the pattern ``import_unit`` creates) are touched,
    never a live owner's folder, never anything outside ``staging_root``. A cancelled or killed copy can
    leave many GB here; the inputs themselves are never inside this folder.
    """
    removed = freed = 0
    try:
        entries = list(os.scandir(staging_root))
    except OSError:
        return 0, 0
    for entry in entries:
        match = _ANY_STAGING.fullmatch(entry.name)
        if not match or _pid_alive(int(match.group(1))):
            continue
        path = Path(entry.path)
        size = _tree_bytes(path)
        try:
            _remove_tree(path)
        except OSError:
            continue
        removed += 1
        freed += size
    return removed, freed


def copy_member(member: Member, target: Path, verify: bool,
                 progress: Callable[[int], None] | None = None) -> str | None:
    """Stream one file into ``target`` (must not exist); returns its SHA-256 when ``verify``."""
    before = os.lstat(member.source)
    if is_link(before) or not stat.S_ISREG(before.st_mode):
        raise ImportFailed("LINK_OR_REPARSE" if is_link(before) else "NOT_REGULAR_FILE")
    if (before.st_size, before.st_mtime_ns) != (member.size, member.mtime_ns):
        raise ImportFailed("SOURCE_CHANGED")
    digest = hashlib.sha256() if verify else None
    buffer = bytearray(CHUNK_BYTES)
    view = memoryview(buffer)
    with member.source.open("rb") as reader, target.open("xb") as writer:
        opened = os.fstat(reader.fileno())
        if (opened.st_size, opened.st_mtime_ns) != (member.size, member.mtime_ns):
            raise ImportFailed("SOURCE_CHANGED")
        while True:
            count = reader.readinto(buffer)
            if not count:
                break
            writer.write(view[:count])
            if digest is not None:
                digest.update(view[:count])
            if progress is not None:
                progress(count)
        writer.flush()
        os.fsync(writer.fileno())
    after = os.lstat(member.source)
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        raise ImportFailed("SOURCE_CHANGED")
    if os.lstat(target).st_size != member.size:
        raise ImportFailed("COPY_SIZE_MISMATCH")
    os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
    if digest is None:
        return None
    check = hashlib.sha256()
    with target.open("rb") as handle:
        while True:
            count = handle.readinto(buffer)
            if not count:
                break
            check.update(view[:count])
    if check.hexdigest() != digest.hexdigest():
        raise ImportFailed("VERIFY_MISMATCH")
    return digest.hexdigest()


def _rename_dir(source: Path, target: Path) -> None:
    """One directory rename; retried while Windows scanners hold a handle; never replaces a target."""
    for attempt in range(RENAME_RETRIES):
        if _lstat(target) is not None:
            raise ImportFailed("DEST_EXISTS")
        try:
            os.rename(source, target)
            return
        except PermissionError:
            if attempt == RENAME_RETRIES - 1:
                raise
            time.sleep(min(2.0, 0.1 * 2 ** attempt))


def import_unit(unit: ImportUnit, root: Path, route: str, *, verify: bool = False, min_free_bytes: int = 0,
                progress: Callable[[int], None] | None = None) -> dict[str, Any]:
    """Copy one unit into ``root/<name>`` through a same-volume staging folder (atomic publish)."""
    if unit.errors:
        raise ImportFailed(unit.errors[0])
    if not unit.members:
        raise ImportFailed("NO_SUPPORTED_FILES")
    root = absolute(root)
    root.mkdir(parents=True, exist_ok=True)
    state, code = destination_state(unit, root, route)
    if state == "present":
        return {"status": "present", "files": len(unit.members), "bytes": unit.bytes}
    if state != "new":
        raise ImportFailed(code or "DEST_EXISTS")
    staging_root = root.parent / STAGING_DIR_NAME
    staging_root.mkdir(exist_ok=True)
    staging_info = os.lstat(staging_root)
    if is_reparse(staging_info) or not stat.S_ISDIR(staging_info.st_mode):
        raise ImportFailed("STAGING_NOT_PLAIN_FOLDER")
    if staging_info.st_dev != os.lstat(root).st_dev:
        raise ImportFailed("STAGING_ON_OTHER_VOLUME")
    cleanup_stale_staging(staging_root, unit.name)
    free = free_bytes(root)
    if free is not None and free - unit.bytes < min_free_bytes:
        raise ImportFailed("INSUFFICIENT_SPACE")
    work = staging_root / f"{unit.name}.{os.getpid()}-{secrets.token_hex(4)}"
    work.mkdir()
    started = time.perf_counter()
    digests: list[str] = []
    try:
        for member in unit.members:
            target = work.joinpath(*member.relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = copy_member(member, target, verify, progress)
            if digest is not None:
                digests.append(f"{member.relative.as_posix()}:{digest}")
        _rename_dir(work, root / unit.name)
    except BaseException:
        try:
            _remove_tree(work)
        except OSError:
            pass
        raise
    content = hashlib.sha256("\n".join(sorted(digests)).encode("utf-8")).hexdigest() if digests else None
    return {"status": "imported", "files": len(unit.members), "bytes": unit.bytes,
            "seconds": round(time.perf_counter() - started, 3), "content_sha256": content}
