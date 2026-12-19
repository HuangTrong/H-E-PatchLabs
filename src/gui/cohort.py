"""Bounded, privacy-safe browsing of the existing slide manifest.

The manifest is streamed from CSV. Only one page of sanitized row metadata is
returned to the UI; raw identifiers and source paths remain internal for the
explicit workflow action. No pipeline data or artifact is modified.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import heapq
import math
from pathlib import Path
import re
import stat
from typing import Iterator

from src.utils import privacy

ROOT = Path(__file__).resolve().parents[2]
MAX_COLUMNS = 100
MAX_DISPLAY_COLUMNS = 48
MAX_SCAN_ROWS = 500_000
MAX_PAGE_SIZE = 100
MAX_OFFSET = 10_000

_IDENTIFIER_FIELDS = frozenset({"slide_id", "patient_id", "case_id", "subject_id", "sample_id"})
_INTERNAL_FIELDS = frozenset({"source_id", "source_locator", "source_identity", "generation", "identity"})
_SOURCE_FIELDS = ("wsi_path", "path", "slide_path", "source_path", "image_path", "file_path", "filepath")
_SAFE_CATEGORICAL_FIELDS = frozenset({
    "cohort", "stage", "grade", "os_event", "patient_join_status", "state", "status",
    "verification", "source_qc", "qc_status",
})
_SAFE_NUMERIC_FIELDS = frozenset({
    "os_time", "size", "size_bytes", "file_size_bytes", "width", "height", "level",
    "tissue_ratio", "num_patches", "patch_count", "mpp", "magnification",
})


@dataclass(frozen=True)
class ManifestRow:
    """One displayed row; raw source values are excluded from representations."""

    token: str
    ordinal: int
    display: dict[str, str]
    source_path: str | None = field(repr=False, default=None)
    raw_slide_id: str | None = field(repr=False, default=None)


@dataclass(frozen=True)
class ManifestPage:
    """A bounded page and the observed matching-row count."""

    columns: tuple[str, ...]
    rows: tuple[ManifestRow, ...]
    total: int
    page: int
    page_size: int
    total_pages: int
    scanned_rows: int
    scan_truncated: bool
    columns_truncated: bool


def _normalized_field(value: str) -> str:
    """Normalize common CSV header spellings without changing source keys."""
    separated = re.sub(r"([A-Z])([A-Z][a-z])", r"\1_\2", value.strip())
    separated = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", separated)
    return re.sub(r"[^a-zA-Z0-9]+", "_", separated).strip("_").casefold()


def _is_source_field(name: str) -> bool:
    return name in _SOURCE_FIELDS or "path" in name or "locator" in name or name.endswith("_file")


def _safe_column_name(name: str, salt: bytes) -> str | None:
    normalized = _normalized_field(name)
    if _is_source_field(normalized) or normalized in _INTERNAL_FIELDS:
        return None
    if normalized in _IDENTIFIER_FIELDS:
        return normalized
    if normalized in _SAFE_CATEGORICAL_FIELDS or normalized in _SAFE_NUMERIC_FIELDS:
        return normalized
    return privacy.pseudonymize(name[:256], salt=salt, prefix="FIELD", length=8)


def _safe_value(name: str, value: str | None, salt: bytes) -> str:
    normalized = _normalized_field(name)
    raw = "" if value is None else value[:4096]
    if normalized in _IDENTIFIER_FIELDS or normalized.endswith("_id"):
        prefix = "SLIDE" if normalized == "slide_id" else "SUBJ"
        return privacy.pseudonymize(raw, salt=salt, prefix=prefix)
    if normalized in _SAFE_NUMERIC_FIELDS:
        try:
            number = float(raw)
        except (ValueError, TypeError):
            number = math.nan
        if math.isfinite(number):
            return raw
        return "" if not raw else privacy.pseudonymize(raw, salt=salt, prefix="TEXT")
    if normalized in _SAFE_CATEGORICAL_FIELDS:
        return privacy.sanitize_text(raw).text[:256]
    if not raw:
        return ""
    return privacy.pseudonymize(raw, salt=salt, prefix="TEXT")


def _resolve_manifest(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    candidate = candidate.absolute()
    for item in (candidate, *candidate.parents):
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("Manifest không được đi qua symlink hoặc reparse point.")
    return candidate.resolve()


def _sort_key(row: ManifestRow, column: str) -> tuple[int, object, int]:
    value = row.display.get(column, "")
    try:
        numeric = Decimal(value)
    except (InvalidOperation, ValueError, TypeError):
        return (1, value.casefold(), row.ordinal)
    if numeric.is_finite():
        return (0, numeric, row.ordinal)
    return (1, value.casefold(), row.ordinal)


def read_manifest_page(
    path: str | Path,
    *,
    page: int = 1,
    page_size: int = 25,
    search: str = "",
    filter_column: str | None = None,
    filter_text: str = "",
    sort_column: str | None = None,
    descending: bool = False,
) -> ManifestPage:
    """Stream a slide manifest and return a sorted, filtered, sanitized page.

    Memory use is bounded by the requested offset and page size. Scanning stops
    at ``MAX_SCAN_ROWS`` and reports that count as a lower bound when necessary.
    """
    if type(page) is not int or page < 1:
        raise ValueError("Trang manifest phải là số nguyên dương.")
    if type(page_size) is not int or not 1 <= page_size <= MAX_PAGE_SIZE:
        raise ValueError("Kích thước trang phải nằm trong 1–100.")
    offset = (page - 1) * page_size
    if offset > MAX_OFFSET:
        raise ValueError("Trang vượt giới hạn duyệt manifest.")
    if type(descending) is not bool:
        raise ValueError("Thứ tự sắp xếp không hợp lệ.")

    target = _resolve_manifest(path)
    if not target.is_file():
        raise ValueError("Manifest không tồn tại hoặc không phải file.")
    salt = privacy.get_salt(ROOT)
    search_text = search.strip().casefold()[:256]
    field_text = filter_text.strip().casefold()[:256]
    matched = 0
    scanned = 0
    scan_truncated = False

    try:
        with target.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise ValueError("Manifest phải có header CSV.")
            if len(reader.fieldnames) > MAX_COLUMNS:
                raise ValueError("Manifest vượt giới hạn số cột.")

            raw_headers = tuple(reader.fieldnames)
            source_header = next((key for key in raw_headers if _normalized_field(key) in _SOURCE_FIELDS), None)
            slide_header = next((key for key in raw_headers if _normalized_field(key) == "slide_id"), None)
            shown_headers: list[tuple[str, str]] = []
            seen_display: set[str] = set()
            for header in raw_headers[:MAX_DISPLAY_COLUMNS]:
                label = _safe_column_name(header, salt)
                if label is None:
                    continue
                base = label
                duplicate = 2
                while label in seen_display:
                    label = f"{base}_{duplicate}"
                    duplicate += 1
                seen_display.add(label)
                shown_headers.append((header, label))
            display_columns = tuple(label for _, label in shown_headers)
            if filter_column is not None and filter_column not in display_columns:
                raise ValueError("Trường lọc không thuộc header manifest đã hiển thị.")
            if sort_column is not None and sort_column not in display_columns:
                raise ValueError("Trường sắp xếp không thuộc header manifest đã hiển thị.")

            def candidates() -> Iterator[ManifestRow]:
                nonlocal matched, scanned, scan_truncated
                for ordinal, raw_row in enumerate(reader, start=1):
                    if ordinal > MAX_SCAN_ROWS:
                        scan_truncated = True
                        break
                    scanned = ordinal
                    row = raw_row if isinstance(raw_row, dict) else {}
                    display: dict[str, str] = {}
                    for raw_header, label in shown_headers:
                        value = row.get(raw_header)
                        if isinstance(value, list):
                            value = ",".join(str(item) for item in value[:8])
                        display[label] = _safe_value(raw_header, value, salt)
                    if search_text and not any(search_text in value.casefold() for value in display.values()):
                        continue
                    if field_text and filter_column and field_text not in display.get(filter_column, "").casefold():
                        continue
                    matched += 1
                    source_value = row.get(source_header) if source_header else None
                    slide_value = row.get(slide_header) if slide_header else None
                    raw_token_value = slide_value or source_value or str(ordinal)
                    token = f"{privacy.pseudonymize(raw_token_value, salt=salt, prefix='SLIDE')} · {ordinal}"
                    yield ManifestRow(
                        token=token,
                        ordinal=ordinal,
                        display=display,
                        source_path=str(source_value).strip() if source_value else None,
                        raw_slide_id=str(slide_value) if slide_value else None,
                    )

            end = offset + page_size
            if sort_column is not None:
                key = lambda row: _sort_key(row, sort_column)
                selected = heapq.nlargest(end, candidates(), key=key) if descending else heapq.nsmallest(end, candidates(), key=key)
            else:
                selected = heapq.nsmallest(end, candidates(), key=lambda row: row.ordinal)
    except (OSError, UnicodeError, csv.Error) as error:
        raise ValueError("Không thể đọc manifest CSV.") from error

    total_pages = max(1, math.ceil(matched / page_size))
    return ManifestPage(
        columns=display_columns,
        rows=tuple(selected[offset:end]),
        total=matched,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        scanned_rows=scanned,
        scan_truncated=scan_truncated,
        columns_truncated=len(raw_headers) > MAX_DISPLAY_COLUMNS,
    )


# MỚI (PatchLab): first-N rows for the cohort rail/table, same sanitization.
MAX_ROWS_LIMIT = 20_000


@dataclass(frozen=True)
class ManifestRows:
    """The first ``limit`` manifest rows (manifest order) and the scanned count."""

    columns: tuple[str, ...]
    rows: tuple[ManifestRow, ...]
    scanned_rows: int
    truncated: bool
    columns_truncated: bool
    header_matches: bool


def read_manifest_rows(path: str | Path, *, limit: int = 2000,
                       expected_header: tuple[str, ...] | list[str] | None = None) -> ManifestRows:
    """Stream a slide manifest and keep at most ``limit`` sanitized rows.

    Memory is bounded by ``limit``; counting stops at ``MAX_SCAN_ROWS``. Raw
    slide identifiers and source paths stay in the non-repr fields of
    ``ManifestRow`` exactly as ``read_manifest_page`` does. No file is written.
    """
    if type(limit) is not int or not 1 <= limit <= MAX_ROWS_LIMIT:
        raise ValueError("Giới hạn số dòng manifest không hợp lệ.")
    target = _resolve_manifest(path)
    if not target.is_file():
        raise ValueError("Manifest không tồn tại hoặc không phải file.")
    salt = privacy.get_salt(ROOT)
    rows: list[ManifestRow] = []
    scanned = 0
    truncated = False
    try:
        with target.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise ValueError("Manifest phải có header CSV.")
            if len(reader.fieldnames) > MAX_COLUMNS:
                raise ValueError("Manifest vượt giới hạn số cột.")
            raw_headers = tuple(reader.fieldnames)
            source_header = next((key for key in raw_headers if _normalized_field(key) in _SOURCE_FIELDS), None)
            slide_header = next((key for key in raw_headers if _normalized_field(key) == "slide_id"), None)
            shown_headers: list[tuple[str, str]] = []
            seen_display: set[str] = set()
            for header in raw_headers[:MAX_DISPLAY_COLUMNS]:
                label = _safe_column_name(header, salt)
                if label is None:
                    continue
                base, duplicate = label, 2
                while label in seen_display:
                    label = f"{base}_{duplicate}"
                    duplicate += 1
                seen_display.add(label)
                shown_headers.append((header, label))
            for ordinal, raw_row in enumerate(reader, start=1):
                if ordinal > MAX_SCAN_ROWS:
                    truncated = True
                    break
                scanned = ordinal
                if len(rows) >= limit:
                    truncated = True
                    continue
                row = raw_row if isinstance(raw_row, dict) else {}
                display: dict[str, str] = {}
                for raw_header, label in shown_headers:
                    value = row.get(raw_header)
                    if isinstance(value, list):
                        value = ",".join(str(item) for item in value[:8])
                    display[label] = _safe_value(raw_header, value, salt)
                source_value = row.get(source_header) if source_header else None
                slide_value = row.get(slide_header) if slide_header else None
                raw_token_value = slide_value or source_value or str(ordinal)
                rows.append(ManifestRow(
                    token=f"{privacy.pseudonymize(raw_token_value, salt=salt, prefix='SLIDE')} · {ordinal}",
                    ordinal=ordinal,
                    display=display,
                    source_path=str(source_value).strip() if source_value else None,
                    raw_slide_id=str(slide_value) if slide_value else None,
                ))
    except (OSError, UnicodeError, csv.Error) as error:
        raise ValueError("Không thể đọc manifest CSV.") from error
    return ManifestRows(
        columns=tuple(label for _, label in shown_headers),
        rows=tuple(rows),
        scanned_rows=scanned,
        truncated=truncated,
        columns_truncated=len(raw_headers) > MAX_DISPLAY_COLUMNS,
        header_matches=expected_header is not None and list(raw_headers) == list(expected_header),
    )
