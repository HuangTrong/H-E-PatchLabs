"""Exokernel data plane: chunked .h5 row-range I/O.

Đối chiếu bất biến
------------------
* Schema output của ``stream_h5_to_h5`` PHẢI giống hệt
  ``04_extract_features.py::save_hdf5``: datasets {features, x, y, coords,
  patch_id} + attrs {slide_id, encoder, feat_dim, n_patches} (đọc file đó
  làm chuẩn, không suy đoán).
* Đọc cả 2 schema tọa độ, giống ``07_anomaly_score.py::load_feature_file`` /
  ``04b_extract_vlm_from_coords.py::read_source_h5``: có ``coords`` (N, >=2)
  HOẶC có ``x`` + ``y`` riêng lẻ.
* KHÔNG có bất kỳ ``dataset[:]`` nào trên toàn bộ ``features`` -- mọi truy
  cập đều bị giới hạn theo lát cắt ``[start:stop]``. ``coords``/``x``/``y``/
  ``patch_id`` cũng được cắt lát theo cùng ``start:stop`` để giữ row
  alignment với ``features`` (bất biến #6 trong PROJECT INSTRUCTIONS).
* Không thay đổi công thức nào -- module này không tính toán gì trên dữ
  liệu, chỉ định tuyến I/O. ``process_fn`` do caller cung cấp là nơi duy
  nhất có phép tính, và kết quả của nó được ghi lại y nguyên.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import h5py
import numpy as np

LOGGER = logging.getLogger("kernel.streaming")

DEFAULT_CHUNK_ROWS = 65536
BYTES_PER_FLOAT32 = 4


# ============================================================= RowChunk


@dataclass
class RowChunk:
    """Một lát hàng [start, stop) của một dataset trong một file .h5.

    Không giữ dữ liệu thật -- chỉ là handle mô tả VỊ TRÍ, để
    ``PipelineKernel.admit`` có thể tách đôi (binary split) một task quá
    lớn TRƯỚC khi bất kỳ byte dữ liệu nào được đọc.
    """

    path: Path
    start: int
    stop: int
    dim: int
    dataset: str = "features"

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if self.stop <= self.start:
            raise ValueError(f"Invalid row range: start={self.start} >= stop={self.stop}")
        if self.dim <= 0:
            raise ValueError(f"dim must be > 0, got {self.dim}")

    @property
    def n_rows(self) -> int:
        return self.stop - self.start

    @property
    def estimated_mb(self) -> float:
        """Ước lượng RAM cần để giữ lát này ở fp32 trong bộ nhớ (chỉ features).

        Đây là ước lượng RAM cho MỘT bản sao float32 của lát ``features`` --
        không tính coords/x/y/patch_id (nhỏ, không đáng kể so với features
        ở quy mô hàng triệu patch) và không tính overhead trung gian mà
        ``process_fn`` của caller có thể tạo thêm.
        """
        return (self.n_rows * self.dim * BYTES_PER_FLOAT32) / (1024 ** 2)

    def split(self) -> tuple["RowChunk", "RowChunk"]:
        """Tách đôi theo hàng (binary split). Không đọc dữ liệu."""
        if self.n_rows < 2:
            raise ValueError(f"Cannot split a RowChunk with only {self.n_rows} row(s)")
        mid = self.start + self.n_rows // 2
        return (
            RowChunk(self.path, self.start, mid, self.dim, self.dataset),
            RowChunk(self.path, mid, self.stop, self.dim, self.dataset),
        )


# ============================================================= shape probe


def get_h5_shape(path: str | Path, dataset: str = "features") -> tuple[int, int]:
    """Đọc shape của ``dataset`` mà KHÔNG đọc dữ liệu (h5py trả metadata,
    không cần I/O nội dung mảng)."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"H5 file not found: {file_path}")
    with h5py.File(file_path, "r") as handle:
        if dataset not in handle:
            raise KeyError(f"No '{dataset}' dataset in {file_path}")
        shape = handle[dataset].shape
    if len(shape) != 2:
        raise ValueError(f"'{dataset}' in {file_path} must be 2D, got shape {shape}")
    return int(shape[0]), int(shape[1])


# ============================================================= chunk reader


def _read_patch_ids(handle: h5py.File, start: int, stop: int, file_stem: str) -> np.ndarray:
    if "patch_id" in handle:
        raw = handle["patch_id"][start:stop]
        return np.array([pid.decode("utf-8") if isinstance(pid, bytes) else str(pid) for pid in raw])
    return np.array([f"{file_stem}_{i:06d}" for i in range(start, stop)])


def _read_coords(handle: h5py.File, start: int, stop: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trả (x, y, coords[N,2]) cho lát [start:stop), chấp nhận cả 2 schema
    ('coords' hoặc 'x'+'y' riêng), giống load_feature_file trong
    07_anomaly_score.py / 07c_vlm_prompt_scoring.py."""
    n = stop - start
    if "coords" in handle:
        coords = handle["coords"][start:stop]
        if coords.ndim == 2 and coords.shape[1] >= 2:
            x = coords[:, 0].astype(np.float32)
            y = coords[:, 1].astype(np.float32)
            coords2 = coords[:, :2].astype(np.int64)
        else:
            LOGGER.warning("Malformed 'coords' slice (shape=%s); using zeros", coords.shape)
            x = np.zeros(n, dtype=np.float32)
            y = np.zeros(n, dtype=np.float32)
            coords2 = np.zeros((n, 2), dtype=np.int64)
        return x, y, coords2

    if "x" in handle and "y" in handle:
        x = handle["x"][start:stop].astype(np.float32)
        y = handle["y"][start:stop].astype(np.float32)
        coords2 = np.stack([x, y], axis=1).astype(np.int64)
        return x, y, coords2

    raise KeyError("Neither 'coords' nor 'x'/'y' datasets are present")


def iter_h5_chunks(
    path: str | Path,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    dataset: str = "features",
    ram_budget_mb: float | None = None,
    *,
    include_features: bool = True,
    start_row: int = 0,
    stop_row: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Generator: yield từng lát {features, x, y, coords, patch_id, start,
    stop} của một file .h5, KHÔNG BAO GIỜ đọc toàn bộ ``dataset`` cùng lúc.

    Nếu ``ram_budget_mb`` được cung cấp và ``chunk_rows`` yêu cầu vượt ngân
    sách đó (ở fp32), ``chunk_rows`` hiệu lực sẽ tự động giảm xuống mức vừa
    đủ ngân sách trước khi đọc bất kỳ lát nào -- không đọc thử rồi mới phát
    hiện quá tải.

    Bắt buộc cả 2 schema tọa độ (xem docstring module).
    # MỚI (P12): include_features=False omits the feature buffer entirely and
    # validates strict row metadata. The default preserves legacy callers.
    """
    file_path = Path(path).expanduser().resolve()
    n_rows, dim = get_h5_shape(file_path, dataset)
    # MỚI (P16): absolute offsets survive restart and batch-size changes.
    end_row = n_rows if stop_row is None else stop_row
    if not isinstance(start_row, int) or not isinstance(end_row, int) or not 0 <= start_row <= end_row <= n_rows:
        raise ValueError("Invalid HDF5 row range")
    if n_rows == 0 and include_features:
        return

    effective_chunk_rows = max(1, int(chunk_rows))
    if ram_budget_mb is not None:
        bytes_per_row = max(1, dim * BYTES_PER_FLOAT32) if include_features else 1024
        if not include_features and (not np.isfinite(ram_budget_mb) or ram_budget_mb * 1024**2 < bytes_per_row):
            raise ValueError("Metadata budget cannot hold one row")
        max_rows_for_budget = max(1, int((float(ram_budget_mb) * 1024 * 1024) // bytes_per_row))
        if max_rows_for_budget < effective_chunk_rows:
            LOGGER.info(
                "iter_h5_chunks(%s): shrinking chunk_rows %d -> %d to respect ram_budget_mb=%s",
                file_path.name, effective_chunk_rows, max_rows_for_budget, ram_budget_mb,
            )
            effective_chunk_rows = max_rows_for_budget

    with h5py.File(file_path, "r") as handle:
        if dataset not in handle:
            raise KeyError(f"No '{dataset}' dataset in {file_path}")
        has_coords_schema = "coords" in handle or ("x" in handle and "y" in handle)
        if not has_coords_schema:
            raise KeyError(
                f"{file_path.name} has neither 'coords' nor 'x'/'y'; row-aligned streaming "
                "requires coordinates to keep features/coords/patch_id in lockstep."
            )

        if not include_features:
            _validate_row_shapes(handle, n_rows)
            # SỬA (P12): storage width may exceed 100 even when actual IDs do not.
            # Reserve bounded decode/string buffers before slicing such a column.
            id_width = handle["patch_id"].dtype.itemsize if "patch_id" in handle else 100
            per_row = max(1024, 8 * id_width + 256)
            metadata_bytes = 16 * 1024**2 if ram_budget_mb is None else int(ram_budget_mb * 1024**2)
            if metadata_bytes < per_row:
                raise ValueError("Metadata budget cannot hold one row")
            effective_chunk_rows = min(effective_chunk_rows, metadata_bytes // per_row)

        for start in range(start_row, end_row, effective_chunk_rows):
            stop = min(start + effective_chunk_rows, end_row)
            # Chỉ lát [start:stop) chạm RAM; đây là điểm mấu chốt của bất biến
            # "không nạp toàn bộ mảng" (mục 2.3 PROJECT INSTRUCTIONS).
            if include_features:
                features = handle[dataset][start:stop].astype(np.float32)
                x, y, coords = _read_coords(handle, start, stop)
            else:
                x, y, coords = _read_strict_coords(handle, start, stop)
            patch_id = _read_patch_ids(handle, start, stop, file_path.stem)

            yield {
                **({"features": features} if include_features else {}),
                "x": x,
                "y": y,
                "coords": coords,
                "patch_id": patch_id,
                "start": start,
                "stop": stop,
            }


# MỚI (P12): strict metadata path, additive to the legacy feature reader.
def _validate_row_shapes(handle: h5py.File, n_rows: int) -> None:
    """Reject malformed row arrays before any metadata slice; never synthesize zeros."""
    if "coords" in handle and handle["coords"].shape != (n_rows, 2):
        raise ValueError("coords must have shape (N, 2)")
    if ("x" in handle) != ("y" in handle):
        raise ValueError("x and y must both be present")
    for key in ("x", "y", "patch_id"):
        if key in handle and handle[key].shape != (n_rows,):
            raise ValueError(f"{key} must have shape (N,)")
    for key in ("coords", "x", "y"):
        if key in handle and handle[key].dtype.kind not in "iuf":
            raise ValueError(f"{key} must be numeric")
    if "patch_id" in handle:
        dtype = handle["patch_id"].dtype
        if dtype.kind != "S" or dtype.itemsize > 4096:
            raise ValueError("Bounded patch_id requires fixed UTF-8 storage width <=4096")


def exact_coordinates(values: np.ndarray) -> np.ndarray:
    """MỚI: integer conversion without truncation, nonfinite values or overflow."""
    values = np.asarray(values)
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("Coordinates must be finite numeric integers")
    if values.size and (np.any(values < 0) or np.any(values >= 2**63)):
        raise ValueError("Coordinates outside nonnegative int64 range")
    if values.dtype.kind == "f" and not np.equal(values, np.rint(values)).all():
        raise ValueError("Fractional coordinates are not valid anchors")
    return values.astype(np.int64)


def _read_strict_coords(handle: h5py.File, start: int, stop: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use authoritative integer coordinates and compare any redundant x/y."""
    if "coords" in handle:
        coords = exact_coordinates(handle["coords"][start:stop])
        if "x" in handle:
            xy = exact_coordinates(np.column_stack((handle["x"][start:stop], handle["y"][start:stop])))
            if not np.array_equal(coords, xy):
                raise ValueError("coords and x/y disagree")
    else:
        coords = exact_coordinates(np.column_stack((handle["x"][start:stop], handle["y"][start:stop])))
    # Legacy x/y output is float32; never publish rounded coordinates as aligned.
    xy32 = coords.astype(np.float32)
    if any(int(a) != int(b) for a, b in zip(coords.flat, xy32.flat)):
        raise ValueError("Coordinates cannot be represented exactly as float32 x/y")
    return xy32[:, 0], xy32[:, 1], coords


# ============================================================= chunked writer


# MỚI (P12 Draft_v3): byte rule shared with 04b ``_ids_s100`` for fixed-width writers.
def encode_patch_ids_s100(values: Any) -> np.ndarray:
    """UTF-8 encode and validate patch IDs BEFORE the fixed-width S100 cast.

    ``astype("S100")`` truncates IDs longer than 100 bytes (IDs that differ only
    after byte 100 collapse) and cannot encode non-ASCII text. Each ID must be
    1..100 UTF-8 bytes without NUL; valid IDs keep their exact bytes.
    """
    ids = np.asarray(values)
    if ids.ndim != 1:
        raise ValueError("patch_id must have shape (N,)")
    encoded = []
    for value in ids:
        text = value.decode("utf-8", errors="strict") if isinstance(value, bytes) else str(value)
        raw = text.encode("utf-8", errors="strict")
        if not raw or b"\0" in raw or len(raw) > 100:
            raise ValueError("patch_id must contain 1..100 UTF-8 bytes without NUL")
        encoded.append(raw)
    return np.asarray(encoded, dtype="S100")


def stream_h5_to_h5(
    source: str | Path,
    dest: str | Path,
    process_fn: Callable[[np.ndarray], np.ndarray],
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    slide_id: str | None = None,
    encoder: str | None = None,
    dataset: str = "features",
    ram_budget_mb: float | None = None,
    overwrite: bool = False,
) -> Path:
    """Đọc ``source`` theo chunk, áp ``process_fn`` lên từng lát features,
    ghi kết quả ra ``dest`` theo chunk, atomic (``.tmp`` -> ``os.replace``).

    Output schema PHẢI khớp ``04_extract_features.py::save_hdf5``:
    datasets {features, x, y, coords, patch_id} + attrs {slide_id, encoder,
    feat_dim, n_patches}. ``process_fn`` chỉ được biến đổi trục feature
    (số cột); số hàng đầu ra của mỗi lát PHẢI bằng số hàng đầu vào của lát
    đó, nếu không alignment với x/y/coords/patch_id (đọc từ CÙNG lát
    start:stop của source) sẽ bị lệch -- kiểm tra này được thực thi tường
    minh bên dưới, không im lặng bỏ qua.

    ``process_fn`` là nơi DUY NHẤT chứa phép tính; hàm này không thay đổi
    bất kỳ công thức nào, chỉ định tuyến I/O theo chunk.
    """
    source_file = Path(source).expanduser().resolve()
    dest_file = Path(dest).expanduser().resolve()
    if dest_file.exists() and not overwrite:
        LOGGER.info("Destination already exists, skipping: %s", dest_file)
        return dest_file

    n_rows, _ = get_h5_shape(source_file, dataset)
    if n_rows == 0:
        raise ValueError(f"Source {source_file} has zero rows in '{dataset}'; nothing to stream")

    dest_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = dest_file.with_suffix(dest_file.suffix + ".tmp")
    if tmp_file.exists():
        tmp_file.unlink()

    feat_ds: h5py.Dataset | None = None
    with h5py.File(tmp_file, "w") as dst:
        x_ds = dst.create_dataset("x", shape=(n_rows,), dtype=np.float32)
        y_ds = dst.create_dataset("y", shape=(n_rows,), dtype=np.float32)
        coords_ds = dst.create_dataset("coords", shape=(n_rows, 2), dtype=np.int64)
        patch_id_ds = dst.create_dataset("patch_id", shape=(n_rows,), dtype="S100")

        for chunk in iter_h5_chunks(source_file, chunk_rows=chunk_rows, dataset=dataset, ram_budget_mb=ram_budget_mb):
            start, stop = chunk["start"], chunk["stop"]
            # SỬA (P12 Draft_v3): reject invalid IDs before compute; never truncate in the cast.
            patch_ids = encode_patch_ids_s100(chunk["patch_id"])
            processed = np.asarray(process_fn(chunk["features"]), dtype=np.float32)
            if processed.ndim != 2:
                raise ValueError(f"process_fn must return a 2D array, got shape {processed.shape}")
            if processed.shape[0] != (stop - start):
                raise ValueError(
                    f"process_fn changed the row count of chunk [{start}:{stop}): "
                    f"expected {stop - start} rows, got {processed.shape[0]}. Row alignment with "
                    "x/y/coords/patch_id would break; refusing to write."
                )

            if feat_ds is None:
                feat_ds = dst.create_dataset("features", shape=(n_rows, processed.shape[1]), dtype=np.float32)

            feat_ds[start:stop] = processed
            x_ds[start:stop] = chunk["x"]
            y_ds[start:stop] = chunk["y"]
            coords_ds[start:stop] = chunk["coords"]
            patch_id_ds[start:stop] = patch_ids

        if feat_ds is None:
            raise ValueError(f"No chunks were produced for {source_file}; refusing to write an empty 'features'")

        # feat_ds trở nên vô hiệu ngay khi khối `with` này đóng file --
        # phải chốt feat_dim thành biến thường TRƯỚC khi thoát khối, không
        # được truy cập feat_ds.shape sau os.replace().
        out_dim = int(feat_ds.shape[1])
        if slide_id:
            dst.attrs["slide_id"] = slide_id
        if encoder:
            dst.attrs["encoder"] = encoder
        dst.attrs["feat_dim"] = np.int64(out_dim)
        dst.attrs["n_patches"] = np.int64(n_rows)

    os.replace(tmp_file, dest_file)
    LOGGER.info("Streamed %s -> %s (%d rows, dim=%d)", source_file.name, dest_file.name, n_rows, out_dim)
    return dest_file
