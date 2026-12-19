# H&E patch pipeline: 01–04b

Bản tách mã nguồn nguyên byte của pipeline 01–04 và các nhánh 03b, 04b.
Không có stage tên 04x trong nguồn; 04b là nhánh cuối được đóng gói.

## Nội dung

- scripts/01_build_manifest.py: lập manifest WSI.
- scripts/02_tissue_mask.py: tạo tissue mask.
- scripts/03_extract_patches.py: trích patches từ WSI.
- scripts/03b_ingest_prepped_patches.py: nhập ảnh patch có sẵn.
- scripts/04_extract_features.py: trích feature.
- scripts/04b_extract_vlm_from_coords.py: trích lại VLM feature theo tọa độ.
- scripts/00_check_env.py: hỗ trợ kiểm tra môi trường.
- scripts/00c_import_inputs.py: nạp file input từ ngoài vào data/raw (mỗi input một thư mục cùng tên, copy byte-identical).
- scripts/00b_convert_btf_to_tif.py: chuyển BigTIFF .btf RGB một tầng thành .tif kim tự tháp cho luồng WSI.
- scripts/p26_bank.py: dựng normal bank và chấm điểm bất thường kNN (P26), mỗi job một process.
- scripts/run_gui.py, start_gui.cmd: khởi động GUI H&E PatchLab.
- scripts/build_cpp.py: build lại module C++ (cần CMake và trình biên dịch C++ riêng; không bắt buộc).
- src/utils, src/kernel, src/cpp: thư viện phụ thuộc và mã build C++ dùng chung; src/gui: mã GUI.
- configs/default.yaml, requirements.txt: giữ nguyên từ dự án gốc, có thể chứa cấu hình/dependency cho các stage sau.
- HUONG_DAN_SU_DUNG.md: hướng dẫn sử dụng từng bước (cài đặt, nạp input, từng ô của GUI, xử lý sự cố).
- docs/gui.md: hướng dẫn GUI.
- data/: chỉ có khung thư mục rỗng; mọi output được tạo khi chạy.
- SOURCE_MANIFEST.json: SHA-256 của từng file trong gói.

Không kèm dữ liệu WSI, ảnh bệnh nhân, artifact chạy thật, model weights, môi trường .venv hay salt định danh.
Các model VLM cần checkpoint và dependency tương ứng trên máy.
Mã C++ giữ nguyên toàn bộ bộ build dùng chung, bao gồm một số kernel cho các stage khác.
Module C++ kNN dựng sẵn (src/cpp/lib) chỉ nạp được trên Python 3.14 (Windows x64); với Python khác,
`--engine auto` tự dùng bản NumPy cùng công thức.

## Chạy

Mở terminal tại thư mục này. Tạo môi trường Python 3.10+ và cài PyTorch/torchvision
phù hợp phần cứng theo hướng dẫn trong requirements.txt, sau đó cài dependency:

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python scripts/00_check_env.py --route all

`00_check_env.py` liệt kê gói còn thiếu theo từng luồng (exit 1 nếu thiếu gói bắt buộc; CONCH là tùy chọn).

Nạp input từ ngoài (WSI → data/raw/slides, patch ≤ 224 px → data/raw/prepped_patches_small,
ảnh lớn hơn → data/raw/prepped_patches_large; `--dry-run` chỉ đọc header và in kế hoạch):

    python scripts/00c_import_inputs.py --source D:/scans/case01.svs --route wsi
    python scripts/00c_import_inputs.py --source D:/patches/set_a --route auto --dry-run

Luồng WSI (đặt dữ liệu tại data/raw/slides hoặc truyền đường dẫn riêng; thêm `--recursive`
khi slide nằm trong thư mục con như layout của 00c):

    python scripts/01_build_manifest.py --raw-dir data/raw/slides
    python scripts/02_tissue_mask.py
    python scripts/03_extract_patches.py
    python scripts/04_extract_features.py

Luồng ảnh patch có sẵn thay cho 01–03:

    python scripts/03b_ingest_prepped_patches.py --input-dir PATH_TO_PATCH_FOLDERS --mode resize
    python scripts/04_extract_features.py

Nhánh 04b:

    python scripts/04b_extract_vlm_from_coords.py --feature-dir data/features --output-dir data/features_conch --wsi-dir data/raw/slides

Xem --help của mỗi stage để chọn model, thiết bị, batch và đường dẫn.
Các ví dụ tham chiếu stage 07c trong docstring gốc thuộc pipeline phía sau, không nằm trong gói này.

## GUI cục bộ

Chạy `python scripts/run_gui.py` (cửa sổ desktop, cần requirements-gui.txt) hoặc
`python scripts/run_gui.py --browser` (mở bằng trình duyệt). `start_gui.cmd` gọi `python`
trên PATH, nên hãy kích hoạt `.venv` trước.
Giao diện H&E PatchLab tại `http://127.0.0.1:8501` cung cấp viewer artifact
(thumbnail, mask, patch, inspector), cohort, các stage hiện có, quy trình WSI/
patch có sẵn, theo dõi và hủy job, cấu hình YAML và xem trước artifact, nạp input
từ ngoài có hướng dẫn chọn route (tự chọn stage ở Runs) và lưu bản sao features .h5
vào thư mục tuỳ chọn.
Tắt bằng nút ⏻ "Tắt hệ thống" ở góc phải: hỏi xác nhận, huỷ job đang chạy nếu bạn đồng ý,
dừng server và giải phóng cổng. Đóng tab trình duyệt không tắt server.
Cài bổ sung bằng `python -m pip install -r requirements-gui.txt` nếu cần.
Hướng dẫn sử dụng từng bước: [HUONG_DAN_SU_DUNG.md](HUONG_DAN_SU_DUNG.md). Chi tiết kỹ thuật của GUI: [docs/gui.md](docs/gui.md).

## Lần chạy đầu

- Lần chạy đầu tự tạo khóa định danh `.pseudonym_salt` tại thư mục này; mọi alias `SLIDE-…` trong
  log, ledger và GUI phụ thuộc khóa đó. Giữ bí mật, không chia sẻ và không xóa (xóa thì alias đổi hết).
- `data/` chỉ có khung thư mục; GUI tự tạo `data/gui` khi khởi động, các stage tự tạo thư mục output.
- Gói không kèm dữ liệu mẫu: nạp ảnh vào `data/raw/...` bằng 00c hoặc truyền đường dẫn riêng cho từng stage.
