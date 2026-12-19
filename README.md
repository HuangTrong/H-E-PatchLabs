## H&E PatchLab
> **Giấy phép:** Apache License, Version 2.0 + "Commons Clause" License Condition v1.0 (**source-available**, không phải Open Source; không cấp quyền bán hoặc thu phí dịch vụ từ phần mềm). Xem toàn văn tại [`LICENSE`](./LICENSE).
Cập nhật: 30/11/2026.

## Mục lục

1. [Hệ thống làm gì](#1-hệ-thống-làm-gì)
2. [Cài đặt](#2-cài-đặt)
3. [Mở và tắt GUI](#3-mở-và-tắt-gui)
4. [Bố cục giao diện](#4-bố-cục-giao-diện)
5. [Nạp input (00c)](#5-nạp-input-00c)
6. [Tab Runs: chọn stage, điền ô, chạy job](#6-tab-runs-chọn-stage-điền-ô-chạy-job)
7. [Quy trình mẫu từng bước](#7-quy-trình-mẫu-từng-bước)
8. [Các tab khác](#8-các-tab-khác)
9. [Thư mục dữ liệu](#9-thư-mục-dữ-liệu)
10. [Xử lý sự cố](#10-xử-lý-sự-cố)
11. [Chạy bằng dòng lệnh (không dùng GUI)](#11-chạy-bằng-dòng-lệnh-không-dùng-gui)
12. [Phụ lục A: từng ô trong form của mỗi stage](#12-phụ-lục-a-từng-ô-trong-form-của-mỗi-stage)
13. [Phụ lục B: trạng thái của 03b](#13-phụ-lục-b-trạng-thái-của-03b)

---

## 1. Hệ thống làm gì

H&E PatchLab là giao diện chạy ngay trên máy để điều khiển pipeline xử lý ảnh mô bệnh học H&E. Mỗi bước (stage) là một script trong thư mục `scripts/`:

| Stage | Việc làm | Đầu vào → đầu ra chính |
|---|---|---|
| 00 | Kiểm tra môi trường: gói Python, thư viện native, GPU | → READY / NOT READY cho từng luồng |
| 00b | Chuyển BigTIFF `.btf` RGB một tầng thành `.tif` kim tự tháp (không mất dữ liệu) | `.btf` → `.tif` pyramid |
| 00c | Nạp input từ ngoài vào `data/raw` (copy nguyên byte) | file/thư mục của bạn → `data/raw/<route>/<tên>/` |
| 01 | Lập slide manifest | `data/raw/slides` → `data/manifests/slides.csv` |
| 02 | Tạo tissue mask (ngưỡng Otsu trên thumbnail) | `slides.csv` → `data/masks/` |
| 03 | Cắt patch 256 px từ WSI | `slides.csv` + mask → `data/patches/`, `data/manifests/patches.csv` |
| 03b | Nhập ảnh/patch có sẵn (không phải WSI) | thư mục ảnh → `data/patches/`, `data/manifests/patches.csv` |
| 04 | Trích feature (mặc định ResNet50; tuỳ chọn CONCH / PLIP / BiomedCLIP) | `patches.csv` → `data/features/<slide>.h5` |
| 04b | Mã hoá lại feature bằng mô hình VLM, dùng lại toạ độ đã có | `.h5` + ảnh → `data/features_conch/` |
| P26 | Dựng normal bank và chấm điểm bất thường kNN | `.h5` → bank, file điểm `.npz` |
| C++ | Biên dịch module native (không bắt buộc) | → module trong thư mục build |

Hai luồng chính:

```
                 ┌─ WSI có pyramid (.svs, .ndpi, TIFF pyramid…)  → 01 → 02 → 03 → 04 → (04b) → (P26)
Nạp input (00c) ─┤
                 └─ Ảnh / patch có sẵn (thư mục ảnh, ảnh lớn 1 tầng) → 03b → 04 → (04b) → (P26)
```

Stage 05–14 (MIL, clustering, đánh giá lâm sàng, report) chưa có trong mã nguồn. Các nút liên quan trong GUI bị khoá và có ghi chú giải thích.

Nguyên tắc chung:

- GUI chỉ điều phối các script có sẵn. Mỗi lệnh chạy trong một process riêng, có giới hạn RAM và thời gian. Các job chạy lần lượt, không song song.
- Trước khi chạy, GUI luôn hiện bản xem lệnh để bạn xác nhận.
- File nguồn của bạn không bao giờ bị sửa hay xoá. 00c chỉ copy.
- Tên slide và đường dẫn hiển thị trong GUI được che: slide hiện dạng `SLIDE-…`, đường dẫn lạ hiện `[PATH]`. Job vẫn nhận đúng giá trị bạn nhập.
- Ảnh không rời khỏi máy. GUI không gọi mạng.

---

## 2. Cài đặt

### 2.1 Yêu cầu

- Windows 10/11 64-bit, Python 3.10 trở lên.
- Cửa sổ desktop cần Microsoft Edge WebView2 Runtime (thường có sẵn trên Windows 11). Không có thì mở GUI bằng trình duyệt (`--browser`).
- GPU NVIDIA có CUDA giúp stage 04/04b nhanh hơn nhiều. Không có GPU vẫn chạy được bằng CPU.
- Dung lượng đĩa: 00c copy nguyên file vào `data/raw`, nên cần chỗ trống bằng dung lượng input cộng 2 GB dự phòng (mặc định). Thêm chỗ cho patch JPEG và feature `.h5`.

### 2.2 Cài lần đầu

Mở PowerShell tại thư mục gói (thư mục có `README.md`) và chạy lần lượt. Tạo môi trường Python riêng:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
```

Cài PyTorch **trước** các gói khác. Chọn một trong hai:

```powershell
# Máy có GPU NVIDIA: chọn bản CUDA hợp với driver theo hướng dẫn trên pytorch.org, ví dụ CUDA 12.1:
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# Máy chỉ có CPU:
.venv\Scripts\python.exe -m pip install torch torchvision
```

Cài phần còn lại rồi kiểm tra môi trường:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -r requirements-gui.txt
.venv\Scripts\python.exe scripts\00_check_env.py --route all
```

`00_check_env.py` in READY hoặc NOT READY cho từng luồng (`core`, `wsi`, `prepped`, `features`). Lệnh thoát mã 1 nếu thiếu gói bắt buộc và liệt kê gói còn thiếu.

CONCH là tuỳ chọn: cần chấp nhận license của model trên Hugging Face, đăng nhập bằng `huggingface-cli login`, rồi cài theo chú thích trong `requirements.txt`. Không có CONCH thì `--backbone auto` tự dùng PLIP hoặc BiomedCLIP.

Lần chạy đầu tiên tạo file khoá `.pseudonym_salt` trong thư mục gói. Mọi alias `SLIDE-…` trong log, ledger và GUI phụ thuộc file này. Giữ bí mật, không chia sẻ và không xoá: xoá thì toàn bộ alias đổi.

Module C++ kNN dựng sẵn (`src/cpp/lib`) chỉ nạp được trên Python 3.14 (Windows x64). Với Python khác, `--engine auto` tự dùng bản NumPy cùng công thức.

---

## 3. Mở và tắt GUI

### 3.1 Mở GUI

Dùng Python của `.venv` đã cài ở mục 2.2:

| Cách mở | Lệnh (chạy tại thư mục gói) | Ghi chú |
|---|---|---|
| Cửa sổ desktop (mặc định) | `.venv\Scripts\python.exe scripts\run_gui.py` | Cần pywebview + WebView2 |
| Trình duyệt | `.venv\Scripts\python.exe scripts\run_gui.py --browser` | Mở `http://127.0.0.1:8501` |
| Chỉ server, cổng khác | `.venv\Scripts\python.exe scripts\run_gui.py --headless --port 8502` | Không mở cửa sổ; mở địa chỉ được in ra bằng trình duyệt |
| File `start_gui.cmd` | Mở **cmd**, chạy `.venv\Scripts\activate.bat` rồi `start_gui.cmd` | `start_gui.cmd` gọi `python` trên PATH, nên phải kích hoạt `.venv` trước; nhận cùng tham số như `run_gui.py` (vd. `start_gui.cmd --browser`) |

Lưu ý khi mở:

- GUI chỉ nghe trên `127.0.0.1`. Mở bằng tên máy hay IP mạng LAN sẽ không kết nối được (chủ ý, để chống truy cập từ ngoài).
- Mỗi lúc chỉ một GUI giữ hàng đợi job `data/gui/jobs`. Nếu cổng đang bận, launcher dừng với thông báo `Port 8501 is already in use`: tắt GUI cũ, hoặc mở thêm bằng `--port` khác kèm biến môi trường `PATCHLAB_JOB_STORAGE` trỏ tới một thư mục job riêng.
- Sau khi cập nhật code, phải tắt rồi mở lại GUI. Trang tự báo cần khởi động lại khi code trên đĩa mới hơn bản đang chạy.
- Các ô đường dẫn và ô chữ gõ tay (Đường dẫn dùng chung, manifest, thư mục feature, file YAML…) chỉ được giữ trong bộ nhớ của trang. Chúng mất khi tải lại trang hoặc mở lại GUI. Lựa chọn dạng danh sách, số và công tắc thì được lưu lại.

### 3.2 Tắt GUI

| Cách | Kết quả |
|---|---|
| Nút ⏻ **Tắt hệ thống** (góc phải trên) | Hiện hộp xác nhận. Nếu còn job đang chạy/chờ, nút đổi thành **Huỷ N job và tắt**: job bị huỷ có ghi nhận (CANCELLED). Server dừng, cổng được giải phóng, trang báo "Đã tắt". **Quay lại** để không làm gì. |
| Nút ✕ của cửa sổ desktop | Hỏi xác nhận. Đồng ý thì server và job dừng ngay; job đang chạy được ghi INTERRUPTED ở lần mở GUI sau. |
| Ctrl+C trong terminal đang chạy `run_gui.py` | Dừng server. |
| Đóng tab trình duyệt | **Không** tắt server. Dùng nút ⏻ hoặc Ctrl+C. |

Tắt GUI không xoá artifact, manifest hay lịch sử job.

---

## 4. Bố cục giao diện

### 4.1 Thanh trên cùng (topbar)

Từ trái sang phải:

| Thành phần | Chức năng |
|---|---|
| Logo "H&E PatchLab" | — |
| 6 tab `01 Studio`, `02 Cohort`, `03 Runs`, `04 Features`, `05 Cấu hình`, `06 Artifacts` | Chuyển màn hình (phím `1`–`6`) |
| Ô trạng thái | `sẵn sàng`, `<stage> · x/y lệnh` khi đang chạy, `chờ · N job`, hoặc trạng thái job gần nhất |
| Icon ⤒ (mũi tên lên) | Mở popup **Nạp input từ ngoài** (phím `I`) |
| Icon loa | Bật/tắt âm thanh giao diện |
| Icon ⓘ | **Hợp đồng pipeline & phím tắt**: bản đồ stage, ý nghĩa exit code, danh sách trạng thái 03b, phím tắt, phiên bản Python/Streamlit |
| Nút ▶ **Chạy pipeline** | Xem lệnh các stage đang chọn ở Runs rồi chạy. Khi có job đang chạy, nút thành ■ **Dừng** |
| Nút ⏻ | **Tắt hệ thống** (mục 3.2) |

### 4.2 Cột trái "Cohort" (rail)

- Ô **Tìm slide…** lọc danh sách slide.
- Mỗi thẻ slide: thumbnail (nếu đã chạy 02), tên pseudonym, định dạng, chấm màu trạng thái. Bấm thẻ để mở slide trong Studio. Nút **+ / ✓** ở góc thẻ để thêm/bỏ slide khỏi **hàng đợi** (mục 6.10).
- Số đếm cuối cột: **WSI** (số dòng manifest), **Mask · 02**, **Patch đã cắt**.
- Nút **Đặt lại workspace**: chỉ xoá trạng thái giao diện (hàng đợi, view đã lưu, thứ tự kéo-thả, tuỳ chọn CLI đã nhập, console). Không xoá manifest, artifact hay job. Có nút Hoàn tác.

Danh sách slide lấy từ slide manifest (`data/manifests/slides.csv`) của luồng WSI. Luồng 03b không tạo file này, nên với 03b hãy xem kết quả ở tab Features, Artifacts và panel Artifacts của Runs.

### 4.3 Thông báo

- **Toast** ở góc màn hình: kết quả thao tác. Một số toast có nút **Hoàn tác** hoặc nút hành động (vd. "Chạy pipeline").
- **Modal** ở giữa màn hình: bản xem lệnh, chi tiết job, popup nạp input. Đóng bằng ✕ hoặc `Esc`.
- **Drawer** bên phải: chi tiết một slide (từ Cohort).

### 4.4 Phím tắt

| Phím | Tác dụng |
|---|---|
| `1` – `6` | Chuyển tab |
| `/` | Nhảy tới ô tìm kiếm của Cohort |
| `I` | Nạp input từ ngoài |
| `Space` | Xem lệnh hàng đợi; khi đang có job thì hỏi dừng job |
| `R` | Vừa khung ảnh lam (Studio) |
| `G` | Bật/tắt lưới (Studio) |
| `M` | Đổi lớp phủ (Studio) |
| `Ctrl+Z` | Hoàn tác thao tác giao diện |
| `Esc` | Đóng drawer/modal |
| Cuộn chuột / kéo | Zoom / di chuyển ảnh lam |

Phím tắt không hoạt động khi con trỏ đang ở trong ô nhập.

---

## 5. Nạp input (00c)

### 5.1 Khi nào cần nạp

Khi ảnh nằm ngoài thư mục dự án (ổ khác, USB, thư mục scan…). 00c copy nguyên byte vào `data/raw`, đúng cấu trúc mà 01 và 03b đọc, rồi tab Runs tự chọn sẵn luồng phù hợp.

Nếu dữ liệu đã nằm đúng chỗ trong `data/raw`, bạn có thể bỏ qua bước này (mục 5.6).

### 5.2 Chọn route cho từng input

| Route | Dùng cho | Thư mục đích | Runs tự chọn |
|---|---|---|---|
| **Patch nhỏ** | Thư mục patch đã cắt sẵn, cả hai cạnh ≤ 224 px | `data/raw/prepped_patches_small/<tên>/` | 03b `--mode resize` → 04 |
| **Patch lớn** | Ảnh lớn hơn 224 px nhưng không phải WSI có pyramid: crop lớn, ảnh TIFF/BigTIFF một tầng… | `data/raw/prepped_patches_large/<tên>/` | 03b `--mode grid` → 04 |
| **WSI** | `.svs` `.ndpi` `.mrxs`, TIFF có pyramid, `.qptiff` `.bif` `.vms`/`.vmu` | `data/raw/slides/<tên>/` | 01 `--recursive --overwrite` → 02 → 03 → 04 |

`<tên>` là tên file bỏ phần mở rộng (`.ome.tiff`, `.ome.tif`, `.ome.btf` bỏ cả hai phần). Khi chọn một thư mục thì dùng tên thư mục.

Mẹo chọn route:

- Dấu ★ là gợi ý của GUI, dựa trên header file (GUI không giải mã ảnh khi quét).
- Ảnh RGB TIFF/BigTIFF **một tầng** (không có pyramid, ví dụ file `.btf` của máy 10x): chọn **Patch lớn**. Luồng WSI dừng ở stage 02 với loại ảnh này khi ảnh lớn. Muốn dùng luồng WSI thì chuyển sang `.tif` pyramid bằng 00b trước (mục 7.6).
- Ảnh IF/OME nhiều kênh (huỳnh quang, thường 16-bit) không phải ảnh H&E. Với mặc định, 03b từ chối chúng (trạng thái `rejected:ome_multichannel`). Chỉ khi bạn chủ động chọn "Chính sách kênh" = `ome_pseudocolor_subtractive`, 03b mới đưa chúng vào dưới dạng ảnh giả màu. Đây là quyết định khoa học của bạn.
- GUI cảnh báo khi route trái quy tắc 224 px. Chọn Patch nhỏ cho ảnh lớn: `--mode resize` biến mỗi ảnh thành **một** patch. Chọn Patch lớn cho ảnh nhỏ: `--mode grid` không cắt được ô nào.

### 5.3 Các bước

1. Mở popup **Nạp input từ ngoài** bằng một trong các cách: icon ⤒ trên topbar, phím `I`, nút **+ Thêm slide** (tab Cohort), nút **Nạp input…** (tab Runs).
2. Màn hình đầu "Hướng dẫn chọn đúng input" có 3 thẻ route, ghi quy tắc, thư mục đích và luồng chạy của từng route.
3. Chọn input:
   - **Chọn file…**: một hoặc nhiều file.
   - **Chọn thư mục patch / DICOM…**: một thư mục chứa ảnh patch (ảnh nằm trực tiếp bên trong) hoặc một series DICOM.
   - **Hoặc dán đường dẫn**: mở mục này, dán mỗi dòng một file/thư mục rồi bấm **Quét đường dẫn**.

   Ở cửa sổ desktop, hộp thoại chọn file là của cửa sổ PatchLab. Khi mở bằng trình duyệt, hộp thoại hệ thống mở trên cùng máy và có thể nằm sau cửa sổ trình duyệt. Nếu môi trường không mở được hộp thoại, hãy dán đường dẫn.
4. GUI quét: chỉ đọc header, chưa copy gì. Bảng review hiện ra.
5. Kiểm tra bảng review (mục 5.4), chọn route cho từng dòng, bỏ chọn dòng không muốn nạp.
6. Bấm **Nạp N input**. Modal **Xem lệnh nạp input** hiện các lệnh 00c (đường dẫn đã che). Bấm **Chạy job**.
7. Job 00c chạy ở tab Runs. Ngay khi tạo job, Runs tự chọn luồng của route chiếm nhiều input nhất (nếu hoà: WSI > Patch lớn > Patch nhỏ), điền sẵn thư mục input và `--mode` hoặc `--recursive --overwrite`. Các route còn lại có nút **↳ Input vừa nạp · <route> (N)** trong danh sách preset. Các nút này mất khi tải lại trang.
8. Khi job nạp xong, toast "Đã nạp xong input…" có nút **Chạy pipeline**. Chỉ chạy pipeline sau khi job nạp đã xong.

### 5.4 Các ô trong bảng review

| Ô / nút | Ý nghĩa |
|---|---|
| Thẻ route phía trên | Mỗi thẻ hiện số input sẽ nạp vào route đó, dung lượng cần, chỗ trống còn lại. Báo "không đủ chỗ" khi thiếu dung lượng. |
| Ô tick đầu dòng | Nạp hay không nạp input này. Dòng lỗi không tick được. |
| **input (pseudonym)** | Tên đã che, kèm "file"/"thư mục", số file, phần mở rộng. |
| **loại** | WSI, WSI (chưa có stage đọc), Ảnh, TIFF, Thư mục patch, DICOM (chưa có stage đọc). Dòng phụ: số tầng, số kênh, bit-depth nếu khác thường. |
| **kích thước** | Kích thước ảnh (với thư mục: nhỏ nhất … lớn nhất). |
| **dung lượng** | Tổng dung lượng sẽ copy. |
| **route** | Ba nút Patch nhỏ / Patch lớn / WSI. ★ = gợi ý. Nút xám = route không hợp với input. |
| **đích** | `mới` = sẽ copy; `đã có` = đích đã có đúng file đó (bỏ qua); `xung đột` = đích có nội dung khác (không nạp được; đổi tên nguồn hoặc dọn đích). Dòng `chọn route` = chưa chọn route. |
| Dòng ghi chú dưới mỗi input | Cảnh báo: TIFF một tầng, OME nhiều kênh/IF, thư mục lẫn cỡ ảnh, route trái quy tắc 224 px, header không đọc được, file bị bỏ qua khi nạp theo thư mục. |
| **Dán thêm đường dẫn** → **Thêm vào danh sách** | Thêm input vào bảng hiện tại. |
| Công tắc **Kiểm tra SHA-256 sau khi copy** | Đọc lại file đích và so SHA-256 với nguồn. An toàn hơn, chậm hơn. |
| **Bỏ danh sách** | Xoá bảng review, quay lại màn hình đầu. |
| **+ File…** / **+ Thư mục…** | Thêm input bằng hộp thoại. |
| **Nạp N input** | Tạo lệnh nạp (N = số dòng đang tick và hợp lệ). |

### 5.5 Định dạng nhận và quy tắc copy

- Nhận: `.svs` `.ndpi` `.mrxs` (kèm thư mục `.dat`/`.ini` cùng tên), `.tif` `.tiff` `.ome.tiff` `.btf` `.qptiff` `.bif` `.vms`/`.vmu`, ảnh `.png` `.jpg` `.jpeg`, và thư mục patch.
- `.isyntax` `.czi` `.dcm` `.scn` `.svslide`: chỉ copy để lưu khi bạn tick (chưa có stage đọc).
- File nguồn chỉ được đọc, không bao giờ bị sửa hay xoá.
- Copy theo từng khối vào vùng tạm `data/raw/.import_staging/`, xong mới đổi tên thành thư mục đích. Lỗi giữa chừng không để lại thư mục đích dở dang.
- Không ghi đè: đích có nội dung khác bị từ chối (xung đột); cùng file, cùng kích thước thì coi là "đã có".
- File đi kèm được giữ đúng vị trí: thư mục `.dat`/`.ini` của MIRAX, file do index VMS/VMU khai báo, các `.dcm` cùng thư mục.
- Khi nạp một thư mục: chỉ ảnh nằm trực tiếp trong thư mục được nạp như một bộ patch. File WSI, thư mục con, liên kết và file ẩn trong đó không được nạp kèm (GUI ghi rõ số mục bị bỏ qua).
- Sau mỗi input, ổ đích phải còn trống ít nhất 2 GB (`--min-free-gb`).
- Nhật ký nạp ở `data/reports/import_inputs/` chỉ chứa alias, không chứa đường dẫn thật.

### 5.6 Tự đặt dữ liệu (không qua 00c)

- **WSI**: copy file vào `data/raw/slides/`. Nếu để mỗi slide trong một thư mục con, bật "Duyệt thư mục con" (`--recursive`) của stage 01.
- **Ảnh/patch có sẵn cho 03b**: tạo một thư mục gốc, bên trong mỗi slide một thư mục con, ảnh nằm trực tiếp trong thư mục con:

  ```
  data/raw/prepped_patches_large/      ← điền đường dẫn này vào "Thư mục patch đầu vào (03b)"
  ├── slide_A/
  │   └── slide_A.tif                  (một ảnh lớn, hoặc nhiều ảnh)
  └── slide_B/
      ├── patch_0001.png
      └── patch_0002.png
  ```

  Tên thư mục con trở thành `slide_id`. 03b đọc `.png` `.jpg` `.jpeg` `.tif` `.tiff` `.btf`. Ảnh đặt thẳng trong thư mục gốc, hoặc nằm trong thư mục lồng sâu hơn, sẽ không được đọc.

---

## 6. Tab Runs: chọn stage, điền ô, chạy job

### 6.1 Bố cục

- **Thanh trên**: tiêu đề "Pipeline runner", nhãn "hàng đợi: N", các nút **Nạp input…**, **Chạy lại job lỗi** (chạy lại job lỗi/huỷ gần nhất), **Xoá log** (chỉ xoá trên giao diện), **Chạy hàng đợi** (giống ▶ Chạy pipeline).
- **Cột trái**: panel **Stage** (preset + danh sách stage), bên dưới là **Tuỳ chọn CLI · từ catalog** gồm "Đường dẫn dùng chung", form của từng stage đã chọn và "Giới hạn process điều phối".
- **Cột giữa**: panel **Job** và **Console**.
- **Cột phải**: panel **Artifacts** (output mới nhất trong các thư mục của stage).

### 6.2 Chọn stage

- Preset:
  - **Luồng WSI 01→04**: bật 01, 02, 03, 04.
  - **Luồng prepped 03b→04**: bật 03b, 04.
  - **Bỏ chọn**: tắt hết.
  - **↳ Input vừa nạp · <route> (N)**: chỉ có sau khi nạp input (mục 5.3). Chọn đúng luồng và điền sẵn thư mục, `--mode` cho route đó.
- Bấm vào tên từng stage trong danh sách để bật/tắt. Mỗi dòng có một mô tả ngắn.
- Lệnh luôn chạy theo thứ tự cố định 00 → 00b → 00c → 01 → 02 → 03 → 03b → 04 → 04b → P26 → C++, không theo thứ tự bạn bấm.
- Không chọn cùng lúc 03 và 03b.
- Khi chọn nhiều stage, các ô liên kết tự nối: output của bước trước là input của bước sau (mục 6.3).

### 6.3 Ô "Đường dẫn dùng chung"

Đây là nhóm ô đầu tiên trong "Tuỳ chọn CLI". Các stage được chọn đọc/ghi đúng các đường dẫn này, nên chỉ cần sửa một chỗ. Có thể nhập đường dẫn tương đối (tính từ thư mục dự án, như các giá trị mặc định) hoặc tuyệt đối. Để trống thì dùng giá trị mặc định (hiện mờ trong ô).

| Ô | Mặc định | Truyền cho | Ghi chú |
|---|---|---|---|
| Thư mục WSI (`--raw-dir`) | `data/raw/slides` | 01 `--raw-dir`; 00c `--slides-root` | Nơi chứa WSI. 00c nạp WSI vào đây. |
| Slide manifest | `data/manifests/slides.csv` | 01 `--output` → 02, 03 `--manifest` | Danh sách slide của luồng WSI. |
| Thư mục mask | `data/masks` | 02, 03 `--mask-dir` | Mask, thumbnail và sidecar của 02. |
| Partial manifests theo slide | `data/manifests/patches_by_slide` | 03 `--partial-manifest-dir` | Manifest riêng từng slide, ghi xong slide nào lưu slide đó. Studio dùng để vẽ ô patch. |
| Thư mục patch | `data/patches` | 03, 03b `--patch-dir` | JPEG patch, mỗi slide một thư mục. |
| Patch manifest | `data/manifests/patches.csv` | 03, 03b `--output` → 04 `--manifest` | Danh sách patch đưa vào 04. |
| Thư mục feature | `data/features` | 04 `--feature-dir` | File `.h5` theo slide. |
| **Thư mục patch đầu vào (03b)** `*` | *(trống)* | 03b `--input-dir` | **Bắt buộc khi chạy 03b.** Điền thư mục **gốc** chứa mỗi slide một thư mục con (mục 5.6). Ví dụ `data/raw/prepped_patches_large` (ảnh lớn, đi với `--mode grid`) hoặc `data/raw/prepped_patches_small` (patch nhỏ, đi với `--mode resize`). Không điền thư mục của riêng một slide, không điền đường dẫn file. |
| Root patch nhỏ ≤ 224 px (00c → 03b) | `data/raw/prepped_patches_small` | 00c `--small-root` | Nơi 00c đặt input route Patch nhỏ. |
| Root patch lớn > 224 px (00c → 03b) | `data/raw/prepped_patches_large` | 00c `--large-root` | Nơi 00c đặt input route Patch lớn. |
| Manifest hàng đợi (GUI) | `data/manifests/gui_queue_slides.csv` | 01 `--output` khi chạy hàng đợi | Chỉ hiện khi hàng đợi có slide và có chọn 01. Phải khác Slide manifest để không ghi đè cohort. |
| Patch manifest hàng đợi (GUI) | `data/manifests/gui_queue_patches.csv` | 03 `--output` → 04 khi chạy hàng đợi | Như trên. |

Các ô chỉ hiện khi liên quan: "Thư mục patch đầu vào (03b)" khi chọn 03b; hai ô "Root patch…" khi chọn 03b hoặc 00c; hai ô hàng đợi khi có hàng đợi và chọn 01.

### 6.4 Form của từng stage

Mỗi stage đã chọn có một khối thu gọn với tiêu đề `<mã> <tên> · N tuỳ chọn`. Bấm tiêu đề để mở hoặc đóng.

- Mỗi ô gồm nhãn tiếng Việt, cờ CLI (vd. `--mode`) và dấu `*` đỏ nếu bắt buộc.
- Ô liên kết hiện dạng **↳ <tên ô dùng chung>** và không sửa được ở đây. Muốn đổi thì sửa trong "Đường dẫn dùng chung".
- Ô danh sách: **Mặc định CLI** nghĩa là không truyền cờ, script tự dùng mặc định. **Chọn giá trị…** nghĩa là ô bắt buộc, phải chọn.
- Ô chữ: chữ mờ "Mặc định CLI (không truyền)" hoặc "bắt buộc", hoặc hiện giá trị mặc định.
- Công tắc: "Bật = truyền `--cờ`" hoặc "Tắt = truyền `--no-…`". Một số ô có ba nút **Mặc định CLI / Bật / Tắt**.
- Ô nhiều giá trị (khung nhiều dòng): mỗi dòng một giá trị.
- Phần **Tham số nâng cao (N)** chứa các ô ít dùng.
- Stage có `--config` (01, 04b, P26) có thêm công tắc **Truyền toàn bộ giá trị form (ghi đè mặc định trong YAML)**. Tắt (mặc định): chỉ truyền ô đã đổi hoặc bắt buộc, phần còn lại do CLI/YAML quyết định. Bật: truyền mọi giá trị trong form.
- Ô để nguyên mặc định thì không được truyền vào lệnh. Lệnh chỉ chứa ô bạn đã đổi và ô bắt buộc.

Danh sách đầy đủ từng ô của mỗi stage: [Phụ lục A](#12-phụ-lục-a-từng-ô-trong-form-của-mỗi-stage).

### 6.5 "Giới hạn process điều phối"

| Ô | Mặc định | Ý nghĩa |
|---|---|---|
| RAM tối đa của process tree (GB) | 16 | Supervisor đo RAM của cả cây process của **mỗi lệnh** và dừng lệnh khi vượt. |
| Timeout mỗi lệnh (giây) | 86400 (24 giờ) | Dừng lệnh chạy quá thời gian này. |

Giới hạn này khác với "RAM của stage (GB)" (`--ram-budget-gb`) và "Timeout của từng slide/job" trong form của stage: hai ô đó là giới hạn **mỗi slide** bên trong script. Nên để giới hạn điều phối lớn hơn giới hạn của stage.

### 6.6 Chạy

1. Bấm ▶ **Chạy pipeline** (topbar), **Chạy hàng đợi**, hoặc phím `Space`.
2. GUI kiểm tra form. Thiếu tham số bắt buộc thì Console và toast báo lỗi, chưa có gì được tạo (mục 10).
3. Modal **Xem lệnh trước khi chạy** hiện: tên job, số lệnh, giới hạn RAM/timeout, từng bước dạng `$ python.exe -B scripts\03b_ingest_prepped_patches.py --input-dir … --mode grid`, và ghi chú nếu có. Đường dẫn lạ được che thành `[PATH]`, chữ lạ thành `ARG-…`, nhưng job nhận đúng giá trị bạn nhập.
4. Bấm **Chạy job** để đưa vào hàng đợi, hoặc **Huỷ** để bỏ.

Khi job đang chạy, nút ▶ thành ■ **Dừng**. Bấm Dừng (hoặc `Space`) sẽ hỏi "Dừng job đang chạy?". Supervisor dừng cả cây process. Sau đó có thể chạy lại từ bước chưa xong.

### 6.7 Panel Job

- Mỗi dòng là một job: mã stage đang/đã chạy, nhãn · mã job ngắn, thanh tiến độ (số lệnh xong / tổng), trạng thái.
- Tiêu đề panel: "N job · đang chạy … / rảnh", số **done** và số **failed**.
- Dưới danh sách là các chip exit code của các job gần nhất: `0` = sạch; `2` = stage 01 có input bị từ chối (cohort một phần); khác 0 = lỗi.
- Bấm vào một job để mở chi tiết: trạng thái, thời gian chạy, peak RSS (supervisor đo), VRAM (không đo), returncode, nhóm lỗi, thời điểm tạo, nhật ký đã lọc định danh. Job của stage 00 có thêm bảng "Kết quả kiểm tra môi trường". Các nút: **Hủy job** (khi đang chạy/chờ), **Chạy lại từ bước chưa hoàn tất** (khi lỗi/huỷ/gián đoạn), **Đóng**.

Trạng thái job:

| Trạng thái | Nghĩa |
|---|---|
| PENDING | Chờ chạy |
| RUNNING | Đang chạy |
| CANCELLING | Đang huỷ |
| DONE | Hoàn thành |
| FAILED | Thất bại |
| CANCELLED | Đã huỷ |
| INTERRUPTED | Gián đoạn (GUI bị tắt khi job đang chạy) |
| BLOCKED | Cần kiểm tra process: chưa xác nhận được cây process đã dừng, GUI ngừng nhận job mới. Tắt và mở lại GUI. |

Nhóm lỗi thường gặp:

| Mã lỗi | Nghĩa |
|---|---|
| CHILD_FAILED | Lệnh con thoát với mã khác 0. Xem chi tiết job và output của stage. |
| RSS_BUDGET | Cây process vượt "RAM tối đa" của mục 6.5. |
| TIMEOUT | Vượt "Timeout mỗi lệnh". |
| CANCELLED | Bị huỷ theo yêu cầu. |
| OWNER_INTERRUPTED | GUI trước đó tắt khi job đang chạy. |
| COMMAND_VALIDATION | Lệnh không qua kiểm tra catalog. |
| UNCONFIRMED_TERMINATION | Chưa xác nhận cây process đã dừng: GUI ngừng nhận job mới. |

Mọi exit code khác 0, kể cả mã 2 của stage 01, đều làm job dừng ở bước đó: các bước sau trong cùng job không chạy.

### 6.8 Console

- Ghi các sự kiện GUI quan sát được: lệnh đã che (CMD), job vào hàng đợi, chuyển trạng thái, mã thoát, lỗi kiểm tra form. Log thô của script không hiện ở đây.
- Bộ lọc: **all**, **warn**, **error**, **qc**.
- **tải log**: tải các dòng đang hiện về máy.
- **Xoá log** (thanh trên): chỉ xoá trên giao diện.

### 6.9 Panel Artifacts (cột phải)

Liệt kê output mới nhất trong các thư mục của stage (manifest, mask, patch, feature…). Bấm file để xem trước; bấm thư mục để mở ở tab Artifacts. Nút **làm mới** để đọc lại.

### 6.10 Hàng đợi slide

Dùng để chạy luồng WSI cho **một phần** cohort.

1. Thêm slide vào hàng đợi: nút **+** trên thẻ slide ở cột trái, hoặc chọn nhiều dòng ở tab Cohort → **Đưa vào hàng đợi**.
2. Ở Runs, bật 01 (và 02, 03, 04 nếu cần). Có hàng đợi mà không bật 01, GUI báo lỗi.
3. Chạy. 01 nhận các slide qua `--source` và ghi vào **Manifest hàng đợi (GUI)** với `--overwrite`. Manifest cohort gốc không bị ghi đè.

Tối đa 200 slide mỗi job. Muốn chạy toàn bộ manifest thì bỏ hàng đợi (Đặt lại workspace, hoặc bỏ dấu ✓ trên thẻ slide).

---

## 7. Quy trình mẫu từng bước

### 7.1 Kiểm tra môi trường (stage 00)

1. Runs → **Bỏ chọn** → bấm stage **00**.
2. (Tuỳ chọn) Form 00 → "Route đích" để kiểm tra một luồng.
3. ▶ Chạy pipeline → **Chạy job**.
4. Bấm vào job: bảng "Kết quả kiểm tra môi trường" hiện READY / NOT READY cho `core`, `wsi`, `prepped`, `features`, gói còn thiếu, thư viện native, codec TIFF, GPU.

### 7.2 Ảnh lớn có sẵn: 03b (grid) → 04

Dùng cho ảnh lớn hơn 224 px không phải WSI có pyramid, gồm cả ảnh TIFF/BigTIFF một tầng.

1. Nạp ảnh bằng route **Patch lớn** (mục 5), hoặc đặt sẵn theo cấu trúc ở mục 5.6.
2. Runs → **↳ Input vừa nạp · Patch lớn** (nếu vừa nạp) hoặc **Luồng prepped 03b→04**.
3. Đường dẫn dùng chung → **Thư mục patch đầu vào (03b)** = `data/raw/prepped_patches_large`.
4. Mở form **03b** → **Chế độ ingest (`--mode`)** = `grid`.
   Tuỳ chọn: "Kích thước patch" (`--size`, mặc định 256), "Ngưỡng tissue_ratio" (0.25), "Chính sách kênh" (mặc định `reject` với ảnh IF nhiều kênh), "Source QC" (mặc định `warn`).
5. Form **04**: Encoder (`--backbone`), Thiết bị (`--device`), Batch size, Workers. Có thể chỉnh nhanh ở tab Features.
6. ▶ Chạy pipeline → kiểm tra bản xem lệnh → **Chạy job**.
7. Kết quả:
   - `data/patches/<slide>/*.jpg` và sidecar thế hệ `<slide>_ingest_generation.json`;
   - `data/manifests/patches.csv`;
   - `data/manifests/patches_ingest_statuses.csv`: trạng thái của từng nguồn (bị từ chối, cảnh báo QC…, xem Phụ lục B);
   - `data/features/<slide>.h5`.

### 7.3 Patch nhỏ có sẵn: 03b (resize) → 04

1. Nạp thư mục patch bằng route **Patch nhỏ**, hoặc đặt sẵn `data/raw/prepped_patches_small/<slide>/*.png`.
2. Runs → **↳ Input vừa nạp · Patch nhỏ** hoặc **Luồng prepped 03b→04**.
3. **Thư mục patch đầu vào (03b)** = `data/raw/prepped_patches_small`; form 03b → `--mode` = `resize`.
4. Chạy như 7.2.

Lưu ý: `--mode resize` phóng mỗi ảnh lên đúng `--size` × `--size` và giữ làm **một** patch. Toạ độ x/y là toạ độ lưới giả (synthetic), không phải vị trí thật trên lam. Muốn chạy 04b với các patch này thì phải có `--patch-map` (CSV patch cha).

### 7.4 WSI: 01 → 02 → 03 → 04

1. Nạp WSI bằng route **WSI** (Runs tự bật 01 `--recursive --overwrite` → 02 → 03 → 04), hoặc đặt file vào `data/raw/slides` rồi chọn **Luồng WSI 01→04**.
2. Nếu tự chọn preset, mở form **01**:
   - slide nằm trong thư mục con (như cấu trúc của 00c) → bật **Duyệt thư mục con** (`--recursive`);
   - `data/manifests/slides.csv` đã tồn tại → bật **Ghi đè output đã có** (`--overwrite`). Nếu không bật, 01 dừng với lỗi "Manifest exists; explicit overwrite required".
3. Tuỳ chọn: form 02 "Cạnh dài thumbnail" (`--thumb-max-size`, mặc định 2048); form 03 "Spatial pruning", "QuadTree leaf cells", "Engine". Các ô này cũng chỉnh được ở Bộ điều khiển của Studio.
4. Chạy. Theo dõi ở panel Job.
5. Nếu 01 thoát mã **2**: một số input bị từ chối, manifest vẫn được ghi với các slide hợp lệ, nhưng job dừng sau 01. Muốn chạy tiếp với các slide hợp lệ: **bỏ chọn 01**, giữ 02 → 03 → 04 rồi chạy lại.
6. Kết quả: `data/manifests/slides.csv`, `data/masks/`, `data/patches/`, `data/manifests/patches.csv`, `data/manifests/patches_by_slide/`, `data/features/`. Xem slide trong Studio (mục 8.1).

### 7.5 Chạy một phần cohort

Thêm slide vào hàng đợi rồi chạy với 01 được bật (mục 6.10). Ở tab Cohort cũng có nút **Chạy 01→02→03** cho các dòng đang chọn.

### 7.6 Chuyển `.btf` sang `.tif` pyramid (00b) để chạy luồng WSI

00b copy nguyên pixel level 0 (không mất dữ liệu) và thêm các tầng thu nhỏ, để OpenSlide đọc được như một WSI. 00b từ chối ảnh IF/OME nhiều kênh.

1. Runs → **Bỏ chọn** → bấm **00b**.
2. Form 00b:
   - **Thư mục đầu ra** (`--output-dir`): ví dụ `data/raw/slides`. Không được trùng thư mục chứa file nguồn.
   - Mở **Tham số nâng cao** → ô **input** (`--input`): đường dẫn file `.btf` hoặc thư mục chứa `.btf`, mỗi dòng một mục.
   - Tuỳ chọn: `--compression`, `--tile`, `--workers`, `--dry-run` (chỉ in kế hoạch).
3. Chạy. Sau đó chạy luồng WSI (7.4).

Hai ô `--input` và `--output-dir` không được GUI kiểm tra trước. Để trống thì job thất bại ngay với exit code 2.

### 7.7 Mã hoá lại feature bằng VLM (04b)

Cần model VLM (mặc định CONCH) đã cài cùng checkpoint.

1. Tab **Features** → nút **04b · re-encode VLM**, hoặc chọn 04b ở Runs.
2. Form: **Thư mục features** (`.h5` nguồn, mặc định `data/features`), **Thư mục đầu ra** (`data/features_conch`), **Thư mục WSI nguồn** (`data/raw/slides`) hoặc **Thư mục patches** (dùng JPEG patch đã có thay cho WSI), **Encoder**, **Model / checkpoint**, Thiết bị, Batch size.
3. Patch từ 03b `--mode resize` (toạ độ synthetic) cần **Patch map** (`--patch-map`, CSV patch cha với cột `slide_id,patch_id,path,x,y`).
4. **Tạo lệnh** → kiểm tra → **Chạy job**.

### 7.8 Normal bank và chấm điểm (P26)

1. Tab **Features** → panel **P26 bank & kNN scoring**. Chỉnh nhanh **--bank-size**, **--topk**, **--profile**.
2. **Build bank**: form P26 với Thao tác = `build`.
   - **Features đầu vào** (`--features`): thư mục chứa `.h5`, ví dụ `data/features`.
   - **File đầu ra** (`--output`): đường dẫn bank trong thư mục dự án, **ngoài** thư mục feature, ví dụ `data/bank/normal`.
3. **Score**: form P26 với Thao tác = `score`.
   - **Normal bank** (`--bank`): bank vừa dựng, ví dụ `data/bank/normal`.
   - **Features đầu vào**: một file `.h5` của slide cần chấm.
   - **File đầu ra**: file `.npz` ngoài thư mục feature, ví dụ `data/scores/slide_A.npz`.
   - Profile phải là `exact`.
4. Xem kết quả: nhập đường dẫn `.npz` vào ô "score .npz do P26 ghi" → **Xem top-k**. Danh sách top-k hiện patch có điểm cao nhất. Nếu slide đang mở trong Studio khớp, bấm một dòng để nhảy tới patch và bật lớp phủ **Score**.

Điểm = 1 − trung bình cosine của top-k láng giềng trong bank, hiệu chỉnh ECDF khi có reference. GUI chỉ đọc file `.npz` đã ghi, không tính lại điểm.

### 7.9 Lưu bản sao features `.h5`

- Tab **Features** → **Đọc** thư mục feature → nút **⤓ .h5** ở từng dòng, hoặc **Tải tất cả .h5…**.
- Cũng có ở drawer của slide trong Cohort (**⤓ Features .h5**) và khi xem file `.h5` ở tab Artifacts (**⤓ Lưu bản sao .h5…**).
- Chọn **thư mục lưu** đã tồn tại, nằm **ngoài** `data/` của pipeline. GUI copy nguyên byte trong process riêng, giữ tên file, không ghi đè file đã có, có tiến độ và nút **Huỷ**.
- GUI tạm từ chối khi job 04/04b đang chạy, và cảnh báo nếu thư mục đích có vẻ được đồng bộ đám mây.

### 7.10 Chạy lại sau lỗi, tiếp tục sau khi dừng

- Bấm vào job lỗi → **Chạy lại từ bước chưa hoàn tất**, hoặc nút **Chạy lại job lỗi** ở thanh trên.
- Các stage tự bỏ qua output đã có (slide đã xong không làm lại), trừ khi bật **Ghi đè output đã có** (`--overwrite`).
- Đổi tham số thì nên chạy lại bằng job mới, không dùng "Chạy lại": "Chạy lại" dùng đúng lệnh cũ.

---

## 8. Các tab khác

### 8.1 Studio (01)

Xem một slide của luồng WSI cùng mask, lưới patch và từng patch. Cần đã chạy 02 (thumbnail, mask) và 03 (patch) cho slide đó.

- **Mở slide**: bấm thẻ slide ở cột trái.
- **Thanh trên**: tên slide (pseudonym), kích thước level-0, µm/px, định dạng, `fp` (generation fingerprint), nhãn `stale` khi mask đã được tạo lại sau lần chạy 03 (patch và feature cần chạy lại).
- **Khung ảnh lam**: thumbnail của 02, lớp phủ mask, viền mask, lưới và ô patch của 03. Cuộn để zoom, kéo để di chuyển, double-click hoặc `R` để vừa khung, nút `+` / `−` / `⤢`. Góc ảnh có badge `mask`, `ds` (hệ số thu nhỏ), `otsu` (ngưỡng thật của slide) và thước tỉ lệ.
- **Hàng số liệu**: số patch, ô bị loại, tissue fraction, ratio trung bình, số đếm pruning, shape H5 của 04.
- **Patch đang chọn**: bấm một ô patch trên lam để xem JPEG thật, toạ độ level-0 và provenance. Nút **Copy patch_id**, **Zoom tới patch**, **Tải JPEG**, **Xem .prov.json**.
- **Bộ điều khiển**:
  - *Hình học patch*: Kích thước patch (khoá 256, cố định trong 03), Ngưỡng tissue_ratio (khoá 0.25), Thu phóng khung nhìn.
  - *Mặt nạ mô (02)*: **thumb_max_size** (`--thumb-max-size` của 02). GaussianBlur, lệch ngưỡng Otsu, Morphology bị khoá vì là hằng số trong mã nguồn.
  - *Pruning & engine*: **QuadTree spatial pruning** (`--spatial-pruning` của 03), **leaf_cells** (`--quadtree-leaf-cells`), **Engine** (`--engine`).
  - *Hiển thị*: Lớp phủ **RGB / Mask / Ratio / Patch / Prune / Score**, công tắc **Lưới & guides**, **Nhãn patch_id**, **Viền mask**. Tách kênh Hematoxylin/Eosin, Prompt heatmap (07), JPEG quality bị khoá (chưa có trong mã nguồn hoặc là hằng số).
  - *Thế hệ & xuất*: generation_fp; nút tải **manifest.csv**, **mask.png**, **contact sheet**, **sidecar.json** (đã pseudonymize); **Đọc lại artifact từ đĩa**.
  - Các ô có cờ CLI ở đây chỉ đổi tham số cho **lần chạy tới**: đó cũng là giá trị trong form 02/03 ở Runs. Ảnh đang xem không đổi cho tới khi chạy lại stage.

### 8.2 Cohort (02)

Bảng slide của slide manifest.

- Ô đường dẫn manifest + **Tải manifest**. Khi mở GUI, `data/manifests/slides.csv` được tự tải nếu có.
- Nút **Tải slides.csv** (bản đã pseudonymize theo bộ lọc hiện tại), **+ Thêm slide** (mở popup nạp input).
- Thanh công cụ: ô tìm kiếm (phím `/`), lọc **trạng thái** (features / patches, chỉ có mask, stale, chưa chạy, thiếu nguồn), lọc **nguồn** (Có trên máy, Không tìm thấy, Không có cột path), lọc **định dạng**, **Lưu view** (lưu bộ lọc + sắp xếp hiện tại).
- Bảng: `slide_id`, `source`, `kind`, `level-0`, `µm/px`, `cohort`, `tissue`, `patches`, `status`. Bấm tiêu đề cột để sắp xếp; kéo-thả dòng ở cột đầu để đổi thứ tự hiển thị (chỉ trên giao diện, không sửa manifest); phân trang 25/50/100. GUI đọc tối đa 2.000 dòng đầu để hiển thị.
- Trạng thái được suy từ file thật: có `.h5` (features), có patch (patches), chỉ có mask, `stale` (mask đã được tạo lại sau lần chạy 03, cần chạy lại 03 → 04), thiếu nguồn (file WSI không còn).
- Chọn nhiều dòng (ô tick) → thanh hành động: **Đưa vào hàng đợi**, **Chạy 01→02→03**, **Tải CSV đã chọn**, **Bỏ chọn**. "Đổi cohort" và "Xoá" bị khoá (không có API sửa manifest).
- Bấm một dòng → **drawer**: thumbnail, nhận dạng nguồn đã che, lineage (mask, tissue, patches, generation_fp, features), cảnh báo hợp đồng. Nút **Mở trong Studio**, **Thêm/Bỏ khỏi hàng đợi**, **Chạy 01→02→03**, **⤓ Features .h5** (khi đã có H5).

### 8.3 Features (04)

- Nút **04 · trích feature** và **04b · re-encode VLM** mở form đầy đủ của stage đó (chạy riêng, có ô RAM/timeout, nút **Tạo lệnh**).
- Hàng chỉnh nhanh cho 04: **--backbone**, **--embedding-space**, **--batch-size**, **--num-workers**, **--device**, công tắc **fp16**. "normalize L2" bị khoá vì 04 tự quyết theo encoder. Ô **--patch-map (04b)**. Các ô này là cùng giá trị với form 04/04b ở Runs.
- **H5 theo slide**: nhập thư mục feature → **Đọc**. Mỗi dòng có: tên file, số patch × số chiều, **căn hàng OK / lệch hàng** (features/coords/patch_id cùng độ dài và thứ tự), dtype và chuẩn hoá, encoder, nút **⤓ .h5**. GUI chỉ đọc shape/dtype/metadata, không đọc dữ liệu feature. Nút **tải features.csv** (bảng tóm tắt đã pseudonymize), **Tải tất cả .h5…**.
- **P26 bank & kNN scoring**: mục 7.8.
- **Không gian embedding**: chưa khả dụng (chiếu 2D thuộc các stage 05–14 chưa có).

### 8.4 Cấu hình (05)

- Ô đường dẫn file YAML (mặc định `configs/default.yaml`) + **Mở**: hiện nội dung trong khung soạn.
- Sửa nội dung → nhập **Tên file đầu ra (configs/gui\*.yaml)** (mặc định `gui.yaml`) → **Kiểm tra & lưu**. GUI kiểm tra YAML bằng loader chuẩn rồi ghi an toàn. GUI chỉ lưu bản riêng `configs/gui*.yaml`, không ghi đè file cấu hình gốc.
- Danh sách "Stage nhận --config" (01, 04b, P26): điền file vừa lưu vào ô **File YAML cấu hình** (`--config`) của stage đó.

### 8.5 Artifacts (06)

- Nhập thư mục → **Đọc thư mục**. Ô số trang (mỗi trang tối đa 100 mục), **↑ thư mục cha**. Không quét đệ quy.
- Bấm thư mục để vào; bấm file để xem trước có giới hạn: CSV (vài dòng đầu, định danh đã pseudonymize), JSON, ảnh, HDF5 (chỉ tên dataset, shape, dtype, chunks; có **⤓ Lưu bản sao .h5…**). File WSI không được xem như ảnh thường.

---

## 9. Thư mục dữ liệu

| Đường dẫn | Nội dung | Tạo bởi |
|---|---|---|
| `data/raw/slides/<tên>/` | WSI đã nạp | 00c, hoặc bạn tự đặt |
| `data/raw/prepped_patches_small/<tên>/` | Patch nhỏ đã nạp | 00c |
| `data/raw/prepped_patches_large/<tên>/` | Ảnh lớn đã nạp | 00c |
| `data/raw/.import_staging/` | Vùng tạm khi copy (tự dọn) | 00c |
| `data/manifests/slides.csv` | Slide manifest | 01 |
| `data/masks/<slide>.png`, `<slide>_thumb.png`, `<slide>_mask_meta.json` | Mask, thumbnail, sidecar của mask | 02 |
| `data/patches/<slide>/` | JPEG patch và sidecar thế hệ | 03, 03b |
| `data/manifests/patches.csv` | Patch manifest | 03, 03b |
| `data/manifests/patches_by_slide/<slide>.csv` | Manifest riêng từng slide | 03 |
| `data/manifests/patches_ingest_statuses.csv` | Trạng thái từng nguồn của 03b | 03b |
| `data/features/<slide>.h5` | Feature | 04 |
| `data/features_conch/<slide>.h5` | Feature VLM | 04b |
| `data/reports/import_inputs/` | Nhật ký nạp (chỉ alias) | 00c |
| `data/reports/btf2tif/` | Nhật ký chuyển `.btf` | 00b |
| `data/gui/jobs/` | Lịch sử job của GUI | GUI |
| `data/gui/handoff/`, `data/gui/intake/`, `data/gui/webview/` | File tạm của hộp thoại, kết quả quét input, hồ sơ cửa sổ desktop | GUI |
| `configs/gui*.yaml` | Cấu hình lưu từ tab Cấu hình | GUI |

Các file `.lock`, `.feature-progress-*`, `.manifest_index` cạnh output là dấu vết để chạy tiếp sau khi dừng. Không xoá chúng khi job đang chạy.

---

## 10. Xử lý sự cố

| Thông báo / hiện tượng | Nguyên nhân | Cách xử lý |
|---|---|---|
| `Cần thư mục patch đầu vào cho 03b (Đường dẫn dùng chung).` | Ô "Thư mục patch đầu vào (03b)" đang trống | Điền thư mục gốc chứa mỗi slide một thư mục con (mục 6.3). |
| `the following arguments are required: --mode` | Chưa chọn "Chế độ ingest" của 03b | Mở form 03b (bấm tiêu đề khối 03b trong Tuỳ chọn CLI), chọn `--mode`: `grid` cho ảnh lớn, `resize` cho patch nhỏ. |
| `the following arguments are required: …` (P26, C++) | Thiếu ô bắt buộc (`*`) của stage đó | Điền các ô có dấu `*` trong form. |
| `Chọn một luồng: 03 (WSI) hoặc 03b (patch có sẵn), không cả hai.` | Chọn cả 03 và 03b | Bỏ một trong hai. |
| `Hàng đợi slide cần stage 01 (--source)…` | Có hàng đợi nhưng không bật 01 | Bật 01, hoặc bỏ hàng đợi. |
| `auto/mixed require --small-policy and --mixed-dims-policy` | 03b `--mode auto`/`mixed` thiếu chính sách | Chọn "small policy" và "mixed dims policy" trong Tham số nâng cao của 03b, hoặc dùng `grid`/`resize`. |
| Job 00b hoặc 00c thất bại ngay, exit code 2 | Để trống `--input`/`--output-dir` (00b) hoặc `--source` (00c) | Điền các ô đó (00b: ô "input" nằm trong Tham số nâng cao). Nạp input nên dùng popup Nạp input. |
| 01 lỗi "Manifest exists; explicit overwrite required" | `slides.csv` đã có | Bật "Ghi đè output đã có" của 01. |
| 01 exit code 2, job dừng sau 01 | Một số input bị từ chối; manifest vẫn ghi slide hợp lệ | Bỏ chọn 01, chạy tiếp 02 → 03 → 04 (mục 7.4). |
| 01 không thấy slide nào | Slide nằm trong thư mục con | Bật "Duyệt thư mục con" (`--recursive`) của 01. |
| Luồng WSI dừng ở 02 với ảnh TIFF/BTF lớn một tầng | Ảnh không có pyramid | Chạy ảnh đó bằng 03b `--mode grid` (route Patch lớn), hoặc chuyển bằng 00b trước (mục 7.6). |
| 03b không tạo patch cho ảnh IF/OME nhiều kênh (`rejected:ome_multichannel`) | Chính sách kênh mặc định `reject` | Bình thường với ảnh không phải H&E. Chỉ đổi "Chính sách kênh" nếu bạn chủ động chọn ảnh giả màu. |
| 03b `--mode grid` không ra patch nào từ ảnh nhỏ / `--mode resize` chỉ ra một patch mỗi ảnh lớn | Chọn sai chế độ | Ảnh lớn → `grid`; patch nhỏ → `resize`. |
| Job RSS_BUDGET hoặc TIMEOUT | Vượt giới hạn điều phối | Tăng "RAM tối đa" / "Timeout mỗi lệnh" (mục 6.5), hoặc giảm Batch size / Workers của 04. |
| Job BLOCKED, GUI ngừng nhận job | Chưa xác nhận được cây process đã dừng | Tắt và mở lại GUI. |
| `Port 8501 is already in use` | GUI cũ còn chạy | Tắt GUI cũ (⏻ hoặc Ctrl+C), hoặc mở bằng `--port` khác. |
| Console: "Hàng đợi job data/gui/jobs đang thuộc một GUI khác" | Một GUI khác đang giữ hàng đợi job | Đóng GUI kia rồi mở lại GUI này. Muốn chạy song song thì đặt `PATCHLAB_JOB_STORAGE` cho GUI thứ hai. |
| "Thao tác không được hỗ trợ" hoặc thông báo cần khởi động lại | Code trên đĩa mới hơn GUI đang chạy | Tắt và mở lại GUI. |
| Cửa sổ desktop không mở | Thiếu pywebview hoặc WebView2 | Mở bằng `--browser`, hoặc cài `requirements-gui.txt` / WebView2. |
| Đường dẫn đã gõ biến mất | Tải lại trang hoặc mở lại GUI (chủ ý, vì lý do riêng tư) | Gõ lại. Lựa chọn dạng danh sách/số/công tắc vẫn được giữ. |
| Không lưu được bản sao `.h5` | Job 04/04b đang chạy, hoặc thư mục đích nằm trong `data/` | Chờ job xong; chọn thư mục ngoài `data/`. |
| Bấm chọn file không thấy hộp thoại (chế độ trình duyệt) | Hộp thoại nằm sau cửa sổ trình duyệt | Tìm trên thanh tác vụ, hoặc dán đường dẫn. |

Exit code chung: `0` = sạch; `1` = lỗi (00: thiếu gói bắt buộc); `2` = 01 có input bị từ chối, hoặc tham số dòng lệnh không hợp lệ.

---

## 11. Chạy bằng dòng lệnh (không dùng GUI)

`python` dưới đây là Python của môi trường đã cài (ví dụ `.venv\Scripts\python.exe`). Chạy tại thư mục gói.
Mỗi script có `--help` liệt kê đủ tham số.

```powershell
# Kiểm tra môi trường
python scripts\00_check_env.py --route all

# Nạp input (--dry-run: chỉ đọc header và in kế hoạch, không copy)
python scripts\00c_import_inputs.py --source ... --route wsi
python scripts\00c_import_inputs.py --source ... --route auto --dry-run

# Luồng WSI
python scripts\01_build_manifest.py --raw-dir data/raw/slides --recursive
python scripts\02_tissue_mask.py
python scripts\03_extract_patches.py
python scripts\04_extract_features.py

# Luồng ảnh/patch có sẵn
python scripts\03b_ingest_prepped_patches.py --input-dir data/raw/prepped_patches_large --mode grid
python scripts\04_extract_features.py

# Chuyển .btf sang .tif pyramid
python scripts\00b_convert_btf_to_tif.py --input ...\slide.btf --output-dir data/raw/slides

# 04b (mặc định CONCH)
python scripts\04b_extract_vlm_from_coords.py --feature-dir data/features --output-dir data/features_conch --wsi-dir data/raw/slides

# P26
python scripts\p26_bank.py build --features data/features --output data/bank/normal
python scripts\p26_bank.py score --bank data/bank/normal --features data/features/slide_A.h5 --output data/scores/slide_A.npz
```

Đường dẫn `…\`, `slide_A` chỉ là ví dụ. Không chạy cùng một stage bằng dòng lệnh trong khi GUI đang chạy stage đó trên cùng thư mục output.

---

## 12. Phụ lục A: từng ô trong form của mỗi stage

Bảng được trích tự động từ catalog mà GUI dựng từ chính parser của từng script (cùng nguồn với form trong GUI). Cột "Mô tả" giữ nguyên văn phần help (tiếng Anh) của CLI.

- **chính**: ô hiện ngay trong form; **nâng cao**: nằm trong "Tham số nâng cao (N)".
- **liên kết ← …**: khi chạy từ Runs, ô này lấy giá trị từ ô cùng tên trong "Đường dẫn dùng chung" và hiện dạng "↳ …". Khi mở form riêng của stage (nút ở tab Features), ô này nhập trực tiếp.
- **bắt buộc**: phải điền mới tạo được lệnh.
- Mặc định "—": không truyền cờ, script tự quyết.

### 00 · Kiểm tra môi trường

Script `scripts/00_check_env.py`. Environment readiness check per pipeline route (exit 0 = ready, 1 = not ready).

| Ô trong form | Cờ CLI | Mặc định | Nhóm | Mô tả (help của CLI) |
|---|---|---|---|---|
| Route đích | `--route` | — · chọn: `all`, `core`, `wsi`, `prepped`, `features` | nâng cao | Route that must be ready; repeatable. all (default) = core + wsi + prepped + features. core: numpy, Pillow. wsi (01->02->03): + PyYAML, psutil, tifffile, OpenSlide with its native library, TIFF codecs LZW/JPEG. prepped (03b): + tifffile, TIFF codecs LZW/JPEG. features (04, 04b): + h5py, psutil, torch, torchvision, PyYAML. Optional packages never change the exit code. |

### 00b · Chuyển .btf thành .tif pyramid

Script `scripts/00b_convert_btf_to_tif.py`. Convert .btf (BigTIFF) slides into pyramidal tiled .tif files for the WSI flow (01 -> 02 -> 03); level-0 pixels are copied losslessly, one OS process per file.

| Ô trong form | Cờ CLI | Mặc định | Nhóm | Mô tả (help của CLI) |
|---|---|---|---|---|
| input | `--input` | — | nâng cao | A .btf file (or .tif/.tiff file) or a folder scanned for .btf files; repeatable |
| Thư mục đầu ra | `--output-dir` | — | chính | Destination root; folder inputs keep their relative layout. Must not be the folder of any source. |
| Duyệt thư mục con | `--recursive` | tắt | nâng cao | Scan input folders recursively (links and reparse points are skipped) |
| tile | `--tile` | `512` | nâng cao | Output tile edge in pixels, multiple of 16 (default: 512) |
| compression | `--compression` | `none` · chọn: `none`, `deflate`, `lzw`, `zstd` | nâng cao | Lossless output compression (default: none); zstd needs a zstd-enabled reader |
| bigtiff | `--bigtiff` | `auto` · chọn: `auto`, `always`, `never` | nâng cao | BigTIFF container: auto = only when the output can exceed 4 GB (default: auto) |
| Ghi đè output đã có | `--overwrite` | tắt | nâng cao | Replace an existing .tif whose sidecar does not match (SHA-256 compare-and-swap) |
| skip verify | `--skip-verify` | tắt | nâng cao | Do not re-read the published file (pixel digests, OpenSlide levels, stage-02 thumbnail) |
| Chỉ lập kế hoạch | `--dry-run` | tắt | nâng cao | Print the plan (levels, sizes, free space) without converting |
| workers | `--workers` | `1` | nâng cao | Files converted at the same time, one OS process each (default: 1) |
| window budget mb | `--window-budget-mb` | `128` | nâng cao | Pixel window size per read in MiB (default: 128) |
| RAM của stage (GB) | `--ram-budget-gb` | `2.0` | nâng cao | RSS limit of each file's process tree; the tree is killed above it (default: 2.0) |
| Timeout của từng slide/job (giây) | `--job-timeout-seconds` | `14400.0` | nâng cao | Wall-time limit per file (default: 14400.0) |
| Thư mục ledger | `--run-dir` | `data/reports/btf2tif` | nâng cao | Run ledger, summary and child reports (default: data/reports/btf2tif) |

### 00c · Nạp input từ ngoài

Script `scripts/00c_import_inputs.py`. Import external input files into data/raw: one folder per input, named after the input (byte-identical copy; sources are never modified).

| Ô trong form | Cờ CLI | Mặc định | Nhóm | Mô tả (help của CLI) |
|---|---|---|---|---|
| Nguồn đầu vào (mỗi dòng một nguồn) | `--source` | — | chính | Input file or folder; repeatable. A folder is one patch set (images directly inside) or one DICOM series |
| File danh sách nguồn | `--sources-from` | — | nâng cao | UTF-8 text file with one input path per line, added to --source |
| Route đích | `--route` | `auto` · chọn: `auto`, `wsi`, `patch_small`, `patch_large` | nâng cao | wsi = slides root (01 -> 04); patch_small = patches whose sides are <= --small-max-px (03b resize -> 04); patch_large = larger images (03b grid -> 04); auto = suggestion from header metadata (default: auto) |
| Root WSI đích | `--slides-root` | `data/raw/slides` | liên kết ← Thư mục WSI (--raw-dir); chính | WSI destination root; keep it equal to the --raw-dir of 01 (default: data/raw/slides) |
| Root patch nhỏ | `--small-root` | `data/raw/prepped_patches_small` | liên kết ← Root patch nhỏ; chính | Destination root of small pre-cut patches, used as the --input-dir of 03b (default: data/raw/prepped_patches_small) |
| Root patch lớn | `--large-root` | `data/raw/prepped_patches_large` | liên kết ← Root patch lớn; chính | Destination root of images larger than --small-max-px, used as the --input-dir of 03b (default: data/raw/prepped_patches_large) |
| Ngưỡng patch nhỏ (px) | `--small-max-px` | `224` | nâng cao | --route auto: largest width and height of a small patch (default: 224) |
| Copy cả định dạng chưa có stage đọc | `--allow-unsupported` | tắt | nâng cao | Also copy WSI formats that no stage reads yet (.isyntax, .czi, .dcm, .scn, .svslide) |
| Kiểm tra SHA-256 sau khi copy | `--verify` | tắt | nâng cao | Re-read every copied file and compare its SHA-256 with the source (slower) |
| Dung lượng trống tối thiểu (GB) | `--min-free-gb` | `2.0` | nâng cao | Free space that must remain on the destination volume after each input (default: 2.0) |
| Chỉ lập kế hoạch | `--dry-run` | tắt | nâng cao | Probe headers and print the plan; nothing is copied |
| File kế hoạch JSON | `--plan-out` | — | nâng cao | With --dry-run: also write the plan as JSON (contains raw paths; keep it local) |
| Thư mục ledger | `--run-dir` | `data/reports/import_inputs` | nâng cao | Task ledger and import records, aliases only (default: data/reports/import_inputs) |

### 01 · Lập manifest

Script `scripts/01_build_manifest.py`. Build a slide manifest from raw WSI files

| Ô trong form | Cờ CLI | Mặc định | Nhóm | Mô tả (help của CLI) |
|---|---|---|---|---|
| Thư mục WSI | `--raw-dir` | `data/raw/slides` | liên kết ← Thư mục WSI (--raw-dir); chính | Directory containing raw slides |
| File đầu ra | `--output` | `data/manifests/slides.csv` | liên kết ← Slide manifest; chính | Path to output manifest CSV |
| Metadata lâm sàng (CSV) | `--clinical` | `data/clinical.csv` | nâng cao | Optional clinical metadata CSV |
| Cohort | `--cohort` | `dummy` | nâng cao | Cohort label to assign |
| Ghi đè output đã có | `--overwrite` | tắt | nâng cao | Overwrite existing manifest if present |
| Nguồn đầu vào (mỗi dòng một nguồn) | `--source` | — | chính | Input file, folder, or CSV manifest; repeatable |
| Registry SQLite | `--registry` | — | chính | Persistent SQLite index path |
| Duyệt thư mục con | `--recursive` | theo CLI/YAML | nâng cao | Recurse folders, denying all links/reparse points |
| File YAML cấu hình | `--config` | — | chính | YAML config; optional registry policy mapping |

### 02 · Tạo tissue mask

Script `scripts/02_tissue_mask.py`. Create tissue masks for slides

| Ô trong form | Cờ CLI | Mặc định | Nhóm | Mô tả (help của CLI) |
|---|---|---|---|---|
| Manifest đầu vào | `--manifest` | `data/manifests/slides.csv` | liên kết ← Slide manifest; chính | Path to slide manifest |
| Thư mục tissue masks | `--mask-dir` | `data/masks` | liên kết ← Thư mục mask; chính | Directory to save generated masks |
| Ghi đè output đã có | `--overwrite` | tắt | nâng cao | Overwrite existing masks if present |
| Cạnh dài thumbnail (px) | `--thumb-max-size` | `2048` | nâng cao | Longest-side cap (px) for the thumbnail used to compute the Otsu threshold and mask (default: 2048). Larger values give a finer mask at the cost of more RAM/CPU. |
| RAM của stage (GB) | `--ram-budget-gb` | `8.0` | nâng cao | Per-slide process-tree RSS/commit budget in GB (default: 8.0) |
| Timeout của từng slide/job (giây) | `--job-timeout-seconds` | `3600.0` | nâng cao | Per-slide wall-clock limit in seconds (default: 3600.0) |

### 03 · Trích xuất patches từ WSI

Script `scripts/03_extract_patches.py`. Extract tissue patches from slides

| Ô trong form | Cờ CLI | Mặc định | Nhóm | Mô tả (help của CLI) |
|---|---|---|---|---|
| Manifest đầu vào | `--manifest` | `data/manifests/slides.csv` | liên kết ← Slide manifest; chính | Path to slide manifest |
| Thư mục patches | `--patch-dir` | `data/patches` | liên kết ← Thư mục patch; chính | Directory to save patch images |
| File đầu ra | `--output` | `data/manifests/patches.csv` | liên kết ← Patch manifest; chính | Path to output patch manifest |
| Thư mục tissue masks | `--mask-dir` | `data/masks` | liên kết ← Thư mục mask; chính | Directory containing masks |
| Giới hạn số slide | `--limit` | — | nâng cao | Only process the first N slides |
| Ghi đè output đã có | `--overwrite` | tắt | nâng cao | Overwrite existing patches if present |
| Partial manifests theo slide | `--partial-manifest-dir` | `data/manifests/patches_by_slide` | liên kết ← Partial manifests theo slide; chính | Per-slide manifest CSVs, written as each slide finishes so a mid-run crash cannot lose already-completed slides (default: data/manifests/patches_by_slide) |
| Kiểu patch_id | `--patch-id-mode` | `counter` · chọn: `counter`, `coords` | nâng cao | 'counter' (default): {slide_id}_{NNNN}, identical to prior versions. 'coords': {slide_id}_x{X:09d}_y{Y:09d}, deterministic and collision-free across reruns. |
| Spatial pruning | `--spatial-pruning` | tắt | nâng cao | Opt-in (default off, identical output to prior versions when unset): use a QuadTree over the tissue mask to skip whole blocks of grid cells with zero tissue before checking each cell individually. No-op when the slide's tissue_ratio_threshold is <= 0. |
| QuadTree leaf cells | `--quadtree-leaf-cells` | `16` | nâng cao | --spatial-pruning only: stop subdividing a non-empty QuadTree block once it has this many grid cells or fewer (default: 16). |
| Chính sách mask cũ | `--legacy-mask-policy` | `error` · chọn: `error`, `convert`, `regenerate` | nâng cao | What to do when a mask PNG is full-resolution while its sidecar claims a thumbnail mask_shape (known-bad pre-fix 02 output). 'error' (default): fail clearly -- no silent wrong mapping. 'convert': bounded, provable block-ANY conversion (exact integer downsample only). 'regenerate': re-run 02_tissue_mask.py (mask_space v2) for that slide. |
| Kiểm tra JPEG cache | `--validate-cache` | tắt | nâng cao | Full-decode every cached JPEG before trusting it (expensive). By default only a lightweight header check is performed; this flag adds Image.open().load() to catch bitstream corruption. |
| Engine | `--engine` | `auto` · chọn: `auto`, `python`, `cpp` | chính | — |
| spatial config | `--spatial-config` | — | nâng cao | YAML with reviewed spatial_pruning.native capability |
| spatial page cells | `--spatial-page-cells` | `4096` | nâng cao | — |
| mask budget bytes | `--mask-budget-bytes` | — | nâng cao | Mask decode budget in bytes (default 512 MiB); applies to the thumbnail, convert and no-sidecar legacy paths. |
| RAM của stage (GB) | `--ram-budget-gb` | `8.0` | nâng cao | Per-slide (and cohort-merge) process-tree RSS/commit budget in GB (default: 8.0) |
| Timeout của từng slide/job (giây) | `--job-timeout-seconds` | `3600.0` | nâng cao | Per-slide (and cohort-merge) wall-clock limit in seconds (default: 3600.0) |

### 03b · Nhập patches có sẵn

Script `scripts/03b_ingest_prepped_patches.py`. Ingest pre-cut patches (not a WSI) into the pipeline

| Ô trong form | Cờ CLI | Mặc định | Nhóm | Mô tả (help của CLI) |
|---|---|---|---|---|
| Thư mục patches đầu vào | `--input-dir` | — | **bắt buộc**; liên kết ← Thư mục patch đầu vào (03b); chính | Directory with one subfolder per slide (each holding patch images) |
| Thư mục patches | `--patch-dir` | `data/patches` | liên kết ← Thư mục patch; chính | Directory to save patch images (same layout as 03_extract_patches.py) |
| File đầu ra | `--output` | `data/manifests/patches.csv` | liên kết ← Patch manifest; chính | Path to the patch manifest CSV |
| Chế độ ingest | `--mode` | — · chọn: `resize`, `grid`, `auto`, `mixed` | **bắt buộc**; chính | resize = every input image is one patch, upsized to --size. grid = every input image is diced into a --size grid with tissue filtering. auto\|mixed = per-file policy routing (policy matrix SMALL/EXACT/LARGE/MIXED_DIMS + WSI skip); requires --small-policy and --mixed-dims-policy. |
| Kích thước patch | `--size` | `256` | nâng cao | Target patch size in pixels |
| Ngưỡng tissue_ratio | `--tissue-ratio-threshold` | `0.25` | nâng cao | --mode grid only: minimum tissue coverage to keep a patch (matches 03_extract_patches.py's default) |
| append | `--append` | tắt | nâng cao | Append to an existing patches.csv instead of overwriting it |
| Ghi đè output đã có | `--overwrite` | tắt | nâng cao | Overwrite existing patch image files if present |
| small policy | `--small-policy` | — · chọn: `resize`, `pad`, `native`, `reject` | nâng cao | --mode auto\|mixed only: policy for SMALL sources (both dims <= size) |
| mixed dims policy | `--mixed-dims-policy` | — · chọn: `reject`, `resize`, `pad` | nâng cao | --mode auto\|mixed only: policy for MIXED_DIMS sources (one dim < size, one > size) |
| resize kernel | `--resize-kernel` | `bilinear` · chọn: `nearest`, `bilinear`, `bicubic`, `lanczos` | nâng cao | --mode auto\|mixed only: kernel for policy resize (default bilinear, legacy) |
| resize aspect | `--resize-aspect` | `distort` · chọn: `distort`, `preserve` | nâng cao | --mode auto\|mixed only: distort = stretch; preserve = fit + pad |
| pad color | `--pad-color` | `white` | nâng cao | --mode auto\|mixed only: pad color white\|black\|R,G,B (default white) |
| Chính sách page TIFF | `--tiff-page-policy` | `first` · chọn: `first`, `reject` | nâng cao | plain multi-page TIFF (several full-resolution pages, no declared channel/Z/T axes): first (default) = read page 0 on every route; reject = refuse the source as rejected:multi_page. Applies to --mode grid\|resize\|auto\|mixed; recorded in the generation fingerprint when not the default |
| Chính sách kênh | `--channel-policy` | `reject` · chọn: `reject`, `ome_pseudocolor_subtractive` | nâng cao | --mode grid only: OME channel stacks (one plane per channel) -- reject (default) or ome_pseudocolor_subtractive (P05 policy v1, approved; recorded in the sidecar) |
| Engine | `--engine` | `auto` · chọn: `auto`, `python`, `cpp` | chính | tissue-mask pass engine: auto (default) = the native mask_resample module when --mask-native-config approves it, else the numpy block engine; python = numpy only; cpp = native only (fails before any output when not approved/loadable) |
| mask native config | `--mask-native-config` | — | nâng cao | YAML with a reviewed mask_resample.native capability (lib_dir, sha256, evidence); absent = closed native gate |
| Source QC | `--source-qc` | `warn` · chọn: `warn`, `reject`, `off` | nâng cao | --mode grid only: warn (default) = record qc_warning:* statuses for low-resolution or uncalibrated 10x CytAssist-format slide-overview sources and for tissue masks that keep no cell or mostly the image border; rows, JPEGs and fingerprints are unchanged. reject = also refuse low-resolution / CytAssist-format sources as rejected:qc_* before any decode (recorded in the generation fingerprint). off = no check (legacy). Every --mode (warn\|reject): one advisory status per slide folder that holds no supported image, or image-like files that are not ingested (e.g. .svs, .bmp) |
| qc max um per px | `--qc-max-um-per-px` | `1.0` | nâng cao | --mode grid only: coarsest calibrated pixel size (um/px) that --source-qc still accepts as a microscope image (default 1.0) |
| RAM của stage (GB) | `--ram-budget-gb` | `8.0` | nâng cao | Per-slide process-tree RSS/commit budget in GB (default: 8.0) |
| Timeout của từng slide/job (giây) | `--job-timeout-seconds` | `3600.0` | nâng cao | Per-slide wall-clock limit in seconds (default: 3600.0) |

### 04 · Trích xuất features

Script `scripts/04_extract_features.py`. Extract ResNet50 features for patches on the GPU

| Ô trong form | Cờ CLI | Mặc định | Nhóm | Mô tả (help của CLI) |
|---|---|---|---|---|
| Manifest đầu vào | `--manifest` | `data/manifests/patches.csv` | liên kết ← Patch manifest; chính | Path to patch manifest |
| Thư mục features | `--feature-dir` | `data/features` | liên kết ← Thư mục feature; chính | Directory to save feature files |
| Encoder | `--backbone` | `resnet50` · chọn: `resnet50`, `auto`, `conch`, `plip`, `biomedclip` | chính | auto = CONCH, else PLIP, else BiomedCLIP; conch/plip/biomedclip give 512-d features in the same space as that model's text tower (-> 07c zero-shot) |
| Model / checkpoint | `--model-id` | — | chính | Checkpoint override: hf_hub:MahmoodLab/conch, a local checkpoints/conch/pytorch_model.bin, or vinid/plip |
| Không gian embedding | `--embedding-space` | `contrastive` · chọn: `contrastive`, `mil` | nâng cao | CONCH only: contrastive = comparable with text prompts; mil = pre-projection features |
| Thiết bị tính toán | `--device` | `auto` · chọn: `auto`, `cuda`, `cpu` | chính | Compute device |
| Batch size | `--batch-size` | `128` | chính | Batch size (halved automatically on CUDA OOM) |
| Workers | `--num-workers` | `6` | chính | DataLoader workers for JPEG decode |
| prefetch factor | `--prefetch-factor` | `4` | nâng cao | DataLoader prefetch_factor per worker, only applied when --num-workers > 0 (reduces GPU starvation when CPU JPEG decode is the bottleneck; default: 4) |
| FP16 | `--no-fp16` | bật | nâng cao | Disable fp16 autocast on CUDA |
| Giới hạn số slide | `--slide-limit` | — | nâng cao | Process only the first N slides (default: all) |
| Ghi đè output đã có | `--overwrite` | tắt | nâng cao | Overwrite existing feature files if present |
| manifest index dir | `--manifest-index-dir` | — | nâng cao | Directory for the disk-backed manifest index (default: <feature-dir>/.manifest_index) |
| Pin memory | `--pin-memory` / `--no-pin-memory` | theo CLI/YAML | nâng cao | — |
| Giữ DataLoader workers | `--persistent-workers` / `--no-persistent-workers` | bật | nâng cao | — |
| RAM của stage (GB) | `--ram-budget-gb` | `8.0` | nâng cao | — |
| job commit gb | `--job-commit-gb` | — | nâng cao | Windows job commit cap per slide job (default: --ram-budget-gb + (1 + --num-workers) x 2 GB measured allowance per torch process) |
| VRAM của stage (GB) | `--vram-budget-gb` | — | nâng cao | — |
| Timeout của từng slide/job (giây) | `--job-timeout-seconds` | `3600.0` | nâng cao | — |

### 04b · Mã hóa lại features bằng VLM

Script `scripts/04b_extract_vlm_from_coords.py`. Re-encode existing feature .h5 files with a VLM image tower, reusing their coords

| Ô trong form | Cờ CLI | Mặc định | Nhóm | Mô tả (help của CLI) |
|---|---|---|---|---|
| Thư mục features | `--feature-dir` | `data/features` | chính | Folder of source .h5 files (any encoder/dim) |
| Thư mục đầu ra | `--output-dir` | `data/features_conch` | chính | Where to write the re-encoded .h5 files |
| Thư mục WSI nguồn | `--wsi-dir` | `data/raw/slides` | chính | Slide images to crop from |
| Thư mục patches | `--patch-dir` | — | chính | Use existing patch images (matched by patch_id) instead of a WSI |
| Encoder | `--backbone` | `conch` · chọn: `conch`, `plip`, `biomedclip`, `auto` | chính | VLM image tower (default conch, since its text tower does the prompt scoring) |
| Model / checkpoint | `--model-id` | — | chính | Checkpoint override (hf_hub:MahmoodLab/conch or a local pytorch_model.bin) |
| patch size | `--patch-size` | — | nâng cao | Crop size, with explicit/source units |
| level | `--level` | — | nâng cao | Pyramid level (must agree with source geometry) |
| page | `--page` | — | nâng cao | Source page (reader currently supports page 0) |
| Không gian toạ độ | `--coordinate-space` | — · chọn: `level0`, `synthetic` | nâng cao | — |
| patch size units | `--patch-size-units` | — · chọn: `level_pixels`, `level0_pixels` | nâng cao | — |
| Registry SQLite | `--registry` | — | chính | Read-only P04 registry SQLite |
| source map | `--source-map` | — | nâng cao | P04 aliases/manifest CSV |
| Patch map (CSV patch cha) | `--patch-map` | — | nâng cao | Parent patch CSV: slide_id,patch_id,path,x,y |
| legacy infer patch size | `--legacy-infer-patch-size` | tắt | nâng cao | Explicit legacy stride-as-size policy; recorded in output |
| Thiết bị tính toán | `--device` | `auto` · chọn: `auto`, `cuda`, `cpu` | chính | Compute device |
| Batch size | `--batch-size` | `64` | chính | Patches per forward pass (halved on CUDA OOM) |
| Workers | `--num-workers` | `0` | chính | Bounded DataLoader workers for cropping/decoding |
| chunk rows | `--chunk-rows` | `65536` | nâng cao | Row-chunk size for streaming source read + streaming .h5 write (bounds RAM regardless of slide size; default: 65536) |
| FP16 | `--no-fp16` | bật | nâng cao | Disable fp16 inference on CUDA |
| Giới hạn số slide | `--slide-limit` | — | nâng cao | Process at most this many slides |
| Ghi đè output đã có | `--overwrite` | tắt | nâng cao | Overwrite existing outputs |
| File YAML cấu hình | `--config` | — | chính | Optional project YAML, reencode section |
| RAM của stage (GB) | `--ram-budget-gb` | `8` | nâng cao | — |
| VRAM của stage (GB) | `--vram-budget-gb` | — | nâng cao | — |
| decode budget mb | `--decode-budget-mb` | `256` | nâng cao | — |
| Timeout của từng slide/job (giây) | `--job-timeout-seconds` | `3600` | nâng cao | — |

### P26 · Normal bank và anomaly scoring

Script `scripts/p26_bank.py`. P26 frontend bank/score adapter (CPU float32)

| Ô trong form | Cờ CLI | Mặc định | Nhóm | Mô tả (help của CLI) |
|---|---|---|---|---|
| Thao tác bank | `operation` (vị trí) | — · chọn: `build`, `score` | **bắt buộc**; chính | — |
| Features đầu vào | `--features` | — | **bắt buộc**; chính | — |
| File đầu ra | `--output` | — | **bắt buộc**; chính | — |
| Normal bank | `--bank` | — | chính | — |
| Caller | `--caller` | `06` · chọn: `06`, `07c` | nâng cao | — |
| Kích thước bank | `--bank-size` | `50000` | nâng cao | — |
| Seed | `--seed` | `42` | nâng cao | — |
| Top-k | `--topk` | `10` | nâng cao | — |
| Reference size | `--reference-size` | `10000` | nâng cao | — |
| Engine | `--engine` | `auto` · chọn: `auto`, `python`, `cpp` | chính | — |
| Profile tìm kiếm | `--profile` | `exact` · chọn: `exact`, `ann_hnsw` | nâng cao | — |
| File YAML cấu hình | `--config` | — | chính | — |
| artifact root | `--artifact-root` | — | nâng cao | — |
| rss mb | `--rss-mb` | `2048` | nâng cao | — |
| timeout | `--timeout` | `300` | nâng cao | — |
| retries | `--retries` | `0` · chọn: `0`, `1` | nâng cao | — |

### C++ · Biên dịch các module native

Script `scripts/build_cpp.py`. MỚI: Opt-in native builds with separate configure/build/import receipts. A fresh output generation prevents a stale binary from being called a success. Building a module never enables its runtime parity gate.

| Ô trong form | Cờ CLI | Mặc định | Nhóm | Mô tả (help của CLI) |
|---|---|---|---|---|
| C++ target | `--target` | — · chọn: `hdf5_stream`, `wsi_tile`, `knn`, `heatmap`, `spatial_index`, `memguard`, `mask_resample` | **bắt buộc**; chính | — |
| Thư mục build | `--build-dir` | — | **bắt buộc**; chính | — |
| cmake | `--cmake` | `cmake` | nâng cao | — |
| compiler | `--compiler` | — | nâng cao | — |
| compiler arg1 | `--compiler-arg1` | — | nâng cao | — |
| ninja | `--ninja` | — | nâng cao | — |
| define | `--define` | `[]` | nâng cao | — |
| timeout | `--timeout` | `180` | nâng cao | — |

---

## 13. Phụ lục B: trạng thái của 03b

03b ghi trạng thái của từng nguồn vào `data/manifests/patches_ingest_statuses.csv` (cạnh patch manifest). Danh sách đầy đủ cũng có ở nút ⓘ trên topbar.

| Nhóm | Trạng thái | Nghĩa |
|---|---|---|
| Bị từ chối (không tạo patch) | `rejected:ome_multichannel`, `rejected:ome_channels` | Ảnh OME nhiều kênh (IF) với "Chính sách kênh" = `reject` |
| | `rejected:multi_page` | TIFF nhiều trang với "Chính sách page TIFF" = `reject` |
| | `rejected:plane_selection` | Ảnh nhiều mặt phẳng (Z/T…) cần chính sách chọn mặt phẳng |
| | `rejected:channel_policy` | Chưa có chính sách kênh cho loại ảnh này |
| | `rejected:bad_header`, `rejected:probe` | Không đọc được header |
| | `rejected:native_nonsquare` | `--mode auto`/`mixed` với chính sách `native` gặp ảnh không vuông |
| | `rejected:qc_…` | Bị Source QC từ chối khi đặt `--source-qc reject` |
| | `rejected:append_patch_id_collision` | Chạy `--append` mà `patch_id` trùng với manifest cũ |
| Lỗi khi xử lý | `error_decode_budget` | Ảnh vượt giới hạn bộ nhớ giải mã |
| | `error_dependency` | Thiếu thư viện codec |
| | `error_write` | Không ghi được (vd. ổ tạm đầy) |
| | `error_corrupt` | Dữ liệu ảnh hỏng |
| | `error_render` | Không dựng được ảnh patch |
| | `size_mismatch` | `--mode resize` gặp ảnh lớn hơn `--size` |
| Bỏ qua theo chính sách (`auto`/`mixed`) | `skipped_small_reject`, `skipped_mixed_reject` | Ảnh nhỏ / lệch cạnh bị chính sách `reject` bỏ qua |
| | `skipped_wsi_origin` | Nguồn là WSI thật (không gán toạ độ giả) |
| Cảnh báo QC (vẫn tạo patch) | `qc_warning:no_tissue_cells` | Mask không giữ ô nào (nguồn ra 0 patch) |
| | `qc_warning:mask_on_border` | Phần lớn ô giữ lại nằm ở viền ảnh |
| | `qc_warning:no_supported_images` | Thư mục slide không có ảnh 03b đọc được |
| | `qc_warning:unsupported_files` | Thư mục slide có file ảnh-giống mà 03b không nạp (vd. `.svs`, `.bmp`) |
| | `qc_warning:low_resolution`, `qc_warning:overview_image` | `--mode grid`: ảnh có kích thước pixel thô hơn `--qc-max-um-per-px`, hoặc ảnh overview kiểu CytAssist chưa hiệu chuẩn (không phải ảnh kính hiển vi) |

## Giấy phép (License)

Phần mềm này được cấp phép theo **Apache License, Version 2.0**, chịu sự ràng buộc của điều kiện **"Commons Clause" License Condition v1.0**. Đây là giấy phép dạng **source-available** (công khai mã nguồn có điều kiện), **không phải** giấy phép mã nguồn mở (Open Source) được OSI phê duyệt.

Không làm hạn chế các điều kiện khác trong giấy phép, quyền được cấp **không bao gồm** quyền **"Sell"** (bán) phần mềm. Trong phạm vi điều khoản này, "Sell" là việc thực thi bất kỳ hoặc toàn bộ quyền được cấp trong giấy phép để cung cấp cho bên thứ ba — nhằm thu phí hoặc khoản đối giá khác (bao gồm nhưng không giới hạn ở phí hosting, tư vấn hoặc hỗ trợ liên quan đến phần mềm) — một sản phẩm hoặc dịch vụ có giá trị bắt nguồn toàn bộ hoặc phần lớn từ chức năng của phần mềm.

Nội dung tiếng Việt trên đây chỉ nhằm mục đích tóm tắt tham khảo. Toàn văn điều khoản bằng tiếng Anh nằm tại tệp [`LICENSE`](./LICENSE) ở thư mục gốc; trường hợp có khác biệt về cách hiểu, văn bản trong tệp `LICENSE` là bản có giá trị ưu tiên.

Copyright 2026 Huang Trọng (@HuangTrong)
