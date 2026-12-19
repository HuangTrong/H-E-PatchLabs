# GUI H&E PatchLab chạy tại máy

Giao diện tái tạo thiết kế PatchLab (`H&E PatchLab — patch extraction console`):
topbar 6 tab, rail cohort bên trái, viewer lam, drawer, modal, toast, âm thanh,
phím tắt, nền blob/grain và các animation của bản tham chiếu. Phần hiển thị là
một custom component Streamlit v2 (`src/gui/patchlab/assets`), còn mọi dữ liệu
và thao tác đi qua Python: catalog CLI, `JobManager`, bộ đọc manifest/artifact
có giới hạn và helper YAML canonical. Bản HTML tham chiếu chỉ là mẫu thị giác;
dữ liệu mô phỏng, engine trong trình duyệt và số liệu giả của nó không được
chép vào sản phẩm.

## Cài đặt và khởi động

Trong môi trường Python 3.10+ đã cài dependency của pipeline:

```powershell
python -m pip install -r requirements-gui.txt
python scripts/run_gui.py
```

Mặc định launcher mở cửa sổ desktop bằng pywebview (tiêu đề "H&E PatchLab").
Server Streamlit chỉ bind `127.0.0.1`, tắt usage telemetry, chạy headless; đóng
cửa sổ (sau khi xác nhận, xem "Tắt hệ thống") sẽ dừng server cùng process tree
của launcher. Cửa sổ desktop bật tải
file (để xuất CSV/PNG/JSON) và lưu tuỳ chọn giao diện trong `data/gui/webview`.
WebSocket của GUI chỉ nhận Host `127.0.0.1` hoặc `localhost`
(`--server.allowedHosts`, chống DNS rebinding — QA/SEC 2026-11-28, SEC-01); mở
GUI bằng tên máy hay IP LAN sẽ không kết nối được. GUI đang chạy chỉ có thiết
lập này sau khi khởi động lại.

```powershell
python scripts/run_gui.py --browser
```

```powershell
python scripts/run_gui.py --headless --port 8502
```

Địa chỉ mặc định `http://127.0.0.1:8501`. pywebview trên Windows cần runtime
WebView2; nếu không có, dùng `--browser`. Giao diện và luồng thao tác giống
nhau giữa cửa sổ desktop và trình duyệt; khác biệt duy nhất là hộp thoại chọn
file/thư mục (xem "Nạp input từ ngoài").

Mỗi lúc chỉ một GUI giữ hàng đợi job `data/gui/jobs` (owner lock). Muốn chạy
thêm một instance để thử (ví dụ cổng khác), đặt biến môi trường
`PATCHLAB_JOB_STORAGE` tới một thư mục job riêng; mặc định không đổi.

Cập nhật code GUI chỉ có hiệu lực sau khi khởi động lại: Ctrl+C trong terminal
đang chạy `scripts/run_gui.py` (hoặc đóng cửa sổ PatchLab) rồi chạy lại. Một
process GUI luôn chạy đúng phiên bản code đã nạp lúc khởi động; khi code trên đĩa
mới hơn, giao diện báo cần khởi động lại. Nếu cổng đã có server (thường là GUI
cũ chưa tắt), launcher dừng với thông báo `Port … is already in use` thay vì mở
trình duyệt vào server cũ.

### Tắt hệ thống (2026-11-29)

Nút ⏻ ở góc phải topbar ("Tắt hệ thống") mở hộp xác nhận; "Quay lại" không thay
đổi gì. Khi còn job đang chạy/chờ, hộp thoại liệt kê chúng và nút đổi thành
"Huỷ N job và tắt": Python huỷ qua `JobManager.close` (supervisor dừng process
tree của từng job, TaskLedger ghi CANCELLED) rồi ghi file yêu cầu một lần
`data/gui/.shutdown-<token>.json` — tên ngẫu nhiên cho mỗi lần chạy, launcher
truyền cho server qua biến môi trường `PATCHLAB_SHUTDOWN_FILE`. Launcher thấy file
thì dừng cả cây process của server, xoá file và thoát, nên cổng được giải phóng;
trang tự hỏi `/_stcore/health` và chỉ báo "Đã tắt" khi cổng không còn trả lời
(quá 20 giây vẫn trả lời thì báo dùng Ctrl+C). Hoạt động ở cả ba chế độ: cửa sổ
desktop tự đóng mà không hỏi lần hai, `--browser` và `--headless` thì launcher
thoát. Đóng tab trình duyệt **không** tắt server — dùng nút này hoặc Ctrl+C.

Bấm ✕ của cửa sổ desktop cũng hỏi xác nhận trước (pywebview `confirm_close`);
đồng ý thì server và job dừng ngay, job đang chạy được ghi INTERRUPTED ở lần mở
GUI sau. Muốn huỷ job có ghi nhận CANCELLED thì dùng nút ⏻. Server không do
`scripts/run_gui.py` khởi động (ví dụ chạy thẳng `streamlit run`) không có
launcher để dừng, nên nút báo dùng Ctrl+C.

### Phiên bản dependency (kiểm tra 2026-11-26)

- `streamlit==1.65.0`: bản mới nhất còn `Requires-Python >=3.10`. PyPI ghi
  1.66.0 (14/10/2026) và 1.67.0 (05/11/2026, mới nhất) yêu cầu Python >=3.11,
  nên không nâng để giữ hợp đồng Python 3.10+ của repo.
- `pywebview==6.2.1`: bản mới nhất trên PyPI (`>=3.8`).
- GUI dùng API custom component v2 (`st.components.v2`), có trong cả Streamlit
  1.61.1 (venv pipeline hiện tại) và 1.65.0. Không thêm thư viện chart/UI nào.

### Font

Thiết kế dùng Space Grotesk, Inter và JetBrains Mono (SIL OFL 1.1). Bản
variable WOFF2 của cả ba đã được vendor nguyên byte trong `src/gui/static/fonts/`
kèm văn bản giấy phép; nguồn, kích thước và SHA-256 ghi trong README của thư mục
đó. Launcher bật static serving cho `src/gui/static`, nên GUI không tải font từ
mạng. Nếu chạy `streamlit run` trực tiếp mà không có
`--server.enableStaticServing=true`, giao diện rơi về Segoe UI/Consolas.

## Các khu vực

Phím tắt: `1`–`6` chuyển tab, `/` tìm trong cohort, `I` nạp input từ ngoài,
`Space` xem lệnh hàng đợi hoặc dừng job (có xác nhận), `R` vừa khung lam, `G`
lưới, `M` đổi lớp phủ, `Ctrl+Z` hoàn tác thao tác giao diện, `Esc` đóng
drawer/modal.

- **01 Studio**: slide đang chọn (pseudonym), kích thước level-0 và các badge
  `mask`/`ds`/`otsu` đọc từ sidecar `_mask_meta.json` của stage 02. Viewer vẽ
  ảnh `_thumb.png` (02), lớp phủ mask PNG, viền mask, lưới patch 03 và các ô
  patch từ partial manifest (`patches_by_slide/<slide>.csv`) — zoom, pan, pinch,
  double-click/`R` vừa khung, tooltip, chọn patch. Khi chưa có sidecar 02,
  khung vẽ là bao của toạ độ patch thật và được ghi rõ như vậy. Inspector đọc
  JPEG thật của patch và `.prov.json` (đã pseudonymize, đường dẫn bị che).
  Metrics lấy từ artifact: số patch, ô bị loại theo lưới 03, tissue fraction,
  ratio trung bình, số đếm pruning trong sidecar thế hệ, shape H5 của 04.
  Bộ điều khiển chỉ đổi tham số CLI thật (`02 --thumb-max-size`,
  `03 --spatial-pruning`, `--quadtree-leaf-cells`, `--engine`) cho lần chạy
  tới; kích thước patch 256, ngưỡng 0.25, GaussianBlur(1), Min(3)→Max(3) và
  JPEG q75 là hằng số trong source nên chỉ hiển thị khoá. Xuất: partial
  manifest (pseudonymize), mask PNG gốc, contact sheet từ JPEG thật, sidecar
  thế hệ (pseudonymize).
- **02 Cohort**: đọc tối đa 2.000 dòng đầu của manifest slide (quét tối đa
  500.000 dòng để đếm), tìm kiếm, lọc trạng thái/nguồn/kind, sắp xếp theo cột,
  phân trang 25/50/100, chọn nhiều dòng, kéo-thả thứ tự hiển thị cục bộ, view
  đã lưu (localStorage, không sửa manifest). Trạng thái mỗi slide suy từ file
  thật: H5 (features), partial manifest/sidecar 03 (patches), mask (mask),
  marker `_downstream_stale.json` mới hơn sidecar 03 (stale), nguồn không tồn
  tại (thiếu nguồn). Drawer hiển thị nhận dạng đã che, lineage và cảnh báo.
  Bulk: đưa vào hàng đợi, chạy 01→02→03 cho lựa chọn, tải CSV đã pseudonymize.
  "Thêm slide" mở popup nạp input từ ngoài (00c). Drawer của slide đã có H5
  có nút "⤓ Features .h5".
- **03 Runs**: danh sách stage dựng từ `get_stages()` (00, 00b, 00c, 01, 02,
  03, 03b, 04, 04b, P26, C++), preset luồng WSI 01→04 và prepped 03b→04 (sau
  một lần nạp có thêm nút "↳ Input vừa nạp" cho từng route, giữ trong phiên
  trang hiện tại — mất khi tải lại trang vì chứa đường dẫn root, SEC-08), form
  đầy đủ mọi tuỳ chọn công khai của từng stage, "Đường dẫn dùng chung" liên
  kết output của bước trước vào input bước sau, giới hạn RAM/timeout. Mọi lệnh
  được xem trước đã che rồi mới gửi khi bấm "Chạy job". Hàng đợi slide được
  truyền cho 01 qua `--source` và ghi vào manifest hàng đợi riêng
  (`data/manifests/gui_queue_slides.csv`, `--overwrite`), không bao giờ ghi đè
  manifest cohort. Job list, tiến độ (lệnh hoàn tất/tổng), exit code, chi tiết
  job (thời gian, peak RSS do supervisor đo, lỗi đã phân loại, log tail đã
  redact, kết quả 00), huỷ và chạy lại từ bước chưa hoàn tất. Console ghi sự
  kiện GUI quan sát được (lệnh đã che, chuyển trạng thái job), không phải log
  thô của engine. Panel Artifacts liệt kê output mới nhất trong các thư mục
  stage.
- **04 Features**: tuỳ chọn nhanh của 04 (backbone, embedding space, batch,
  workers, device, fp16) và `--patch-map` của 04b; nút 04/04b mở form đầy đủ.
  Bảng H5 theo slide chỉ đọc shape/dtype/chunks/căn hàng và vài attrs an toàn,
  không đọc payload `features`; mỗi dòng có "⤓ .h5" và header có "Tải tất cả
  .h5…" (xem "Tải features .h5"). P26: build/score qua form `p26_bank.py`; "Xem
  top-k" đọc NPZ score đã ghi theo chunk, lấy top-k và (nếu khớp slide đang mở)
  bật lớp phủ Score trong Studio. Không tính lại điểm.
- **05 Cấu hình**: đọc YAML qua `src/utils/config.py`; chỉ lưu bản riêng
  `configs/gui*.yaml` sau validate và atomic write.
- **06 Artifacts**: duyệt từng trang 100 mục, không đệ quy; xem trước có giới
  hạn byte/dòng/pixel; HDF5 chỉ metadata (modal xem trước có "⤓ Lưu bản sao
  .h5…"); WSI không được xem như ảnh thường.

## Nạp input từ ngoài (00c)

Mở bằng icon tải lên trên topbar, phím `I`, "+ Thêm slide" ở Cohort hoặc
"Nạp input…" ở Runs. Popup hướng dẫn chọn đúng input theo ba route; mỗi input
được copy vào **một thư mục mới cùng tên với file** (tên file bỏ phần mở rộng;
`.ome.tiff`/`.ome.tif`/`.ome.btf` bỏ cả hai phần; chọn thư mục thì dùng tên thư mục):

| Route | Quy tắc gợi ý | Đích (đường dẫn dùng chung) | Runs tự chọn |
|---|---|---|---|
| Patch nhỏ | patch đã cắt, cả hai cạnh ≤ 224 px | `data/raw/prepped_patches_small/<tên>/` | 03b `--mode resize` → 04 |
| Patch lớn | ảnh/patch lớn hơn 224 px | `data/raw/prepped_patches_large/<tên>/` | 03b `--mode grid` → 04 |
| WSI | .svs .ndpi .mrxs, TIFF pyramid, .qptiff .bif .vms/.vmu | `data/raw/slides/<tên>/` (= `--raw-dir` của 01) | 01 `--recursive --overwrite` → 02 → 03 → 04 |

1. **Chọn input**: "Chọn file…" (nhiều file) hoặc "Chọn thư mục patch / DICOM…".
   Trong cửa sổ desktop là hộp thoại native của pywebview; launcher ghi lựa
   chọn vào file handoff một lần `data/gui/handoff/<token>.json` (hết hạn sau 15
   phút) và trang chỉ nhận token. Chạy bằng trình duyệt thì server mở hộp thoại
   tkinter trong một process riêng trên cùng máy. Luôn có thể dán đường dẫn
   (mỗi dòng một file/thư mục).
2. **Quét**: chạy `scripts/00c_import_inputs.py --dry-run --plan-out` trong
   process riêng, chỉ đọc header bằng `registry_probe.probe_header` (hợp đồng
   P04 mà 01/03b dùng), không giải mã pixel, không copy. Bảng review hiện
   pseudonym, loại, kích thước, dung lượng, route gợi ý (★), trạng thái đích
   (mới / đã có / xung đột) và cảnh báo: TIFF một tầng (luồng WSI dừng ở 02 với
   ảnh lớn), OME nhiều kênh/IF (pseudo-color là quyết định khoa học), thư mục
   lẫn cỡ, route trái quy tắc 224 px, header không đọc được. Có thể đổi route,
   bỏ chọn, thêm file/thư mục, bật kiểm tra SHA-256.
3. **Nạp**: tạo lệnh catalog 00c (mỗi input một lệnh, gộp lô khi nhiều) →
   bản xem đã che → "Chạy job" → JobManager (tuần tự với job pipeline nên 01
   không quét `data/raw` khi đang copy). Tab Runs tự chọn stage của route
   chiếm đa số (hoà thì WSI > Patch lớn > Patch nhỏ), đặt thư mục input
   tương ứng; các route còn lại có nút "↳ Input vừa nạp". Khi job nạp xong có
   toast "Chạy pipeline".

Bất biến của 00c (`src/utils/input_import.py`): file nguồn chỉ được đọc; copy
stream theo chunk vào `<root>/../.import_staging/` (cùng volume, ngoài mọi root
mà 01/03b quét) rồi đổi tên thư mục một lần; không ghi đè (đích có nội dung khác
bị từ chối, cùng file + kích thước là "đã có"); không đi qua symlink/junction
(kể cả thư mục trung gian của companion do index VMS/VMU khai báo — SEC-05).
Companion được giữ nguyên vị trí: MIRAX `.mrxs` + thư mục `.dat/.ini` cùng tên,
file do index VMS/VMU khai báo, các `.dcm` cùng thư mục. `.isyntax .czi .dcm .scn
.svslide` chỉ copy để lưu khi người dùng tick (chưa có stage đọc). Thư mục
được nạp như một bộ patch (ảnh nằm trực tiếp bên trong) hoặc một series DICOM;
file WSI trong thư mục không được nạp kèm. Ledger và `imports.jsonl` ở
`data/reports/import_inputs/` chỉ chứa alias.

## Tải features .h5

"⤓ .h5" ở bảng H5 (Features), "Tải tất cả .h5…" (mọi file đang liệt kê),
"⤓ Features .h5" trong drawer Cohort và "⤓ Lưu bản sao .h5…" khi xem H5 ở
Artifacts. Người dùng chọn **thư mục lưu** (hộp thoại như trên, hoặc gõ đường
dẫn khi không mở được hộp thoại). Một process riêng (`export_worker`) copy
byte-identical theo chunk, giữ nguyên tên file và mtime, ghi file tạm ẩn rồi đổi
tên một lần, không ghi đè file đã có (báo "đã có"), có tiến độ và nút huỷ. Không
cho lưu vào `data/` của pipeline (so theo danh tính thư mục, nên cách viết
`\\?\…`, admin share `\\localhost\X$\…` hay tên 8.3 cũng bị chặn — SEC-04); tạm từ chối khi job 04/04b đang chạy (tránh
chặn bước ghi atomic của stage; từ 2026-11-29 kiểm cả stage mà JobManager đang thực thi trong bộ nhớ, nên job 04/04b cũ
không bị "che" bởi các job mới hơn đã huỷ/xong trong lịch sử — U-07; như trước, khi không lấy được JobManager — vd. một GUI
khác giữ hàng đợi — hay 04 chạy từ terminal riêng, GUI không biết và vẫn cho xuất, còn bản sao vẫn được kiểm nguồn không
đổi trong lúc copy); cảnh báo khi thư mục đích có vẻ được đồng bộ
đám mây. GUI không đọc dataset nào trong file.

## Không khả dụng (hiển thị rõ trạng thái)

Source không có stage 05–14 (MIL/patient embedding, clustering, đánh giá
survival/stage/grade, report). Vì vậy GUI không có nút chạy, điểm, biểu đồ hay
embedding scatter cho các stage đó; panel "Không gian embedding" chỉ báo không
khả dụng. Các điều khiển chỉ có trong prototype được khoá kèm giải thích: tách
kênh Hematoxylin/Eosin, lệch ngưỡng Otsu, GaussianBlur, prompt heatmap (07),
lớp phủ Prune (sidecar chỉ có số đếm, không có hình học khối). "Sửa", "Xoá",
"Đổi cohort" bị vô hiệu vì không có API/CLI sửa bản ghi.

## Thực thi, schema và privacy

GUI chỉ tổ chức thực thi; không đổi engine hay công thức Otsu, integral image,
L2 normalization, feature extraction, VLM, kNN/LOO, ECDF calibration hoặc
sampling, không ghi artifact pipeline nào và không đổi schema
`src/utils/schema.py`. Bản sao input mới chỉ được ghi vào `data/raw` bởi job
00c; bản sao .h5 chỉ được ghi ra thư mục người dùng chọn ngoài `data/`.
Queue job có giới hạn, chạy tuần tự qua `JobManager`,
`isolated_stage`, process supervisor và TaskLedger hiện có; mỗi lệnh là một
process riêng có giới hạn RAM/timeout. VRAM không được suy ra từ RSS.

Dữ liệu gửi tới trình duyệt chỉ chứa pseudonym (`SLIDE-…`, `PATCH-…`, `ART-…`)
và token mờ; đường dẫn và định danh thô ở lại phía Python. Tên file/thư mục
chỉ hiện nguyên khi là tên pipeline chung hoặc thuộc đường dẫn người dùng đã
cấu hình; còn lại được pseudonymize. Ảnh chỉ hiển thị cục bộ; mã GUI không gọi
mạng và không nạp tài nguyên từ xa (đo 2026-11-28: mọi request của trang đều tới
loopback).

Giới hạn đã đo trong đợt QA/SEC 2026-11-28:

- Server chạy CLI `streamlit run` không đổi qua bootstrap `src/gui/server_boot.py`
  (`run_gui.py` gọi `python -m src.gui.server_boot run …`). Khi một trang web khác thử
  mở WebSocket tới GUI (Origin lạ), Streamlit từng tra IP nội bộ/công khai (`8.8.8.8`,
  `checkip.amazonaws.com`) trước khi trả 403; bootstrap trả lời hai câu hỏi đó cục bộ
  (`127.0.0.1` / không có IP ngoài), nên không còn lookup nào ra ngoài và vẫn 403
  (SEC-02, sửa 2026-11-28 vòng 3). Bản Streamlit thiếu hook này làm GUI không khởi động
  (mã 3, launcher báo rõ) thay vì chạy thiếu bảo vệ; phiên bản được pin trong
  `requirements.txt`.
- `localStorage` (`patchlab.v2`) chỉ lưu tuỳ chọn giao diện (âm thanh, bộ lọc, sắp
  xếp, view đã lưu, hiển thị, giới hạn RAM/timeout, stage đã chọn) và giá trị form là
  lựa chọn/số/bool của catalog. Đường dẫn và text gõ tay (manifest, thư mục
  feature/artifact, score, YAML, đường dẫn dùng chung, ô tìm kiếm, giá trị form dạng
  text) chỉ ở bộ nhớ trang: còn qua các lần rerun, mất khi tải lại trang hoặc mở lại
  GUI. Bản lưu cũ được viết lại theo luật này ngay khi GUI mới nạp catalog (SEC-08).
- Mọi response HTTP có `X-Frame-Options: SAMEORIGIN` và CSP `frame-ancestors 'self';
  base-uri 'self'; form-action 'self'; object-src 'none'` (middleware của bootstrap,
  SEC-09): trang khác origin không nhúng GUI vào iframe được (chống clickjacking); script,
  style, ảnh và kết nối không bị giới hạn thêm.
- Cảnh báo của tifffile (vd. OME-XML hỏng) không còn in tên file: logger `tifffile`
  được lọc qua `privacy.sanitize_text` ở mọi process nạp `src/utils/logger.py`,
  `slide_reader.py` hoặc `registry_probe.py` (SEC-10).
- Giá trị form bắt đầu bằng `-` (vd. `--compiler-arg1 "-target x86_64-windows-gnu"`) được
  ghi thành `--compiler-arg1=-target x86_64-windows-gnu` để argparse và kiểm tra lệnh
  của JobManager đọc đúng là giá trị (U-01).
- CSV xuất ở trình duyệt thêm `'` trước ô văn bản bắt đầu bằng `=`, `+`, `-`, `@`,
  TAB, CR để bảng tính không chạy công thức; số giữ nguyên (SEC-03).
- Tab có `aria-selected`, switch có `aria-checked` và tên truy cập theo trạng thái
  hiển thị (A11Y-01); mọi input/select/textarea có tên truy cập — `aria-label`
  tường minh hoặc lấy từ nhãn hiển thị của ô chứa nó (A11Y-02; đo 0/149 control
  thiếu tên).
- Thông báo lỗi/console đã qua `sanitize_text` nay che cả đường dẫn `X:/…`, đường
  dẫn trong dấu nháy có dấu cách và tên file `.btf .qptiff .bif .isyntax .svslide
  .ome.tif` (SEC-06).

Đợt QA/SEC 2026-11-29:

- Đọc score `.npz` của P26 (tab Features → "Xem top-k"): mỗi lần đọc/giải mã giữ tối đa
  32 MiB đo trên member rộng nhất (`patch_id` dạng `S` tính 4 byte/ký tự vì được giải mã).
  File thường vẫn đọc khối 65 536 dòng như trước; file `patch_id` rất rộng không còn làm
  process GUI cấp phát hàng GiB (SEC-11: file 0,5 MB từng đẩy RSS > 2,6 GiB rồi `MemoryError`).
  Giá trị top-k và lớp phủ Score không đổi.
- Input hỏng là lỗi kiểm tra có thông báo rõ thay vì "Lỗi ngoài dự kiến" (U-02): `.npz` không
  phải zip / CRC sai / luồng deflate hỏng ("File score .npz bị hỏng hoặc không phải NPZ (zip)
  hợp lệ."), CSV có trường vượt giới hạn của bộ đọc CSV, ảnh có header khai số pixel vượt giới
  hạn chống decompression bomb (vẫn không giải mã).
