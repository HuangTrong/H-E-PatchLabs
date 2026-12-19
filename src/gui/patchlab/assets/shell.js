/* MỚI: PatchLab shell controller — visual/interaction port of the reference design.
 *
 * Bất biến: file này KHÔNG tính mask, feature, score hay embedding. Mọi số liệu
 * đến từ artifact thật do Python đọc (có giới hạn, đã pseudonymize). Thao tác có
 * tác dụng phụ đi qua setTriggerValue('action', …) tới catalog/JobManager phía
 * Python; lệnh luôn được xem trước (đã che) rồi mới chạy khi người dùng xác nhận.
 */
"use strict";

const LS_KEY = "patchlab.v2";
// MỚI (QA/SEC 2026-11-28, SEC-08): đường dẫn và text người dùng gõ tự do chỉ giữ trong bộ nhớ của trang (còn qua các
// lần rerun Streamlit, mất khi tải lại trang); localStorage chỉ nhận tuỳ chọn giao diện và giá trị form là lựa chọn
// cố định/số/bool của catalog — không bao giờ là đường dẫn hay định danh thô.
const MEMORY_ONLY_UI = ["q", "manPath", "featDir", "brDir", "scorePath", "cfgPath", "cfgDest", "shared", "lastImport"];
const PERSISTED_OPT_KINDS = ["bool", "choice", "multi_choice", "int", "float"];
const VIEWS = ["studio", "cohort", "runs", "features", "config", "artifacts"];
const VIEW_LABELS = {studio: "Studio", cohort: "Cohort", runs: "Runs", features: "Features", config: "Cấu hình", artifacts: "Artifacts"};
const OVERLAYS = ["rgb", "mask", "ratio", "patches", "pruned", "score"];
const DEF_DISP = {overlay: "patches", grid: true, labels: false, contour: true, zoom: 1};
const STATE_CLS = {DONE: "ready", FAILED: "err", BLOCKED: "err", INTERRUPTED: "err", RUNNING: "run", CANCELLING: "run", PENDING: "idle", CANCELLED: "warn"};
const STATE_VI = {DONE: "Hoàn thành", FAILED: "Thất bại", BLOCKED: "Cần kiểm tra process", INTERRUPTED: "Gián đoạn", RUNNING: "Đang chạy", CANCELLING: "Đang huỷ", PENDING: "Chờ chạy", CANCELLED: "Đã huỷ"};
const ERROR_VI = {
  CANCELLED: "Đã huỷ theo yêu cầu.", TIMEOUT: "Vượt timeout của lệnh.", RSS_BUDGET: "Process tree vượt giới hạn RAM.",
  CHILD_FAILED: "Lệnh con thoát với mã khác 0.", UNCONFIRMED_TERMINATION: "Chưa xác nhận process tree đã dừng — GUI ngừng nhận job mới.",
  SUPERVISOR_ERROR: "Supervisor gặp lỗi.", OWNER_INTERRUPTED: "GUI trước đó dừng khi job đang chạy.",
  OWNER_UNVERIFIED: "Không xác minh được process của GUI trước.", PERSISTENCE_ERROR: "Không ghi được metadata job.",
  COMMAND_VALIDATION: "Lệnh không qua kiểm tra catalog.", COMMAND_PREPARATION: "Không chuẩn bị được lệnh cô lập.",
  LEDGER_FINALIZATION: "Không chốt được TaskLedger.", CONTAINMENT_UNVERIFIED: "Không xác minh được cơ chế cô lập process.",
  RUN_LOCATOR_UNAVAILABLE: "Thiếu thông tin run để khôi phục."
};
/* MỚI (stage-00 routes): readiness view of the whitelisted summary built by src/gui/jobs.py. */
const ENV_ROUTES = ["core", "wsi", "prepped", "features"];
const ENV_ROUTE_FLOW = {core: "numpy + Pillow", wsi: "01 → 02 → 03", prepped: "03b", features: "04, 04b"};
const ENV_STATUS_VI = {NATIVE_MISSING: "đã cài, thiếu thư viện native", IMPORT_ERROR: "đã cài, import lỗi",
  CODEC_MISSING: "thiếu imagecodecs", CODEC_BROKEN: "imagecodecs lỗi giải mã", CODEC_UNTESTABLE: "không thử được (thiếu numpy/tifffile)"};
const FMT_LABEL = {svs: "Aperio SVS", ndpi: "Hamamatsu NDPI", mrxs: "MIRAX", tif: "TIFF", tiff: "TIFF", btf: "BigTIFF", scn: "Leica SCN",
  vms: "Hamamatsu VMS", vmu: "Hamamatsu VMU", bif: "Ventana BIF", czi: "Zeiss CZI", dcm: "DICOM", png: "Raster PNG", jpg: "Raster JPEG", jpeg: "Raster JPEG"};
const SVG_SEARCH = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>';
const SVG_CHECK = '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="3.5"><path d="M4 12l6 6L20 6"/></svg>';
const SVG_PLAY = '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>';
const SVG_STOP = '<svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>';
/* MỚI (INPUT-IMPORT): import routes (00c) and the dialogs that feed them. */
const SVG_UP = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 15V4M7.5 8.5L12 4l4.5 4.5"/><path d="M4 15v3.5A1.5 1.5 0 005.5 20h13a1.5 1.5 0 001.5-1.5V15"/></svg>';
/* MỚI (SHUTDOWN 2026-11-29): nút "Tắt hệ thống" và nhịp kiểm tra cổng sau khi tắt. */
const SVG_POWER = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 3v8"/><path d="M6.4 6.6a8 8 0 1011.2 0"/></svg>';
const OFF_PROBE_MS = 500, OFF_PROBE_LIMIT_MS = 20000;
const ROUTES = ["patch_small", "patch_large", "wsi"];
const ROUTE_LABEL = {patch_small: "Patch nhỏ", patch_large: "Patch lớn", wsi: "WSI"};
const ROUTE_FLOW = {patch_small: "03b --mode resize → 04", patch_large: "03b --mode grid → 04", wsi: "01 --recursive → 02 → 03 → 04"};
const FAMILY_VI = {wsi: "WSI", wsi_unsupported: "WSI (chưa có stage đọc)", raster: "Ảnh", tiff: "TIFF", patch_set: "Thư mục patch", dicom: "DICOM (chưa có stage đọc)", unknown: "—"};
const DIALOG_WAIT_MS = 30 * 60 * 1000;

const TEMPLATE = `
<div id="bg"><div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div></div>
<div id="grain"></div>
<header id="topbar">
  <div class="brand">
    <div class="mark"><svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.9" stroke-linecap="round"><rect x="2.5" y="4.5" width="19" height="15" rx="2.5"/><path d="M2.5 9.5h19M2.5 14.5h19M8.5 4.5v15M14.5 4.5v15"/></svg></div>
    <div><h1>H&amp;E PatchLab</h1><small>patch extraction console</small></div>
  </div>
  <nav class="tabs" id="tabs" role="tablist">
    <button class="tab on" data-view="studio" role="tab"><span class="n">01</span>Studio</button>
    <button class="tab" data-view="cohort" role="tab"><span class="n">02</span>Cohort</button>
    <button class="tab" data-view="runs" role="tab"><span class="n">03</span>Runs</button>
    <button class="tab" data-view="features" role="tab"><span class="n">04</span>Features</button>
    <button class="tab" data-view="config" role="tab"><span class="n">05</span>Cấu hình</button>
    <button class="tab" data-view="artifacts" role="tab"><span class="n">06</span>Artifacts</button>
  </nav>
  <div class="top-actions">
    <div id="runPill"><i class="dot"></i><span>sẵn sàng</span></div>
    <button class="iconbtn" id="impBtn" title="Nạp input từ ngoài (I)" aria-label="Nạp input">${SVG_UP}</button>
    <button class="iconbtn on" id="soundBtn" title="Âm thanh: BẬT" aria-label="Bật tắt âm thanh"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M11 5L6 9H2v6h4l5 4V5z"/><path d="M15.5 8.5a5 5 0 010 7"/></svg></button>
    <button class="iconbtn" id="infoBtn" title="Hợp đồng pipeline &amp; phím tắt" aria-label="Thông tin"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 16v-4M12 8h.01"/></svg></button>
    <button class="btn primary" id="runBtn">${SVG_PLAY}<span>Chạy pipeline</span></button>
    <button class="iconbtn off" id="offBtn" title="Tắt hệ thống: huỷ job, dừng server, giải phóng cổng" aria-label="Tắt hệ thống">${SVG_POWER}</button>
  </div>
</header>

<div class="shell">
  <aside class="rail">
    <div class="rail-head"><h2>Cohort</h2><span class="chip" id="railCount">0</span></div>
    <div class="rail-search">${SVG_SEARCH}<input id="railSearch" type="text" placeholder="Tìm slide…" aria-label="Tìm slide"></div>
    <div class="rail-list" id="railList"></div>
    <div class="rail-foot">
      <div class="minirow"><span>WSI</span><b id="statWsi">0</b></div>
      <div class="minirow"><span>Mask · 02</span><b id="statMask">0</b></div>
      <div class="minirow"><span>Patch đã cắt</span><b id="statPatches">0</b></div>
      <button class="btn sm ghost" id="resetWs">Đặt lại workspace</button>
    </div>
  </aside>

  <main>
    <section class="view on" id="view-studio">
      <div class="studio">
        <div>
          <div class="stagebar enter">
            <div class="title"><span id="stTitle">—</span></div>
            <span class="tag h" id="stDims">—</span>
            <span class="tag c" id="stMpp">µm/px —</span>
            <span class="tag e" id="stKind">—</span>
            <span class="tag" id="stFp">fp —</span>
            <span class="tag a hidden" id="stStale">stale</span>
            <span class="tag a hidden" id="stBusy">đang tải…</span>
          </div>
          <div class="lightbox enter" style="animation-delay:.05s">
            <canvas id="slideCanvas"></canvas>
            <div class="lb-empty hidden" id="lbEmpty"></div>
            <div class="lb-badge"><div class="b" id="lbMask">mask —</div><div class="b" id="lbDs">ds —</div><div class="b" id="lbThr">otsu —</div></div>
            <div class="lb-tools"><button id="zoomIn" title="Phóng to">+</button><button id="zoomOut" title="Thu nhỏ">−</button><button id="zoomFit" title="Vừa khung (R)">⤢</button></div>
            <div class="lb-scale"><div class="bar" id="scaleBar" style="width:90px"></div><span id="scaleTxt">—</span></div>
            <div id="tip"></div>
          </div>
          <div class="metrics" id="metrics"></div>
          <div class="panel enter" style="margin-top:12px;animation-delay:.1s">
            <div class="panel-h"><h3>Patch đang chọn</h3><span class="sub" id="inspSub">chưa chọn</span><div class="right"><span class="tag" id="jpegSize">—</span></div></div>
            <div class="panel-b">
              <div class="inspector">
                <div class="insp-prev"><img id="inspImg" alt="" class="hidden"><div class="empty" id="inspEmpty">Nhấp một ô patch trên lam để xem pixel, toạ độ level-0 và chứng cứ provenance.</div></div>
                <div>
                  <dl class="kv" id="inspKv"></dl>
                  <div class="insp-actions">
                    <button class="btn sm" id="inspCopy">Copy patch_id</button>
                    <button class="btn sm" id="inspZoom">Zoom tới patch</button>
                    <button class="btn sm" id="inspJpeg">Tải JPEG</button>
                    <button class="btn sm" id="inspProv">Xem .prov.json</button>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>

        <div class="panel controls enter" style="animation-delay:.14s">
          <div class="panel-h"><h3>Bộ điều khiển</h3><span class="sub">live</span><div class="right"><button class="btn sm ghost" id="ctlReset">Reset</button></div></div>
          <div class="panel-b">
            <p class="sect-t">Hình học patch</p>
            <div class="ctl locked"><label>Kích thước patch <b><span id="vSize">256</span> px<span class="lockb">03 cố định</span></b></label>
              <input type="range" id="ctlSize" min="96" max="512" step="32" value="256" disabled>
              <div class="hint">03_extract_patches dùng size = 256 cố định (không có tham số CLI); lưới không chồng lấn, stride = size. 03b có --size riêng.</div></div>
            <div class="ctl locked"><label>Ngưỡng tissue_ratio <b id="vThresh">0.25</b></label>
              <input type="range" id="ctlThresh" min="0" max="1" step="0.01" value="0.25" disabled>
              <div class="hint">03 giữ ô khi ratio ≥ 0.25 (cố định trong source). 03b dùng --tissue-ratio-threshold.</div></div>
            <div class="ctl"><label>Thu phóng khung nhìn <b id="vZoom">1.00×</b></label>
              <input type="range" id="ctlZoom" min="0.4" max="8" step="0.05" value="1"></div>

            <p class="sect-t">Mặt nạ mô (02)</p>
            <div class="ctl"><label>thumb_max_size <b class="mono" style="font-size:10.5px">--thumb-max-size</b></label>
              <select id="ctlThumb"></select>
              <div class="hint" id="hThumb">Mask ở thumbnail space v2 — PNG đúng mask_shape của sidecar.</div></div>
            <div class="ctl locked"><label>GaussianBlur radius <b id="vBlur">1.0</b></label><input type="range" id="ctlBlur" min="0" max="3" step="0.5" value="1" disabled>
              <div class="hint">02 cố định GaussianBlur(radius=1) trước Otsu — không phải tham số CLI.</div></div>
            <div class="ctl locked"><label>Lệch ngưỡng Otsu <b id="vBias">0</b></label><input type="range" id="ctlBias" min="-40" max="40" step="1" value="0" disabled>
              <div class="hint">02 dùng ngưỡng Otsu nguyên bản, không có tham số lệch. Ngưỡng thật của slide hiện ở badge “otsu”.</div></div>
            <div class="tog locked"><span>Morphology Min(3)→Max(3)</span><button class="switch on" id="ctlMorph" role="switch" aria-checked="true" disabled title="Cố định trong 02"></button></div>

            <p class="sect-t">Pruning &amp; engine</p>
            <div class="tog"><span>QuadTree spatial pruning</span><button class="switch" id="ctlPrune" role="switch" aria-checked="false"></button></div>
            <div class="ctl"><label>leaf_cells <b class="mono" style="font-size:10.5px">--quadtree-leaf-cells</b></label>
              <div class="stepper"><button id="leafMinus" aria-label="Giảm">−</button><div class="val" id="vLeaf">16</div><button id="leafPlus" aria-label="Tăng">+</button></div>
              <div class="hint" id="hLeaf">Chỉ loại khối có block_sum = 0 — tập patch cuối không đổi.</div></div>
            <div class="ctl"><label>Engine <b class="mono" style="font-size:10.5px">--engine</b></label><select id="ctlEngine"></select><div class="hint" id="hEngine"></div></div>

            <p class="sect-t">Hiển thị</p>
            <div class="ctl"><label>Lớp phủ</label>
              <div class="seg" id="ctlOverlay"><button data-v="rgb">RGB</button><button data-v="mask">Mask</button><button data-v="ratio">Ratio</button><button data-v="patches" class="on">Patch</button><button data-v="pruned">Prune</button><button data-v="score">Score</button></div></div>
            <div class="ctl"><label>Tách kênh nhuộm</label>
              <div class="seg" id="ctlChannel"><button data-v="he" class="on">H&amp;E</button><button data-v="h" disabled title="Source không có stage tách kênh nhuộm">Hematoxylin</button><button data-v="e" disabled title="Source không có stage tách kênh nhuộm">Eosin</button></div>
              <div class="hint">Không có color deconvolution trong source; GUI không tự tạo kênh nhuộm.</div></div>
            <div class="ctl locked"><label>Prompt heatmap (07)</label><select id="ctlPrompt" disabled><option>stage 07 chưa có trong source</option></select></div>
            <div class="tog"><span>Lưới &amp; guides</span><button class="switch on" id="ctlGrid" role="switch" aria-checked="true"></button></div>
            <div class="tog"><span>Nhãn patch_id</span><button class="switch" id="ctlLabels" role="switch" aria-checked="false"></button></div>
            <div class="tog"><span>Viền mask</span><button class="switch on" id="ctlContour" role="switch" aria-checked="true"></button></div>
            <div class="ctl locked"><label>JPEG quality <b id="vQual">75</b></label><input type="range" id="ctlQuality" min="40" max="95" step="1" value="75" disabled>
              <div class="hint">03 ghi JPEG bằng Pillow với chất lượng mặc định (75); không có tham số CLI.</div></div>

            <p class="sect-t">Thế hệ &amp; xuất</p>
            <div class="fpbox" id="fpBox">generation_fp —</div>
            <div class="grid2" style="margin-top:9px">
              <button class="btn sm" id="expCsv">manifest.csv</button>
              <button class="btn sm" id="expMask">mask.png</button>
              <button class="btn sm" id="expSheet">contact sheet</button>
              <button class="btn sm" id="expSide">sidecar.json</button>
            </div>
            <button class="btn sm" id="ctlRefresh" style="width:100%;margin-top:8px;justify-content:center">Đọc lại artifact từ đĩa</button>
          </div>
        </div>
      </div>
    </section>

    <section class="view" id="view-cohort">
      <div class="stagebar"><div class="title">Manifest cohort</div>
        <span class="tag h" id="cohCount">0 slide</span><span class="tag" id="cohName">slides.csv · REQUIRED_COLUMNS</span>
        <div style="margin-left:auto;display:flex;gap:7px;flex-wrap:wrap"><button class="btn sm" id="expSlides">Tải slides.csv</button><button class="btn primary sm" id="addSlide">+ Thêm slide</button></div>
      </div>
      <div class="pathbar" style="margin-bottom:10px"><input id="manPath" type="text" placeholder="data/manifests/slides.csv" aria-label="Manifest slide"><button class="btn sm" id="manLoad">Tải manifest</button><span class="hint" id="manInfo"></span></div>
      <div class="toolbar">
        <div class="grow">${SVG_SEARCH}<input type="text" id="cohSearch" aria-label="Tìm trong cohort" placeholder="Tìm theo slide (pseudonym), định dạng, cohort…  ( / )"></div>
        <select id="fStatus" aria-label="Lọc theo trạng thái"><option value="all">Mọi trạng thái</option><option value="ready">features / patches</option><option value="run">chỉ có mask</option><option value="warn">stale</option><option value="idle">chưa chạy</option><option value="err">thiếu nguồn</option></select>
        <select id="fFlow" aria-label="Lọc theo nguồn"><option value="all">Mọi nguồn</option><option value="present">Có trên máy</option><option value="missing">Không tìm thấy</option><option value="unknown">Không có cột path</option></select>
        <select id="fKind" aria-label="Lọc theo định dạng"></select>
        <button class="btn sm" id="saveView">Lưu view</button>
      </div>
      <div class="savedviews" id="savedViews"></div>
      <div class="tablewrap">
        <table id="cohTable">
          <thead><tr>
            <th style="width:30px" data-k="ord" title="Thứ tự manifest / kéo-thả"></th>
            <th style="width:34px"><button class="cbx" id="selAll" aria-label="Chọn tất cả">${SVG_CHECK}</button></th>
            <th data-k="sid">slide_id <span class="ar">▲</span></th>
            <th data-k="src">source <span class="ar">▲</span></th>
            <th data-k="fmt">kind <span class="ar">▲</span></th>
            <th data-k="w">level-0 <span class="ar">▲</span></th>
            <th data-k="mpp">µm/px <span class="ar">▲</span></th>
            <th data-k="cohort">cohort <span class="ar">▲</span></th>
            <th data-k="tissue">tissue <span class="ar">▲</span></th>
            <th data-k="patches">patches <span class="ar">▲</span></th>
            <th data-k="status">status <span class="ar">▲</span></th>
          </tr></thead>
          <tbody id="cohBody"></tbody>
        </table>
      </div>
      <div class="toolbar" id="cohPager" style="margin-top:10px;margin-bottom:0"></div>
      <div id="cohEmpty" class="empty hidden">
        <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#7E75A3" stroke-width="1.5"><circle cx="11" cy="11" r="7"/><path d="M20 20l-4-4"/></svg>
        <h4 id="cohEmptyT">Không có slide nào khớp bộ lọc</h4><p id="cohEmptyP">Thử xoá từ khoá hoặc chọn “Mọi trạng thái”.</p>
      </div>
      <div class="bulkbar hidden" id="bulkBar">
        <b id="bulkN">0</b> slide đã chọn
        <button class="btn sm" id="bulkQueue">Đưa vào hàng đợi</button>
        <button class="btn sm" id="bulkCohort" disabled title="Không có API/CLI sửa bản ghi cohort trong source">Đổi cohort</button>
        <button class="btn sm" id="bulkRun">Chạy 01→02→03</button>
        <button class="btn sm" id="bulkCsv">Tải CSV đã chọn</button>
        <button class="btn sm danger" id="bulkDel" disabled title="Không có API/CLI xoá bản ghi trong source">Xoá</button>
        <button class="btn sm ghost" id="bulkClear" style="margin-left:auto">Bỏ chọn</button>
      </div>
    </section>

    <section class="view" id="view-runs">
      <div class="stagebar"><div class="title">Pipeline runner</div><span class="tag c">process supervisor</span><span class="tag" id="queueTag">hàng đợi: 0</span>
        <div style="margin-left:auto;display:flex;gap:7px;flex-wrap:wrap"><button class="btn sm" id="impBtn2">Nạp input…</button><button class="btn sm" id="retryBtn">Chạy lại job lỗi</button><button class="btn sm" id="clearLog">Xoá log</button><button class="btn primary sm" id="runBtn2">Chạy hàng đợi</button></div>
      </div>
      <div class="runs">
        <div class="panel">
          <div class="panel-h"><h3>Stage</h3><span class="sub">scripts/</span></div>
          <div class="panel-b"><div class="presets" id="presets"></div><div id="stageList" style="display:flex;flex-direction:column;gap:3px"></div></div>
          <div class="panel-h" style="border-top:1px solid var(--line)"><h3>Tuỳ chọn CLI</h3><span class="sub">từ catalog</span></div>
          <div class="panel-b" id="cliForms"></div>
        </div>

        <div style="display:flex;flex-direction:column;gap:14px;min-width:0">
          <div class="panel">
            <div class="panel-h"><h3>Job</h3><span class="sub" id="jobSub">chưa chạy</span><div class="right"><span class="tag g" id="jobOk">0 done</span><span class="tag r" id="jobErr">0 failed</span></div></div>
            <div class="panel-b">
              <div class="progline" style="margin-bottom:10px"><i id="runProg" style="width:0%"></i></div>
              <div class="jobs" id="jobList"></div>
              <div class="exitcodes" style="margin-top:11px" id="exitCodes"></div>
            </div>
          </div>
          <div class="panel">
            <div class="panel-h"><h3>Console</h3><span class="sub" id="logCount">0 dòng</span>
              <div class="right">
                <div class="seg" id="logFilter" style="padding:2px"><button data-v="all" class="on">all</button><button data-v="WARN">warn</button><button data-v="ERROR">error</button><button data-v="QC">qc</button></div>
                <button class="btn sm ghost" id="dlLog">tải log</button>
              </div>
            </div>
            <div class="panel-b"><div class="log" id="log"></div>
              <div class="note">Console ghi sự kiện GUI quan sát được: lệnh đã che (CMD), chuyển trạng thái job do JobManager báo, mã thoát và lỗi đã redact. Log thô của engine không được hiển thị.</div>
            </div>
          </div>
        </div>

        <div class="panel artcol">
          <div class="panel-h"><h3>Artifacts</h3><span class="sub" id="artCount">0</span><div class="right"><button class="btn sm ghost" id="refreshArt">làm mới</button></div></div>
          <div class="panel-b"><div class="tree" id="artTree"><div class="empty" style="padding:18px;font-size:12px">Chưa đọc artifact.</div></div></div>
        </div>
      </div>
    </section>

    <section class="view" id="view-features">
      <div class="stagebar"><div class="title">Feature &amp; bank scoring</div><span class="tag h" id="encTag">—</span>
        <div style="margin-left:auto;display:flex;gap:7px;flex-wrap:wrap"><button class="btn sm" id="run04b">04b · re-encode VLM</button><button class="btn primary sm" id="run04">04 · trích feature</button></div>
      </div>
      <div class="panel" style="margin-bottom:14px">
        <div class="panel-b fieldrow" id="featQuick"></div>
      </div>
      <div class="feat">
        <div style="display:flex;flex-direction:column;gap:14px;min-width:0">
          <div class="panel">
            <div class="panel-h"><h3>H5 theo slide</h3><span class="sub" id="featSub">0 file</span><div class="right"><button class="btn sm ghost" id="expFeat">tải features.csv</button><button class="btn sm" id="expAllH5" title="Lưu bản sao mọi file .h5 đang liệt kê vào thư mục bạn chọn">Tải tất cả .h5…</button></div></div>
            <div class="panel-b">
              <div class="pathbar" style="margin-bottom:8px"><input id="featDir" type="text" aria-label="Thư mục feature"><button class="btn sm" id="featLoad">Đọc</button></div>
              <div style="max-height:300px;overflow:auto"><table class="ftable"><tbody id="featBody"></tbody></table></div>
              <div class="empty" id="featEmpty" style="padding:20px;font-size:12px">Chưa đọc thư mục feature. Nhập thư mục rồi bấm “Đọc” — chỉ đọc shape/dtype/chunks, không đọc payload.</div>
              <div id="expList"></div>
              <div class="note">“⤓ .h5” lưu bản sao byte-identical vào thư mục bạn chọn (giữ nguyên tên file, không ghi đè file đã có, không ghi vào data/ của pipeline). Copy chạy trong process riêng, có tiến độ.</div>
            </div>
          </div>
          <div class="panel">
            <div class="panel-h"><h3>P26 bank &amp; kNN scoring</h3><span class="sub" id="bankSub">chưa có score</span></div>
            <div class="panel-b">
              <div class="fieldrow" style="margin-bottom:10px" id="bankQuick"></div>
              <div class="pathbar" style="margin-bottom:8px"><input id="scorePath" type="text" placeholder="score .npz do P26 ghi" aria-label="Score NPZ"><button class="btn sm primary" id="scoreLoad">Xem top-k</button></div>
              <div class="promptchips" id="promptChips"></div>
              <div style="display:flex;flex-direction:column;gap:6px;margin-top:11px" id="hits"></div>
              <div class="note">Điểm P26/07: khoảng cách kNN = 1 − mean(cosine top-k) so với bank, hiệu chỉnh ECDF khi có reference. GUI chỉ đọc NPZ đã ghi và sắp xếp top-k; không tính lại điểm.</div>
            </div>
          </div>
        </div>
        <div class="panel">
          <div class="panel-h"><h3>Không gian embedding</h3><span class="sub" id="scatSub">không khả dụng</span><div class="right"><button class="btn sm ghost" id="scatPng" disabled>tải PNG</button></div></div>
          <div class="panel-b">
            <div class="scatterwrap"><canvas id="scatter"></canvas><div class="na">Source hiện tại không có stage chiếu embedding 2D<br>(UMAP/PCA thuộc các stage 05–14 chưa có).<br><br>GUI không tự chiếu feature để tránh tạo kết quả khoa học mới.</div></div>
            <div class="legend" id="scatLegend"></div>
            <div class="note">Mỗi encoder có một không gian riêng — đổi backbone là đổi không gian, toạ độ không so sánh chéo được. Panel chỉ vẽ khi có artifact embedding thật.</div>
          </div>
        </div>
      </div>
    </section>

    <section class="view" id="view-config">
      <div class="stagebar"><div class="title">Cấu hình YAML</div><span class="tag" id="cfgTag">configs/</span>
        <div style="margin-left:auto;display:flex;gap:7px;flex-wrap:wrap"><button class="btn sm" id="cfgOpen">Mở</button><button class="btn primary sm" id="cfgSave">Kiểm tra &amp; lưu</button></div>
      </div>
      <div class="cfggrid">
        <div class="panel"><div class="panel-h"><h3>Nội dung YAML</h3><span class="sub" id="cfgSub">—</span></div>
          <div class="panel-b"><div class="pathbar" style="margin-bottom:8px"><input id="cfgPath" type="text" aria-label="File cấu hình"></div>
            <textarea id="cfgText" class="cfg-text" spellcheck="false" aria-label="Nội dung YAML"></textarea><div class="err hidden" id="cfgErr"></div></div></div>
        <div class="panel"><div class="panel-h"><h3>Lưu bản GUI</h3></div><div class="panel-b">
          <div class="field"><label>Tên file đầu ra (configs/gui*.yaml)</label><input id="cfgDest" type="text" aria-label="Tên file YAML đầu ra"></div>
          <div class="note">Đọc bằng loader canonical <span class="mono">src/utils/config.py</span>. Chỉ lưu bản riêng <span class="mono">configs/gui*.yaml</span> sau khi validate, ghi atomic (.tmp → os.replace); không ghi đè cấu hình nguồn. Chọn file này ở trường --config của stage hỗ trợ.</div>
          <p class="sect-t" style="margin-top:14px">Stage nhận --config</p><div id="cfgStages" style="display:flex;gap:6px;flex-wrap:wrap"></div>
        </div></div>
      </div>
    </section>

    <section class="view" id="view-artifacts">
      <div class="stagebar"><div class="title">Duyệt artifact</div><span class="tag" id="brTag">0 mục</span><span class="tag h" id="brLabel">—</span></div>
      <div class="panel"><div class="panel-b">
        <div class="pathbar" style="margin-bottom:10px"><input id="brDir" type="text" aria-label="Thư mục"><input id="brPage" type="number" min="1" value="1" style="width:84px" aria-label="Trang"><button class="btn sm primary" id="brLoad">Đọc thư mục</button><button class="btn sm" id="brUp">↑ thư mục cha</button></div>
        <div class="tree" id="brTree" style="max-height:calc(100vh - 260px)"><div class="empty" style="padding:18px;font-size:12px">Nhập thư mục rồi bấm “Đọc thư mục”. Không quét đệ quy.</div></div>
        <div class="note">Mỗi trang tối đa 100 mục. Xem trước có giới hạn byte/dòng/pixel; HDF5 chỉ đọc tên dataset, shape, dtype, chunks và căn hàng — không đọc payload feature. Tên có thể chứa định danh được pseudonymize.</div>
      </div></div>
    </section>
  </main>
</div>

<div id="scrim"></div>
<aside id="drawer" aria-hidden="true">
  <div class="drawer-h">
    <div style="flex:1;min-width:0"><div style="font-family:var(--fm);font-size:10px;color:var(--dim);letter-spacing:1px">SLIDE DETAIL</div>
      <h3 id="dwTitle" style="margin:2px 0 0;font-family:var(--fd);font-size:16px;overflow:hidden;text-overflow:ellipsis"></h3></div>
    <button class="iconbtn" id="dwClose" aria-label="Đóng">✕</button>
  </div>
  <div class="drawer-b" id="dwBody"></div>
  <div class="drawer-f" id="dwFoot"></div>
</aside>
<div id="modal" role="dialog" aria-modal="true">
  <div class="modal-h"><h3 id="mdTitle">—</h3><button class="iconbtn" id="mdClose" style="margin-left:auto" aria-label="Đóng">✕</button></div>
  <div class="modal-b" id="mdBody"></div>
  <div class="modal-f" id="mdFoot"></div>
</div>
<div id="toasts"></div>
<div id="offScreen" class="hidden" role="alertdialog" aria-modal="true" aria-labelledby="offTitle" aria-describedby="offMsg">
  <div class="off-card"><div class="off-icon">${SVG_POWER}</div><h2 id="offTitle">—</h2><p id="offMsg"></p></div>
</div>`;

/* ---------- 0. pure utils ---------- */
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const isNum = v => typeof v === "number" && isFinite(v);
const nf = n => (isNum(n) ? Number(n).toLocaleString("vi-VN") : "—");
const bytes = n => (!isNum(n) ? "—" : n < 1024 ? n + " B" : n < 1048576 ? (n / 1024).toFixed(1) + " KB" : n < 1073741824 ? (n / 1048576).toFixed(2) + " MB" : (n / 1073741824).toFixed(2) + " GB");
const pad = (n, w) => String(n).padStart(w, "0");
const stamp = () => { const d = new Date(); return pad(d.getHours(), 2) + ":" + pad(d.getMinutes(), 2) + ":" + pad(d.getSeconds(), 2) + "." + pad(d.getMilliseconds(), 3); };
const now = () => performance.now();
const fmtDur = s => (!isNum(s) ? "—" : s < 60 ? s.toFixed(1) + " s" : s < 3600 ? (s / 60).toFixed(1) + " phút" : (s / 3600).toFixed(2) + " giờ");
const fpShort = f => String(f || "").slice(0, 12);
const fmtLabel = f => (f ? (FMT_LABEL[f] || f.toUpperCase()) : "không rõ định dạng");
const sameVal = (a, b) => JSON.stringify(a === undefined ? null : a) === JSON.stringify(b === undefined ? null : b);

function jsonHtml(value) {
  const txt = JSON.stringify(value, null, 2) || "null";
  return esc(txt)
    .replace(/&quot;([^&]*?)&quot;(\s*:)/g, '<span class="jk">"$1"</span>$2')
    .replace(/:\s*&quot;([^&]*?)&quot;/g, ': <span class="jv">"$1"</span>')
    .replace(/:\s*(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)/gi, ': <span class="jn">$1</span>')
    .replace(/:\s*(true|false|null)/g, ': <span class="jb">$1</span>');
}

function toCSV(rows, cols) {
  // SỬA (QA/SEC 2026-11-28, SEC-03): ô văn bản bắt đầu bằng = + - @ TAB CR được thêm ' ở đầu để Excel/LibreOffice
  // không chạy như công thức (CSV injection); số hợp lệ (vd. -1.5, 3e-4) giữ nguyên. Header đi qua cùng luật quote.
  const cell = v => { const s = String(v == null ? "" : v); return /^[=+\-@\t\r]/.test(s) && !/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(s) ? "'" + s : s; };
  const q = v => { const s = cell(v); return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
  return cols.map(q).join(",") + "\n" + rows.map(r => cols.map(k => q(r[k])).join(",")).join("\n") + "\n";
}

/* ---------- 1. sound (WebAudio, no assets) ---------- */
const Sound = {ctx: null, on: true, last: 0,
  init() { if (this.ctx) return; try { this.ctx = new (window.AudioContext || window.webkitAudioContext)(); } catch (e) { this.on = false; } },
  play(type) {
    if (!this.on) return; this.init(); if (!this.ctx) return;
    if (this.ctx.state === "suspended") this.ctx.resume();
    const t = this.ctx.currentTime, g = this.ctx.createGain(); g.connect(this.ctx.destination);
    const mk = (f, f2, dur, vol, wave) => { const o = this.ctx.createOscillator(); o.type = wave || "sine"; o.frequency.setValueAtTime(f, t);
      if (f2) o.frequency.exponentialRampToValueAtTime(f2, t + dur); o.connect(g); o.start(t); o.stop(t + dur + .02);
      g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(vol, t + .008); g.gain.exponentialRampToValueAtTime(.0001, t + dur); };
    if (type === "tick") mk(760, 520, .05, .035, "triangle");
    else if (type === "plip") { const n = now(); if (n - this.last < 70) return; this.last = n; mk(1180, 1620, .045, .022, "sine"); }
    else if (type === "ok") { mk(660, 660, .13, .05); setTimeout(() => { if (!this.on || !this.ctx) return; const t2 = this.ctx.currentTime, g2 = this.ctx.createGain();
      g2.connect(this.ctx.destination); const o = this.ctx.createOscillator(); o.type = "sine"; o.frequency.value = 990; o.connect(g2);
      o.start(t2); o.stop(t2 + .19); g2.gain.setValueAtTime(0, t2); g2.gain.linearRampToValueAtTime(.05, t2 + .01); g2.gain.exponentialRampToValueAtTime(.0001, t2 + .19); }, 110); }
    else if (type === "err") mk(150, 86, .28, .06, "sawtooth");
    else if (type === "sweep") mk(240, 880, .36, .045, "sine");
    else if (type === "scan") mk(420, 300, .16, .02, "triangle");
  }};

/* ---------- 2. controller ---------- */
function createController(host) {
  const root = document.createElement("div");
  root.className = "pl-app";
  root.innerHTML = TEMPLATE;
  host.appendChild(root);
  const $ = (s, r = root) => r.querySelector(s);
  const $$ = (s, r = root) => Array.from(r.querySelectorAll(s));
  const bootT = Date.now();

  const S = {
    view: "studio", data: null, comp: null,
    ui: {sound: true, q: "", status: "all", src: "all", fmt: "all", sort: {k: "ord", d: 1}, views: [], activeView: null,
      queue: [], order: [], stages: {"01": true, "02": true, "03": true, "04": false}, opts: {}, force: {}, shared: {}, limits: {},
      disp: Object.assign({}, DEF_DISP), logFilter: "all", manPath: "", featDir: "", brDir: "", cfgPath: "", cfgDest: "gui.yaml",
      scorePath: "", pageSize: 50, openForms: {}},
    sel: new Set(), page: 1,
    outbox: [], inflight: null, seq: 0, sent: new Set(),
    seenToasts: new Set(), seenReplies: new Set(), logClearedAt: 0, undo: [],
    stages: [], stageById: {}, catalogRev: null,
    cohortRev: null, rows: [], rowByTok: new Map(),
    st: null, studioKey: null, assets: null, selected: null, patch: null, wantTok: null,
    jobs: {t: 0, items: [], active: false}, events: [],
    artRev: null, brRev: null, featRev: null, hitsRev: null, cfgRev: null,
    shared: {}, sharedLabels: {}, limits: {ram_gb: 16, timeout_s: 86400}, env: {},
    // MỚI (INPUT-IMPORT): sanitized scan, per-input choices, presets waiting for their submit, .h5 exports.
    imp: null, impRev: null, impSel: {}, impInc: {}, impVerify: false, pendingPresets: {}, exports: [], lastInspectTok: null,
    off: null, offNonce: null, offTimer: 0,  // MỚI (SHUTDOWN)
  };

  /* --- persistence (UI state only; never artifacts) --- */
  // SỬA (QA/SEC 2026-11-28, SEC-08): chỉ phần không nhạy cảm của S.ui; text/repeat của form (có thể là đường dẫn)
  // và các trường MEMORY_ONLY_UI ở lại bộ nhớ. Chưa có catalog thì chưa ghi (không làm mất tuỳ chọn đã lưu).
  function persistableUi() {
    const out = {}, opts = {};
    for (const [k, v] of Object.entries(S.ui)) if (!MEMORY_ONLY_UI.includes(k) && k !== "opts") out[k] = v;
    for (const [sid, vals] of Object.entries(S.ui.opts || {})) {
      const st = S.stageById[sid]; if (!st || !vals || typeof vals !== "object") continue;
      for (const [dest, v] of Object.entries(vals)) {
        const o = st.options.find(x => x.dest === dest);
        if (o && PERSISTED_OPT_KINDS.includes(o.kind)) (opts[sid] = opts[sid] || {})[dest] = v;
      }
    }
    out.opts = opts;
    return out;
  }
  function save() { if (!S.stages.length) return; try { localStorage.setItem(LS_KEY, JSON.stringify(persistableUi())); } catch (e) { /* storage unavailable */ } }
  function load() {
    try {
      const d = JSON.parse(localStorage.getItem(LS_KEY) || "null");
      if (d && typeof d === "object") {
        Object.assign(S.ui, d);
        S.ui.disp = Object.assign({}, DEF_DISP, d.disp || {});
        S.ui.queue = Array.isArray(d.queue) ? d.queue.filter(x => typeof x === "string") : [];
        S.ui.order = Array.isArray(d.order) ? d.order : [];
        S.ui.views = Array.isArray(d.views) ? d.views : [];
        ["opts", "force", "shared", "limits", "stages", "openForms"].forEach(k => { if (!S.ui[k] || typeof S.ui[k] !== "object") S.ui[k] = {}; });
        if (!S.ui.sort || typeof S.ui.sort !== "object") S.ui.sort = {k: "ord", d: 1};
      }
    } catch (e) { /* ignore corrupt UI state */ }
  }
  load();
  Sound.on = S.ui.sound !== false;

  /* --- toasts, undo, download --- */
  function toast(msg, kind = "info", action) {
    const t = document.createElement("div"); t.className = "toast " + kind;
    t.innerHTML = `<div class="ic">${kind === "ok" ? "✓" : kind === "err" ? "!" : "i"}</div><div style="flex:1;min-width:0">${esc(msg)}</div>`;
    const close = () => { if (!t.isConnected) return; t.classList.add("out"); setTimeout(() => t.remove(), 260); };
    if (action) { const b = document.createElement("button"); b.className = "btn sm"; b.textContent = action.label; b.onclick = () => { action.fn(); close(); }; t.appendChild(b); }
    $("#toasts").appendChild(t);
    const timer = setTimeout(close, action ? 8000 : 3400);
    t.addEventListener("click", e => { if (e.target === t) { clearTimeout(timer); close(); } });
  }
  function pushUndo(label, fn) { S.undo.push({label, fn}); if (S.undo.length > 25) S.undo.shift(); }
  function doUndo() { const u = S.undo.pop(); if (!u) { toast("Không còn gì để hoàn tác", "info"); return; } u.fn(); save(); renderAll(); toast("Đã hoàn tác: " + u.label, "ok"); }
  function download(name, data, mime) {
    let url, revoke = false;
    if (typeof data === "string" && data.startsWith("data:")) url = data;
    else { url = URL.createObjectURL(new Blob([data], {type: mime || "text/plain;charset=utf-8"})); revoke = true; }
    const a = document.createElement("a"); a.href = url; a.download = name; root.appendChild(a); a.click(); a.remove();
    if (revoke) setTimeout(() => URL.revokeObjectURL(url), 4000);
  }

  /* --- bridge to Python: one action in flight, the rest queued --- */
  // MỚI (INPUT-IMPORT): action types an older Python bridge does not know (payload without "actions").
  const NEW_ACTIONS = new Set(["import_scan", "import_submit", "import_clear", "export_h5", "export_cancel",
    "shutdown"]);  // SỬA (SHUTDOWN)
  function serverCan(type) { const a = S.data && S.data.actions; return Array.isArray(a) ? a.includes(type) : !NEW_ACTIONS.has(type); }
  function needRestart(what) {
    openModal("Cần khởi động lại GUI", `<p style="font-size:13px;color:var(--muted);margin:0 0 10px">${esc(what)} cần phiên bản Python mới của GUI, nhưng process GUI đang chạy vẫn dùng code đã nạp lúc khởi động.</p>
      <div class="note">Đóng GUI (Ctrl+C trong terminal đang chạy <span class="mono">scripts/run_gui.py</span>, hoặc đóng cửa sổ PatchLab) rồi chạy lại lệnh đó. Hàng đợi job, artifact và tuỳ chọn giao diện không bị mất.</div>`,
      [{label: "Đã hiểu", cls: "btn primary", fn: closeModal}]);
    Sound.play("err");
  }
  function send(type, payload, opts) {
    if (!serverCan(type)) { needRestart("Thao tác này"); return null; }
    const nonce = Date.now().toString(36) + "-" + (++S.seq);
    const msg = Object.assign({type, nonce}, payload || {});
    S.sent.add(nonce);
    // SỬA (INPUT-IMPORT): a native dialog or an import scan may legitimately take minutes.
    S.outbox.push({msg, btn: opts && opts.btn, wait: (opts && opts.timeoutMs) || 60000});
    pump();
    return nonce;
  }
  /* MỚI (INPUT-IMPORT): pywebview js_api of the desktop window (absent in a plain browser). */
  function desktopApi() { const a = window.pywebview && window.pywebview.api; return a && typeof a.pick === "function" ? a : null; }
  function dialogMode() { return desktopApi() ? "desktop" : S.env.tk ? "tk" : "none"; }
  function pump() {
    if (S.inflight || !S.outbox.length || !S.comp) return;
    const item = S.outbox.shift();
    S.inflight = Object.assign(item, {t: now()});
    if (item.btn) item.btn.classList.add("busy");
    try { S.comp.setTriggerValue("action", item.msg); }
    catch (e) { if (item.btn) item.btn.classList.remove("busy"); S.inflight = null; toast("Không gửi được thao tác tới Python", "err"); }
  }
  function settle(ack) {
    if (S.inflight && ack === S.inflight.msg.nonce) {
      if (S.inflight.btn) S.inflight.btn.classList.remove("busy");
      S.inflight = null; pump();
    }
  }

  /* --- catalog helpers --- */
  const optSpec = (sid, dest) => { const st = S.stageById[sid]; return st ? st.options.find(o => o.dest === dest) : null; };
  function optVal(sid, dest) {
    const o = S.ui.opts[sid];
    if (o && Object.prototype.hasOwnProperty.call(o, dest)) return o[dest];
    const sp = optSpec(sid, dest); return sp ? sp.default : undefined;
  }
  function setOpt(sid, dest, v, silent) {
    const sp = optSpec(sid, dest); if (!sp) return;
    S.ui.opts[sid] = S.ui.opts[sid] || {};
    if (sameVal(v, sp.default)) delete S.ui.opts[sid][dest]; else S.ui.opts[sid][dest] = v;
    save();
    if (!silent) syncBoundControls();
  }
  const stageCode = id => (id === "bank" ? "P26" : id === "cpp" ? "C++" : id);
  function stageOfScript(stem) {
    if (!stem) return null;
    const st = S.stages.find(s => s.script === stem || s.script === stem + ".py");
    return st ? st.id : null;
  }
  const sharedVal = k => (S.ui.shared[k] != null && S.ui.shared[k] !== "" ? S.ui.shared[k] : (S.shared[k] || ""));
  function currentShared() { const o = {}; Object.keys(S.shared).forEach(k => { o[k] = sharedVal(k); }); return o; }

  /* ---------- 3. data intake ---------- */
  function update(component) {
    S.comp = component;
    const d = component.data || {};
    const first = !S.data;
    S.data = d;
    if (d.env) S.env = d.env;
    if (S.env.stale_code && !S.staleShown) {  // MỚI (INPUT-IMPORT): code on disk is newer than this process
      S.staleShown = true;
      toast("Mã GUI trên đĩa đã được cập nhật — khởi động lại GUI để dùng bản mới", "info", {label: "Cách làm", fn: () => needRestart("Bản cập nhật")});
    }
    if (d.shared) { S.shared = d.shared.defaults || {}; S.sharedLabels = d.shared.labels || {}; }
    if (d.limits) S.limits = d.limits;
    if (d.catalog && d.catalog.rev !== S.catalogRev) setCatalog(d.catalog);
    if (first) boot(d);
    if (d.cohort && d.cohort.rev !== S.cohortRev) setCohort(d.cohort);
    setStudio(d.studio || null);
    if (d.jobs && (d.jobs.t || 0) >= (S.jobs.t || 0)) { S.jobs = d.jobs; watchImportJob(); }
    if (Array.isArray(d.events)) S.events = d.events;
    if (d.artifacts && d.artifacts.rev !== S.artRev) { S.artRev = d.artifacts.rev; S.art = d.artifacts; }
    if (d.browser !== undefined && (d.browser ? d.browser.rev : null) !== S.brRev) { S.brRev = d.browser ? d.browser.rev : null; S.browser = d.browser; }
    if (d.features !== undefined && (d.features ? d.features.rev : null) !== S.featRev) { S.featRev = d.features ? d.features.rev : null; S.features = d.features; }
    if (d.hits !== undefined && (d.hits ? d.hits.rev : null) !== S.hitsRev) { S.hitsRev = d.hits ? d.hits.rev : null; S.hits = d.hits; }
    if (d.config && d.config.rev !== S.cfgRev) { S.cfgRev = d.config.rev; S.config = d.config; applyConfig(); }
    if (d.import !== undefined && (d.import ? d.import.rev : null) !== S.impRev) setImport(d.import);  // MỚI (INPUT-IMPORT)
    if (Array.isArray(d.exports)) S.exports = d.exports;
    (d.toasts || []).forEach(t => {
      if (S.seenToasts.has(t.id)) return; S.seenToasts.add(t.id);
      if (isNum(t.at) && t.at < bootT - 2000) return;
      toast(t.msg, t.kind || "info", t.view ? {label: "Xem " + (VIEW_LABELS[t.view] || t.view), fn: () => setView(t.view)} : null);
      if (t.sound) Sound.play(t.sound);
    });
    if (d.reply && d.reply.nonce && S.sent.has(d.reply.nonce) && !S.seenReplies.has(d.reply.nonce)) {
      S.seenReplies.add(d.reply.nonce); handleReply(d.reply);
    }
    settle(d.ack);
    renderAll();
  }
  function onFeed(detail) {
    if (!detail || !root.isConnected) return;
    if (detail.jobs && (detail.jobs.t || 0) >= (S.jobs.t || 0)) S.jobs = detail.jobs;
    if (Array.isArray(detail.events)) S.events = detail.events;
    if (Array.isArray(detail.exports)) { S.exports = detail.exports; if (S.view === "features") renderExports(); }
    watchImportJob();
    renderRunPill(); if (S.view === "runs") { renderJobs(); renderLog(); }
  }
  function boot(d) {
    if (!S.ui.manPath) S.ui.manPath = (d.cohort && d.cohort.path) || S.shared.slide_manifest || "data/manifests/slides.csv";
    if (!S.ui.featDir) S.ui.featDir = S.shared.feature_dir || "data/features";
    if (!S.ui.brDir) S.ui.brDir = "data";
    if (!S.ui.cfgPath) S.ui.cfgPath = (d.config && d.config.path) || "configs/default.yaml";
    $("#manPath").value = S.ui.manPath; $("#featDir").value = S.ui.featDir; $("#brDir").value = S.ui.brDir;
    $("#cfgPath").value = S.ui.cfgPath; $("#cfgDest").value = S.ui.cfgDest || "gui.yaml"; $("#scorePath").value = S.ui.scorePath || "";
    $("#cohSearch").value = S.ui.q; $("#railSearch").value = S.ui.q;
    $("#fStatus").value = S.ui.status; $("#fFlow").value = S.ui.src;
    $("#soundBtn").classList.toggle("on", Sound.on); $("#soundBtn").title = "Âm thanh: " + (Sound.on ? "BẬT" : "TẮT");
    const loadedPath = d.cohort && d.cohort.path;
    const sharedChanged = Object.keys(S.ui.shared || {}).some(k => S.ui.shared[k] && S.ui.shared[k] !== S.shared[k]);
    if (S.ui.manPath && (S.ui.manPath !== loadedPath || sharedChanged)) send("load_manifest", {path: S.ui.manPath, shared: currentShared()});
  }
  function setCatalog(cat) {
    S.catalogRev = cat.rev; S.stages = cat.stages || []; S.stageById = {};
    S.stages.forEach(s => { S.stageById[s.id] = s; });
    buildStageList(); buildStudioControls(); buildFeatureQuick(); buildBankQuick();
    $("#cfgStages").innerHTML = S.stages.filter(s => s.has_config).map(s => `<span class="tag h">${esc(stageCode(s.id))} · ${esc(s.script)}</span>`).join("") || '<span class="hint">Không có.</span>';
    save();  // MỚI (SEC-08): viết lại ngay bản lưu cũ (có thể còn đường dẫn thô) theo luật mới khi đã có catalog
  }
  function setCohort(c) {
    S.cohortRev = c.rev; S.cohort = c; S.rows = c.rows || []; S.rowByTok = new Map(S.rows.map(r => [r.tok, r]));
    const valid = new Set(S.rows.map(r => r.tok));
    S.sel.forEach(t => { if (!valid.has(t)) S.sel.delete(t); });
    if (c.status === "loaded") {
      const before = S.ui.queue.length; S.ui.queue = S.ui.queue.filter(t => valid.has(t));
      if (before !== S.ui.queue.length) { save(); toast(`Bỏ ${before - S.ui.queue.length} mục hàng đợi không còn trong manifest`, "info"); }
    }
    if (c.path && $("#manPath") !== host.activeElement) { S.ui.manPath = c.path; }
    const kinds = Array.from(new Set(S.rows.map(r => r.fmt || ""))).sort();
    $("#fKind").innerHTML = `<option value="all">Mọi kind</option>` + kinds.map(k => `<option value="${esc(k)}">${esc(k ? fmtLabel(k) : "không rõ")}</option>`).join("");
    $("#fKind").value = kinds.includes(S.ui.fmt) ? S.ui.fmt : "all";
    S.page = 1;
  }

  /* ---------- 4. replies from Python ---------- */
  function handleReply(r) {
    if (r.nonce && r.nonce === S.offNonce && r.kind !== "shutdown") hideOff();  // MỚI (SHUTDOWN): refused → page stays usable
    if (r.kind === "shutdown") { showOff("stopping"); probeUntilDown(); return; }  // MỚI (SHUTDOWN)
    if (r.kind === "preview") { if (r.preset) S.pendingPresets[r.id] = r.preset; return showPreview(r); }
    if (r.kind === "error") { Sound.play("err"); if (r.modal) openModal(r.title || "Không thực hiện được", `<div class="err" style="font-size:12px">${esc(r.error)}</div>`, [{label: "Đóng", cls: "btn", fn: closeModal}]); else toast(r.error, "err"); return; }
    if (r.kind === "patch") { S.patch = r; renderInspector(); return; }
    if (r.kind === "download") { if (r.data) { download(r.name, r.data, r.mime); Sound.play("ok"); toast("Đã tải " + r.name, "ok"); } return; }
    if (r.kind === "inspect") return showInspect(r);
    if (r.kind === "submitted") { closeModal(); Sound.play("sweep"); if (r.preset) applyImportPreset(r.preset, r.id); return; }
    // MỚI (INPUT-IMPORT)
    if (r.kind === "import") { openImport(); Sound.play("scan"); return; }
    if (r.kind === "import_cancel") { toast("Không chọn input nào", "info"); return; }
    if (r.kind === "export_cancel") { toast("Không chọn thư mục lưu", "info"); return; }
    if (r.kind === "export_started") { if (S.view === "features") renderExports(); return; }
  }

  /* ---------- 5. modal / drawer ---------- */
  function openModal(title, body, actions, wide) {
    $("#mdTitle").textContent = title; $("#mdBody").innerHTML = body;
    $("#modal").classList.toggle("wide", !!wide);
    const f = $("#mdFoot"); f.innerHTML = "";
    (actions || [{label: "Đóng", cls: "btn", fn: closeModal}]).forEach(a => {
      const b = document.createElement("button"); b.className = a.cls || "btn"; b.textContent = a.label; b.onclick = () => a.fn(b);
      if (a.disabled) b.disabled = true; if (a.title) b.title = a.title; f.appendChild(b); });
    $("#modal").classList.add("on"); $("#scrim").classList.add("on");
    const inp = $("#mdBody input,#mdBody select,#mdBody textarea"); if (inp) setTimeout(() => inp.focus(), 80);
  }
  function closeModal() { $("#modal").classList.remove("on"); if (!$("#drawer").classList.contains("on")) $("#scrim").classList.remove("on"); }
  function closeDrawer() { $("#drawer").classList.remove("on"); $("#drawer").setAttribute("aria-hidden", "true"); if (!$("#modal").classList.contains("on")) $("#scrim").classList.remove("on"); }
  $("#mdClose").onclick = closeModal; $("#dwClose").onclick = closeDrawer;
  $("#scrim").onclick = () => { closeModal(); closeDrawer(); };

  function showPreview(r) {
    const steps = r.commands.map((c, i) => `<div class="sect-t" style="margin:10px 0 6px">Bước ${i + 1} · ${esc(stageCode(r.steps[i] || ""))}</div><div class="cmd"><span class="s">$</span> ${esc(c)}</div>`).join("")
      + (r.more ? `<div class="hint" style="margin-top:4px">… và ${nf(r.more)} lệnh cùng dạng nữa (mỗi lệnh một input hoặc một lô).</div>` : "");
    const notes = (r.notes || []).map(n => `<div class="note" style="margin-top:6px">${esc(n)}</div>`).join("")
      + (r.preset ? `<div class="note" style="margin-top:6px;border-left-color:var(--cyan)">Sau khi tạo job, tab Runs tự chọn ${esc(presetText(r.preset.primary, r.preset.roots))}.</div>` : "");
    openModal(r.title || "Xem lệnh trước khi chạy",
      `<div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px"><span class="tag h">${esc(r.label)}</span><span class="tag">${r.commands.length + (r.more || 0)} lệnh</span><span class="tag a">${esc(r.ram_gb)} GB RAM · ${esc(r.timeout_s)} s/lệnh</span></div>
       <div class="hint" style="margin-bottom:4px">Tên định danh và đường dẫn trong bản xem đã được che. Job nhận đúng giá trị đã nhập; mỗi lệnh chạy trong process riêng do supervisor giám sát.</div>
       ${steps}${notes}`,
      [{label: "Huỷ", cls: "btn", fn: closeModal},
       {label: "Chạy job", cls: "btn primary", fn: b => send("submit", {preview: r.id}, {btn: b})}], true);
    Sound.play("scan");
  }
  function previewBody(p) {
    if (!p) return '<div class="hint">Không có nội dung.</div>';
    let body = "";
    const meta = p.metadata || {};
    const metaRest = Object.assign({}, meta); delete metaRest.content;
    if (Object.keys(metaRest).length) body += `<div class="jsonview" style="max-height:20vh;margin-bottom:10px">${jsonHtml(metaRest)}</div>`;
    if (meta.content !== undefined) body += `<div class="jsonview">${jsonHtml(meta.content)}</div>`;
    if (Array.isArray(p.datasets)) body += `<p class="sect-t" style="margin-top:10px">Datasets (không đọc payload)</p><div class="csvwrap"><table><thead><tr><th>key</th><th>shape</th><th>dtype</th><th>chunks</th></tr></thead><tbody>${p.datasets.map(x => `<tr><td>${esc(x.key)}</td><td>${esc(JSON.stringify(x.shape))}</td><td>${esc(x.dtype)}</td><td>${esc(JSON.stringify(x.chunks))}</td></tr>`).join("")}</tbody></table></div>`;
    if (Array.isArray(p.rows)) {
      const cols = p.rows.length ? Object.keys(p.rows[0]) : [];
      body += `<div style="font-size:11.5px;color:var(--muted);margin:8px 0">${nf(p.rows.length)} dòng đầu · định danh đã pseudonymize</div><div class="csvwrap"><table><thead><tr>${cols.map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${p.rows.map(r => `<tr>${cols.map(c => `<td>${esc(typeof r[c] === "object" ? JSON.stringify(r[c]) : r[c])}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
    }
    if (p.text != null) body += `<div class="jsonview">${esc(p.text)}</div>`;
    if (p.image) body += `<div style="text-align:center;background:#0B0916;border-radius:12px;padding:12px;margin-top:10px"><img src="${p.image}" alt="preview" style="max-width:100%;max-height:46vh;border-radius:8px"></div>`;
    if (p.message) body += `<div class="note">${esc(p.message)}</div>`;
    return body || '<div class="hint">Chỉ có metadata cho định dạng này.</div>';
  }
  function showInspect(r) {
    const tok = S.lastInspectTok, h5 = r.kind_label === "h5" && tok;  // SỬA (INPUT-IMPORT): save a copy of an H5
    openModal(r.title || "Artifact", (r.kind_label ? `<div style="display:flex;gap:6px;margin-bottom:10px"><span class="tag h">${esc(r.kind_label)}</span>${r.size != null ? `<span class="tag">${bytes(r.size)}</span>` : ""}</div>` : "") + previewBody(r.preview),
      [...(h5 ? [{label: "⤓ Lưu bản sao .h5…", cls: "btn", fn: b => exportH5({tok}, b)}] : []), {label: "Đóng", cls: "btn", fn: closeModal}], true);
  }

  /* ---------- 6. views ---------- */
  function setView(v) {
    if (!VIEWS.includes(v)) return;
    S.view = v;
    $$(".view").forEach(x => x.classList.toggle("on", x.id === "view-" + v));
    $$(".tab").forEach(t => t.classList.toggle("on", t.dataset.view === v));
    if (v === "studio") { resizeCanvas(); view.dirty = true; }
    renderView();
  }
  $("#tabs").onclick = e => { const b = e.target.closest("[data-view]"); if (!b) return; setView(b.dataset.view); Sound.play("tick"); };
  function renderView() {
    if (S.view === "studio") renderStudio();
    else if (S.view === "cohort") renderCohort();
    else if (S.view === "runs") renderRuns();
    else if (S.view === "features") renderFeatures();
    else if (S.view === "config") renderConfig();
    else if (S.view === "artifacts") renderBrowser();
  }
  function renderAll() { renderRail(); renderRunPill(); renderView(); }

  /* ---------- 7. rail ---------- */
  function rowMatches(r, q) {
    if (!q) return true;
    const hay = [r.sid, r.fmt, fmtLabel(r.fmt), r.cohort, r.label, ...(Object.values(r.meta || {}))].join(" ").toLowerCase();
    return hay.includes(q);
  }
  function renderRail() {
    const q = (S.ui.q || "").toLowerCase(), list = $("#railList");
    const items = orderedRows().filter(r => rowMatches(r, q));
    $("#railCount").textContent = items.length + "/" + S.rows.length;
    const c = S.cohort;
    if (!S.rows.length) {
      list.innerHTML = `<div class="rail-empty">${c && c.status === "error" ? "Không đọc được manifest.<br>" + esc(c.error || "") : "Chưa có manifest.<br>Mở tab Cohort để tải slides.csv."}</div>`;
    } else {
      const shown = items.slice(0, 400);
      list.innerHTML = shown.map(r => {
        const active = S.st && S.st.tok === r.tok || S.wantTok === r.tok;
        const inQ = S.ui.queue.includes(r.tok);
        return `<button class="slidecard${active ? " on" : ""}" data-tok="${esc(r.tok)}">
          ${r.img ? `<img class="thumb" src="${r.img}" alt="">` : `<div class="thumb none">${r.mask ? "mask" : "…"}</div>`}
          <div style="min-width:0"><div class="nm">${esc(r.sid)}</div>
          <div class="mt"><i class="sdot ${r.cls === "ready" ? "ok" : r.cls === "warn" ? "warn" : r.cls === "err" ? "err" : r.cls === "run" ? "run" : ""}"></i>${esc(fmtLabel(r.fmt))}${r.present === false ? " · thiếu nguồn" : ""}</div></div>
          <span class="qmark ${inQ ? "on" : ""}" title="Hàng đợi">${inQ ? "✓" : "+"}</span></button>`;
      }).join("") + (items.length > shown.length ? `<div class="rail-empty">+${nf(items.length - shown.length)} slide — lọc ở Cohort</div>` : "");
    }
    const st = (c && c.stats) || {};
    $("#statWsi").textContent = nf(st.rows || 0);
    $("#statMask").textContent = nf(st.masks || 0);
    $("#statPatches").textContent = nf(st.patches || 0);
  }
  $("#railList").onclick = e => {
    const b = e.target.closest("[data-tok]"); if (!b) return;
    const tok = b.dataset.tok;
    if (e.target.classList.contains("qmark")) { toggleQueue(tok); return; }
    selectSlide(tok);
  };
  function toggleQueue(tok) {
    const i = S.ui.queue.indexOf(tok);
    if (i >= 0) S.ui.queue.splice(i, 1); else S.ui.queue.push(tok);
    Sound.play("tick"); save(); renderRail(); if (S.view === "runs") renderRuns(); if (S.view === "cohort") renderCohort();
  }
  function selectSlide(tok, opts) {
    if (!S.rowByTok.has(tok)) return;
    S.wantTok = tok; S.patch = null; S.selected = null;
    $("#stBusy").classList.remove("hidden");
    send("select", {tok, refresh: !!(opts && opts.refresh), shared: currentShared()});
    Sound.play("tick"); renderRail();
  }

  /* ---------- 8. studio viewport ---------- */
  const cv = $("#slideCanvas"), ctx = cv.getContext("2d");
  const scene = document.createElement("canvas"); const sctx = scene.getContext("2d");
  const view = {zoom: 1, px: 0, py: 0, fit: 1, dirty: true, reveal: 1, hover: null, scan: -1, dpr: 1};
  function resizeCanvas() {
    const r = cv.parentElement.getBoundingClientRect();
    view.dpr = Math.min(2, window.devicePixelRatio || 1);
    cv.width = Math.max(2, Math.round(r.width * view.dpr)); cv.height = Math.max(2, Math.round(r.height * view.dpr));
    view.dirty = true;
  }
  function loadImage(src) { return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; }); }
  function setStudio(st) {
    if (!st) {
      if (S.st) { S.st = null; S.studioKey = null; S.assets = null; S.patch = null; view.dirty = true; }
      if (!S.inflight || S.inflight.msg.type !== "select") $("#stBusy").classList.add("hidden");
      return;
    }
    if (st.key === S.studioKey) return;
    const sameSlide = S.st && S.st.tok === st.tok;
    S.st = st; S.studioKey = st.key; S.wantTok = null;
    if (!sameSlide) { S.patch = null; S.selected = null; resetView(); }
    buildPatchIndex(st);
    S.assets = null; view.dirty = true;
    $("#stBusy").classList.remove("hidden");
    loadStudioAssets(st).then(a => {
      if (S.studioKey !== st.key) return;
      S.assets = a; view.reveal = sameSlide ? 1 : 0; view.dirty = true;
      if (!sameSlide && (st.patches && st.patches.n)) view.scan = 0;
      $("#stBusy").classList.add("hidden");
      renderStudio();
    }).catch(() => { if (S.studioKey === st.key) { S.assets = {}; $("#stBusy").classList.add("hidden"); toast("Không giải mã được ảnh preview", "err"); } });
  }
  async function loadStudioAssets(st) {
    const a = {thumb: null, maskColor: null, maskEdge: null};
    if (st.thumb) a.thumb = await loadImage(st.thumb);
    if (st.mask) {
      const im = await loadImage(st.mask);
      const w = im.naturalWidth, h = im.naturalHeight;
      const c = document.createElement("canvas"); c.width = w; c.height = h;
      const g = c.getContext("2d", {willReadFrequently: true}); g.drawImage(im, 0, 0);
      const src = g.getImageData(0, 0, w, h).data;
      const col = document.createElement("canvas"); col.width = w; col.height = h;
      const edge = document.createElement("canvas"); edge.width = w; edge.height = h;
      const cg = col.getContext("2d"), eg = edge.getContext("2d");
      const cd = cg.createImageData(w, h), ed = eg.createImageData(w, h);
      const on = i => src[i * 4] > 127;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const i = y * w + x, t = on(i);
        cd.data[i * 4] = t ? 34 : 20; cd.data[i * 4 + 1] = t ? 211 : 12; cd.data[i * 4 + 2] = t ? 238 : 40; cd.data[i * 4 + 3] = t ? 120 : 70;
        if (t && x > 0 && y > 0 && x < w - 1 && y < h - 1 && (!on(i - 1) || !on(i + 1) || !on(i - w) || !on(i + w))) {
          ed.data[i * 4] = 163; ed.data[i * 4 + 1] = 230; ed.data[i * 4 + 2] = 53; ed.data[i * 4 + 3] = 235; }
      }
      cg.putImageData(cd, 0, 0); eg.putImageData(ed, 0, 0);
      a.maskColor = col; a.maskEdge = edge;
    }
    return a;
  }
  function buildPatchIndex(st) {
    S.pIndex = new Map();
    const P = st && st.patches; if (!P || !P.n) return;
    const s = P.size || 256;
    for (let i = 0; i < P.n; i++) S.pIndex.set(Math.floor(P.x[i] / s) + "," + Math.floor(P.y[i] / s), i);
  }
  function sceneDims(st) {
    const sl = st && st.slide;
    if (sl && sl.w > 0 && sl.h > 0) {
      const k = 1400 / Math.max(sl.w, sl.h);
      return [Math.max(2, Math.round(sl.w * k)), Math.max(2, Math.round(sl.h * k))];
    }
    if (S.assets && S.assets.thumb) return [S.assets.thumb.naturalWidth, S.assets.thumb.naturalHeight];
    return [0, 0];
  }
  function overlayAvail(o) {
    const st = S.st; if (!st) return o === "rgb";
    if (o === "rgb") return !!st.thumb;
    if (o === "mask") return !!st.mask;
    if (o === "ratio" || o === "patches") return !!(st.patches && st.patches.n);
    if (o === "score") return !!(st.scores && st.scores.values && st.patches && st.patches.n);
    return false;
  }
  function currentOverlay() {
    const o = S.ui.disp.overlay;
    if (overlayAvail(o)) return o;
    return ["patches", "mask", "rgb"].find(overlayAvail) || "rgb";
  }
  function renderScene() {
    const st = S.st, A = S.assets;
    const [SW, SH] = sceneDims(st);
    if (!st || !SW || !A) { scene.width = 0; view.dirty = false; return; }
    if (scene.width !== SW || scene.height !== SH) { scene.width = SW; scene.height = SH; }
    sctx.clearRect(0, 0, SW, SH);
    if (A.thumb) { sctx.imageSmoothingEnabled = true; sctx.drawImage(A.thumb, 0, 0, SW, SH); }
    else { const g = sctx.createLinearGradient(0, 0, SW, SH); g.addColorStop(0, "#FCF8FA"); g.addColorStop(1, "#F0E7EE"); sctx.fillStyle = g; sctx.fillRect(0, 0, SW, SH); }
    const ov = currentOverlay(), d = S.ui.disp;
    if (ov === "mask" && A.maskColor) { sctx.imageSmoothingEnabled = false; sctx.drawImage(A.maskColor, 0, 0, SW, SH); sctx.imageSmoothingEnabled = true; }
    if (d.contour && A.maskEdge && (ov === "mask" || ov === "patches" || ov === "ratio")) { sctx.imageSmoothingEnabled = false; sctx.drawImage(A.maskEdge, 0, 0, SW, SH); sctx.imageSmoothingEnabled = true; }
    const sl = st.slide, P = st.patches, G = st.grid;
    if (!sl || !sl.w) { view.dirty = false; return; }
    const sx = SW / sl.w, sy = SH / sl.h;
    if (d.grid && ov !== "rgb" && G && G.cols > 0 && G.rows > 0) {
      sctx.strokeStyle = "rgba(42,31,61,.20)"; sctx.lineWidth = Math.max(.4, SW / 1400); sctx.beginPath();
      for (let c = 0; c <= G.cols; c++) { const x = c * G.size * sx; sctx.moveTo(x, 0); sctx.lineTo(x, G.rows * G.size * sy); }
      for (let r = 0; r <= G.rows; r++) { const y = r * G.size * sy; sctx.moveTo(0, y); sctx.lineTo(G.cols * G.size * sx, y); }
      sctx.stroke();
    }
    if (P && P.n && (ov === "patches" || ov === "ratio" || ov === "score")) {
      const showN = Math.floor(P.n * view.reveal), size = P.size || 256;
      const sc = st.scores, buckets = [[], [], [], [], [], [], [], []];
      for (let i = 0; i < showN; i++) {
        let t;
        if (ov === "score") { const v = sc.values[i]; if (v == null) continue; t = sc.calibrated ? v : (sc.max > sc.min ? (v - sc.min) / (sc.max - sc.min) : 0); }
        else if (ov === "ratio") t = P.r[i];
        else t = clamp((P.r[i] - .15) / .7, 0, 1);
        buckets[clamp(Math.floor(t * 8), 0, 7)].push(i);
      }
      const PAL = (ov === "score" || ov === "ratio")
        ? ["#2A1F5C", "#4B3B8F", "#7B4FB0", "#C42C68", "#E8437F", "#F5A524", "#C9E265", "#A3E635"]
        : ["rgba(232,67,127,.10)", "rgba(232,67,127,.16)", "rgba(232,67,127,.22)", "rgba(232,67,127,.28)", "rgba(232,67,127,.34)", "rgba(232,67,127,.40)", "rgba(232,67,127,.46)", "rgba(232,67,127,.52)"];
      for (let b = 0; b < 8; b++) { if (!buckets[b].length) continue; sctx.fillStyle = PAL[b]; sctx.beginPath();
        for (const i of buckets[b]) sctx.rect(P.x[i] * sx, P.y[i] * sy, size * sx, size * sy); sctx.fill(); }
      sctx.strokeStyle = ov === "score" ? "rgba(20,14,40,.5)" : "rgba(158,31,81,.85)";
      sctx.lineWidth = Math.max(.5, SW / 1200); sctx.beginPath();
      for (let i = 0; i < showN; i++) sctx.rect(P.x[i] * sx, P.y[i] * sy, size * sx, size * sy); sctx.stroke();
      if (d.labels && size * sx * view.zoom * view.fit > 44) {
        sctx.fillStyle = "rgba(20,14,40,.85)"; sctx.font = `${Math.max(7, Math.min(13, size * sx * .16))}px 'JetBrains Mono',monospace`;
        for (let i = 0; i < showN; i++) sctx.fillText(String(i + 1), P.x[i] * sx + 3, P.y[i] * sy + 12);
      }
    }
    view.dirty = false;
  }
  function drawViewport() {
    const W = cv.width, H = cv.height;
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, W, H);
    const g = ctx.createLinearGradient(0, 0, W, H); g.addColorStop(0, "#FBF6F8"); g.addColorStop(1, "#E9DFE8");
    ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
    const st = S.st;
    if (!st || !scene.width) { $("#scaleTxt").textContent = "—"; return; }
    const fit = Math.min(W / scene.width, H / scene.height); view.fit = fit;
    const sc = fit * view.zoom;
    const ox = (W - scene.width * sc) / 2 + view.px * view.dpr, oy = (H - scene.height * sc) / 2 + view.py * view.dpr;
    ctx.imageSmoothingEnabled = view.zoom < 3;
    ctx.drawImage(scene, ox, oy, scene.width * sc, scene.height * sc);
    ctx.strokeStyle = "rgba(42,31,61,.35)"; ctx.lineWidth = 1; ctx.strokeRect(ox, oy, scene.width * sc, scene.height * sc);
    const sl = st.slide, P = st.patches;
    if (sl && sl.w && P) {
      const sx = scene.width / sl.w, sy = scene.height / sl.h, size = P.size || 256;
      if (view.hover != null && view.hover >= 0) { const i = view.hover;
        ctx.strokeStyle = "#22D3EE"; ctx.lineWidth = 2.2 * view.dpr;
        ctx.strokeRect(ox + P.x[i] * sx * sc, oy + P.y[i] * sy * sc, size * sx * sc, size * sy * sc);
        ctx.fillStyle = "rgba(34,211,238,.14)"; ctx.fillRect(ox + P.x[i] * sx * sc, oy + P.y[i] * sy * sc, size * sx * sc, size * sy * sc); }
      if (S.selected && S.selected.tok === st.tok && S.selected.i < P.n) { const i = S.selected.i;
        ctx.strokeStyle = "#F5A524"; ctx.lineWidth = 3 * view.dpr;
        ctx.strokeRect(ox + P.x[i] * sx * sc, oy + P.y[i] * sy * sc, size * sx * sc, size * sy * sc);
        ctx.strokeStyle = "rgba(255,255,255,.85)"; ctx.lineWidth = 1 * view.dpr;
        ctx.strokeRect(ox + P.x[i] * sx * sc - 2, oy + P.y[i] * sy * sc - 2, size * sx * sc + 4, size * sy * sc + 4); }
    }
    if (view.scan >= 0 && view.scan <= 1) {
      const y = oy + scene.height * sc * view.scan;
      const lg = ctx.createLinearGradient(0, y - 40 * view.dpr, 0, y + 8 * view.dpr);
      lg.addColorStop(0, "rgba(34,211,238,0)"); lg.addColorStop(1, "rgba(34,211,238,.42)");
      ctx.fillStyle = lg; ctx.fillRect(ox, y - 40 * view.dpr, scene.width * sc, 48 * view.dpr);
      ctx.fillStyle = "rgba(163,230,53,.9)"; ctx.fillRect(ox, y, scene.width * sc, 1.6 * view.dpr);
    }
    if (sl && sl.w) {
      const sx = scene.width / sl.w, targetPx = 90 * view.dpr, level0Px = targetPx / sc / sx, um = st.mpp || 0;
      $("#scaleTxt").textContent = (um > 0 ? (level0Px * um >= 1000 ? (level0Px * um / 1000).toFixed(2) + " mm" : Math.round(level0Px * um) + " µm") : nf(Math.round(level0Px)) + " px") + " · level-0";
    } else $("#scaleTxt").textContent = "thumbnail · không có kích thước level-0";
  }
  function screenToSlide(cx, cy) {
    const st = S.st; if (!st || !scene.width || !st.slide) return null;
    const rect = cv.getBoundingClientRect(), W = cv.width, H = cv.height, sc = view.fit * view.zoom;
    const ox = (W - scene.width * sc) / 2 + view.px * view.dpr, oy = (H - scene.height * sc) / 2 + view.py * view.dpr;
    const X = (cx - rect.left) * view.dpr, Y = (cy - rect.top) * view.dpr;
    return {x: (X - ox) / sc / scene.width * st.slide.w, y: (Y - oy) / sc / scene.height * st.slide.h};
  }
  function cellAt(cx, cy) {
    const p = screenToSlide(cx, cy), st = S.st; if (!p || !st || !st.patches) return null;
    const size = st.patches.size || 256, c = Math.floor(p.x / size), r = Math.floor(p.y / size);
    if (p.x < 0 || p.y < 0 || p.x > st.slide.w || p.y > st.slide.h) return null;
    const i = S.pIndex ? S.pIndex.get(c + "," + r) : undefined;
    return {c, r, x: c * size, y: r * size, i: i == null ? -1 : i};
  }
  let drag = null; const pointers = new Map(); let pinch = null;
  cv.addEventListener("pointerdown", e => {
    cv.setPointerCapture(e.pointerId); pointers.set(e.pointerId, {x: e.clientX, y: e.clientY});
    if (pointers.size === 2) { const [a, b] = [...pointers.values()]; pinch = {d: Math.hypot(a.x - b.x, a.y - b.y), z: view.zoom}; drag = null; return; }
    drag = {x: e.clientX, y: e.clientY, px: view.px, py: view.py, moved: 0}; cv.classList.add("grabbing");
  });
  cv.addEventListener("pointermove", e => {
    if (pointers.has(e.pointerId)) pointers.set(e.pointerId, {x: e.clientX, y: e.clientY});
    if (pinch && pointers.size === 2) { const [a, b] = [...pointers.values()]; setZoom(clamp(pinch.z * Math.hypot(a.x - b.x, a.y - b.y) / pinch.d, .4, 8)); return; }
    if (drag) { const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.moved = Math.max(drag.moved, Math.hypot(dx, dy)); view.px = drag.px + dx; view.py = drag.py + dy; $("#tip").style.opacity = 0; return; }
    const q = cellAt(e.clientX, e.clientY), st = S.st; view.hover = q && q.i >= 0 ? q.i : null;
    const tip = $("#tip");
    if (q && st) { const rect = cv.parentElement.getBoundingClientRect();
      tip.style.left = Math.min(rect.width - 190, e.clientX - rect.left + 14) + "px";
      tip.style.top = Math.max(4, e.clientY - rect.top - 40) + "px";
      const P = st.patches;
      tip.innerHTML = q.i >= 0 ? `#${q.i + 1} · x${P.x[q.i]} y${P.y[q.i]}<br>ratio <b style="color:#A3E635">${Number(P.r[q.i]).toFixed(4)}</b>${st.scores && st.scores.values[q.i] != null ? ` · score <b style="color:#F5A524">${Number(st.scores.values[q.i]).toFixed(4)}</b>` : ""}`
        : `x${q.x} y${q.y}<br><span style="color:#7E75A3">không có patch (ratio &lt; ngưỡng / ngoài mask)</span>`;
      tip.style.opacity = 1; } else tip.style.opacity = 0;
  });
  function endPointer(e) {
    pointers.delete(e.pointerId); if (pointers.size < 2) pinch = null;
    if (drag && drag.moved < 4) { const q = cellAt(e.clientX, e.clientY); if (q && q.i >= 0) { selectPatch(q.i); Sound.play("tick"); } }
    drag = null; cv.classList.remove("grabbing");
  }
  cv.addEventListener("pointerup", endPointer);
  cv.addEventListener("pointercancel", endPointer);
  cv.addEventListener("pointerleave", () => { $("#tip").style.opacity = 0; view.hover = null; });
  cv.addEventListener("wheel", e => {
    e.preventDefault();
    const before = screenToSlide(e.clientX, e.clientY);
    setZoom(clamp(view.zoom * (e.deltaY < 0 ? 1.14 : 1 / 1.14), .4, 8));
    const after = screenToSlide(e.clientX, e.clientY);
    if (before && after && S.st && S.st.slide) { const sl = S.st.slide, sc = view.fit * view.zoom;
      view.px += (after.x - before.x) / sl.w * scene.width * sc / view.dpr;
      view.py += (after.y - before.y) / sl.h * scene.height * sc / view.dpr; }
  }, {passive: false});
  cv.addEventListener("dblclick", resetView);
  function setZoom(z) { view.zoom = z; S.ui.disp.zoom = z; $("#ctlZoom").value = z; $("#vZoom").textContent = z.toFixed(2) + "×"; view.dirty = true; }
  function resetView() { setZoom(1); view.px = 0; view.py = 0; }
  $("#zoomIn").onclick = () => { setZoom(clamp(view.zoom * 1.3, .4, 8)); Sound.play("tick"); };
  $("#zoomOut").onclick = () => { setZoom(clamp(view.zoom / 1.3, .4, 8)); Sound.play("tick"); };
  $("#zoomFit").onclick = () => { resetView(); Sound.play("tick"); };
  function selectPatch(i) {
    if (!S.st) return;
    S.selected = {tok: S.st.tok, i}; S.patch = null; renderInspector();
    send("patch", {tok: S.st.tok, i});
  }
  function focusPatch(i) {
    const st = S.st; if (!st || !st.patches || i < 0 || i >= st.patches.n || !st.slide) return;
    renderScene();
    const P = st.patches, size = P.size || 256, sc = view.fit * 3;
    setZoom(3);
    view.px = -((P.x[i] + size / 2) / st.slide.w - .5) * scene.width * sc / view.dpr;
    view.py = -((P.y[i] + size / 2) / st.slide.h - .5) * scene.height * sc / view.dpr;
    if (!S.selected || S.selected.i !== i) selectPatch(i);
    setView("studio");
  }

  /* ---------- 9. studio panels ---------- */
  const metric = (k, v, s, accent) => `<div class="metric" style="--accent:${accent}"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${s}</div></div>`;
  function renderStudio() {
    const st = S.st;
    const empty = $("#lbEmpty");
    if (!st) {
      $("#stTitle").textContent = S.rows.length ? "Chọn một slide" : "—";
      ["#stDims", "#stKind"].forEach(s => { $(s).textContent = "—"; });
      $("#stMpp").textContent = "µm/px —"; $("#stFp").textContent = "fp —"; $("#stStale").classList.add("hidden");
      $("#lbMask").textContent = "mask —"; $("#lbDs").textContent = "ds —"; $("#lbThr").textContent = "otsu —";
      $("#metrics").innerHTML = ""; $("#fpBox").textContent = "generation_fp —";
      empty.classList.remove("hidden");
      empty.innerHTML = S.rows.length ? `<div><b>Chưa chọn slide</b>Chọn một slide ở rail bên trái để xem thumbnail, mask và patch đã cắt.</div>`
        : `<div><b>Cohort trống</b>Tải manifest slide ở tab Cohort (mặc định data/manifests/slides.csv).<br><button class="btn sm" data-go="cohort">Mở Cohort</button></div>`;
      renderInspector(); syncBoundControls(); return;
    }
    const mm = st.maskMeta, sl = st.slide;
    $("#stTitle").textContent = st.sid;
    $("#stDims").textContent = sl ? (sl.extent ? `≥ ${nf(sl.w)} × ${nf(sl.h)} px · từ toạ độ patch` : `${nf(sl.w)} × ${nf(sl.h)} px`) : "kích thước —";
    $("#stDims").title = sl && sl.extent ? "Chưa có sidecar 02: khung vẽ là bao của toạ độ patch thật, không phải kích thước level-0." : "";
    $("#stMpp").textContent = isNum(st.mpp) && st.mpp > 0 ? st.mpp.toFixed(4) + " µm/px" : "µm/px —";
    $("#stMpp").title = isNum(st.mpp) ? "" : "Manifest không có cột mpp; GUI không suy ra từ header TIFF.";
    $("#stKind").textContent = fmtLabel(st.fmt) + (mm && mm.backend ? " · " + mm.backend : "");
    $("#stFp").textContent = "fp " + (st.gen && st.gen.fp ? fpShort(st.gen.fp) : "—");
    $("#stStale").classList.toggle("hidden", !st.stale); $("#stStale").title = st.stale ? st.stale.reason || "" : "";
    $("#lbMask").textContent = mm ? `mask ${mm.shape[0]}×${mm.shape[1]} · space v${mm.spaceV || "?"}` : "mask —";
    $("#lbDs").textContent = mm && mm.ds ? `ds ${Number(mm.ds[0]).toFixed(2)}×${Number(mm.ds[1]).toFixed(2)}` : "ds —";
    $("#lbThr").textContent = mm && isNum(mm.otsu) ? `otsu ${mm.otsu}` : "otsu —";
    const hasImg = st.thumb || st.mask || (st.patches && st.patches.n);
    empty.classList.toggle("hidden", !!hasImg);
    if (!hasImg) empty.innerHTML = `<div><b>Chưa có thumbnail cho slide này</b>Stage 02 ghi <span class="mono">_thumb.png</span> và mask PNG vào thư mục mask.${st.present === false ? "<br>Nguồn WSI không tìm thấy trên máy này." : ""}<br>
      <button class="btn sm" data-go="run02">Chuẩn bị 01→02 cho slide này</button></div>`;
    const P = st.patches, G = st.grid;
    const kept = P ? P.total : null, total = G && !(sl && sl.extent) ? G.total : null;
    const pct = isNum(kept) && isNum(total) && total > 0 ? (kept / total * 100).toFixed(1) + "% của " + nf(total) + " ô" : (P ? "từ partial manifest" : "chưa chạy 03");
    const meanR = P && P.n ? (P.r.reduce((a, b) => a + b, 0) / P.n) : null;
    const sp = st.gen && st.gen.spatial;
    const h5 = st.h5;
    $("#metrics").innerHTML =
      metric("Patch giữ lại", nf(kept), pct, "var(--eosin-500)") +
      metric("Ô bị loại", isNum(kept) && isNum(total) ? nf(Math.max(0, total - kept)) : "—", `ratio &lt; ${st.fixed ? st.fixed.thresh : 0.25} · 03 cố định`, "var(--dim)") +
      metric("Tissue fraction", mm && isNum(mm.tissue) ? (mm.tissue * 100).toFixed(1) + "%" : "—", mm && isNum(mm.otsu) ? `ngưỡng Otsu ${mm.otsu}` : "chưa chạy 02", "var(--cyan)") +
      metric("Ratio trung bình", isNum(meanR) ? meanR.toFixed(3) : "—", P && P.truncated ? `trên ${nf(P.n)} patch đầu` : "trên patch giữ lại", "var(--acid)") +
      metric("Pruning", sp && isNum(sp.pruned_cells) ? nf(sp.pruned_cells) : (sp ? "on" : "off"), sp ? esc([sp.backend, isNum(sp.candidate_cells) ? nf(sp.candidate_cells) + " ô chạm" : ""].filter(Boolean).join(" · ") || "sidecar P20") : "không có sidecar pruning", "var(--violet)") +
      metric("Feature H5", h5 ? `${nf(h5.rows)}×${nf(h5.dim)}` : "—", h5 ? esc([h5.encoder, h5.dtype].filter(Boolean).join(" · ")) : "chưa chạy 04", "var(--amber)");
    $("#fpBox").textContent = st.gen && st.gen.fp ? "generation_fp\n" + st.gen.fp : "generation_fp —";
    $$("#ctlOverlay button").forEach(b => {
      const ok = overlayAvail(b.dataset.v); b.disabled = !ok;
      b.title = ok ? "" : b.dataset.v === "pruned" ? "Sidecar chỉ ghi số đếm pruning, không có hình học khối bị loại" : b.dataset.v === "score" ? "Chưa nạp score NPZ của P26 cho slide này (tab Features)" : "Chưa có artifact tương ứng";
      b.classList.toggle("on", b.dataset.v === currentOverlay());
    });
    ["#expCsv", "#expSheet"].forEach(s => { $(s).disabled = !(P && P.n); });
    $("#expMask").disabled = !st.mask; $("#expSide").disabled = !st.gen;
    renderInspector(); syncBoundControls();
    view.dirty = true;
  }
  root.addEventListener("click", e => {
    const go = e.target.closest("[data-go]"); if (!go) return;
    const g = go.dataset.go;
    if (g === "cohort") setView("cohort");
    if (g === "run02" && S.st) {
      if (!S.ui.queue.includes(S.st.tok)) S.ui.queue.push(S.st.tok);
      S.ui.stages = {"01": true, "02": true}; save(); setView("runs"); toast("Đã chọn 01→02 và đưa slide vào hàng đợi — kiểm tra tuỳ chọn rồi bấm “Chạy hàng đợi”", "info");
    }
  });
  function renderInspector() {
    const st = S.st, sel = S.selected, r = S.patch;
    const ok = st && sel && sel.tok === st.tok;
    $("#inspEmpty").classList.toggle("hidden", !!(ok && r && r.img));
    const img = $("#inspImg");
    if (!ok) {
      img.classList.add("hidden"); img.removeAttribute("src");
      $("#inspKv").innerHTML = ""; $("#inspSub").textContent = "chưa chọn"; $("#jpegSize").textContent = "—";
      $("#inspEmpty").textContent = "Nhấp một ô patch trên lam để xem pixel, toạ độ level-0 và chứng cứ provenance."; return;
    }
    const P = st.patches, i = sel.i;
    if (!r || r.i !== i || r.tok !== st.tok) {
      img.classList.add("hidden"); $("#inspEmpty").textContent = "Đang đọc patch JPEG…";
      $("#inspSub").textContent = "#" + (i + 1);
      $("#inspKv").innerHTML = `<dt>x, y (level-0)</dt><dd>${P.x[i]}, ${P.y[i]}</dd><dt>tissue_ratio</dt><dd>${Number(P.r[i]).toFixed(4)}</dd>`;
      return;
    }
    if (r.img) { img.src = r.img; img.classList.remove("hidden"); }
    else { img.classList.add("hidden"); $("#inspEmpty").textContent = r.error || "Không có JPEG cho patch này."; }
    $("#inspSub").textContent = r.pid;
    $("#jpegSize").textContent = isNum(r.bytes) ? bytes(r.bytes) + " · JPEG" : "—";
    const kv = [["patch_id", r.pid], ["slide_id", st.sid], ["x, y (level-0)", `${r.x}, ${r.y}`], ["level / size", `${r.level} / ${r.size}`],
      ["tissue_ratio", isNum(r.ratio) ? r.ratio.toFixed(4) : r.ratio], ["page / role", `${r.page || "—"} / ${r.role || "—"}`],
      ["path", "[Đường dẫn đã che]"], ["generation_fp", r.fp ? fpShort(r.fp) + "…" : "—"]];
    if (st.scores && st.scores.values[i] != null) kv.push(["score " + (st.scores.label || ""), Number(st.scores.values[i]).toFixed(4)]);
    $("#inspKv").innerHTML = kv.map(([k, v]) => `<dt>${esc(k)}</dt><dd title="${esc(v)}">${esc(v)}</dd>`).join("");
  }
  $("#inspCopy").onclick = () => {
    const r = S.patch; if (!r) { toast("Chưa chọn patch", "err"); return; }
    const done = () => toast("Đã copy " + r.pid + " (pseudonym)", "ok");
    if (navigator.clipboard) navigator.clipboard.writeText(r.pid).then(done, () => toast(r.pid, "info")); else toast(r.pid, "info");
  };
  $("#inspZoom").onclick = () => { if (!S.selected) { toast("Chưa chọn patch", "err"); return; } focusPatch(S.selected.i); };
  $("#inspJpeg").onclick = () => {
    const r = S.patch; if (!r || !r.img) { toast("Chưa có JPEG của patch", "err"); return; }
    download(r.pid + ".jpg", r.img, "image/jpeg"); Sound.play("ok"); toast("Đã tải JPEG gốc của patch", "ok");
  };
  $("#inspProv").onclick = () => {
    const r = S.patch; if (!r) { toast("Chưa chọn patch", "err"); return; }
    if (!r.prov) { toast("Patch này không có .prov.json", "info"); return; }
    openModal(r.pid + ".prov.json", `<div class="jsonview">${jsonHtml(r.prov)}</div>
      <div class="note">JPEG chỉ được reuse khi sidecar này khớp generation_fp + bộ (patch_id, x, y, level, size) và stat token — không có chứng cứ thì 03 trích lại. Định danh đã pseudonymize.</div>`,
      [{label: "Tải .prov.json", cls: "btn primary", fn: () => download(r.pid + ".prov.json", JSON.stringify(r.prov, null, 2), "application/json")}, {label: "Đóng", cls: "btn", fn: closeModal}]);
  };

  /* --- studio controls bound to real CLI options --- */
  function buildStudioControls() {
    const thumb = optSpec("02", "thumb_max_size");
    const sel = $("#ctlThumb");
    if (thumb) {
      const vals = Array.from(new Set([512, 1024, 2048, 4096, thumb.default, optVal("02", "thumb_max_size")].filter(isNum))).sort((a, b) => a - b);
      sel.innerHTML = vals.map(v => `<option value="${v}">${v} px${v === thumb.default ? " (mặc định CLI)" : ""}</option>`).join("");
      $("#hThumb").textContent = thumb.help || "";
    } else { sel.innerHTML = "<option>không có trong catalog</option>"; sel.disabled = true; }
    const eng = optSpec("03", "engine");
    if (eng) { $("#ctlEngine").innerHTML = (eng.choices || []).map(v => `<option value="${esc(v)}">${esc(v)}${v === eng.default ? " (mặc định)" : ""}</option>`).join(""); $("#hEngine").textContent = eng.help || "Engine của 03; mọi engine C++ có fallback Python."; }
    const leaf = optSpec("03", "quadtree_leaf_cells"); if (leaf && leaf.help) $("#hLeaf").textContent = leaf.help;
    syncBoundControls();
  }
  function syncBoundControls() {
    const t = optVal("02", "thumb_max_size"); if (t != null) $("#ctlThumb").value = String(t);
    const pr = !!optVal("03", "spatial_pruning"); $("#ctlPrune").classList.toggle("on", pr); $("#ctlPrune").setAttribute("aria-checked", String(pr));
    const lf = optVal("03", "quadtree_leaf_cells"); $("#vLeaf").textContent = lf == null ? "—" : lf;
    const en = optVal("03", "engine"); if (en != null) $("#ctlEngine").value = en;
    const d = S.ui.disp;
    [["#ctlGrid", d.grid], ["#ctlLabels", d.labels], ["#ctlContour", d.contour]].forEach(([s, v]) => { $(s).classList.toggle("on", !!v); $(s).setAttribute("aria-checked", String(!!v)); });
  }
  $("#ctlThumb").onchange = e => { setOpt("02", "thumb_max_size", parseInt(e.target.value, 10)); Sound.play("scan"); toast("02 --thumb-max-size = " + e.target.value + " cho lần chạy tới", "info"); };
  $("#ctlEngine").onchange = e => { setOpt("03", "engine", e.target.value); Sound.play("tick"); if (e.target.value === "cpp") toast("cpp: cần capability native đã duyệt (--spatial-config); không có thì chọn auto", "info"); };
  $("#ctlPrune").onclick = () => { setOpt("03", "spatial_pruning", !optVal("03", "spatial_pruning")); Sound.play("tick"); };
  $("#leafMinus").onclick = () => { setOpt("03", "quadtree_leaf_cells", Math.max(1, (optVal("03", "quadtree_leaf_cells") || 16) - 4)); Sound.play("tick"); };
  $("#leafPlus").onclick = () => { setOpt("03", "quadtree_leaf_cells", Math.min(4096, (optVal("03", "quadtree_leaf_cells") || 16) + 4)); Sound.play("tick"); };
  $("#ctlZoom").addEventListener("input", e => { setZoom(parseFloat(e.target.value)); Sound.play("plip"); });
  [["#ctlGrid", "grid"], ["#ctlLabels", "labels"], ["#ctlContour", "contour"]].forEach(([s, k]) => {
    $(s).onclick = () => { S.ui.disp[k] = !S.ui.disp[k]; syncBoundControls(); view.dirty = true; Sound.play("tick"); save(); };
  });
  $("#ctlOverlay").onclick = e => {
    const b = e.target.closest("button"); if (!b || b.disabled) return;
    S.ui.disp.overlay = b.dataset.v; $$("#ctlOverlay button").forEach(x => x.classList.toggle("on", x === b));
    view.dirty = true; Sound.play("tick"); save();
  };
  $("#ctlChannel").onclick = e => { const b = e.target.closest("button"); if (b && b.disabled) toast("Source không có tách kênh nhuộm — chỉ hiển thị H&E gốc", "info"); };
  $("#ctlReset").onclick = () => {
    S.ui.disp = Object.assign({}, DEF_DISP);
    ["thumb_max_size"].forEach(k => { if (S.ui.opts["02"]) delete S.ui.opts["02"][k]; });
    ["spatial_pruning", "quadtree_leaf_cells", "engine"].forEach(k => { if (S.ui.opts["03"]) delete S.ui.opts["03"][k]; });
    resetView(); syncBoundControls(); view.dirty = true; save(); renderStudio(); Sound.play("sweep"); toast("Đã đặt lại hiển thị và tuỳ chọn 02/03 về mặc định CLI", "ok");
  };
  $("#ctlRefresh").onclick = () => { if (!S.st) { toast("Chưa chọn slide", "err"); return; } selectSlide(S.st.tok, {refresh: true}); };
  const exp = what => { if (!S.st) { toast("Chưa chọn slide", "err"); return; } send("download", {what, tok: S.st.tok}); };
  $("#expCsv").onclick = e => exp("manifest");
  $("#expMask").onclick = () => exp("mask");
  $("#expSheet").onclick = () => exp("contact");
  $("#expSide").onclick = () => exp("sidecar");

  /* ---------- 10. cohort ---------- */
  function orderedRows() {
    const ord = S.ui.order && S.ui.order.length ? new Map(S.ui.order.map((t, i) => [t, i])) : null;
    if (!ord) return S.rows.slice();
    return S.rows.slice().sort((a, b) => {
      const x = ord.has(a.tok) ? ord.get(a.tok) : 1e9 + a.ord, y = ord.has(b.tok) ? ord.get(b.tok) : 1e9 + b.ord; return x - y; });
  }
  function filteredRows() {
    const q = (S.ui.q || "").toLowerCase();
    const arr = orderedRows().filter(r => {
      if (!rowMatches(r, q)) return false;
      if (S.ui.src !== "all") { const s = r.present === true ? "present" : r.present === false ? "missing" : "unknown"; if (s !== S.ui.src) return false; }
      if (S.ui.fmt !== "all" && (r.fmt || "") !== S.ui.fmt) return false;
      if (S.ui.status !== "all" && r.cls !== S.ui.status) return false;
      return true;
    });
    const k = S.ui.sort.k, d = S.ui.sort.d;
    if (k === "ord") return d > 0 ? arr : arr.reverse();
    const val = r => k === "src" ? (r.present === true ? 2 : r.present === false ? 0 : 1) : k === "w" ? (r.w || -1) : k === "status" ? r.label : r[k] == null ? -1 : r[k];
    arr.sort((a, b) => { const x = val(a), y = val(b); return (typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y))) * d; });
    return arr;
  }
  function renderCohort() {
    const c = S.cohort || {};
    $("#manPath").value = S.ui.manPath || "";
    $("#cohName").textContent = (c.name || "slides.csv") + (c.required_ok ? " · REQUIRED_COLUMNS" : c.status === "loaded" ? " · header khác REQUIRED_COLUMNS" : "");
    $("#manInfo").textContent = c.status === "loaded" ? `${nf(c.scanned)} dòng đã quét${c.truncated ? ` · giới hạn ${nf(c.rows.length)} dòng hiển thị` : ""}` : c.status === "error" ? "" : "chưa tải";
    const arr = filteredRows(), body = $("#cohBody");
    $("#cohCount").textContent = arr.length + " / " + S.rows.length + " slide";
    const empty = !arr.length;
    $("#cohEmpty").classList.toggle("hidden", !empty);
    if (empty) {
      $("#cohEmptyT").textContent = c.status === "error" ? "Không đọc được manifest" : !S.rows.length ? "Chưa có manifest" : "Không có slide nào khớp bộ lọc";
      $("#cohEmptyP").textContent = c.status === "error" ? (c.error || "") : !S.rows.length ? "Nhập đường dẫn slides.csv rồi bấm “Tải manifest”." : "Thử xoá từ khoá hoặc chọn “Mọi trạng thái”.";
    }
    const pages = Math.max(1, Math.ceil(arr.length / S.ui.pageSize)); S.page = clamp(S.page, 1, pages);
    const pageRows = arr.slice((S.page - 1) * S.ui.pageSize, S.page * S.ui.pageSize);
    body.innerHTML = pageRows.map(r => `<tr draggable="true" data-tok="${esc(r.tok)}" class="${S.sel.has(r.tok) ? "sel" : ""}">
      <td><span class="handle" title="Kéo để sắp xếp (chỉ thứ tự hiển thị cục bộ)">⠿</span></td>
      <td><button class="cbx ${S.sel.has(r.tok) ? "on" : ""}" data-cb="${esc(r.tok)}" aria-label="Chọn">${SVG_CHECK}</button></td>
      <td class="idc" title="${esc(r.sid)}">${esc(r.sid)}${S.ui.queue.includes(r.tok) ? ' <span class="tag g" style="padding:1px 5px">Q</span>' : ""}</td>
      <td class="idc" style="color:var(--muted)">${r.present === true ? "có trên máy" : r.present === false ? "không tìm thấy" : "không có cột path"}</td>
      <td><span class="tag ${r.fmt === "btf" || r.fmt === "png" || r.fmt === "jpg" ? "e" : "h"}">${esc(r.fmt || "?")}</span></td>
      <td class="mono" style="font-size:11px">${r.w ? nf(r.w) + "×" + nf(r.h) : "—"}</td>
      <td class="mono" style="font-size:11px">${isNum(r.mpp) ? r.mpp.toFixed(3) : "—"}</td>
      <td>${esc(r.cohort || "—")}</td>
      <td class="mono" style="font-size:11px;color:var(--cyan)">${isNum(r.tissue) ? (r.tissue * 100).toFixed(1) + "%" : "—"}</td>
      <td class="mono" style="font-size:11px;color:var(--eosin-300)">${isNum(r.patches) ? nf(r.patches) : "—"}</td>
      <td><span class="pill ${esc(r.cls)}">${esc(r.label)}</span></td></tr>`).join("");
    $$("#cohTable thead th[data-k]").forEach(th => {
      const on = th.dataset.k === S.ui.sort.k; th.classList.toggle("sorted", on);
      const ar = th.querySelector(".ar"); if (ar) ar.textContent = on ? (S.ui.sort.d > 0 ? "▲" : "▼") : "▲"; });
    $("#selAll").classList.toggle("on", arr.length > 0 && arr.every(r => S.sel.has(r.tok)));
    $("#bulkBar").classList.toggle("hidden", S.sel.size === 0);
    $("#bulkN").textContent = S.sel.size;
    $("#cohPager").innerHTML = arr.length ? `<span class="tag">trang ${S.page}/${pages}</span>
      <button class="btn sm" data-pg="-1" ${S.page <= 1 ? "disabled" : ""}>‹ Trước</button><button class="btn sm" data-pg="1" ${S.page >= pages ? "disabled" : ""}>Sau ›</button>
      <select id="pgSize" aria-label="Số dòng mỗi trang" style="width:auto">${[25, 50, 100].map(n => `<option value="${n}" ${n === S.ui.pageSize ? "selected" : ""}>${n} dòng/trang</option>`).join("")}</select>
      <span class="hint" style="margin:0">${S.ui.sort.k === "ord" && S.ui.order.length ? "thứ tự kéo-thả cục bộ · " : ""}${c.truncated ? "manifest dài: chỉ " + nf(S.rows.length) + " dòng đầu được tải" : ""}</span>` : "";
    renderSavedViews();
  }
  $("#cohPager").onclick = e => { const b = e.target.closest("[data-pg]"); if (!b) return; S.page += +b.dataset.pg; renderCohort(); Sound.play("tick"); };
  $("#cohPager").onchange = e => { if (e.target.id === "pgSize") { S.ui.pageSize = +e.target.value; S.page = 1; save(); renderCohort(); } };
  const tbody = $("#cohBody");
  tbody.onclick = e => {
    const cb = e.target.closest("[data-cb]"); if (cb) { toggleSel(cb.dataset.cb); return; }
    const tr = e.target.closest("tr[data-tok]"); if (tr) openDrawer(tr.dataset.tok);
  };
  let dragTok = null;
  tbody.addEventListener("dragstart", e => { const tr = e.target.closest("tr[data-tok]"); if (!tr) return; dragTok = tr.dataset.tok; e.dataTransfer.setData("text/plain", dragTok); e.dataTransfer.effectAllowed = "move"; tr.classList.add("dragging"); });
  tbody.addEventListener("dragend", () => { $$(".dragging,.dragover", tbody).forEach(x => x.classList.remove("dragging", "dragover")); dragTok = null; });
  tbody.addEventListener("dragover", e => { const tr = e.target.closest("tr[data-tok]"); if (!tr) return; e.preventDefault(); $$(".dragover", tbody).forEach(x => x.classList.remove("dragover")); tr.classList.add("dragover"); });
  tbody.addEventListener("drop", e => {
    e.preventDefault(); const tr = e.target.closest("tr[data-tok]"); if (!tr || !dragTok || dragTok === tr.dataset.tok) return;
    const cur = filteredRows().map(r => r.tok); const base = orderedRows().map(r => r.tok);
    const full = S.ui.sort.k === "ord" ? base : cur.concat(base.filter(t => !cur.includes(t)));
    const old = S.ui.order.slice(), oldSort = Object.assign({}, S.ui.sort);
    const a = full.indexOf(dragTok), b = full.indexOf(tr.dataset.tok); if (a < 0 || b < 0) return;
    const [m] = full.splice(a, 1); full.splice(b, 0, m);
    S.ui.order = full; S.ui.sort = {k: "ord", d: 1};
    pushUndo("sắp xếp lại cohort", () => { S.ui.order = old; S.ui.sort = oldSort; });
    Sound.play("tick"); save(); renderCohort(); renderRail();
  });
  function toggleSel(tok) { if (S.sel.has(tok)) S.sel.delete(tok); else S.sel.add(tok); Sound.play("tick"); renderCohort(); }
  function renderSavedViews() {
    const box = $("#savedViews");
    if (!S.ui.views.length) { box.innerHTML = `<span style="font-size:11px;color:var(--dim)">Chưa có view lưu — lọc rồi bấm “Lưu view”.</span>`; return; }
    box.innerHTML = S.ui.views.map((v, i) => `<span class="sv${S.ui.activeView === i ? " on" : ""}" data-sv="${i}"><span>${esc(v.name)}</span><button aria-label="Xoá view" data-svdel="${i}">×</button></span>`).join("");
  }
  $("#savedViews").onclick = e => {
    const del = e.target.closest("[data-svdel]");
    if (del) { const i = +del.dataset.svdel, v = S.ui.views[i], old = S.ui.views.slice(); S.ui.views.splice(i, 1); S.ui.activeView = null;
      pushUndo("xoá view " + v.name, () => { S.ui.views = old; }); save(); renderCohort(); return; }
    const sv = e.target.closest("[data-sv]"); if (!sv) return;
    const i = +sv.dataset.sv, v = S.ui.views[i];
    Object.assign(S.ui, {q: v.q, status: v.status, src: v.src, fmt: v.fmt, sort: Object.assign({}, v.sort), activeView: i});
    $("#cohSearch").value = v.q; $("#railSearch").value = v.q; $("#fStatus").value = v.status; $("#fFlow").value = v.src; $("#fKind").value = v.fmt;
    S.page = 1; save(); renderCohort(); renderRail(); Sound.play("tick");
  };
  $("#saveView").onclick = () => {
    openModal("Lưu view hiện tại", `<div class="field"><label>tên view</label><input id="svName" type="text" placeholder="VD: WSI chưa có mask"></div>
      <div class="note">Lưu từ khoá + bộ lọc trạng thái/nguồn/kind + thứ tự sắp xếp vào bộ nhớ cục bộ của giao diện. Không sửa manifest.</div>`,
      [{label: "Huỷ", cls: "btn", fn: closeModal}, {label: "Lưu", cls: "btn primary", fn: () => {
        const n = $("#svName").value.trim() || "View " + (S.ui.views.length + 1);
        S.ui.views.push({name: n, q: S.ui.q, status: S.ui.status, src: S.ui.src, fmt: S.ui.fmt, sort: Object.assign({}, S.ui.sort)});
        S.ui.activeView = S.ui.views.length - 1; closeModal(); save(); renderCohort(); toast("Đã lưu view “" + n + "”", "ok"); }}]);
  };
  $("#cohSearch").addEventListener("input", e => { S.ui.q = e.target.value; $("#railSearch").value = e.target.value; S.ui.activeView = null; S.page = 1; renderCohort(); renderRail(); save(); });
  $("#railSearch").addEventListener("input", e => { S.ui.q = e.target.value; $("#cohSearch").value = e.target.value; S.page = 1; renderRail(); if (S.view === "cohort") renderCohort(); save(); });
  [["fStatus", "status"], ["fFlow", "src"], ["fKind", "fmt"]].forEach(([id, k]) => { $("#" + id).onchange = e => { S.ui[k] = e.target.value; S.ui.activeView = null; S.page = 1; renderCohort(); save(); }; });
  $$("#cohTable thead th[data-k]").forEach(th => th.onclick = () => {
    const k = th.dataset.k; if (S.ui.sort.k === k) S.ui.sort.d *= -1; else S.ui.sort = {k, d: 1};
    Sound.play("tick"); renderCohort(); save(); });
  $("#selAll").onclick = () => {
    const arr = filteredRows();
    if (arr.length && arr.every(r => S.sel.has(r.tok))) arr.forEach(r => S.sel.delete(r.tok)); else arr.forEach(r => S.sel.add(r.tok));
    Sound.play("tick"); renderCohort(); };
  $("#bulkClear").onclick = () => { S.sel.clear(); renderCohort(); };
  $("#bulkQueue").onclick = () => {
    const old = S.ui.queue.slice(); let n = 0;
    S.sel.forEach(t => { if (!S.ui.queue.includes(t)) { S.ui.queue.push(t); n++; } });
    pushUndo("thêm hàng đợi", () => { S.ui.queue = old; });
    toast(`Đã thêm ${n} slide vào hàng đợi`, "ok", {label: "Hoàn tác", fn: doUndo}); S.sel.clear(); save(); renderAll(); };
  $("#bulkRun").onclick = () => {
    S.sel.forEach(t => { if (!S.ui.queue.includes(t)) S.ui.queue.push(t); });
    S.ui.stages = {"01": true, "02": true, "03": true}; S.sel.clear(); save(); setView("runs"); runPipeline(); };
  $("#bulkCsv").onclick = () => exportRows(S.rows.filter(r => S.sel.has(r.tok)), "slides_selected_pseudonymized.csv");
  $("#expSlides").onclick = () => exportRows(filteredRows(), "slides_pseudonymized.csv");
  function exportRows(rows, name) {
    if (!rows.length) { toast("Không có dòng để xuất", "err"); return; }
    const metaCols = Array.from(new Set(rows.flatMap(r => Object.keys(r.meta || {}))));
    const out = rows.map(r => Object.assign({slide: r.sid, row: r.ord, format: r.fmt, source: r.present === true ? "present" : r.present === false ? "missing" : "",
      level0_w: r.w || "", level0_h: r.h || "", tissue_fraction: isNum(r.tissue) ? r.tissue : "", patches: isNum(r.patches) ? r.patches : "", status: r.label}, r.meta || {}));
    download(name, toCSV(out, ["slide", "row", "format", "source", "level0_w", "level0_h", "tissue_fraction", "patches", "status", ...metaCols]), "text/csv");
    Sound.play("ok"); toast("Đã xuất CSV đã pseudonymize (" + rows.length + " dòng)", "ok");
  }
  $("#manLoad").onclick = e => { const p = $("#manPath").value.trim(); if (!p) { toast("Nhập đường dẫn manifest", "err"); return; } S.ui.manPath = p; save(); send("load_manifest", {path: p, shared: currentShared()}, {btn: e.currentTarget}); };
  $("#manPath").addEventListener("keydown", e => { if (e.key === "Enter") $("#manLoad").click(); });
  // SỬA (INPUT-IMPORT): "Thêm slide" = nạp file từ ngoài vào data/raw (00c), rồi Runs chọn sẵn luồng phù hợp.
  $("#addSlide").onclick = () => openImport();

  function openDrawer(tok) {
    const r = S.rowByTok.get(tok); if (!r) return;
    const st = S.st && S.st.tok === tok ? S.st : null;
    $("#dwTitle").textContent = r.sid;
    const thumb = st && st.thumb ? st.thumb : r.img;
    const meta = Object.entries(r.meta || {}).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v || "—")}</dd>`).join("");
    const lin = r.lineage || {};
    $("#dwBody").innerHTML = `
      <div style="border-radius:12px;overflow:hidden;border:1px solid var(--line2);margin-bottom:12px;background:#F8F2F5;aspect-ratio:760/420;display:grid;place-items:center">
        ${thumb ? `<img src="${thumb}" alt="" style="width:100%;height:100%;object-fit:contain;display:block">` : `<div style="color:#6b5b8f;font-size:12px;padding:20px;text-align:center">Chưa có thumbnail (stage 02 chưa chạy)</div>`}</div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:12px">
        <span class="pill ${esc(r.cls)}">${esc(r.label)}</span><span class="tag h">${esc(fmtLabel(r.fmt))}</span>
        <span class="tag">${esc(r.cohort || "—")}</span>${S.ui.queue.includes(tok) ? '<span class="tag g">trong hàng đợi</span>' : ""}</div>
      <p class="sect-t">Nhận dạng nguồn</p>
      <dl class="kv"><dt>pseudonym</dt><dd>${esc(r.sid)}</dd><dt>dòng manifest</dt><dd>#${r.ord}</dd>
        <dt>nguồn</dt><dd>${r.present === true ? "có trên máy (đường dẫn đã che)" : r.present === false ? "không tìm thấy trên máy" : "manifest không có cột path"}</dd>
        <dt>level-0</dt><dd>${r.w ? nf(r.w) + " × " + nf(r.h) + " px" : "— (đọc từ sidecar 02)"}</dd>
        <dt>µm/px</dt><dd>${isNum(r.mpp) ? r.mpp.toFixed(4) : "không có trong manifest"}</dd>
        <dt>flow</dt><dd>01 → 02 → 03 → 04</dd>${meta}</dl>
      <p class="sect-t" style="margin-top:14px">Lineage</p>
      <dl class="kv"><dt>mask</dt><dd>${lin.mask_shape ? `${lin.mask_shape[0]}×${lin.mask_shape[1]} · otsu ${lin.otsu}` : "chưa tạo"}</dd>
        <dt>tissue</dt><dd>${isNum(r.tissue) ? (r.tissue * 100).toFixed(2) + "%" : "—"}</dd>
        <dt>patches</dt><dd>${isNum(r.patches) ? nf(r.patches) : "—"}</dd>
        <dt>generation_fp</dt><dd style="color:var(--acid)">${lin.fp ? fpShort(lin.fp) + "…" : "—"}</dd>
        <dt>features</dt><dd>${r.h5 ? "có H5 (" + bytes(lin.h5_bytes) + ")" : "chưa có"}</dd></dl>
      <p class="sect-t" style="margin-top:14px">Status hợp đồng</p>
      ${(r.flags || []).length ? r.flags.map(x => `<div style="margin-bottom:7px"><span class="pill ${esc(x.cls)}">${esc(x.s)}</span><div style="font-size:10.5px;color:var(--dim);margin-top:3px;line-height:1.45">${esc(x.d)}</div></div>`).join("")
        : `<div style="font-size:11.5px;color:var(--dim)">Không có cảnh báo nào từ artifact hiện có.</div>`}`;
    const f = $("#dwFoot"); f.innerHTML = "";
    [["Mở trong Studio", "btn primary", () => { selectSlide(tok); setView("studio"); closeDrawer(); }],
     ["Sửa", "btn", null, "Không có API/CLI sửa bản ghi manifest trong source"],
     [S.ui.queue.includes(tok) ? "Bỏ khỏi hàng đợi" : "Thêm hàng đợi", "btn", () => { toggleQueue(tok); openDrawer(tok); }],
     ["Chạy 01→02→03", "btn", () => { if (!S.ui.queue.includes(tok)) S.ui.queue.push(tok); S.ui.stages = {"01": true, "02": true, "03": true}; save(); closeDrawer(); setView("runs"); runPipeline(); }],
     ...(r.h5 ? [["⤓ Features .h5", "btn", e => exportH5({row: tok}, e && e.currentTarget)]] : []),  // MỚI (INPUT-IMPORT)
     ["Xoá", "btn danger", null, "Không có API/CLI xoá bản ghi trong source"]
    ].forEach(([l, cls, fn, title]) => { const b = document.createElement("button"); b.className = cls + " sm"; b.textContent = l;
      if (fn) b.onclick = fn; else { b.disabled = true; b.title = title; } f.appendChild(b); });
    $("#drawer").classList.add("on"); $("#drawer").setAttribute("aria-hidden", "false"); $("#scrim").classList.add("on");
    Sound.play("tick");
  }

  /* ---------- 11. runs ---------- */
  const SHORT = {"00": "Python / torch / openslide / h5py", "00b": ".btf → .tif pyramid lossless", "00c": "Copy input → data/raw/<route>/<tên>/",
    "01": "SourceRegistry → slides.csv (exit 0/2/1)",
    "02": "Otsu thumbnail-space v2 + sidecar", "03": "SAT + dice + provenance JPEG", "03b": "resize / grid / auto / mixed + QC",
    "04": "ManifestIndex → H5 streaming", "04b": "Re-encode coords sang CONCH/PLIP", "bank": "Bank build + 07 score adapter", "cpp": "CMake / pybind11 native targets"};
  function buildStageList() {
    $("#stageList").innerHTML = S.stages.map(s => `<button class="stageitem" data-st="${esc(s.id)}"><span class="code">${esc(stageCode(s.id))}</span>
      <span style="min-width:0"><span class="nm">${esc(s.script.replace(/\.py$/, ""))}</span><span class="ds">${esc(s.short || SHORT[s.id] || s.desc || "")}</span></span></button>`).join("")
      + `<div class="stageitem na" title="Không có script trong source"><span class="code">05–14</span><span style="min-width:0"><span class="nm">MIL · clustering · đánh giá · report</span><span class="ds">chưa có trong source hiện tại</span></span></div>`;
    renderPresets();
  }
  // SỬA (INPUT-IMPORT): + one preset per route of the last import (stages, input root, 03b mode / 01 recursive).
  function renderPresets() {
    const li = S.ui.lastImport, extra = li && li.routes ? ROUTES.filter(r => li.routes[r]).map(r =>
      `<button class="btn sm imp" data-preset="imp:${r}" title="${esc(presetText(r, li.roots))}">↳ Input vừa nạp · ${esc(ROUTE_LABEL[r])} (${nf(li.routes[r])})</button>`).join("") : "";
    $("#presets").innerHTML = `<button class="btn sm" data-preset="wsi">Luồng WSI 01→04</button><button class="btn sm" data-preset="prepped">Luồng prepped 03b→04</button><button class="btn sm ghost" data-preset="none">Bỏ chọn</button>` + extra;
  }
  $("#stageList").onclick = e => { const b = e.target.closest("[data-st]"); if (!b) return; const id = b.dataset.st; S.ui.stages[id] = !S.ui.stages[id]; Sound.play("tick"); save(); renderRuns(); };
  $("#presets").onclick = e => {
    const b = e.target.closest("[data-preset]"); if (!b) return;
    const p = b.dataset.preset;
    if (p.startsWith("imp:")) { const li = S.ui.lastImport; if (li) applyRoutePreset(p.slice(4), li.roots); return; }
    S.ui.stages = p === "wsi" ? {"01": true, "02": true, "03": true, "04": true} : p === "prepped" ? {"03b": true, "04": true} : {};
    Sound.play("tick"); save(); renderRuns();
  };
  const enabledStages = () => S.stages.filter(s => S.ui.stages[s.id]).map(s => s.id);
  function linkMap(ids) {
    const L = {}, q = S.ui.queue.length > 0 && ids.includes("01"), has = id => ids.includes(id);
    const lab = k => S.sharedLabels[k] || k;
    if (has("00c")) L["00c"] = {slides_root: lab("raw_dir"), small_root: lab("prepped_small"), large_root: lab("prepped_large")};  // MỚI
    const slideMan = q ? lab("queue_manifest") : lab("slide_manifest");
    if (has("01")) L["01"] = q ? {source: `Hàng đợi (${S.ui.queue.length} slide) → --source`, raw_dir: "bỏ qua khi có --source", output: lab("queue_manifest"), overwrite: "bật — manifest hàng đợi do GUI quản lý"}
      : {raw_dir: lab("raw_dir"), output: lab("slide_manifest")};
    if (has("02")) L["02"] = {manifest: slideMan, mask_dir: lab("mask_dir")};
    if (has("03")) L["03"] = {manifest: slideMan, mask_dir: lab("mask_dir"), patch_dir: lab("patch_dir"), output: q ? lab("queue_patches") : lab("patch_manifest"), partial_manifest_dir: lab("partial_dir")};
    if (has("03b")) L["03b"] = {input_dir: lab("prepped_input"), patch_dir: lab("patch_dir"), output: lab("patch_manifest")};
    if (has("04")) L["04"] = {manifest: q && has("03") ? lab("queue_patches") : lab("patch_manifest"), feature_dir: lab("feature_dir")};
    return L;
  }
  function renderRuns() {
    $$("#stageList .stageitem[data-st]").forEach(b => b.classList.toggle("on", !!S.ui.stages[b.dataset.st]));
    $("#queueTag").textContent = "hàng đợi: " + S.ui.queue.length;
    renderPresets(); renderForms(); renderJobs(); renderLog(); renderArtifacts();
  }
  function renderForms() {
    const box = $("#cliForms"), ids = enabledStages();
    const focusEl = host.activeElement && box.contains(host.activeElement) ? host.activeElement : null;
    if (focusEl) return;  // never rebuild while the user is typing
    if (!ids.length) { box.innerHTML = '<div class="empty" style="padding:16px;font-size:12px">Chọn stage ở danh sách trên để hiện form CLI.</div>'; return; }
    const L = linkMap(ids), q = S.ui.queue.length > 0 && ids.includes("01");
    const keys = ["raw_dir", "slide_manifest", "mask_dir", "partial_dir", "patch_dir", "patch_manifest", "feature_dir"];
    if (ids.includes("03b")) keys.push("prepped_input");
    if (ids.includes("03b") || ids.includes("00c")) keys.push("prepped_small", "prepped_large");  // MỚI (INPUT-IMPORT)
    if (q) keys.push("queue_manifest", "queue_patches");
    let html = `<details class="fstage" ${S.ui.openForms.__shared !== false ? "open" : ""} data-open="__shared"><summary><span class="code">⇄</span>Đường dẫn dùng chung<span class="cnt">${keys.length}</span></summary><div class="fbody">
      ${keys.map(k => `<div class="fopt"><div class="fl"><span>${esc(S.sharedLabels[k] || k)}</span>${k === "prepped_input" ? '<span class="req">*</span>' : ""}</div>
        <input type="text" data-shared="${k}" value="${esc(sharedVal(k))}" placeholder="${esc(S.shared[k] || "")}"></div>`).join("")}
      <div class="hint">Các stage liên kết đọc/ghi đúng các đường dẫn này để manifest đầu ra của bước trước là đầu vào của bước sau.</div></div></details>`;
    html += ids.map(id => { const st = S.stageById[id]; if (!st) return "";
      return `<details class="fstage" ${S.ui.openForms[id] ? "open" : ""} data-open="${esc(id)}"><summary><span class="code">${esc(stageCode(id))}</span>${esc(st.title.split(" · ").slice(-1)[0])}<span class="cnt">${st.options.length} tuỳ chọn</span></summary><div class="fbody" data-form="${esc(id)}"></div></details>`; }).join("");
    html += `<details class="fstage" ${S.ui.openForms.__limits ? "open" : ""} data-open="__limits"><summary><span class="code">⏱</span>Giới hạn process điều phối</summary><div class="fbody">
      <div class="fopt"><div class="fl"><span>RAM tối đa của process tree (GB)</span></div><input type="number" min="0.25" step="0.25" data-limit="ram_gb" value="${esc(S.ui.limits.ram_gb != null ? S.ui.limits.ram_gb : S.limits.ram_gb)}"></div>
      <div class="fopt"><div class="fl"><span>Timeout mỗi lệnh (giây)</span></div><input type="number" min="1" step="60" data-limit="timeout_s" value="${esc(S.ui.limits.timeout_s != null ? S.ui.limits.timeout_s : S.limits.timeout_s)}"></div>
      <div class="hint">Supervisor đo peak RSS và dừng cả process tree khi vượt RAM/timeout. Stage còn có ngân sách riêng trong tham số CLI.</div></div></details>`;
    box.innerHTML = html;
    $$("[data-form]", box).forEach(el => renderForm(el.dataset.form, el, {linked: L[el.dataset.form] || {}}));
  }
  $("#cliForms").addEventListener("toggle", e => { const d = e.target.closest("[data-open]"); if (d) { S.ui.openForms[d.dataset.open] = d.open; save(); } }, true);
  $("#cliForms").addEventListener("input", e => {
    const t = e.target;
    if (t.dataset.shared) { S.ui.shared[t.dataset.shared] = t.value; save(); }
    if (t.dataset.limit) { const v = parseFloat(t.value); if (isFinite(v)) S.ui.limits[t.dataset.limit] = v; else delete S.ui.limits[t.dataset.limit]; save(); }
  });

  /* --- catalog-driven form (one field per public CLI option) --- */
  function fieldHtml(st, o, linked) {
    const flag = o.flags.length ? o.flags.join(" / ") : o.dest + " (positional)";
    const head = `<div class="fl"><span>${esc(o.label)}</span><span class="flag">${esc(flag)}</span>${o.required ? '<span class="req">*</span>' : ""}</div>`;
    const hint = o.help ? `<div class="hint" title="${esc(o.help)}">${esc(o.help)}</div>` : "";
    const a = `data-st="${esc(st.id)}" data-dest="${esc(o.dest)}"`;
    if (linked[o.dest]) return `<div class="fopt">${head}<div class="linked" title="Liên kết qua Đường dẫn dùng chung">↳ ${esc(linked[o.dest])}</div></div>`;
    const v = optVal(st.id, o.dest);
    let ctl = "";
    if (o.kind === "bool") {
      const dual = o.flags.some(f => f.startsWith("--no-")) && o.flags.some(f => !f.startsWith("--no-"));
      if (dual || o.default === null) {
        const opts = dual ? [[null, "Mặc định CLI"], [true, "Bật"], [false, "Tắt"]] : [[null, "Mặc định CLI"], [true, "Bật"]];
        ctl = `<div class="seg" ${a} data-kind="tri">${opts.map(([val, l]) => `<button data-v="${JSON.stringify(val)}" class="${sameVal(v, val) ? "on" : ""}">${l}</button>`).join("")}</div>`;
      } else {
        const neg = o.flags.length === 1 && o.flags[0].startsWith("--no-");
        ctl = `<div class="tog" style="padding:2px 0"><span class="hint" style="margin:0">${neg ? "Tắt = truyền " + esc(o.flags[0]) : "Bật = truyền " + esc(o.flags[0] || "")}</span><button class="switch ${v ? "on" : ""}" ${a} data-kind="switch" role="switch" aria-checked="${!!v}"></button></div>`;
      }
    } else if (o.kind === "choice") {
      const choices = (o.choices || []).slice();
      const none = o.default === null ? `<option value="" ${v == null ? "selected" : ""}>${o.required ? "Chọn giá trị…" : "Mặc định CLI"}</option>` : "";
      ctl = `<select ${a} data-kind="choice">${none}${choices.map(c => `<option value="${esc(c)}" ${sameVal(c, v) ? "selected" : ""}>${esc(c)}${c === o.default ? " (mặc định)" : ""}</option>`).join("")}</select>`;
    } else if (o.kind === "multi_choice") {
      const sel = Array.isArray(v) ? v : v == null ? [] : [v];
      ctl = `<div class="chips" ${a} data-kind="multi">${(o.choices || []).map(c => `<button data-v="${esc(c)}" class="${sel.includes(c) ? "on" : ""}">${esc(c)}</button>`).join("")}</div>`;
    } else if (o.kind === "repeat") {
      ctl = `<textarea rows="3" ${a} data-kind="repeat" placeholder="mỗi dòng một giá trị">${esc(Array.isArray(v) ? v.join("\n") : v == null ? "" : v)}</textarea>`;
    } else if (o.kind === "int" || o.kind === "float") {
      ctl = `<input type="number" ${a} data-kind="${o.kind}" step="${o.kind === "int" ? 1 : "any"}" value="${v == null ? "" : esc(v)}" placeholder="${o.default == null ? "Mặc định CLI (không truyền)" : ""}">`;
    } else {
      ctl = `<input type="text" ${a} data-kind="text" value="${v == null ? "" : esc(v)}" placeholder="${o.default == null ? (o.required ? "bắt buộc" : "Mặc định CLI (không truyền)") : esc(o.default)}">`;
    }
    return `<div class="fopt">${head}${ctl}${hint}</div>`;
  }
  function renderForm(sid, el, ctx) {
    const st = S.stageById[sid]; if (!st) { el.innerHTML = '<div class="hint">Stage không có trong catalog.</div>'; return; }
    const linked = (ctx && ctx.linked) || {};
    const main = st.options.filter(o => o.prominent || o.required || linked[o.dest]);
    const adv = st.options.filter(o => !main.includes(o));
    el.innerHTML = `<div class="fgrid">${main.map(o => fieldHtml(st, o, linked)).join("")}</div>` +
      (adv.length ? `<details class="adv"><summary>Tham số nâng cao (${adv.length})</summary><div class="fgrid">${adv.map(o => fieldHtml(st, o, linked)).join("")}</div></details>` : "") +
      (st.has_config ? `<div class="tog"><span>Truyền toàn bộ giá trị form (ghi đè mặc định trong YAML)</span><button class="switch ${S.ui.force[sid] ? "on" : ""}" data-force="${esc(sid)}" role="switch"></button></div>
        <div class="hint">Tắt: chỉ truyền tham số đã đổi hoặc bắt buộc; phần còn lại do CLI/YAML quyết định.</div>` : "");
  }
  function readField(t) {
    const sid = t.dataset.st, dest = t.dataset.dest, kind = t.dataset.kind;
    if (kind === "int" || kind === "float") { const s = t.value.trim(); if (!s) return null; const n = Number(s); return isFinite(n) ? (kind === "int" && Number.isInteger(n) ? n : n) : s; }
    if (kind === "repeat") return t.value.split(/\r?\n/).map(x => x.trim()).filter(Boolean);
    if (kind === "choice") return t.value === "" ? null : (optSpec(sid, dest).choices || []).find(c => String(c) === t.value) ?? t.value;
    if (kind === "text") return t.value === "" ? null : t.value;
    return undefined;
  }
  function onFormEvent(e) {
    const t = e.target;
    const force = t.closest && t.closest("[data-force]");
    if (e.type === "click" && force) { S.ui.force[force.dataset.force] = !S.ui.force[force.dataset.force]; force.classList.toggle("on", !!S.ui.force[force.dataset.force]); save(); Sound.play("tick"); return; }
    const holder = t.closest && t.closest("[data-st][data-dest]"); if (!holder) return;
    const sid = holder.dataset.st, dest = holder.dataset.dest, kind = holder.dataset.kind;
    if (e.type === "click") {
      if (kind === "switch") { const v = !holder.classList.contains("on"); holder.classList.toggle("on", v); holder.setAttribute("aria-checked", String(v)); setOpt(sid, dest, v, true); Sound.play("tick"); }
      else if (kind === "tri") { const b = t.closest("button[data-v]"); if (!b) return; const v = JSON.parse(b.dataset.v); $$("button", holder).forEach(x => x.classList.toggle("on", x === b)); setOpt(sid, dest, v, true); Sound.play("tick"); }
      else if (kind === "multi") { const b = t.closest("button[data-v]"); if (!b) return; b.classList.toggle("on"); setOpt(sid, dest, $$("button.on", holder).map(x => x.dataset.v), true); Sound.play("tick"); }
      if (sid === "02" || sid === "03") syncBoundControls();
      return;
    }
    if (e.type === "input" || e.type === "change") { const v = readField(holder); if (v !== undefined) setOpt(sid, dest, v, true); if (sid === "02" || sid === "03" || sid === "04" || sid === "bank" || sid === "04b") syncQuick(); }
  }
  ["click", "input", "change"].forEach(ev => { $("#cliForms").addEventListener(ev, onFormEvent); $("#mdBody").addEventListener(ev, onFormEvent); });

  function collectRequest(ids, standalone) {
    const values = {}; ids.forEach(id => { values[id] = Object.assign({}, S.ui.opts[id] || {}); });
    const shared = currentShared();
    return {stages: ids, values, force: Object.assign({}, S.ui.force), shared, queue: standalone ? [] : S.ui.queue.slice(),
      standalone: !!standalone, limits: {ram_gb: S.ui.limits.ram_gb != null ? S.ui.limits.ram_gb : S.limits.ram_gb, timeout_s: S.ui.limits.timeout_s != null ? S.ui.limits.timeout_s : S.limits.timeout_s}};
  }
  function activeJob() { return (S.jobs.items || []).find(j => ["RUNNING", "PENDING", "CANCELLING"].includes(j.state)); }
  function runPipeline(btn) {
    const act = activeJob();
    if (act) {
      openModal("Dừng job đang chạy?", `<p style="font-size:13px;color:var(--muted);margin:0">Job <span class="mono">${esc(act.short)}</span> (${esc(act.label)}) sẽ bị huỷ; supervisor dừng toàn bộ process tree. Có thể chạy lại từ bước chưa hoàn tất sau đó.</p>`,
        [{label: "Không", cls: "btn", fn: closeModal}, {label: "Dừng job", cls: "btn danger", fn: b => { send("cancel", {id: act.id}, {btn: b}); closeModal(); }}]);
      return;
    }
    const ids = enabledStages();
    if (!ids.length) { toast("Chưa chọn stage nào — chọn ở tab Runs", "err"); Sound.play("err"); setView("runs"); return; }
    send("preview", collectRequest(ids, false), {btn});
  }
  $("#runBtn").onclick = e => runPipeline(e.currentTarget);
  $("#runBtn2").onclick = e => runPipeline(e.currentTarget);
  $("#retryBtn").onclick = e => {
    const j = (S.jobs.items || []).find(x => ["FAILED", "CANCELLED", "INTERRUPTED"].includes(x.state));
    if (!j) { toast("Không có job lỗi để chạy lại", "info"); return; }
    send("retry", {id: j.id}, {btn: e.currentTarget});
  };
  $("#clearLog").onclick = () => { const ev = S.events; S.logClearedAt = ev.length ? ev[ev.length - 1].id : S.logClearedAt; renderLog(); toast("Đã xoá console (chỉ trên giao diện)", "info"); };
  $("#dlLog").onclick = () => download("patchlab_run.log", visibleEvents().map(l => `${l.t} ${l.lv} ${l.m}`).join("\n"), "text/plain");
  $("#logFilter").onclick = e => { const b = e.target.closest("button"); if (!b) return; S.ui.logFilter = b.dataset.v; $$("#logFilter button").forEach(x => x.classList.toggle("on", x === b)); save(); renderLog(); };

  function renderRunPill() {
    const jobs = S.jobs.items || [], act = activeJob(), pill = $("#runPill"), span = pill.querySelector("span");
    const running = jobs.find(j => j.state === "RUNNING"), cancelling = jobs.find(j => j.state === "CANCELLING");
    const blocked = jobs.find(j => j.state === "BLOCKED");
    let text = "sẵn sàng", cls = "";
    if (running) { text = `${stageCode(stageOfScript(running.stage) || "") || "job"} · ${running.done}/${running.total} lệnh`; cls = "live"; }
    else if (cancelling) { text = "đang huỷ…"; cls = "live"; }
    else if (act) { text = `chờ · ${jobs.filter(j => j.state === "PENDING").length} job`; cls = "live"; }
    else if (blocked) { text = "đã khoá nhận job"; cls = "err"; }
    else if (jobs.length) { const j = jobs[0]; text = j.state === "DONE" ? `${j.label} · xong` : `${STATE_VI[j.state] || j.state}${j.error ? " · " + j.error : ""}`; cls = j.state === "DONE" ? "" : "err"; }
    pill.className = cls; span.textContent = text; span.title = text;
    const rb = $("#runBtn"); rb.classList.toggle("stop", !!act);
    rb.innerHTML = (act ? SVG_STOP : SVG_PLAY) + `<span>${act ? "Dừng" : "Chạy pipeline"}</span>`;
    $("#runBtn2").textContent = act ? "Dừng" : "Chạy hàng đợi";
  }
  function renderJobs() {
    const jobs = (S.jobs.items || []).slice().reverse();
    $("#jobOk").textContent = jobs.filter(j => j.state === "DONE").length + " done";
    $("#jobErr").textContent = jobs.filter(j => ["FAILED", "BLOCKED", "INTERRUPTED"].includes(j.state)).length + " failed";
    const act = activeJob();
    $("#jobSub").textContent = jobs.length ? `${jobs.length} job · ${act ? "đang chạy " + fmtDur(act.elapsed) : "rảnh"}` : "chưa chạy";
    const jl = $("#jobList");
    if (!jobs.length) jl.innerHTML = `<div class="empty" style="padding:20px">Chọn stage rồi bấm “Chạy hàng đợi”.</div>`;
    else {
      const near = jl.scrollHeight - jl.scrollTop - jl.clientHeight < 40;
      jl.innerHTML = jobs.slice(-60).map(j => `<button class="job" data-job="${esc(j.id)}"><span class="tag h">${esc(stageCode(stageOfScript(j.stage) || "") || "—")}</span>
        <span style="min-width:0"><span class="mono" style="font-size:11px;display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(j.label)} · ${esc(j.short)}</span>
        <span class="bar"><i style="width:${j.total ? Math.round(j.done / j.total * 100) : j.state === "DONE" ? 100 : 0}%"></i></span></span><span class="pill ${STATE_CLS[j.state] || "idle"}">${esc(j.state)}</span></button>`).join("");
      if (near) jl.scrollTop = jl.scrollHeight;
    }
    const cur = act || jobs[jobs.length - 1];
    $("#runProg").style.width = (cur && cur.total ? cur.done / cur.total * 100 : 0) + "%";
    const term = jobs.filter(j => j.rc != null).slice(-8);
    $("#exitCodes").innerHTML = term.map(j => `<span class="code-chip ${j.rc === 2 ? "two" : j.rc === 0 ? "" : "one"}">${esc(stageCode(stageOfScript(j.stage) || "") || j.short)} → exit <b>${esc(j.rc)}</b></span>`).join("")
      || `<span style="font-size:11px;color:var(--dim)">Exit code: 0 = sạch · 2 = có input bị từ chối (01) · khác 0 = lỗi.</span>`;
  }
  $("#jobList").onclick = e => { const b = e.target.closest("[data-job]"); if (!b) return; const j = (S.jobs.items || []).find(x => x.id === b.dataset.job); if (j) openJob(j); };
  /* MỚI (stage-00 routes): READY / NOT READY per route, the RESULT verdict, native/codec and package
   * status. Only observed values are shown: an unobserved route is labelled, never derived from RESULT. */
  function envHtml(env) {
    const routes = env.routes || {}, res = env.result, pk = env.packages || {}, nat = env.native || {}, cod = env.codecs || {};
    const row = "display:flex;gap:5px;flex-wrap:wrap;align-items:center";
    const pill = st => `<span class="pill ${st === "READY" ? "ready" : "err"}">${esc(st)}</span>`;
    const tags = (list, cls) => (list || []).map(x => `<span class="tag ${cls}" style="white-space:normal">${esc(x)}</span>`).join("");
    const cut = complete => complete === false ? `<span class="tag a" title="Dòng log bị cắt hoặc có mục ngoài từ vựng cố định; phần đó không hiển thị">danh sách chưa đầy đủ</span>` : "";
    const counted = res && Array.isArray(res.routes) ? res.routes : null, unseen = ENV_ROUTES.filter(r => !routes[r]);
    let html = "";
    if (res) html += `<div style="${row};margin-bottom:10px">${pill(res.status)}<span class="mono" style="font-size:11px;color:var(--muted)">RESULT · route quyết định exit code: ${esc((counted || []).join(", "))}</span>`
      + ((res.unavailable || []).length ? `<span style="font-size:11px;color:var(--dim)">thiếu bắt buộc:</span>${tags(res.unavailable, "r")}` : "") + `${cut(res.complete)}</div>`;
    if (res || unseen.length < ENV_ROUTES.length) {
      html += `<div style="display:grid;grid-template-columns:auto auto minmax(0,1fr);gap:7px 10px;align-items:center;font-size:11.5px">` + ENV_ROUTES.map(r => {
        const v = routes[r], extra = counted && !counted.includes(r) ? `<span style="color:var(--dim)">(không tính vào exit code)</span>` : "";
        const name = `<span class="mono" style="color:var(--ink)">${esc(r)}</span>`, flow = `<span style="color:var(--dim)">${esc(ENV_ROUTE_FLOW[r])}</span>`;
        if (!v) return `${name}<span class="pill idle">chưa quan sát</span><span style="${row}">${flow}<span style="color:var(--dim)">— dòng route không có trong log giữ lại</span>${extra}</span>`;
        const optional = (v.optional_missing || []).length ? `<span style="color:var(--dim)">tuỳ chọn thiếu:</span>${tags(v.optional_missing, "")}` : "";
        return `${name}${pill(v.status)}<span style="${row}">${flow}${tags(v.unavailable, "r")}${optional}${cut(v.complete)}${extra}</span>`;
      }).join("") + `</div>`;
      if (unseen.length) html += `<div class="note">Supervisor chỉ giữ 2 KB cuối của stdout; route không có trong phần đó để trống, không suy ra từ RESULT.</div>`;
    }
    const natLabel = (k, v) => v.status === "OK" ? `${k}: thư viện native OK ${v.version || ""}` : `${k}: ${ENV_STATUS_VI[v.status] || v.status}`;
    const sys = Object.entries(nat).map(([k, v]) => `<span class="tag ${v.status === "OK" ? "g" : "r"}">${esc(natLabel(k, v).trim())}</span>`)
      .concat(Object.entries(cod).map(([k, v]) => `<span class="tag ${v.status === "OK" ? "g" : "r"}">TIFF ${esc(k)}: ${esc(v.status === "OK" ? "OK" : ENV_STATUS_VI[v.status] || v.status)}</span>`));
    if (typeof env.cuda_available === "boolean") sys.push(`<span class="tag ${env.cuda_available ? "c" : ""}">CUDA: ${env.cuda_available ? "có" + (isNum(env.cuda_device_count) ? " · " + esc(env.cuda_device_count) + " GPU" : "") : "không"}</span>`);
    if (sys.length) html += `<p class="sect-t" style="margin:12px 0 6px">Thư viện native · TIFF codec · GPU</p><div style="${row}">${sys.join("")}</div>`;
    const pks = Object.entries(pk).map(([k, v]) => { const n = nat[k], ok = v.status === "OK";
      const txt = ok ? `${k} ${v.version || ""}` : n && n.status !== "OK" ? `${k}: ${ENV_STATUS_VI[n.status] || n.status}` : `${k}: MISSING`;
      return `<span class="tag ${ok ? "" : "a"}">${esc(txt.trim())}</span>`; });
    if (pks.length) html += `<p class="sect-t" style="margin:12px 0 6px">Package (${pks.length} quan sát được)</p><div style="${row}">${pks.join("")}</div>`;
    return html + `<details class="adv" style="margin-top:10px"><summary>JSON đã lọc</summary><div class="jsonview" style="max-height:26vh">${jsonHtml(env)}</div></details>`;
  }
  function openJob(j) {
    const active = ["RUNNING", "PENDING", "CANCELLING"].includes(j.state), retry = ["FAILED", "CANCELLED", "INTERRUPTED"].includes(j.state);
    const env = j.env && Object.keys(j.env).length ? `<p class="sect-t" style="margin-top:12px">Kết quả kiểm tra môi trường</p>${envHtml(j.env)}` : "";  // SỬA (stage-00 routes)
    openModal(`${j.label} · ${j.short}`,
      `<div style="display:flex;gap:8px;margin-bottom:12px;flex-wrap:wrap"><span class="pill ${STATE_CLS[j.state] || "idle"}">${esc(j.state)}</span>
        <span class="tag h">${j.done}/${j.total} lệnh</span>${j.stage ? `<span class="tag">${esc(j.stage)}</span>` : ""}</div>
       <dl class="kv"><dt>trạng thái</dt><dd>${esc(STATE_VI[j.state] || j.state)}</dd><dt>thời gian đo được</dt><dd>${fmtDur(j.elapsed)}</dd>
        <dt>peak RSS</dt><dd>${isNum(j.rss) && j.rss > 0 ? bytes(j.rss) + " (supervisor đo)" : "—"}</dd><dt>VRAM</dt><dd>không đo bởi supervisor</dd>
        <dt>returncode</dt><dd>${j.rc == null ? "—" : esc(j.rc)}</dd><dt>lỗi</dt><dd>${j.error ? esc(j.error) + " — " + esc(ERROR_VI[j.error] || "") : "—"}</dd>
        <dt>tạo lúc</dt><dd>${j.created ? new Date(j.created * 1000).toLocaleString("vi-VN") : "—"}</dd></dl>
       <p class="sect-t" style="margin-top:12px">Nhật ký (đã lọc định danh)</p>
       <div class="log" style="height:auto;max-height:26vh">${esc(j.tail || "Chưa có log. Nhật ký chỉ giữ trạng thái và chỉ số.")}</div>${env}`,
      [...(active ? [{label: "Hủy job", cls: "btn danger", fn: b => { send("cancel", {id: j.id}, {btn: b}); closeModal(); }}] : []),
       ...(retry ? [{label: "Chạy lại từ bước chưa hoàn tất", cls: "btn primary", fn: b => { send("retry", {id: j.id}, {btn: b}); closeModal(); }}] : []),
       {label: "Đóng", cls: "btn", fn: closeModal}], !!(j.env && (j.env.routes || j.env.result)));  // SỬA: wide for the route table
  }
  function visibleEvents() {
    const f = S.ui.logFilter;
    return (S.events || []).filter(l => l.id > S.logClearedAt && (f === "all" || l.lv === f || (f === "WARN" && l.lv === "QC")));
  }
  function renderLog() {
    const lines = visibleEvents(), box = $("#log");
    $$("#logFilter button").forEach(x => x.classList.toggle("on", x.dataset.v === S.ui.logFilter));
    const near = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
    box.innerHTML = lines.slice(-320).map(l => `<div class="l"><span class="t">${esc(l.t)}</span><span class="lv ${esc(l.lv)}">${esc(l.lv)}</span><span class="m">${esc(l.m)}</span></div>`).join("");
    $("#logCount").textContent = `${lines.length} dòng${lines.length > 320 ? " (320 cuối)" : ""}`;
    if (near) box.scrollTop = box.scrollHeight;
  }
  const ICON = k => k === "image" ? "▣" : k === "csv" || k === "tsv" ? "▤" : k === "h5" ? "◈" : k === "directory" ? "▸" : k === "npz" ? "◇" : "{}";
  function renderArtifacts() {
    const a = S.art, tree = $("#artTree");
    if (!a || !a.groups) { tree.innerHTML = `<div class="empty" style="padding:18px;font-size:12px">Chưa đọc artifact.</div>`; $("#artCount").textContent = "0"; return; }
    let n = 0;
    tree.innerHTML = a.groups.map(g => { n += (g.items || []).length;
      return `<div class="fold" title="${esc(g.label)}">▾ ${esc(g.label)}/</div>` + (g.missing ? `<div class="miss">chưa tồn tại</div>` : g.error ? `<div class="miss">${esc(g.error)}</div>` :
        (g.items || []).length ? g.items.map(it => `<button class="f" data-tok="${esc(it.tok)}" data-kind="${esc(it.kind)}"><span style="color:var(--eosin-400)">${ICON(it.kind)}</span><span class="fn">${esc(it.name)}</span><span class="sz">${it.kind === "directory" ? "dir" : bytes(it.size)}</span></button>`).join("") + (g.more ? `<div class="miss">+ thêm mục — xem ở tab Artifacts</div>` : "")
        : `<div class="miss">trống</div>`); }).join("");
    $("#artCount").textContent = n + " file";
  }
  $("#artTree").onclick = e => { const b = e.target.closest("[data-tok]"); if (!b) return;
    if (b.dataset.kind === "directory") { setView("artifacts"); send("browse", {tok: b.dataset.tok, page: 1}); }
    else { S.lastInspectTok = b.dataset.tok; send("inspect", {tok: b.dataset.tok}); } };
  $("#refreshArt").onclick = e => send("artifacts", {shared: currentShared()}, {btn: e.currentTarget});

  /* ---------- 12. features ---------- */
  function quickSelect(sid, dest, label, extra) {
    const o = optSpec(sid, dest); if (!o) return "";
    const v = optVal(sid, dest);
    let opts;
    if (o.choices) opts = o.choices.slice();
    else opts = Array.from(new Set([...(extra || []), o.default, v].filter(x => x != null))).sort((a, b) => a - b);
    const none = o.default == null && !o.choices ? `<option value="">mặc định CLI</option>` : "";
    return `<div style="min-width:120px;flex:1;max-width:230px"><label class="fl">${esc(label)}</label><select data-quick="${sid}|${dest}">${none}${opts.map(c => `<option value="${esc(c)}" ${sameVal(c, v) ? "selected" : ""}>${esc(c)}${c === o.default ? " · mặc định" : ""}</option>`).join("")}</select></div>`;
  }
  function buildFeatureQuick() {
    const fp = optSpec("04", "fp16");
    $("#featQuick").innerHTML = quickSelect("04", "backbone", "--backbone") + quickSelect("04", "embedding_space", "--embedding-space") +
      quickSelect("04", "batch_size", "--batch-size", [32, 64, 128, 256]) + quickSelect("04", "num_workers", "--num-workers", [0, 2, 4, 6, 8]) +
      quickSelect("04", "device", "--device") +
      (fp ? `<div class="tog" style="width:130px"><span>fp16</span><button class="switch ${optVal("04", "fp16") ? "on" : ""}" data-quickbool="04|fp16" role="switch" title="Tắt = --no-fp16"></button></div>` : "") +
      `<div class="tog locked" style="width:170px" title="04 tự quyết định chuẩn hoá L2 theo encoder/embedding space; không có tham số CLI"><span>normalize L2</span><button class="switch on" disabled></button></div>` +
      (optSpec("04b", "patch_map") ? `<div style="min-width:200px;flex:1"><label class="fl">--patch-map (04b) · CSV patch cha</label><input type="text" data-quicktext="04b|patch_map" value="${esc(optVal("04b", "patch_map") || "")}" placeholder="bắt buộc cho toạ độ synthetic"></div>` : "");
  }
  function buildBankQuick() {
    $("#bankQuick").innerHTML = quickSelect("bank", "bank_size", "--bank-size", [5000, 20000, 50000, 100000]) + quickSelect("bank", "topk", "--topk", [5, 10, 20, 50]) +
      quickSelect("bank", "profile", "--profile") +
      `<button class="btn sm" id="buildBank">Build bank</button><button class="btn sm primary" id="scoreBank">Score</button>`;
    $("#buildBank").onclick = () => { setOpt("bank", "operation", "build", true); openStageModal("bank", null, "P26 · build normal bank"); };
    $("#scoreBank").onclick = () => { setOpt("bank", "operation", "score", true); openStageModal("bank", null, "P26 · score bằng bank"); };
  }
  function syncQuick() {
    $$("[data-quick]").forEach(el => { const [sid, dest] = el.dataset.quick.split("|"); const v = optVal(sid, dest); if (host.activeElement !== el) el.value = v == null ? "" : String(v); });
    $$("[data-quickbool]").forEach(el => { const [sid, dest] = el.dataset.quickbool.split("|"); el.classList.toggle("on", !!optVal(sid, dest)); });
    $$("[data-quicktext]").forEach(el => { const [sid, dest] = el.dataset.quicktext.split("|"); if (host.activeElement !== el) el.value = optVal(sid, dest) || ""; });
  }
  root.addEventListener("change", e => {
    const t = e.target;
    if (t.dataset && t.dataset.quick) { const [sid, dest] = t.dataset.quick.split("|"); const o = optSpec(sid, dest);
      let v = t.value === "" ? null : t.value; if (v != null && !o.choices && (o.kind === "int" || o.kind === "float")) v = Number(v);
      if (v != null && o.choices) v = o.choices.find(c => String(c) === t.value) ?? v;
      setOpt(sid, dest, v); renderFeatures(); Sound.play("tick"); }
  });
  root.addEventListener("click", e => { const t = e.target.closest("[data-quickbool]"); if (!t) return; const [sid, dest] = t.dataset.quickbool.split("|"); setOpt(sid, dest, !optVal(sid, dest)); t.classList.toggle("on", !!optVal(sid, dest)); Sound.play("tick"); });
  root.addEventListener("input", e => { const t = e.target; if (t.dataset && t.dataset.quicktext) { const [sid, dest] = t.dataset.quicktext.split("|"); setOpt(sid, dest, t.value || null, true); } });
  function renderFeatures() {
    const b = optVal("04", "backbone"), es = optVal("04", "embedding_space");
    $("#encTag").textContent = `${b || "backbone mặc định"} · ${es || "embedding mặc định"}`;
    syncQuick();
    if (!S.features && !S.featAsked && S.ui.featDir) { S.featAsked = true; send("features", {dir: S.ui.featDir}); }
    const F = S.features, items = F && F.items ? F.items : [];
    $("#featSub").textContent = F ? `${items.length} file${F.more ? "+" : ""}` : "chưa đọc";
    $("#featEmpty").classList.toggle("hidden", !!(F && (items.length || F.error)));
    if (F && F.error) $("#featBody").innerHTML = `<tr><td class="err">${esc(F.error)}</td></tr>`;
    else $("#featBody").innerHTML = items.map(f => {
      const al = f.align || {}, keys = Object.keys(al), ok = keys.length && keys.every(k => al[k]);
      return `<tr><td class="mono" style="font-size:11px" title="${esc(f.name)}">${esc(f.name)}</td>
        <td class="mono" style="font-size:11px;color:var(--eosin-300)">${isNum(f.rows) ? nf(f.rows) + "×" + nf(f.dim) : "—"}</td>
        <td><span class="pill ${f.error ? "err" : keys.length ? (ok ? "ready" : "err") : "idle"}" title="${esc(keys.map(k => k + ":" + (al[k] ? "ok" : "lệch")).join(" · "))}">${f.error ? "lỗi đọc" : keys.length ? (ok ? "căn hàng OK" : "lệch hàng") : "—"}</span></td>
        <td class="mono" style="font-size:10px;color:var(--dim)">${esc(f.dtype || "")}${f.normalization ? " · " + esc(f.normalization) : ""}</td>
        <td>${f.encoder ? `<span class="tag c">${esc(f.encoder)}</span>` : ""}</td>
        <td style="text-align:right">${f.tok && !f.error ? `<button class="btn sm ghost" data-exp="${esc(f.tok)}" title="Lưu bản sao file này vào thư mục bạn chọn${isNum(f.size) ? " · " + bytes(f.size) : ""}">⤓ .h5</button>` : ""}</td></tr>`; }).join("");
    if (host.activeElement !== $("#featDir")) $("#featDir").value = S.ui.featDir || "";
    renderHits(); renderExports();
  }
  $("#featLoad").onclick = e => { const d = $("#featDir").value.trim(); if (!d) { toast("Nhập thư mục feature", "err"); return; } S.ui.featDir = d; save(); send("features", {dir: d}, {btn: e.currentTarget}); };
  $("#featDir").addEventListener("keydown", e => { if (e.key === "Enter") $("#featLoad").click(); });
  $("#expFeat").onclick = () => {
    const items = S.features && S.features.items || [];
    if (!items.length) { toast("Chưa có feature", "err"); return; }
    download("features_pseudonymized.csv", toCSV(items.map(f => ({file: f.name, n_patches: f.rows, feat_dim: f.dim, dtype: f.dtype, encoder: f.encoder || "", normalization: f.normalization || "",
      aligned: Object.keys(f.align || {}).length ? Object.values(f.align).every(Boolean) : ""})), ["file", "n_patches", "feat_dim", "dtype", "encoder", "normalization", "aligned"]), "text/csv");
    toast("Đã tải features.csv (đã pseudonymize)", "ok");
  };
  $("#run04").onclick = () => openStageModal("04", null, "04 · trích feature");
  $("#run04b").onclick = () => openStageModal("04b", null, "04b · re-encode VLM từ toạ độ");
  $("#scoreLoad").onclick = e => { const p = $("#scorePath").value.trim(); if (!p) { toast("Nhập đường dẫn score .npz", "err"); return; } S.ui.scorePath = p; save();
    send("score", {path: p, k: Number(optVal("bank", "topk")) || 10, tok: S.st ? S.st.tok : null}, {btn: e.currentTarget}); };
  function renderHits() {
    const H = S.hits;
    $("#bankSub").textContent = H && !H.error ? `${esc(H.label || "score")} · ${nf(H.rows)} dòng` : "chưa có score";
    $("#promptChips").innerHTML = (H && H.label ? `<button class="pchip on">${esc(H.label)}</button>` : "") + `<button class="pchip" disabled title="Stage 07 (prompt VLM) chưa có trong source">prompt VLM (07) · chưa có</button>`;
    const box = $("#hits");
    if (!H) { box.innerHTML = `<div style="font-size:11.5px;color:var(--dim);padding:8px 0">Chạy P26 score rồi nhập file .npz để xem top-k patch có điểm cao nhất.</div>`; return; }
    if (H.error) { box.innerHTML = `<div class="err">${esc(H.error)}</div>`; return; }
    box.innerHTML = (H.items || []).map((h, k) => `<button class="hit" data-hit="${k}">${h.img ? `<img src="${h.img}" alt="">` : `<span class="ph"></span>`}
      <span style="min-width:0"><span class="mono" style="font-size:10.5px;display:block;overflow:hidden;text-overflow:ellipsis">${esc(h.pid)}</span>
      <span style="font-size:10px;color:var(--dim)">x${esc(h.x)} y${esc(h.y)}${h.i >= 0 ? " · mở trong Studio" : ""}</span>
      <span class="bar"><i style="width:${(clamp(H.calibrated ? h.score : (H.max > H.min ? (h.score - H.min) / (H.max - H.min) : 0), 0, 1) * 100).toFixed(0)}%"></i></span></span>
      <span class="sc">${Number(h.score).toFixed(3)}</span></button>`).join("") || `<div class="hint">NPZ không có dòng nào.</div>`;
  }
  $("#hits").onclick = e => { const b = e.target.closest("[data-hit]"); if (!b || !S.hits) return; const h = S.hits.items[+b.dataset.hit];
    if (h && h.i >= 0 && S.st) { focusPatch(h.i); Sound.play("tick"); } else toast("Patch này không thuộc slide đang mở trong Studio", "info"); };

  /* ---------- 13. stage modal (standalone full form) ---------- */
  function openStageModal(sid, preset, title, note) {
    const st = S.stageById[sid]; if (!st) { toast("Stage không có trong catalog", "err"); return; }
    if (preset) Object.entries(preset).forEach(([k, v]) => setOpt(sid, k, v, true));
    openModal(title || st.title, `<div class="hint" style="margin-bottom:6px">${esc(st.desc || "")}</div>${note ? `<div class="note" style="margin:0 0 10px">${esc(note)}</div>` : ""}<div id="stageModalForm"></div>
      <div class="grid2" style="margin-top:6px"><div class="fopt"><div class="fl"><span>RAM tối đa (GB)</span></div><input type="number" min="0.25" step="0.25" id="mdRam" value="${esc(S.ui.limits.ram_gb != null ? S.ui.limits.ram_gb : S.limits.ram_gb)}"></div>
      <div class="fopt"><div class="fl"><span>Timeout mỗi lệnh (giây)</span></div><input type="number" min="1" step="60" id="mdTimeout" value="${esc(S.ui.limits.timeout_s != null ? S.ui.limits.timeout_s : S.limits.timeout_s)}"></div></div>`,
      [{label: "Huỷ", cls: "btn", fn: closeModal}, {label: "Tạo lệnh", cls: "btn primary", fn: b => {
        const req = collectRequest([sid], true);
        const r = parseFloat($("#mdRam").value), t = parseFloat($("#mdTimeout").value);
        if (isFinite(r)) req.limits.ram_gb = r; if (isFinite(t)) req.limits.timeout_s = t;
        send("preview", req, {btn: b}); }}], true);
    renderForm(sid, $("#stageModalForm"), {});
  }

  /* ---------- 13b. nạp input từ ngoài (00c) & xuất .h5 — MỚI (INPUT-IMPORT) ----------
   * Trình duyệt chỉ thấy token/pseudonym; đường dẫn thô đi từ hộp thoại native (launcher hoặc process tkinter)
   * thẳng tới Python. Quét chỉ đọc header; copy là job 00c qua bản xem đã che; xuất .h5 là process riêng. */
  function rootLabel(route, roots) {
    const key = route === "wsi" ? "raw_dir" : route === "patch_small" ? "prepped_small" : "prepped_large";
    return String((roots && roots[route]) || sharedVal(key) || "").replace(/\\/g, "/");
  }
  function presetText(route, roots) {
    const r = rootLabel(route, roots);
    return route === "wsi" ? `01 → 02 → 03 → 04 (--raw-dir ${r} --recursive --overwrite)`
      : `03b → 04 (--input-dir ${r}, --mode ${route === "patch_small" ? "resize" : "grid"})`;
  }
  function impUnitOk(u) { const r = S.impSel[u.tok]; return !!r && !u.errors.length && u.allowed.includes(r) && !(u.dest[r] && u.dest[r].state === "conflict"); }
  function setImport(v) {
    S.impRev = v ? v.rev : null; S.imp = v; S.impSel = {}; S.impInc = {};
    (v ? v.units : []).forEach(u => {
      S.impSel[u.tok] = u.suggested && u.allowed.includes(u.suggested) ? u.suggested : null;
      S.impInc[u.tok] = !u.unsupported && impUnitOk(u);
    });
    if ($("#modal").classList.contains("on") && $("#mdBody").querySelector("[data-impview]")) openImport();
  }
  function impCounts() {
    const c = {patch_small: 0, patch_large: 0, wsi: 0}, b = {patch_small: 0, patch_large: 0, wsi: 0};
    (S.imp ? S.imp.units : []).forEach(u => { if (S.impInc[u.tok] && impUnitOk(u)) { c[S.impSel[u.tok]]++; b[S.impSel[u.tok]] += u.bytes; } });
    return {c, b, n: c.patch_small + c.patch_large + c.wsi, bytes: b.patch_small + b.patch_large + b.wsi};
  }
  function routeCards(counts) {
    const small = S.imp ? S.imp.small_max : 224, roots = S.imp ? S.imp.roots : null;
    const rule = {patch_small: `patch đã cắt, cả hai cạnh ≤ ${small} px (vd. ${small}×${small})`, patch_large: `ảnh / patch lớn hơn ${small} px`,
      wsi: "svs · ndpi · mrxs · tif pyramid · qptiff · bif · vms"};
    return `<div class="imp-guide">${ROUTES.map(r => {
      const label = roots && roots[r] ? roots[r].label : rootLabel(r), n = counts ? counts.c[r] : 0;
      const free = roots && roots[r] && isNum(roots[r].free) ? "trống " + bytes(roots[r].free) : "";
      const low = counts && n && roots && roots[r] && isNum(roots[r].free) && counts.b[r] > roots[r].free;
      return `<div class="route-card r-${r === "wsi" ? "wsi" : r === "patch_small" ? "small" : "large"}${n ? " on" : ""}">${counts ? `<span class="cnt">${nf(n)}</span>` : ""}
        <b>${esc(ROUTE_LABEL[r])}</b><span class="rule">${esc(rule[r])}</span>
        <span class="path" title="${esc(label)}/‹tên input›/">${esc(label)}/‹tên input›/</span>
        <span class="flow">${esc(ROUTE_FLOW[r])}</span>
        <span class="flow${low ? " low" : ""}">${counts && n ? "cần " + bytes(counts.b[r]) + (free ? " · " : "") : ""}${esc(free)}${low ? " — không đủ chỗ" : ""}</span></div>`; }).join("")}</div>`;
  }
  function importStartBody() {
    const mode = dialogMode();
    const how = mode === "desktop" ? "Hộp thoại của cửa sổ PatchLab." : mode === "tk" ? "Hộp thoại hệ thống mở trên máy này (có thể nằm sau cửa sổ trình duyệt)."
      : "Môi trường này không mở được hộp thoại — dán đường dẫn bên dưới.";
    return `<div data-impview="start">
      <p class="sect-t">Hướng dẫn chọn đúng input</p>${routeCards(null)}
      <p class="sect-t" style="margin-top:4px">Chọn file hoặc thư mục</p>
      <div class="imp-pick"><button class="btn primary" data-imp="files" ${mode === "none" ? "disabled" : ""}>Chọn file…</button>
        <button class="btn" data-imp="folder" ${mode === "none" ? "disabled" : ""}>Chọn thư mục patch / DICOM…</button><span class="hint" style="margin:0">${esc(how)}</span></div>
      <details class="adv" ${mode === "none" ? "open" : ""}><summary>Hoặc dán đường dẫn</summary>
        <textarea id="impPaths" rows="3" aria-label="Đường dẫn input, mỗi dòng một mục" placeholder="Mỗi dòng một file hoặc thư mục"></textarea>
        <div style="display:flex;justify-content:flex-end;margin-top:6px"><button class="btn sm" data-imp="paths">Quét đường dẫn</button></div></details>
      <div class="note">Nhận .svs .ndpi .mrxs (kèm thư mục .dat/.ini cùng tên) .tif/.tiff/.ome.tiff/.btf .qptiff .bif .vms/.vmu, ảnh .png/.jpg/.jpeg và thư mục patch.
        .isyntax .czi .dcm .scn .svslide chỉ được copy để lưu (chưa có stage đọc). GUI chỉ đọc header để gợi ý route; file gốc không bị sửa hay xoá.
        Mỗi input được copy vào một thư mục mới cùng tên với file (hiển thị dạng pseudonym).</div></div>`;
  }
  function sizeNote(u, route, small) {
    if (!u.dims_max || !route || route === "wsi") return [];
    const big = Math.max(u.dims_max[0], u.dims_max[1]) > small;
    if (route === "patch_small" && big) return [{c: "", t: `Lớn hơn ${small} px nhưng đang chọn Patch nhỏ: 03b --mode resize biến mỗi ảnh thành MỘT patch.`}];
    if (route === "patch_large" && !big) return [{c: "", t: `≤ ${small} px nhưng đang chọn Patch lớn: 03b --mode grid không cắt được ô nào từ ảnh nhỏ hơn kích thước patch.`}];
    return [];
  }
  function ignoredNote(u) {
    const g = u.ignored || {}, parts = [g.wsi ? `${g.wsi} file WSI` : "", g.folders ? `${g.folders} thư mục con` : "", g.other ? `${g.other} file khác` : "",
      g.links ? `${g.links} liên kết` : "", g.hidden ? `${g.hidden} file ẩn` : ""].filter(Boolean);
    return parts.length ? [{c: "i", t: "Không nạp theo thư mục: " + parts.join(", ") + "."}] : [];
  }
  function importReviewBody() {
    const I = S.imp, counts = impCounts(), small = I.small_max;
    const rows = I.units.map(u => {
      const sel = S.impSel[u.tok], inc = !!S.impInc[u.tok], bad = u.errors.length > 0, d = sel ? u.dest[sel] : null;
      const dims = u.dims_max ? (u.dims_min && (u.dims_min[0] !== u.dims_max[0] || u.dims_min[1] !== u.dims_max[1])
        ? `${nf(u.dims_min[0])}×${nf(u.dims_min[1])} … ${nf(u.dims_max[0])}×${nf(u.dims_max[1])}` : `${nf(u.dims_max[0])}×${nf(u.dims_max[1])}`) : "—";
      const extra = [u.levels > 1 ? `${u.levels} tầng` : "", isNum(u.channels) && u.channels !== 3 ? `${u.channels} kênh` : "", isNum(u.bit_depth) && u.bit_depth !== 8 ? `${u.bit_depth}-bit` : ""].filter(Boolean).join(" · ");
      const seg = `<div class="seg" data-route="${esc(u.tok)}">${ROUTES.map(r => `<button data-v="${r}" class="${sel === r ? "on" : ""}" ${u.allowed.includes(r) && !bad ? "" : "disabled"} title="${esc(ROUTE_FLOW[r])}">${esc(ROUTE_LABEL[r])}${u.suggested === r ? " ★" : ""}</button>`).join("")}</div>`;
      const pill = bad ? `<span class="pill err">lỗi</span>` : !sel ? `<span class="pill warn">chọn route</span>`
        : d ? `<span class="pill ${d.state === "new" ? "ready" : d.state === "present" ? "idle" : "err"}" title="${esc(d.text)}">${d.state === "new" ? "mới" : d.state === "present" ? "đã có" : "xung đột"}</span>` : "";
      const notes = [...u.errors.map(x => ({c: "e", t: x.text})), ...(d && d.state !== "new" ? [{c: d.state === "present" ? "i" : "e", t: "Đích: " + d.text}] : []),
        ...u.warnings.map(x => ({c: "", t: x.text})), ...sizeNote(u, sel, small), ...ignoredNote(u)];
      return `<tr class="${bad ? "bad" : ""}${inc && impUnitOk(u) ? " pick" : ""}"><td><button class="cbx ${inc ? "on" : ""}" data-inc="${esc(u.tok)}" ${bad ? "disabled" : ""} aria-label="Nạp input này">${SVG_CHECK}</button></td>
        <td><span class="mono">${esc(u.name)}</span><div class="sub">${u.origin === "folder" ? "thư mục" : "file"} · ${nf(u.files)} file${u.ext ? " · " + esc(u.ext) : ""}</div></td>
        <td>${esc(FAMILY_VI[u.family] || u.family)}${extra ? `<div class="sub">${esc(extra)}</div>` : ""}</td>
        <td class="mono">${esc(dims)}${u.probed > 1 ? `<div class="sub">${nf(u.probed)} file đã đọc header</div>` : ""}</td>
        <td class="mono">${bytes(u.bytes)}</td><td>${seg}</td><td>${pill}</td></tr>`
        + (notes.length ? `<tr class="nrow"><td></td><td colspan="6"><div class="imp-notes">${notes.map(n => `<div class="n ${n.c}">${esc(n.t)}</div>`).join("")}</div></td></tr>` : "");
    }).join("");
    return `<div data-impview="review">${routeCards(counts)}
      <div class="imp-sum"><span class="tag h">${nf(I.units.length)} input</span><span class="tag g">${nf(counts.n)} sẽ nạp</span><span class="tag">${bytes(counts.bytes)}</span>
        <span class="hint" style="margin:0">★ = gợi ý từ header. Patch ≤ ${small}×${small} px → Patch nhỏ · lớn hơn → Patch lớn · WSI → slides.</span></div>
      <div class="csvwrap imp-table"><table><thead><tr><th></th><th>input (pseudonym)</th><th>loại</th><th>kích thước</th><th>dung lượng</th><th>route</th><th>đích</th></tr></thead><tbody>${rows}</tbody></table></div>
      <details class="adv" style="margin-top:8px"><summary>Dán thêm đường dẫn</summary>
        <textarea id="impPaths" rows="2" aria-label="Đường dẫn input, mỗi dòng một mục" placeholder="Mỗi dòng một file hoặc thư mục"></textarea>
        <div style="display:flex;justify-content:flex-end;margin-top:6px"><button class="btn sm" data-imp="paths-append">Thêm vào danh sách</button></div></details>
      <div class="tog" style="margin-top:4px"><span>Kiểm tra SHA-256 sau khi copy (đọc lại file đích — chậm hơn)</span><button class="switch ${S.impVerify ? "on" : ""}" data-impverify role="switch" aria-checked="${S.impVerify}"></button></div>
      <div class="note">Sau khi tạo job nạp, tab Runs tự chọn luồng: Patch nhỏ → 03b (--mode resize) → 04 · Patch lớn → 03b (--mode grid) → 04 · WSI → 01 (--recursive --overwrite) → 02 → 03 → 04. Chạy pipeline khi job nạp đã xong.</div></div>`;
  }
  function openImport() {
    if (!serverCan("import_scan")) { needRestart("Nạp input từ ngoài"); return; }
    const review = !!(S.imp && S.imp.units && S.imp.units.length), counts = review ? impCounts() : null;
    const keep = $(".imp-table", $("#mdBody")), top = keep ? keep.scrollTop : 0;
    openModal("Nạp input từ ngoài", review ? importReviewBody() : importStartBody(), review ? [
      {label: "Bỏ danh sách", cls: "btn ghost", fn: () => { setImport(null); send("import_clear", {}); openImport(); }},
      {label: "+ File…", cls: "btn", fn: b => pickImport("files", true, b), disabled: dialogMode() === "none", title: "Thêm file vào danh sách"},
      {label: "+ Thư mục…", cls: "btn", fn: b => pickImport("folder", true, b), disabled: dialogMode() === "none", title: "Thêm thư mục patch / DICOM"},
      {label: `Nạp ${nf(counts.n)} input`, cls: "btn primary", fn: b => submitImport(b), disabled: !counts.n}]
      : [{label: "Đóng", cls: "btn", fn: closeModal}], true);
    const table = $(".imp-table", $("#mdBody")); if (table && top) table.scrollTop = top;
  }
  async function pickImport(mode, append, btn) {
    const api = desktopApi();
    if (api) {
      if (btn) btn.classList.add("busy");
      let r = null; try { r = await api.pick(mode); } catch (e) { r = {error: "js"}; }
      if (btn) btn.classList.remove("busy");
      if (!r || !r.token) { if (r && r.error) toast(r.error === "busy" ? "Một hộp thoại khác đang mở" : "Không mở được hộp thoại", "info"); return; }
      send("import_scan", {handoff: r.token, append: !!append, shared: currentShared()}, {btn, timeoutMs: 15 * 60 * 1000});
    } else if (S.env.tk) send("import_scan", {dialog: mode, append: !!append, shared: currentShared()}, {btn, timeoutMs: DIALOG_WAIT_MS});
    else toast("Không mở được hộp thoại — dán đường dẫn", "err");
  }
  function scanTyped(btn, append) {
    const lines = ($("#impPaths").value || "").split(/\r?\n/).map(x => x.trim()).filter(Boolean);
    if (!lines.length) { toast("Dán ít nhất một đường dẫn", "err"); return; }
    send("import_scan", {paths: lines, append: !!append, shared: currentShared()}, {btn, timeoutMs: 15 * 60 * 1000});
  }
  function submitImport(btn) {
    const I = S.imp; if (!I) return;
    const units = I.units.filter(u => S.impInc[u.tok] && impUnitOk(u)).map(u => ({tok: u.tok, route: S.impSel[u.tok]}));
    if (!units.length) { toast("Chưa chọn input hợp lệ để nạp", "err"); return; }
    send("import_submit", {id: I.id, units, verify: S.impVerify, shared: currentShared(),
      limits: {ram_gb: S.ui.limits.ram_gb != null ? S.ui.limits.ram_gb : S.limits.ram_gb, timeout_s: S.ui.limits.timeout_s != null ? S.ui.limits.timeout_s : S.limits.timeout_s}}, {btn});
  }
  $("#mdBody").addEventListener("click", e => {
    const t = e.target, at = s => t.closest && t.closest(s);
    const pick = at("[data-imp]");
    if (pick) { const m = pick.dataset.imp; if (m.startsWith("paths")) scanTyped(pick, m === "paths-append"); else pickImport(m, false, pick); return; }
    const inc = at("[data-inc]");
    if (inc && !inc.disabled) { S.impInc[inc.dataset.inc] = !S.impInc[inc.dataset.inc]; Sound.play("tick"); openImport(); return; }
    const seg = at("[data-route]");
    if (seg) { const b = at("button[data-v]"); if (!b || b.disabled) return;
      const u = S.imp && S.imp.units.find(x => x.tok === seg.dataset.route); if (!u) return;
      S.impSel[u.tok] = b.dataset.v; S.impInc[u.tok] = impUnitOk(u) && (S.impInc[u.tok] || !u.unsupported); Sound.play("tick"); openImport(); return; }
    if (at("[data-impverify]")) { S.impVerify = !S.impVerify; openImport(); }
  });
  function applyRoutePreset(route, roots, quiet) {
    if (!ROUTES.includes(route)) return;
    const before = JSON.parse(JSON.stringify({stages: S.ui.stages, shared: S.ui.shared, opts: S.ui.opts, queue: S.ui.queue, openForms: S.ui.openForms}));
    pushUndo("chọn stage theo input vừa nạp", () => Object.assign(S.ui, before));
    const queued = S.ui.queue.length;
    if (route === "wsi") {
      S.ui.stages = {"01": true, "02": true, "03": true, "04": true};
      if (roots && roots.wsi) S.ui.shared.raw_dir = roots.wsi;
      setOpt("01", "recursive", true, true); setOpt("01", "overwrite", true, true);
      S.ui.queue = []; S.ui.openForms["01"] = true;
    } else {
      S.ui.stages = {"03b": true, "04": true};
      if (roots && roots[route]) S.ui.shared.prepped_input = roots[route];
      setOpt("03b", "mode", route === "patch_small" ? "resize" : "grid", true);
      S.ui.openForms["03b"] = true;
    }
    save(); Sound.play("tick");
    if (S.view === "runs") renderRuns(); else setView("runs");
    if (!quiet) toast("Đã chọn " + presetText(route, roots) + (route === "wsi" && queued ? " · đã bỏ hàng đợi để 01 quét cả thư mục" : ""), "ok", {label: "Hoàn tác", fn: doUndo});
  }
  function applyImportPreset(preset, jobId) {
    S.ui.lastImport = {job: jobId, routes: preset.routes || {}, roots: preset.roots || {}, primary: preset.primary, at: Date.now(), notified: false};
    setImport(null);
    applyRoutePreset(preset.primary, preset.roots, true);
    const others = ROUTES.filter(r => r !== preset.primary && (preset.routes || {})[r]);
    toast(`Runs đã chọn sẵn ${presetText(preset.primary, preset.roots)}. Bấm “Chạy pipeline” khi job nạp xong.`
      + (others.length ? " Route khác: nút “↳ Input vừa nạp” ở danh sách stage." : ""), "ok", {label: "Hoàn tác", fn: doUndo});
  }
  function watchImportJob() {
    const li = S.ui.lastImport; if (!li || !li.job || li.notified) return;
    const j = (S.jobs.items || []).find(x => x.id === li.job); if (!j) return;
    if (j.state === "DONE") { li.notified = true; save(); Sound.play("ok");
      toast("Đã nạp xong input — Runs đã chọn sẵn luồng phù hợp", "ok", {label: "Chạy pipeline", fn: () => { setView("runs"); runPipeline(); }}); }
    else if (["FAILED", "CANCELLED", "INTERRUPTED", "BLOCKED"].includes(j.state)) { li.notified = true; save(); toast(`Job nạp input: ${STATE_VI[j.state] || j.state} — xem Runs`, "err"); }
  }
  async function exportH5(payload, btn) {
    if (!serverCan("export_h5")) { needRestart("Tải features .h5"); return; }
    const api = desktopApi(), extra = {shared: currentShared()};
    if (api) {
      if (btn) btn.classList.add("busy");
      let r = null; try { r = await api.pick("dest"); } catch (e) { r = {error: "js"}; }
      if (btn) btn.classList.remove("busy");
      if (!r || !r.token) { if (r && r.error) toast(r.error === "busy" ? "Một hộp thoại khác đang mở" : "Không mở được hộp thoại", "info"); return; }
      send("export_h5", Object.assign({handoff: r.token}, extra, payload), {btn}); return;
    }
    if (S.env.tk) { send("export_h5", Object.assign({dialog: true}, extra, payload), {btn, timeoutMs: DIALOG_WAIT_MS}); return; }
    openModal("Lưu bản sao .h5", `<div class="field"><label>Thư mục đích (đã tồn tại, ngoài data/ của pipeline)</label><input id="expDest" type="text"></div>
      <div class="note">Giữ nguyên tên file; file đã có ở đích được giữ nguyên, không ghi đè.</div>`,
      [{label: "Huỷ", cls: "btn", fn: closeModal}, {label: "Lưu", cls: "btn primary", fn: b => { const v = $("#expDest").value.trim();
        if (!v) { toast("Nhập thư mục đích", "err"); return; } send("export_h5", Object.assign({paths: [v]}, extra, payload), {btn: b}); closeModal(); }}]);
  }
  function renderExports() {
    const box = $("#expList"); if (!box) return;
    box.innerHTML = (S.exports || []).slice(-4).reverse().map(x => {
      const pct = x.total ? Math.min(100, Math.round(x.done / x.total * 100)) : x.state === "done" ? 100 : 0;
      const st = x.state === "running" ? `${pct}% · ${bytes(x.done)} / ${bytes(x.total)}` : x.state === "done" ? `xong · ${x.copied} file${x.exists ? " · " + x.exists + " đã có" : ""}`
        : x.state === "cancelled" ? "đã huỷ" : `lỗi · ${x.failed} file`;
      return `<div class="exp-item"><span class="exp-name"><span class="mono">${esc(x.label)}</span> → <span class="mono" style="color:var(--cyan)">${esc(x.dest)}</span>${x.cloud ? ' <span class="tag a">thư mục đồng bộ đám mây?</span>' : ""}</span>
        <span style="display:flex;gap:6px;align-items:center"><span class="pill ${x.state === "done" ? "ready" : x.state === "running" ? "run" : x.state === "cancelled" ? "warn" : "err"}">${esc(st)}</span>${x.state === "running" ? `<button class="btn sm ghost" data-expcancel="${esc(x.id)}">Huỷ</button>` : ""}</span>
        <div class="progline"><i style="width:${pct}%"></i></div></div>`; }).join("");
  }
  $("#expList").onclick = e => { const b = e.target.closest("[data-expcancel]"); if (b) send("export_cancel", {id: b.dataset.expcancel}, {btn: b}); };
  $("#featBody").onclick = e => { const b = e.target.closest("[data-exp]"); if (b) exportH5({tok: b.dataset.exp}, b); };
  $("#expAllH5").onclick = e => {
    const items = (S.features && S.features.items || []).filter(f => f.tok && !f.error);
    if (!items.length) { toast("Chưa có file .h5 nào trong danh sách — bấm “Đọc” trước", "err"); return; }
    if (S.features.more) toast(`Chỉ xuất ${items.length} file đang liệt kê`, "info");
    exportH5({toks: items.map(f => f.tok)}, e.currentTarget);
  };
  $("#impBtn").onclick = () => { openImport(); Sound.play("tick"); };
  $("#impBtn2").onclick = () => openImport();

  /* ---------- 14. config & artifact browser ---------- */
  function applyConfig() {
    const c = S.config; if (!c) return;
    if (c.text != null) $("#cfgText").value = c.text;
    if (c.path) { $("#cfgPath").value = c.path; S.ui.cfgPath = c.path; }
    $("#cfgErr").classList.toggle("hidden", !c.error); $("#cfgErr").textContent = c.error || "";
    $("#cfgSub").textContent = c.saved ? "đã lưu " + c.saved : c.path || "—";
  }
  function renderConfig() {
    $("#cfgTag").textContent = S.config && S.config.path ? S.config.path : "configs/";
    if (!S.config && !S.cfgAsked) { S.cfgAsked = true; send("config_load", {path: S.ui.cfgPath || "configs/default.yaml"}); }
  }
  $("#cfgOpen").onclick = e => { const p = $("#cfgPath").value.trim() || "configs/default.yaml"; S.ui.cfgPath = p; save(); send("config_load", {path: p}, {btn: e.currentTarget}); };
  $("#cfgSave").onclick = e => { const dest = $("#cfgDest").value.trim() || "gui.yaml"; S.ui.cfgDest = dest; save(); send("config_save", {dest, text: $("#cfgText").value}, {btn: e.currentTarget}); };
  function renderBrowser() {
    const B = S.browser, tree = $("#brTree");
    if (host.activeElement !== $("#brDir")) $("#brDir").value = S.ui.brDir || "";
    if (!B && !S.brAsked && S.ui.brDir) { S.brAsked = true; send("browse", {dir: S.ui.brDir, page: 1}); }
    if (!B) { $("#brTag").textContent = "0 mục"; $("#brLabel").textContent = "—"; return; }
    $("#brLabel").textContent = B.label || "—"; $("#brPage").value = B.page || 1;
    if (B.error) { tree.innerHTML = `<div class="empty" style="padding:18px;font-size:12px">${esc(B.error)}</div>`; $("#brTag").textContent = "0 mục"; return; }
    const items = B.items || [];
    $("#brTag").textContent = items.length + " mục" + (B.more ? "+" : "");
    tree.innerHTML = items.length ? items.map(it => `<button class="f" data-tok="${esc(it.tok)}" data-kind="${esc(it.kind)}"><span style="color:var(--eosin-400)">${ICON(it.kind)}</span><span class="fn">${esc(it.name)}</span><span class="sz">${it.kind === "directory" ? "thư mục" : esc(it.kind) + " · " + bytes(it.size)}</span></button>`).join("")
      : `<div class="empty" style="padding:18px;font-size:12px">Trang này không có file được hỗ trợ.</div>`;
  }
  $("#brLoad").onclick = e => { const d = $("#brDir").value.trim(); if (!d) { toast("Nhập thư mục", "err"); return; } S.ui.brDir = d; save(); send("browse", {dir: d, page: Math.max(1, parseInt($("#brPage").value, 10) || 1)}, {btn: e.currentTarget}); };
  $("#brDir").addEventListener("keydown", e => { if (e.key === "Enter") $("#brLoad").click(); });
  $("#brUp").onclick = e => send("browse", {up: true, page: 1}, {btn: e.currentTarget});
  $("#brTree").onclick = e => { const b = e.target.closest("[data-tok]"); if (!b) return; if (b.dataset.kind === "directory") send("browse", {tok: b.dataset.tok, page: 1}); else { S.lastInspectTok = b.dataset.tok; send("inspect", {tok: b.dataset.tok}); } };

  /* ---------- 15. topbar, info, reset, keyboard ---------- */
  $("#soundBtn").onclick = () => { Sound.on = !Sound.on; S.ui.sound = Sound.on; $("#soundBtn").classList.toggle("on", Sound.on);
    $("#soundBtn").title = "Âm thanh: " + (Sound.on ? "BẬT" : "TẮT"); if (Sound.on) Sound.play("ok"); toast("Âm thanh: " + (Sound.on ? "BẬT" : "TẮT"), "info"); save(); };
  $("#infoBtn").onclick = () => {
    const tax = (S.data && S.data.taxonomy) || [];
    openModal("Hợp đồng pipeline & phím tắt",
      `<p class="sect-t">Bản đồ stage (từ catalog)</p>
       <div style="font-size:12.5px;color:var(--muted);line-height:1.7">
       <b class="mono" style="color:var(--cyan)">Nạp input:</b> 00c copy → data/raw/slides | prepped_patches_small (≤ 224 px) | prepped_patches_large → Runs chọn sẵn luồng.<br>
       <b class="mono" style="color:var(--hema-300)">WSI:</b> 01 build_manifest → 02 tissue_mask → 03 extract_patches → 04 features → 04b VLM → P26 bank/score.<br>
       <b class="mono" style="color:var(--eosin-300)">Prepped:</b> 03b ingest (resize / grid / auto / mixed) → 04 → 04b (toạ độ synthetic cần --patch-map).<br>
       <b class="mono" style="color:var(--dim)">05–14:</b> MIL, clustering, đánh giá lâm sàng, report — chưa có script trong source hiện tại.</div>
       <p class="sect-t" style="margin-top:14px">Exit code</p>
       <div class="exitcodes"><span class="code-chip"><b>0</b> sạch</span><span class="code-chip two"><b>2</b> 01: manifest có input bị từ chối (partial cohort)</span><span class="code-chip one"><b>≠0</b> lệnh lỗi</span></div>
       <p class="sect-t" style="margin-top:14px">Taxonomy trạng thái (03b)</p>
       <div style="display:flex;gap:6px;flex-wrap:wrap">${tax.map(x => `<span class="tag ${x.startsWith("error") || x.startsWith("rejected") ? "r" : x.startsWith("qc") ? "a" : ""}">${esc(x)}</span>`).join("")}</div>
       <p class="sect-t" style="margin-top:14px">Phím tắt</p>
       <dl class="kv"><dt>1 – 6</dt><dd>chuyển view</dd><dt>/</dt><dd>ô tìm kiếm cohort</dd><dt>I</dt><dd>nạp input từ ngoài</dd><dt>Space</dt><dd>xem lệnh hàng đợi / dừng job</dd>
       <dt>R</dt><dd>vừa khung lam</dd><dt>G</dt><dd>bật/tắt lưới</dd><dt>M</dt><dd>đổi lớp phủ</dd><dt>Ctrl+Z</dt><dd>hoàn tác thao tác giao diện</dd>
       <dt>Esc</dt><dd>đóng drawer/modal</dd><dt>cuộn / kéo</dt><dd>zoom / pan lam</dd></dl>
       <div class="note">GUI chỉ điều phối CLI có sẵn qua JobManager: mỗi lệnh chạy trong process riêng có giới hạn RAM/timeout, hàng đợi có giới hạn. Ảnh và artifact được đọc cục bộ, có giới hạn; GUI không tính lại Otsu, feature hay score. Python ${esc(S.env.python || "?")} · Streamlit ${esc(S.env.streamlit || "?")}.</div>`,
      [{label: "Đóng", cls: "btn primary", fn: closeModal}]);
  };
  $("#resetWs").onclick = () => {
    openModal("Đặt lại workspace?", `<p style="font-size:13px;color:var(--muted);margin:0">Xoá trạng thái giao diện cục bộ: hàng đợi, view đã lưu, thứ tự kéo-thả, tuỳ chọn CLI đã nhập, console. Không xoá manifest, artifact hay job.</p>`,
      [{label: "Huỷ", cls: "btn", fn: closeModal}, {label: "Đặt lại", cls: "btn danger", fn: () => {
        const backup = JSON.parse(JSON.stringify(S.ui));
        Object.assign(S.ui, {q: "", status: "all", src: "all", fmt: "all", sort: {k: "ord", d: 1}, views: [], activeView: null, queue: [], order: [],
          stages: {"01": true, "02": true, "03": true, "04": false}, opts: {}, force: {}, shared: {}, limits: {}, disp: Object.assign({}, DEF_DISP), openForms: {}});
        S.sel.clear(); S.logClearedAt = S.events.length ? S.events[S.events.length - 1].id : 0;
        pushUndo("đặt lại workspace", () => { S.ui = backup; });
        save(); closeModal(); send("reset", {}); boot(S.data || {}); buildStudioControls(); buildFeatureQuick(); buildBankQuick(); renderAll();
        toast("Đã đặt lại workspace", "ok", {label: "Hoàn tác", fn: doUndo}); }}]);
  };
  /* MỚI (SHUTDOWN 2026-11-29): "Tắt hệ thống". Chỉ gửi sau khi người dùng xác nhận trong modal; job đang chạy/chờ được
     liệt kê và chỉ bị huỷ khi người dùng chọn "Huỷ … job và tắt" (Python: JobManager.close — supervisor dừng process
     tree của từng job, TaskLedger ghi CANCELLED). Launcher dừng cây process của server nên cổng được giải phóng; trang
     tự hỏi /_stcore/health để chỉ báo "Đã tắt" khi cổng thật sự không còn trả lời. */
  const liveJobs = () => (S.jobs.items || []).filter(j => ["RUNNING", "PENDING", "CANCELLING"].includes(j.state));
  function confirmShutdown() {
    if (S.off) return;
    if (!serverCan("shutdown")) { needRestart("Tắt hệ thống"); return; }
    if (!S.env.shutdown) {
      openModal("Không tự tắt được", `<p style="font-size:13px;color:var(--muted);margin:0">GUI này không được mở bằng <span class="mono">scripts/run_gui.py</span> (hoặc <span class="mono">start_gui.cmd</span>) nên không có launcher để dừng server. Dừng server bằng Ctrl+C trong terminal đang chạy nó.</p>`,
        [{label: "Đã hiểu", cls: "btn primary", fn: closeModal}]);
      return;
    }
    const live = liveJobs();
    const names = live.slice(0, 4).map(j => esc(j.label || String(j.id || "").slice(0, 8))).join(", ") + (live.length > 4 ? ", …" : "");
    const warn = live.length ? `<div class="err" style="font-size:12px;margin-top:12px">${live.length} job đang chạy/chờ sẽ bị huỷ: ${names}. Supervisor dừng process tree của từng job; TaskLedger ghi CANCELLED.</div>` : "";
    openModal("Tắt H&E PatchLab?",
      `<p style="font-size:13px;color:var(--muted);margin:0">Server GUI sẽ dừng và cổng <span class="mono">${esc(location.host)}</span> được giải phóng; trang này sẽ mất kết nối. Artifact, manifest và lịch sử job không bị xoá. Mở lại bằng <span class="mono">start_gui.cmd</span> hoặc <span class="mono">python scripts/run_gui.py</span>.</p>${warn}`,
      [{label: "Quay lại", cls: "btn", fn: closeModal},
       {label: live.length ? `Huỷ ${live.length} job và tắt` : "Tắt hệ thống", cls: "btn danger", fn: b => {
         const nonce = send("shutdown", {cancel_jobs: live.length > 0}, {btn: b, timeoutMs: 120000});
         if (nonce) { S.offNonce = nonce; closeModal(); showOff("pending"); Sound.play("err"); }
       }}]);
  }
  $("#offBtn").onclick = confirmShutdown;
  function showOff(stage) {
    const text = {
      pending: ["Đang tắt H&E PatchLab…", "Đang huỷ job (nếu có) và chuyển yêu cầu cho launcher."],
      stopping: ["Đang dừng server…", "Launcher đang dừng cây process của server."],
      off: ["Đã tắt H&E PatchLab", `Server đã dừng và cổng ${location.host} đã được giải phóng. Có thể đóng tab này; mở lại bằng start_gui.cmd hoặc python scripts/run_gui.py.`],
      stuck: ["Server chưa dừng", "Sau 20 giây cổng vẫn trả lời. Dừng server bằng Ctrl+C trong terminal đang chạy scripts/run_gui.py (hoặc đóng cửa sổ PatchLab)."],
    }[stage];
    S.off = stage;
    // Streamlit's own "Connection error … connected to the internet?" dialog would blame the network for a shutdown the
    // user asked for: hide it (page-level, only while this screen is up; the PatchLab shell never uses st.dialog).
    if (!document.getElementById("pl-off-style")) {
      const css = document.createElement("style"); css.id = "pl-off-style";
      css.textContent = '[data-testid="stDialog"]{display:none!important}'; document.head.appendChild(css);
    }
    $("#offTitle").textContent = text[0]; $("#offMsg").textContent = text[1];
    const scr = $("#offScreen");
    scr.classList.toggle("done", stage === "off"); scr.classList.toggle("bad", stage === "stuck"); scr.classList.remove("hidden");
  }
  function hideOff() {
    S.off = null; S.offNonce = null; clearTimeout(S.offTimer); $("#offScreen").classList.add("hidden");
    const css = document.getElementById("pl-off-style"); if (css) css.remove();
  }
  function probeUntilDown() {
    const t0 = now();
    const tick = () => {
      fetch("/_stcore/health", {cache: "no-store"}).then(
        () => { if (now() - t0 > OFF_PROBE_LIMIT_MS) showOff("stuck"); else S.offTimer = setTimeout(tick, OFF_PROBE_MS); },
        () => { showOff("off"); Sound.play("ok"); });  // nothing listens on the port any more
    };
    clearTimeout(S.offTimer); S.offTimer = setTimeout(tick, OFF_PROBE_MS);
  }
  const typingTarget = e => { const t = e.composedPath ? e.composedPath()[0] : e.target; return t && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName || ""); };
  function onKey(e) {
    if (!root.isConnected || S.off) return;  // SỬA (SHUTDOWN): no shortcuts once the GUI is shutting down
    const typing = typingTarget(e);
    if (e.key === "Escape") { closeModal(); closeDrawer(); return; }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !typing) { e.preventDefault(); doUndo(); return; }
    if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
    if ($("#modal").classList.contains("on")) return;
    if (e.key === "/") { e.preventDefault(); setView("cohort"); $("#cohSearch").focus(); return; }
    if (["1", "2", "3", "4", "5", "6"].includes(e.key)) { setView(VIEWS[+e.key - 1]); Sound.play("tick"); return; }
    if (e.key.toLowerCase() === "i") { openImport(); Sound.play("tick"); return; }  // MỚI (INPUT-IMPORT)
    if (e.code === "Space") { e.preventDefault(); runPipeline(); return; }
    if (e.key.toLowerCase() === "r") { resetView(); return; }
    if (e.key.toLowerCase() === "g") { $("#ctlGrid").click(); return; }
    if (e.key.toLowerCase() === "m") {
      const avail = OVERLAYS.filter(overlayAvail); if (!avail.length) return;
      const i = (avail.indexOf(currentOverlay()) + 1) % avail.length; S.ui.disp.overlay = avail[i];
      $$("#ctlOverlay button").forEach(b => b.classList.toggle("on", b.dataset.v === avail[i])); view.dirty = true; save(); }
  }
  document.addEventListener("keydown", onKey);
  const onFeedEvt = e => onFeed(e.detail);
  window.addEventListener("patchlab:feed", onFeedEvt);
  const onResize = () => { if (S.view === "studio") resizeCanvas(); };
  window.addEventListener("resize", onResize);
  if (window.ResizeObserver) new ResizeObserver(() => { if (S.view === "studio") resizeCanvas(); }).observe(cv.parentElement);

  /* ---------- 16. animation loop ---------- */
  let lastT = 0, raf = 0;
  function loop(t) {
    raf = requestAnimationFrame(loop);
    if (!root.isConnected) return;
    const dt = Math.min(64, t - lastT); lastT = t;
    if (view.scan >= 0) { view.scan += dt / 1100; if (view.scan > 1.05) view.scan = -1; }
    if (view.reveal < 1) { view.reveal = Math.min(1, view.reveal + dt / 520); view.dirty = true; }
    if (S.inflight && now() - S.inflight.t > (S.inflight.wait || 60000)) { if (S.inflight.btn) S.inflight.btn.classList.remove("busy"); S.inflight = null; toast("Không nhận được phản hồi từ Python — thử lại", "err"); pump(); }
    if (S.view !== "studio") return;
    if (view.dirty) renderScene();
    drawViewport();
  }
  /* ---------- 17. a11y state (MỚI: QA/SEC 2026-11-28, A11Y-01) ---------- */
  // Trạng thái ARIA luôn theo class "on" mà mọi render dùng làm nguồn sự thật; switch chưa có tên lấy nhãn
  // trường của form (.fl span) hoặc nhãn của hàng .tog. Chỉ quan sát thay đổi class/DOM, nên aria-* không lặp.
  function syncA11y() {
    $$('.tab[role="tab"]').forEach(t => t.setAttribute("aria-selected", String(t.classList.contains("on"))));
    $$('[role="switch"]').forEach(b => {
      b.setAttribute("aria-checked", String(b.classList.contains("on")));
      if (b.getAttribute("aria-label") || b.textContent.trim()) return;
      const field = b.closest(".fopt"), row = b.closest(".tog");
      const label = (field && field.querySelector(".fl span")) || (row && row.querySelector(":scope > span"));
      const text = label ? label.textContent.trim() : "";
      if (text) b.setAttribute("aria-label", text.slice(0, 120));
    });
    // MỚI (QA/SEC 2026-11-28, A11Y-02): control chưa có tên lấy nhãn hiển thị của ô chứa nó (.fopt → .fl span đầu,
    // .ctl/.field/khối select nhanh → <label>, bỏ phần giá trị in đậm), cuối cùng là placeholder.
    $$("input:not([type=hidden]), select, textarea").forEach(el => {
      if (el.getAttribute("aria-label") || el.getAttribute("aria-labelledby")) return;
      const box = el.closest(".fopt, .ctl, .field") || el.parentElement;
      const pick = box && (box.querySelector(".fl > span:first-child") || box.querySelector(":scope > label") || box.querySelector("label.fl"));
      let text = "";
      if (pick) { const copy = pick.cloneNode(true); copy.querySelectorAll("b, .lockb, .flag, .req").forEach(x => x.remove()); text = copy.textContent.trim(); }
      if (!text) text = (el.getAttribute("placeholder") || "").trim();
      if (text) el.setAttribute("aria-label", text.slice(0, 120));
    });
  }
  // MutationObserver gom thay đổi theo microtask (không dùng requestAnimationFrame: rAF dừng khi trang ẩn).
  const a11yObserver = new MutationObserver(syncA11y);
  a11yObserver.observe(root, {subtree: true, childList: true, attributes: true, attributeFilter: ["class"]});
  syncA11y();

  resizeCanvas();
  raf = requestAnimationFrame(loop);

  return {
    update,
    destroy() { cancelAnimationFrame(raf); clearTimeout(S.offTimer); a11yObserver.disconnect(); document.removeEventListener("keydown", onKey); window.removeEventListener("patchlab:feed", onFeedEvt); window.removeEventListener("resize", onResize); },
  };
}

export default function (component) {
  const host = component.parentElement;
  let ctl = host.__patchlab;
  if (!ctl) { ctl = createController(host); host.__patchlab = ctl; }
  ctl.update(component);
  return () => { if (host.__patchlab === ctl && !host.isConnected) { ctl.destroy(); delete host.__patchlab; } };
}
