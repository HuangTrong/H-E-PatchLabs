"""Local Streamlit interface; existing CLI code owns all scientific calculations.

# SỬA (PatchLab): giao diện được tái tạo theo thiết kế PatchLab bằng một custom
component v2 (``src/gui/patchlab``). Python vẫn là nguồn sự thật: form dựng từ
catalog, lệnh được xem trước (đã che) rồi mới gửi JobManager, artifact chỉ đọc
có giới hạn và đã pseudonymize. GUI không nạp WSI/feature payload, không tính
lại mask/feature/score và không đổi schema artifact.

# SỬA (INPUT-IMPORT): file này chỉ còn là điểm vào ổn định. Streamlit biên dịch
lại script chính khi mọi tab ngắt kết nối nhưng giữ các module đã import tới khi
process dừng; toàn bộ logic nằm ở ``src/gui/patchlab/page.py`` để một process GUI
luôn chạy một phiên bản code nhất quán (bản cập nhật có hiệu lực sau khi khởi
động lại GUI, và giao diện báo khi cần khởi động lại).
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gui.patchlab.page import main  # noqa: E402

if __name__ == "__main__":
    main()
