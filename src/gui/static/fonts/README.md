# Font cục bộ cho PatchLab

Thiết kế PatchLab dùng ba họ font giấy phép SIL Open Font License 1.1:
Space Grotesk (tiêu đề), Inter (nội dung), JetBrains Mono (mã, số liệu).
GUI không tải font từ mạng: launcher bật static serving của Streamlit cho
thư mục `src/gui/static`, và `src/gui/app.py` chỉ khai báo `@font-face` cho
file thực sự có mặt ở đây (`/app/static/fonts/...`). Khi thiếu file, giao diện
rơi về font hệ thống (Segoe UI, Consolas).

## File đã vendor (tải 2026-11-26, nhánh `master` của dự án gốc)

| File | Nguồn | Byte | SHA-256 | wght |
|---|---|---|---|---|
| `SpaceGrotesk.woff2` | github.com/floriankarsten/space-grotesk · `fonts/woff2/SpaceGrotesk[wght].woff2` | 49256 | `8e085aa438094f11487a836652edd5c054fa6a96f63fc7c282105ee3a4b08c07` | 300–700 |
| `Inter.woff2` | github.com/rsms/inter · `docs/font-files/InterVariable.woff2` | 352240 | `693b77d4f32ee9b8bfc995589b5fad5e99adf2832738661f5402f9978429a8e3` | 100–900 |
| `JetBrainsMono.woff2` | github.com/JetBrains/JetBrainsMono · `fonts/webfonts/JetBrainsMono[wght].woff2` | 113672 | `31ec365b93e4bad6f202ce23352a56d01ca4462b2afc782ed2cf6fa42ca9ac0e` | 100–800 |

Mỗi file khớp kích thước và git blob SHA mà GitHub API ghi cho đường dẫn nguồn
lúc tải. Văn bản giấy phép đi kèm (bắt buộc khi phân phối lại theo OFL):
`OFL-SpaceGrotesk.txt`, `OFL-Inter.txt`, `OFL-JetBrainsMono.txt`.
Font được giữ nguyên byte, không đổi tên họ font bên trong file.
