"""Gom toàn bộ bảng kết quả thành một file ket_qua/KET_QUA.md để dán vào báo cáo."""
import os
from datetime import datetime

from audio_config import OUT_DIR, TAB_DIR, read_csv

SECTIONS = [
    ("# Kết quả Nội dung 1 và 2", None, None),
    ("## Bước 1. Lọc dữ liệu từ Common Voice", "loc_du_lieu.csv", None),
    ("## Nội dung 1. Bộ dữ liệu", None, None),
    ("### Bảng 1. Thống kê tổng quan", "thong_ke_tong_quan.csv", None),
    ("### Bảng 2. Giọng vùng miền (đếm theo người nói)", "giong_vung.csv", None),
    ("### Bảng 3. Độ tuổi (đếm theo người nói)", "do_tuoi.csv", None),
    ("### Bảng 4. Đặc điểm âm học của các file trong CSDL", "dac_diem_am_hoc.csv",
     "Hai cột cuối: độ lệch chuẩn trung bình giữa các file của CÙNG một người, và độ lệch chuẩn giữa trung bình của CÁC người khác nhau."),
    ("### Tỉ lệ file có F0 trung bình trong dải 85–180 Hz", "ty_le_f0_85_180.csv", None),
    ("### Ví dụ dùng cho hình h06 và h07", "vi_du_noi_dung_1.csv", None),
    ("## Nội dung 2. Bộ đặc trưng", None, None),
    ("### Bảng 5. Giá trị thông tin theo nhóm (F-ratio)", "f_ratio_theo_nhom.csv",
     "F-ratio = phương sai giữa các người nói / phương sai trong cùng một người nói. Càng lớn càng phân biệt người tốt."),
    ("### Bảng 6. F-ratio của 70 đặc trưng", "f_ratio.csv", None),
    ("### Bảng 7. Các cặp đặc trưng tương quan cao nhất", "tuong_quan_cao.csv", None),
    ("### Bảng 8. Tỉ trọng độ lớn (%) của từng nhóm trong vector", "ty_trong_do_lon.csv",
     "Cho thấy trước khi chuẩn hoá, nhóm nào chiếm phần lớn độ dài vector và vì thế quyết định phép so sánh."),
    ("### Bảng 9. So sánh các bộ đặc trưng (mỗi file tìm 5 file gần nhất trong 990 file còn lại)", "so_sanh_bo_dac_trung.csv",
     "top1_dung_nguoi: file gần nhất là cùng người. recall_4_file_con_lai: tỉ lệ trong 4 file còn lại của cùng người được tìm thấy trong top 5."),
    ("### Bảng 10. Ví dụ tính độ tương đồng", "vi_du_cosine.csv", None),
    ("### Bảng 11. Giá trị đặc trưng của 3 file trong ví dụ (thô và sau z-score)", "vi_du_gia_tri_dac_trung.csv", None),
    ("## Lỗi khi trích đặc trưng", "loi_trich_dac_trung.csv", "Các file này bị loại khỏi bảng đặc trưng."),
]


def md_table(rows):
    if not rows:
        return "_Không có dòng nào._"
    cols = list(rows[0].keys())
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def main():
    lines = []
    for title, csv_name, note in SECTIONS:
        lines.append(title)
        if title.startswith("# "):
            lines.append(f"Tạo lúc {datetime.now():%d/%m/%Y %H:%M}. Hình nằm trong thư mục `hinh/`.")
        if csv_name:
            path = os.path.join(TAB_DIR, csv_name)
            if note:
                lines.append(note)
            lines.append(md_table(read_csv(path)) if os.path.exists(path) else "_Chưa có file._")
        lines.append("")
    figs = sorted(os.listdir(os.path.join(OUT_DIR, "hinh"))) if os.path.isdir(os.path.join(OUT_DIR, "hinh")) else []
    lines.append("## Danh sách hình")
    lines += [f"- `hinh/{f}`" for f in figs]
    with open(os.path.join(OUT_DIR, "KET_QUA.md"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(lines) + "\n")
    print(f"Đã ghi {os.path.join(OUT_DIR, 'KET_QUA.md')}")


if __name__ == "__main__":
    main()
