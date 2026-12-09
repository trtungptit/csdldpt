"""Kiểm tra CSDL sau khi nạp và so sánh hai cách tìm: duyệt hết và chỉ mục K-means.

Cách chạy (trong thư mục csdl):
    python kiem_tra_csdl.py
Kết quả in ra màn hình và ghi vào ket_qua_csdl.md (dùng cho báo cáo nội dung 3).
"""
import os
import time

import numpy as np

from chung import CSDL_DIR, FEATURES, doc_vector, don_vi, ket_noi

SQL_TOP5 = """
-- Top 5 file giống nhất với một file, tính cosine ngay trong PostgreSQL
WITH q AS (
    SELECT d.vec_z, d.do_dai_z FROM dac_trung d JOIN file_am_thanh f USING (ma_file)
    WHERE f.ten_file = %s
)
SELECT f.ten_file, f.ma_nguoi,
       ROUND((SUM(a.x * b.x) / (q.do_dai_z * d.do_dai_z))::numeric, 4) AS cosine
FROM q, dac_trung d
JOIN file_am_thanh f USING (ma_file)
CROSS JOIN LATERAL unnest(d.vec_z) WITH ORDINALITY AS a(x, i)
JOIN LATERAL unnest(q.vec_z) WITH ORDINALITY AS b(x, i) ON a.i = b.i
WHERE f.vai_tro = 'csdl' AND f.ten_file <> %s
GROUP BY f.ten_file, f.ma_nguoi, q.do_dai_z, d.do_dai_z
ORDER BY cosine DESC
LIMIT 5;
"""


def danh_gia(nguoi, top):
    """Top-1 đúng người và precision@5 (tỉ lệ file cùng người trong 5 file trả về)."""
    nguoi = np.asarray(nguoi)
    dung = nguoi[top] == nguoi[:, None]
    return dung[:, 0].mean(), dung.mean()


def main():
    out = []

    def p(s=""):
        print(s)
        out.append(s)

    conn = ket_noi()
    cur = conn.cursor()

    p("# Kết quả kiểm tra CSDL (nội dung 3)\n")
    p("## 1. Số bản ghi\n")
    p("| Bảng | Số dòng |\n|---|---|")
    for bang in ["nguoi_noi", "file_am_thanh", "dac_trung", "danh_muc_dac_trung", "cum"]:
        cur.execute(f"SELECT COUNT(*) FROM {bang}")
        p(f"| {bang} | {cur.fetchone()[0]} |")
    p("\n| Vai trò | Trạng thái | Số file |\n|---|---|---|")
    cur.execute("SELECT vai_tro, trang_thai, COUNT(*) FROM file_am_thanh GROUP BY 1, 2 ORDER BY 1, 2")
    for r in cur.fetchall():
        p(f"| {r[0]} | {r[1]} | {r[2]} |")
    cur.execute("SELECT COUNT(*) FROM nguoi_noi WHERE co_trong_csdl")
    p(f"\nSố người có file trong CSDL: {cur.fetchone()[0]}")

    # ---- z-score đúng chưa: trên file CSDL, mỗi cột phải có trung bình 0, độ lệch chuẩn 1 ----
    ids, ten, nguoi, cum, Z = doc_vector(conn, "csdl")
    p("\n## 2. Kiểm tra chuẩn hoá z-score trên các file CSDL\n")
    p(f"Trung bình của 70 cột: lệch khỏi 0 nhiều nhất {np.abs(Z.mean(0)).max():.1e}")
    p(f"Độ lệch chuẩn của 70 cột: lệch khỏi 1 nhiều nhất {np.abs(Z.std(0) - 1).max():.1e}")

    # ---- Một bản ghi mẫu ----
    mau = ten[0]
    cur.execute(f"""SELECT f.ten_file, f.ma_nguoi, f.vai_tro, f.thoi_luong_s, f.cau_doc, {', '.join(FEATURES[:10])}, d.vec_z
                    FROM dac_trung d JOIN file_am_thanh f USING (ma_file) WHERE f.ten_file = %s""", (mau,))
    r = cur.fetchone()
    p(f"\n## 3. Bản ghi mẫu: {r[0]}\n")
    p(f"Người nói {r[1]}, vai trò {r[2]}, dài {r[3]} giây, câu đọc: {r[4]}\n")
    p("| Đặc trưng | Giá trị gốc | z-score |\n|---|---|---|")
    for i, f in enumerate(FEATURES[:10]):
        p(f"| {f} | {r[5 + i]:.4f} | {r[15][i]:.4f} |")
    p("| ... (60 cột nhóm C) | | |")

    # ---- Truy vấn SQL thuần ----
    p(f"\n## 4. Top 5 của {mau} tính bằng SQL trong PostgreSQL\n")
    t = time.perf_counter()
    cur.execute(SQL_TOP5, (mau, mau))
    kq = cur.fetchall()
    p(f"Thời gian: {(time.perf_counter() - t) * 1000:.0f} ms\n")
    p("| Hạng | File | Người | Cosine |\n|---|---|---|---|")
    for h, (tf, mn, c) in enumerate(kq, 1):
        p(f"| {h} | {tf} | {mn} | {c} |")

    # ---- Duyệt hết và K-means, đánh giá leave-one-out ----
    U = don_vi(Z)
    n = len(U)

    t = time.perf_counter()
    top_het = []
    for i in range(n):                    # từng truy vấn một, giống cách đo K-means bên dưới
        s = U @ U[i]
        s[i] = -np.inf
        top_het.append(np.argsort(-s)[:5])
    top_het = np.array(top_het)
    t_het = (time.perf_counter() - t) / n * 1000
    t1, p5 = danh_gia(nguoi, top_het)

    cur.execute("SELECT ma_cum, tam FROM cum ORDER BY ma_cum")
    tam = np.array([r[1] for r in cur.fetchall()], dtype=np.float64)
    cum = np.array(cum)
    p("\n## 5. So sánh duyệt hết và chỉ mục K-means (mỗi file CSDL làm truy vấn, so với các file còn lại)\n")
    p(f"Số cụm K = {len(tam)}.\n")
    p("| Cách tìm | Số file phải so (trung bình) | Thời gian / truy vấn (ms) | Top-1 đúng người | Precision@5 | Top 5 trùng với duyệt hết |")
    p("|---|---|---|---|---|---|")
    p(f"| Duyệt hết | {n - 1} | {t_het:.3f} | {t1:.1%} | {p5:.1%} | 100% |")
    for so_cum in (1, 2, 3, 5):
        t = time.perf_counter()
        gan = np.argsort(-(U @ tam.T), axis=1)[:, :so_cum]   # các cụm gần truy vấn nhất
        top, so_file = [], []
        for i in range(n):
            ung_vien = np.flatnonzero(np.isin(cum, gan[i]))
            ung_vien = ung_vien[ung_vien != i]
            so_file.append(len(ung_vien))
            s = U[ung_vien] @ U[i]
            chon = ung_vien[np.argsort(-s)[:5]]
            top.append(np.pad(chon, (0, 5 - len(chon)), constant_values=i))
        t_cum = (time.perf_counter() - t) / n * 1000
        top = np.array(top)
        a1, a5 = danh_gia(nguoi, top)
        trung = np.mean([len(set(top[i]) & set(top_het[i])) / 5 for i in range(n)])
        p(f"| K-means, tìm trong {so_cum} cụm gần nhất | {np.mean(so_file):.0f} | {t_cum:.3f} | {a1:.1%} | {a5:.1%} | {trung:.1%} |")
    p("\nGhi chú: với 1289 file, duyệt hết chỉ mất phần trăm mili giây mỗi truy vấn. K-means phải so thêm với "
      "các tâm cụm và lọc ứng viên, nên ở cỡ dữ liệu này không nhanh hơn, mà còn mất một phần file đúng. "
      "Thời gian đo bằng Python/NumPy, số tuyệt đối thay đổi theo máy.")

    conn.close()
    path = os.path.join(CSDL_DIR, "ket_qua_csdl.md")
    open(path, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print(f"\nĐã ghi {path}")


if __name__ == "__main__":
    main()
