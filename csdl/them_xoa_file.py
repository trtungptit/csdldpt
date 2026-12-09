"""Thêm hoặc xoá một file âm thanh trong CSDL (mục 3.8 của báo cáo).

Thêm: file mới đi qua đúng các bước như file cũ
    1. Tiền xử lý: mono 16 kHz, cắt lặng, cắt còn tối đa 5 giây, chuẩn hoá đỉnh 0,95 (cần dài ít nhất 3 giây).
    2. Trích 70 đặc trưng bằng đúng hàm của pipeline.
    3. Chuẩn hoá z-score bằng mean/std ĐÃ LƯU trong bảng danh_muc_dac_trung (không tính lại).
    4. Gán vào cụm K-means có tâm gần nhất.
    5. Ghi vào file_am_thanh, nguoi_noi (nếu người mới), dac_trung; tăng số file của cụm.

Cách chạy (trong thư mục csdl):
    python them_xoa_file.py them  D:\\duong\\dan\\file.mp3  --nguoi M300
    python them_xoa_file.py xoa   M300_01.wav
"""
import argparse
import os
import sys

import numpy as np

from chung import BASE_DIR, DATA_DIR, FEATURES, PIPE_DIR, ket_noi

sys.path.insert(0, PIPE_DIR)


def them(conn, nguon, ma_nguoi):
    import soundfile as sf
    from audio_config import SR
    from preprocess_v2 import clean_clip
    from extract_features import extract_all

    y = clean_clip(nguon)
    if y is None:
        sys.exit("File quá ngắn (dưới 3 giây sau khi cắt lặng) hoặc không đọc được.")
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM file_am_thanh WHERE ma_nguoi = %s", (ma_nguoi,))
    ten = f"{ma_nguoi}_{cur.fetchone()[0] + 1:02d}.wav"
    dich = os.path.join(DATA_DIR, ten)
    if os.path.exists(dich):
        sys.exit(f"Đã có file {dich}, dừng để tránh ghi đè.")
    sf.write(dich, y, SR, subtype="PCM_16")
    print(f"1. Đã tiền xử lý, lưu {dich} ({len(y) / SR:.2f} giây)")

    f = extract_all(dich)
    x = np.array([f[k] for k in FEATURES])
    print(f"2. Đã trích 70 đặc trưng. Ví dụ pitch_mean = {x[0]:.1f} Hz")

    cur.execute("SELECT trung_binh, do_lech_chuan FROM danh_muc_dac_trung ORDER BY stt")
    mean, std = np.array(cur.fetchall()).T
    z = (x - mean) / std
    print(f"3. Đã chuẩn hoá z-score bằng mean/std đã lưu. Ví dụ z của pitch_mean = {z[0]:.3f}")

    cur.execute("SELECT ma_cum, tam FROM cum ORDER BY ma_cum")
    cum = cur.fetchall()
    ma_cum = cum[int(np.argmax(np.array([c[1] for c in cum]) @ (z / np.linalg.norm(z))))][0]
    print(f"4. File thuộc cụm {ma_cum}")

    cur.execute("INSERT INTO nguoi_noi (ma_nguoi) VALUES (%s) ON CONFLICT (ma_nguoi) DO NOTHING", (ma_nguoi,))
    cur.execute("UPDATE nguoi_noi SET co_trong_csdl = TRUE WHERE ma_nguoi = %s", (ma_nguoi,))
    cur.execute("""INSERT INTO file_am_thanh (ten_file, ma_nguoi, vai_tro, duong_dan, clip_goc, thoi_luong_s)
                   VALUES (%s, %s, 'csdl', %s, %s, %s) RETURNING ma_file""",
                (ten, ma_nguoi, os.path.relpath(dich, BASE_DIR).replace("\\", "/"), os.path.basename(nguon), len(y) / SR))
    ma_file = cur.fetchone()[0]
    cur.execute(f"""INSERT INTO dac_trung (ma_file, {', '.join(FEATURES)}, vec_z, do_dai_z, ma_cum)
                    VALUES (%s, {', '.join(['%s'] * 70)}, %s, %s, %s)""",
                (ma_file, *x.tolist(), z.astype(np.float32).tolist(), float(np.linalg.norm(z)), ma_cum))
    cur.execute("UPDATE cum SET so_file = so_file + 1 WHERE ma_cum = %s", (ma_cum,))
    conn.commit()
    print(f"5. Đã thêm {ten} (ma_file = {ma_file}) vào CSDL.")


def xoa(conn, ten):
    cur = conn.cursor()
    cur.execute("""SELECT f.ma_file, d.ma_cum FROM file_am_thanh f LEFT JOIN dac_trung d USING (ma_file)
                   WHERE f.ten_file = %s""", (ten,))
    r = cur.fetchone()
    if not r:
        sys.exit(f"Không có file {ten} trong CSDL.")
    cur.execute("DELETE FROM file_am_thanh WHERE ma_file = %s", (r[0],))   # dac_trung tự xoá theo (ON DELETE CASCADE)
    if r[1] is not None:
        cur.execute("UPDATE cum SET so_file = so_file - 1 WHERE ma_cum = %s", (r[1],))
    conn.commit()
    print(f"Đã xoá {ten} khỏi CSDL (file WAV trên đĩa vẫn giữ nguyên).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("viec", choices=["them", "xoa"])
    ap.add_argument("file", help="them: đường dẫn file âm thanh; xoa: tên file trong CSDL")
    ap.add_argument("--nguoi", help="mã người nói của file mới, ví dụ M300")
    a = ap.parse_args()
    conn = ket_noi()
    if a.viec == "them":
        if not a.nguoi:
            sys.exit("Cần --nguoi, ví dụ --nguoi M300")
        them(conn, a.file, a.nguoi)
    else:
        xoa(conn, a.file)
    conn.close()
