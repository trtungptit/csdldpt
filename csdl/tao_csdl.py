"""NỘI DUNG 3. Tạo CSDL PostgreSQL và nạp đặc trưng của tất cả các file.

Các bước:
  1. Tạo database `giong_noi` (nếu chưa có) và 5 bảng theo schema.sql.
  2. Lấy vector 70 số của từng file:
       - mặc định: đọc features_raw.csv (kết quả trích đặc trưng của nội dung 1-2);
       - thêm --trich-lai: trích lại từ file WAV bằng đúng code của pipeline.
  3. Tính trung bình, độ lệch chuẩn của 70 đặc trưng trên các file CSDL, lưu vào bảng danh_muc_dac_trung.
  4. Tính vector z-score cho mọi file (file truy vấn dùng cùng mean/std).
  5. Chia các file CSDL thành K cụm (K-means theo cosine) làm chỉ mục, lưu tâm cụm.
  6. Ghi tất cả vào CSDL trong một giao dịch: lỗi giữa chừng thì không ghi gì.

Cách chạy (trong thư mục csdl):
    python tao_csdl.py
    python tao_csdl.py --trich-lai          (trích lại từ WAV, lâu 10-20 phút)
    python tao_csdl.py --so-cum 36
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

from chung import CSDL_DIR, FEATURES, META_CSV, PIPE_DIR, TAB_DIR, ket_noi, kmeans_cosine, mo_ta

VAI_TRO = {"database": "csdl", "query_known": "truy_van_da_co", "query_unknown": "truy_van_chua_co"}


def doc_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def lay_dac_trung(trich_lai, meta):
    """Trả về (danh sách dòng có 70 đặc trưng, danh sách file lỗi)."""
    if not trich_lai:
        path = os.path.join(TAB_DIR, "features_raw.csv")
        if not os.path.exists(path):
            sys.exit(f"Không thấy {path}. Chạy pipeline trước, hoặc thêm --trich-lai.")
        print(f"Đọc đặc trưng từ {path}")
        return doc_csv(path), doc_csv(os.path.join(TAB_DIR, "loi_trich_dac_trung.csv"))
    # Trích lại từ WAV bằng đúng hàm của pipeline
    if not meta:
        sys.exit(f"Cần {META_CSV} để biết danh sách file.")
    sys.path.insert(0, PIPE_DIR)
    from extract_features import extract_all
    from audio_config import audio_path
    rows, loi = [], []
    t0 = time.time()
    for i, r in enumerate(meta, 1):
        try:
            rows.append({"file_name": r["file_name"], "role": r["role"], "speaker_id": r["speaker_id"],
                         **extract_all(audio_path(r))})
        except Exception as e:
            loi.append({"file_name": r["file_name"], "loi": str(e)})
        if i % 100 == 0:
            print(f"  {i}/{len(meta)} file ({time.time() - t0:.0f} s)")
    return rows, loi


def main(a):
    t0 = time.time()
    meta = {r["file_name"]: r for r in doc_csv(META_CSV)}
    print(f"metadata.csv: {len(meta)} dòng" if meta else f"Không thấy {META_CSV}: chỉ nạp được mã người, không có tuổi/giọng vùng/câu đọc.")

    rows, loi = lay_dac_trung(a.trich_lai, list(meta.values()))
    X = np.array([[float(r[f]) for f in FEATURES] for r in rows])
    la_csdl = np.array([r["role"] == "database" for r in rows])
    print(f"Có đặc trưng: {len(rows)} file ({la_csdl.sum()} file CSDL). File lỗi: {len(loi)}.")

    # ---- Chuẩn hoá z-score: mean/std chỉ tính trên file CSDL ----
    mean, std = X[la_csdl].mean(axis=0), X[la_csdl].std(axis=0)
    std[std == 0] = 1.0
    sc_path = os.path.join(TAB_DIR, "scaler.json")
    if os.path.exists(sc_path):
        sc = json.load(open(sc_path, encoding="utf-8"))
        lech = max(np.abs(mean - sc["mean"]).max(), np.abs(std - sc["std"]).max())
        print(f"So với scaler.json: chênh lệch lớn nhất {lech:.2e} ({'khớp' if lech < 1e-6 else 'KHÁC, kiểm tra lại'})")
    Z = (X - mean) / std

    # ---- Chỉ mục K-means trên file CSDL ----
    tam, nhan = kmeans_cosine(Z[la_csdl], a.so_cum)
    ma_cum = np.full(len(rows), -1)
    ma_cum[la_csdl] = nhan
    print(f"K-means: {a.so_cum} cụm, cụm nhỏ nhất {np.bincount(nhan).min()} file, lớn nhất {np.bincount(nhan).max()} file.")

    # ---- Tạo database nếu chưa có ----
    from psycopg2.extras import execute_values
    c0 = ket_noi("postgres")
    c0.autocommit = True
    with c0.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (a.ten_csdl,))
        if not cur.fetchone():
            cur.execute(f'CREATE DATABASE "{a.ten_csdl}" ENCODING \'UTF8\' TEMPLATE template0')
            print(f"Đã tạo database {a.ten_csdl}")
    c0.close()

    conn = ket_noi(a.ten_csdl)
    try:
        with conn, conn.cursor() as cur:
            cur.execute(open(os.path.join(CSDL_DIR, "schema.sql"), encoding="utf-8").read())

            # 1. danh_muc_dac_trung
            execute_values(cur, "INSERT INTO danh_muc_dac_trung VALUES %s",
                           [(i + 1, f, *mo_ta(f), float(mean[i]), float(std[i])) for i, f in enumerate(FEATURES)])

            # 2. nguoi_noi
            tat_ca = [{"file_name": r["file_name"], "role": r["role"], "speaker_id": r["speaker_id"]} for r in rows]
            for e in loi:   # file lỗi: chỉ ghi nếu file còn trong metadata.csv (tên cũ đã bị đổi thì bỏ qua)
                m = meta.get(e["file_name"])
                if meta and not m:
                    continue
                m = m or {}
                tat_ca.append({"file_name": e["file_name"], "speaker_id": m.get("speaker_id") or None,
                               "role": m.get("role") or ("query_known" if e["file_name"].startswith("Q_") else "database"),
                               "loi": e.get("loi", "")})
            nguoi = {}
            for r in tat_ca:
                s = r["speaker_id"]
                if not s:
                    continue
                m = meta.get(r["file_name"], {})
                p = nguoi.setdefault(s, {"client_id": m.get("client_id"), "gioi_tinh": m.get("gender"),
                                         "do_tuoi": m.get("age"), "giong_vung": m.get("accent"), "csdl": False})
                p["csdl"] |= r["role"] == "database"
            execute_values(cur, "INSERT INTO nguoi_noi VALUES %s",
                           [(s, p["client_id"], p["gioi_tinh"], p["do_tuoi"], p["giong_vung"], p["csdl"])
                            for s, p in sorted(nguoi.items())])

            # 3. file_am_thanh
            def dong_file(r):
                m = meta.get(r["file_name"], {})
                vt = VAI_TRO[r["role"]]
                thu_muc = "dataset_v2" if vt == "csdl" else "dataset_v2/queries"
                tg = m.get("duration_s")
                return (r["file_name"], r["speaker_id"], vt, f"{thu_muc}/{r['file_name']}", m.get("source_clip"),
                        m.get("sentence"), float(tg) if tg else None, int(m.get("sr") or 16000),
                        "loi" if "loi" in r else "ok", r.get("loi"))
            ids = execute_values(cur, """INSERT INTO file_am_thanh (ten_file, ma_nguoi, vai_tro, duong_dan, clip_goc,
                                 cau_doc, thoi_luong_s, tan_so_mau, trang_thai, ghi_chu) VALUES %s RETURNING ma_file, ten_file""",
                                 [dong_file(r) for r in tat_ca], fetch=True)
            ma_file = dict((t, i) for i, t in ids)

            # 4. cum
            execute_values(cur, "INSERT INTO cum VALUES %s",
                           [(j, tam[j].astype(float).tolist(), int((nhan == j).sum())) for j in range(a.so_cum)])

            # 5. dac_trung
            cot = ", ".join(FEATURES)
            execute_values(cur, f"INSERT INTO dac_trung (ma_file, {cot}, vec_z, do_dai_z, ma_cum) VALUES %s",
                           [(ma_file[r["file_name"]], *X[i].tolist(), Z[i].astype(np.float32).tolist(),
                             float(np.linalg.norm(Z[i])), int(ma_cum[i]) if ma_cum[i] >= 0 else None)
                            for i, r in enumerate(rows)], page_size=200)
        print("Đã ghi xong vào CSDL.")
    finally:
        conn.close()
    print(f"HOÀN TẤT sau {time.time() - t0:.1f} s. Chạy tiếp: python kiem_tra_csdl.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trich-lai", action="store_true", help="trích lại đặc trưng từ file WAV")
    ap.add_argument("--so-cum", type=int, default=36, help="số cụm K-means (mặc định 36, khoảng căn bậc hai của 1289)")
    ap.add_argument("--ten-csdl", default=os.environ.get("PGDATABASE", "giong_noi"))
    main(ap.parse_args())
