"""Phần dùng chung cho các script CSDL: kết nối PostgreSQL, tên 70 đặc trưng, K-means.

Thư mục mặc định (giống pipeline):
    fIle_TiengAnh_DanOng/
        dataset_v2/            <- file WAV đã tiền xử lý + metadata.csv
        pipeline/              <- code trích đặc trưng (nội dung 1-2)
            ket_qua/bang/      <- features_raw.csv, scaler.json, loi_trich_dac_trung.csv
        csdl/                  <- thư mục chứa file này
"""
import os
import sys
import getpass

import numpy as np

CSDL_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.environ.get("CV_BASE", os.path.dirname(CSDL_DIR))
PIPE_DIR = os.path.join(BASE_DIR, "pipeline")
TAB_DIR = os.environ.get("CV_TAB", os.path.join(PIPE_DIR, "ket_qua", "bang"))
DATA_DIR = os.path.join(BASE_DIR, "dataset_v2")
META_CSV = os.path.join(DATA_DIR, "metadata.csv")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")   # in tiếng Việt trên cửa sổ lệnh Windows

# ---- 70 đặc trưng, đúng thứ tự Bảng 6.1 của báo cáo ----
GROUP_A = ["pitch_mean", "pitch_std", "zcr_mean", "zcr_std"]
GROUP_B = ["centroid_mean", "centroid_std", "rolloff_mean", "rolloff_std", "bandwidth_mean", "bandwidth_std"]
GROUP_C = ([f"mfcc_mean_{i}" for i in range(1, 21)] + [f"mfcc_std_{i}" for i in range(1, 21)]
           + [f"dmfcc_std_{i}" for i in range(1, 21)])
FEATURES = GROUP_A + GROUP_B + GROUP_C

_Y_NGHIA = {
    "pitch_mean": ("F0 trung bình của các khung hữu thanh: độ cao giọng", "Hz"),
    "pitch_std": ("Độ lệch chuẩn F0: mức lên xuống giọng", "Hz"),
    "zcr_mean": ("Tỉ lệ qua điểm 0 trung bình", "lần/mẫu"),
    "zcr_std": ("Độ lệch chuẩn tỉ lệ qua điểm 0", "lần/mẫu"),
    "centroid_mean": ("Trọng tâm phổ trung bình: năng lượng dồn quanh tần số nào", "Hz"),
    "centroid_std": ("Độ lệch chuẩn trọng tâm phổ", "Hz"),
    "rolloff_mean": ("Tần số dưới đó có 85% năng lượng, trung bình", "Hz"),
    "rolloff_std": ("Độ lệch chuẩn rolloff 85%", "Hz"),
    "bandwidth_mean": ("Độ rộng phổ trung bình", "Hz"),
    "bandwidth_std": ("Độ lệch chuẩn độ rộng phổ", "Hz"),
}


def mo_ta(ten):
    """(nhóm, ý nghĩa, đơn vị) của một đặc trưng."""
    if ten in _Y_NGHIA:
        return ("A" if ten in GROUP_A else "B",) + _Y_NGHIA[ten]
    loai, n = ten.rsplit("_", 1)
    text = {"mfcc_mean": f"Trung bình hệ số MFCC c{n}: hình dạng phổ (âm sắc)",
            "mfcc_std": f"Độ lệch chuẩn hệ số MFCC c{n}: phổ thay đổi nhiều hay ít",
            "dmfcc_std": f"Độ lệch chuẩn Delta của c{n}: phổ chuyển nhanh hay chậm"}[loai]
    return "C", text, "không đơn vị"


# ---- Kết nối PostgreSQL ----
def ket_noi(dbname=None):
    """Kết nối theo biến môi trường PGHOST, PGPORT, PGUSER, PGPASSWORD, PGDATABASE (nếu có)."""
    import psycopg2
    if "PGPASSWORD" not in os.environ and not os.environ.get("PGHOST", "").startswith("/"):
        os.environ["PGPASSWORD"] = getpass.getpass("Mật khẩu PostgreSQL (user postgres): ")
    return psycopg2.connect(
        host=os.environ.get("PGHOST", "localhost"),
        port=int(os.environ.get("PGPORT", 5432)),
        user=os.environ.get("PGUSER", "postgres"),
        dbname=dbname or os.environ.get("PGDATABASE", "giong_noi"),
    )


def doc_vector(conn, vai_tro=None):
    """Đọc vector z từ CSDL. Trả về (ma_file, ten_file, ma_nguoi, ma_cum, Z)."""
    sql = """SELECT f.ma_file, f.ten_file, f.ma_nguoi, d.ma_cum, d.vec_z
             FROM dac_trung d JOIN file_am_thanh f USING (ma_file)"""
    args = ()
    if vai_tro:
        sql += " WHERE f.vai_tro = %s"
        args = (vai_tro,)
    sql += " ORDER BY f.ma_file"
    with conn.cursor() as cur:
        cur.execute(sql, args)
        rows = cur.fetchall()
    Z = np.array([r[4] for r in rows], dtype=np.float64)
    return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows], Z


# ---- K-means trên vector đơn vị (để khớp với cosine) ----
def don_vi(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def kmeans_cosine(X, k, so_vong=100, seed=42):
    """Chia các vector thành k cụm theo cosine. Trả về (tâm cụm độ dài 1, nhãn cụm của từng vector)."""
    rng = np.random.default_rng(seed)
    U = don_vi(X)
    # Khởi tạo k-means++: tâm sau ưu tiên điểm còn xa các tâm đã chọn
    tam = [U[rng.integers(len(U))]]
    for _ in range(1, k):
        d = 1 - np.max(U @ np.array(tam).T, axis=1)
        d = np.clip(d, 0, None) ** 2
        tam.append(U[rng.choice(len(U), p=d / d.sum())])
    tam = np.array(tam)
    nhan = None
    for _ in range(so_vong):
        moi = np.argmax(U @ tam.T, axis=1)
        if nhan is not None and np.array_equal(moi, nhan):
            break
        nhan = moi
        for j in range(k):
            thanh_vien = U[nhan == j]
            if len(thanh_vien):
                tam[j] = thanh_vien.sum(axis=0)
                tam[j] /= np.linalg.norm(tam[j])
    return tam, nhan
