"""Lõi tìm kiếm của demo (nội dung 5). Không phụ thuộc giao diện, chạy được từ dòng lệnh để kiểm tra.

File truy vấn đi qua ĐÚNG các bước như khi xây CSDL:
    1. Tiền xử lý: mono 16 kHz, cắt lặng (top_db 30), tối đa 5 giây, chuẩn hoá đỉnh  (preprocess_v2.clean_clip)
    2. Trích 70 đặc trưng                                                         (extract_features.extract_all)
    3. Chuẩn hoá z-score bằng mean/std ĐÃ LƯU của CSDL (scaler.json hoặc bảng danh_muc_dac_trung)
    4. Tính cosine với mọi file trong CSDL, lấy 5 file lớn nhất

Hai nguồn dữ liệu:
    - "csv"      : đọc pipeline/ket_qua/bang/features_z.csv + scaler.json (không cần cài PostgreSQL)
    - "postgres" : đọc CSDL giong_noi do csdl/tao_csdl.py tạo, cosine tính bằng SQL

Chạy thử từ dòng lệnh (trong thư mục demo):
    python tim_kiem.py ..\\dataset_v2\\queries\\Q_M001.wav
    python tim_kiem.py ..\\dataset_v2\\queries\\Q_M001.wav --nguon postgres
"""
import csv
import json
import os
import sys
import tempfile

import numpy as np

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.environ.get("CV_BASE", os.path.dirname(DEMO_DIR))
PIPE_DIR = os.path.join(BASE_DIR, "pipeline")
CSDL_DIR = os.path.join(BASE_DIR, "csdl")
TAB_DIR = os.environ.get("CV_TAB", os.path.join(PIPE_DIR, "ket_qua", "bang"))
DATA_DIR = os.path.join(BASE_DIR, "dataset_v2")
QUERY_DIR = os.path.join(DATA_DIR, "queries")
META_CSV = os.path.join(DATA_DIR, "metadata.csv")
THEM_DIR = os.path.join(DATA_DIR, "them_tu_demo")          # file thêm từ demo (chế độ csv)
THEM_CSV = os.path.join(DEMO_DIR, "csdl_them_tu_demo.csv")  # vector z của file thêm từ demo (chế độ csv)

sys.path.insert(0, PIPE_DIR)
from audio_config import FEATURES, SR  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def doc_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- Bước 1-3: vector của file truy vấn
def vector_truy_van(duong_dan):
    """Trả về (x thô 70 số, thời lượng giây, file WAV đã tiền xử lý). Báo lỗi nếu file quá ngắn."""
    import soundfile as sf
    from preprocess_v2 import clean_clip
    from extract_features import extract_all

    y = clean_clip(duong_dan)
    if y is None:
        raise ValueError("File quá ngắn (dưới 3 giây tiếng nói sau khi cắt lặng) hoặc không đọc được.")
    fd, wav = tempfile.mkstemp(suffix=".wav", prefix="truy_van_")
    os.close(fd)
    sf.write(wav, y, SR, subtype="PCM_16")     # lưu WAV 16 bit như file trong CSDL rồi mới trích
    f = extract_all(wav)                        # pitch lỗi (không đủ khung hữu thanh) sẽ báo ValueError
    x = np.array([f[k] for k in FEATURES], dtype=np.float64)
    return x, len(y) / SR, wav


# ---------------------------------------------------------------- Nguồn 1: file CSV
class NguonCSV:
    ten = "File CSV (features_z.csv)"

    def __init__(self):
        sc = json.load(open(os.path.join(TAB_DIR, "scaler.json"), encoding="utf-8"))
        assert sc["features"] == FEATURES, "scaler.json không cùng thứ tự đặc trưng với pipeline"
        self.mean, self.std = np.array(sc["mean"]), np.array(sc["std"])
        meta = {r["file_name"]: r for r in doc_csv(META_CSV)}
        rows = [r for r in doc_csv(os.path.join(TAB_DIR, "features_z.csv")) if r["role"] == "database"]
        rows += doc_csv(THEM_CSV)
        self.files = [r["file_name"] for r in rows]
        self.nguoi = [r["speaker_id"] for r in rows]
        self.cau = [meta.get(r["file_name"], {}).get("sentence", "") for r in rows]
        self.duong_dan = [r.get("duong_dan") or os.path.join(DATA_DIR, r["file_name"]) for r in rows]
        self.Z = np.array([[float(r[f]) for f in FEATURES] for r in rows])
        self.U = self.Z / np.linalg.norm(self.Z, axis=1, keepdims=True)

    def so_file(self):
        return len(self.files), len(set(self.nguoi))

    def tim(self, x, k=5, bo_qua=None):
        z = (x - self.mean) / self.std
        cos = self.U @ (z / np.linalg.norm(z))
        thu_tu = np.argsort(-cos)
        kq = []
        for i in thu_tu:
            if bo_qua and self.files[i] == bo_qua:
                continue
            kq.append({"ten_file": self.files[i], "ma_nguoi": self.nguoi[i], "cosine": float(cos[i]),
                       "cau_doc": self.cau[i], "duong_dan": self.duong_dan[i]})
            if len(kq) == k:
                break
        return z, kq

    def them(self, wav_da_xu_ly, x, ma_nguoi):
        """Lưu file đã tiền xử lý vào dataset_v2/them_tu_demo và ghi vector z vào csdl_them_tu_demo.csv."""
        import shutil
        os.makedirs(THEM_DIR, exist_ok=True)
        cu = [r for r in doc_csv(THEM_CSV) if r["speaker_id"] == ma_nguoi]
        ten = f"{ma_nguoi}_demo{len(cu) + 1:02d}.wav"
        dich = os.path.join(THEM_DIR, ten)
        shutil.copyfile(wav_da_xu_ly, dich)
        z = (x - self.mean) / self.std
        moi = not os.path.exists(THEM_CSV)
        with open(THEM_CSV, "a", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            if moi:
                w.writerow(["file_name", "role", "speaker_id", "duong_dan"] + FEATURES)
            w.writerow([ten, "database", ma_nguoi, dich] + [round(float(v), 6) for v in z])
        return ten


# ---------------------------------------------------------------- Nguồn 2: PostgreSQL
SQL_TOP5 = """
SELECT f.ten_file, f.ma_nguoi, f.cau_doc, f.duong_dan,
       (SELECT SUM(a * b) FROM unnest(d.vec_z, %(z)s::float8[]) AS t(a, b))
           / (d.do_dai_z * %(do_dai)s) AS cosine
FROM dac_trung d JOIN file_am_thanh f USING (ma_file)
WHERE f.vai_tro = 'csdl' AND f.trang_thai = 'ok' AND f.ten_file <> %(bo_qua)s
ORDER BY cosine DESC
LIMIT %(k)s;
"""


class NguonPostgres:
    ten = "PostgreSQL (CSDL giong_noi)"

    def __init__(self):
        sys.path.insert(0, CSDL_DIR)
        from chung import ket_noi
        self.conn = ket_noi()
        with self.conn.cursor() as cur:
            cur.execute("SELECT ten, trung_binh, do_lech_chuan FROM danh_muc_dac_trung ORDER BY stt")
            rows = cur.fetchall()
        assert [r[0] for r in rows] == FEATURES, "Bảng danh_muc_dac_trung không cùng thứ tự đặc trưng"
        self.mean = np.array([r[1] for r in rows])
        self.std = np.array([r[2] for r in rows])

    def so_file(self):
        with self.conn.cursor() as cur:
            cur.execute("""SELECT COUNT(*), COUNT(DISTINCT ma_nguoi) FROM file_am_thanh
                           WHERE vai_tro = 'csdl' AND trang_thai = 'ok'""")
            return cur.fetchone()

    def tim(self, x, k=5, bo_qua=None):
        z = (x - self.mean) / self.std
        with self.conn.cursor() as cur:
            cur.execute(SQL_TOP5, {"z": z.tolist(), "do_dai": float(np.linalg.norm(z)),
                                   "bo_qua": bo_qua or "", "k": k})
            rows = cur.fetchall()
        return z, [{"ten_file": r[0], "ma_nguoi": r[1], "cau_doc": r[2] or "",
                    "duong_dan": os.path.join(BASE_DIR, r[3]) if r[3] else "", "cosine": float(r[4])}
                   for r in rows]

    def them(self, wav_da_xu_ly, x, ma_nguoi):
        """Dùng lại đúng hàm them() của csdl/them_xoa_file.py."""
        from them_xoa_file import them
        with self.conn.cursor() as cur:
            cur.execute("SELECT MAX(ma_file) FROM file_am_thanh")
            truoc = cur.fetchone()[0]
        try:
            them(self.conn, wav_da_xu_ly, ma_nguoi)
        except SystemExit as e:              # them() dùng sys.exit để báo lỗi
            self.conn.rollback()
            raise ValueError(str(e))
        with self.conn.cursor() as cur:
            cur.execute("SELECT ten_file FROM file_am_thanh WHERE ma_file > %s ORDER BY ma_file DESC LIMIT 1",
                        (truoc or 0,))
            return cur.fetchone()[0]


def mo_nguon(loai):
    return NguonPostgres() if loai == "postgres" else NguonCSV()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--nguon", choices=["csv", "postgres"], default="csv")
    a = ap.parse_args()
    ng = mo_nguon(a.nguon)
    print(f"Nguồn: {ng.ten}, {ng.so_file()[0]} file của {ng.so_file()[1]} người")
    x, tg, _ = vector_truy_van(a.file)
    _, kq = ng.tim(x, bo_qua=os.path.basename(a.file))
    print(f"File truy vấn: {a.file} ({tg:.2f} s)")
    for i, r in enumerate(kq, 1):
        print(f"{i}. {r['ten_file']:<14} {r['ma_nguoi']:<6} cosine = {r['cosine']:.4f}")
