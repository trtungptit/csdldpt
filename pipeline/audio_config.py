"""Cấu hình chung cho toàn bộ pipeline (cả nhóm dùng chung file này).

Thư mục mặc định:
    fIle_TiengAnh_DanOng/            <- BASE_DIR (chứa clips/ và train.tsv)
        clips/  train.tsv  dev.tsv  test.tsv
        dataset_v2/                  <- 1000 file CSDL + metadata.csv
            queries/                 <- 40 file truy vấn (không nạp vào CSDL)
        pipeline/                    <- thư mục chứa file này
            ket_qua/                 <- toàn bộ kết quả (bảng, hình, KET_QUA.md)
"""
import csv
import os
import sys

import numpy as np

from xu_ly_tin_hieu import doc_am_thanh, chuan_hoa_bien_do, cat_khoang_lang

PIPE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.environ.get("CV_BASE", os.path.dirname(PIPE_DIR))
CLIPS_DIR = os.path.join(BASE_DIR, "clips")
TSV_FILES = [os.path.join(BASE_DIR, n) for n in ("train.tsv", "dev.tsv", "test.tsv")]
DATA_DIR = os.path.join(BASE_DIR, "dataset_v2")
QUERY_DIR = os.path.join(DATA_DIR, "queries")
META_CSV = os.path.join(DATA_DIR, "metadata.csv")
OUT_DIR = os.environ.get("CV_OUT", os.path.join(PIPE_DIR, "ket_qua"))
FIG_DIR = os.path.join(OUT_DIR, "hinh")
TAB_DIR = os.path.join(OUT_DIR, "bang")

# Tín hiệu và khung phân tích
SR = 16000          # tần số lấy mẫu
N_FFT = 512         # 32 ms
WIN_LENGTH = 400    # khung 25 ms
HOP_LENGTH = 160    # bước 10 ms
TOP_DB = 30         # ngưỡng cắt khoảng lặng (dB dưới đỉnh)

# Cao độ (F0) cho giọng nam
F0_MIN = 60
F0_MAX = 300
F0_FRAME = 1024     # 64 ms: F0 thấp cần khung dài hơn để thấy đủ 2 chu kỳ

# Tên đặc trưng theo nhóm (thứ tự cột trong vector 70 chiều)
GROUP_A = ["pitch_mean", "pitch_std", "zcr_mean", "zcr_std"]
GROUP_B = ["centroid_mean", "centroid_std", "rolloff_mean", "rolloff_std",
           "bandwidth_mean", "bandwidth_std"]
GROUP_C = ([f"mfcc_mean_{i}" for i in range(1, 21)]
           + [f"mfcc_std_{i}" for i in range(1, 21)]
           + [f"dmfcc_std_{i}" for i in range(1, 21)])
FEATURES = GROUP_A + GROUP_B + GROUP_C
GROUP_OF = {**{f: "A" for f in GROUP_A}, **{f: "B" for f in GROUP_B}, **{f: "C" for f in GROUP_C}}

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")   # in tiếng Việt trên cửa sổ lệnh Windows


def load_audio(path):
    """Đọc file, đưa về mono 16 kHz, chuẩn hoá biên độ đỉnh về 1."""
    return chuan_hoa_bien_do(doc_am_thanh(path, SR))


def speech_only(y):
    """Ghép các đoạn có tiếng nói, bỏ khoảng lặng (ngưỡng TOP_DB dưới khung to nhất)."""
    return cat_khoang_lang(y, TOP_DB, WIN_LENGTH, HOP_LENGTH)


def audio_path(row):
    """Đường dẫn file âm thanh của một dòng metadata."""
    folder = DATA_DIR if row["role"] == "database" else QUERY_DIR
    return os.path.join(folder, row["file_name"])


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def ensure_out_dirs():
    for d in (OUT_DIR, FIG_DIR, TAB_DIR):
        os.makedirs(d, exist_ok=True)
