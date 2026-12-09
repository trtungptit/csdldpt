"""Chạy toàn bộ: tiền xử lý -> trích đặc trưng -> số liệu Nội dung 1 -> số liệu Nội dung 2 -> KET_QUA.md.

Cách chạy (trong thư mục pipeline):
    python run_all.py
Chạy lại từ đầu (tạo lại dataset_v2):
    python run_all.py --lam-lai-du-lieu
Nếu bước trích đặc trưng báo lỗi về tiến trình trên Windows:
    python run_all.py --jobs 1
"""
import argparse
import os
import time

from audio_config import META_CSV, OUT_DIR
import preprocess_v2
import extract_features
import stats_dataset
import analyze_features
import write_summary

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam-lai-du-lieu", action="store_true", help="tạo lại dataset_v2 dù đã có")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--speakers", type=int, default=200)
    ap.add_argument("--per-speaker", type=int, default=5)
    ap.add_argument("--known-queries", type=int, default=20)
    ap.add_argument("--unknown-queries", type=int, default=20)
    a = ap.parse_args()
    t0 = time.time()
    print("=== Bước 1: tạo dataset_v2 ===")
    if a.lam_lai_du_lieu or not os.path.exists(META_CSV):
        preprocess_v2.main(a.speakers, a.per_speaker, a.known_queries, a.unknown_queries)
    else:
        print(f"Đã có {META_CSV}, bỏ qua (thêm --lam-lai-du-lieu để tạo lại).")
    print("=== Bước 2-3: trích và chuẩn hoá đặc trưng ===")
    extract_features.main(a.jobs)
    print("=== Bước 4: số liệu Nội dung 1 ===")
    stats_dataset.main()
    print("=== Bước 5: số liệu Nội dung 2 ===")
    analyze_features.main()
    write_summary.main()
    print(f"HOÀN TẤT sau {(time.time() - t0) / 60:.1f} phút. Kết quả trong: {OUT_DIR}")
