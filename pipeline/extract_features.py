"""BƯỚC 3. Ghép 3 module thành vector 70 chiều cho mọi file, rồi chuẩn hoá z-score.

Đầu ra (trong ket_qua/bang/):
  features_raw.csv : giá trị thô, 1 dòng mỗi file (CSDL + truy vấn)
  features_z.csv   : giá trị đã chuẩn hoá z = (x - mean) / std
  scaler.json      : mean và std của từng cột, tính trên các file CSDL
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from audio_config import FEATURES, META_CSV, TAB_DIR, audio_path, read_csv, write_csv, ensure_out_dirs
from features_time import extract_time_features
from features_spectral import extract_spectral_features
from features_mfcc import extract_mfcc_features

ID_COLS = ["file_name", "role", "speaker_id"]


def extract_all(path):
    """Vector 70 chiều của một file: nhóm A (4) + nhóm B (6) + nhóm C (60)."""
    feats = {}
    feats.update(extract_time_features(path))
    feats.update(extract_spectral_features(path))
    feats.update(extract_mfcc_features(path))
    return feats


def _job(path):
    try:
        return extract_all(path), None
    except Exception as e:
        return None, str(e)


def fit_scaler(rows):
    X = np.array([[float(r[f]) for f in FEATURES] for r in rows if r["role"] == "database"])
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std == 0] = 1.0
    return mean, std


def main(jobs):
    ensure_out_dirs()
    meta = read_csv(META_CSV)
    paths = [audio_path(r) for r in meta]
    print(f"Trích đặc trưng cho {len(meta)} file với {jobs} tiến trình...")
    t0 = time.time()
    results = []
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            for i, res in enumerate(ex.map(_job, paths, chunksize=8), 1):
                results.append(res)
                if i % 100 == 0:
                    print(f"  {i}/{len(meta)} file ({time.time() - t0:.0f} s)")
    else:
        for i, p in enumerate(paths, 1):
            results.append(_job(p))
            if i % 100 == 0:
                print(f"  {i}/{len(meta)} file ({time.time() - t0:.0f} s)")

    rows, errors = [], []
    for r, (feats, err) in zip(meta, results):
        if feats is None:
            errors.append({"file_name": r["file_name"], "loi": err})
            continue
        rows.append({**{k: r[k] for k in ID_COLS}, **feats})
    print(f"Xong trong {time.time() - t0:.0f} s. Thành công {len(rows)}, lỗi {len(errors)}.")

    mean, std = fit_scaler(rows)
    json.dump({"features": FEATURES, "mean": mean.tolist(), "std": std.tolist()},
              open(os.path.join(TAB_DIR, "scaler.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    z_rows = []
    for r in rows:
        x = (np.array([float(r[f]) for f in FEATURES]) - mean) / std   # file truy vấn dùng CÙNG mean/std
        z_rows.append({**{k: r[k] for k in ID_COLS}, **{f: round(float(v), 6) for f, v in zip(FEATURES, x)}})
    write_csv(os.path.join(TAB_DIR, "features_raw.csv"), rows, ID_COLS + FEATURES)
    write_csv(os.path.join(TAB_DIR, "features_z.csv"), z_rows, ID_COLS + FEATURES)
    write_csv(os.path.join(TAB_DIR, "loi_trich_dac_trung.csv"), errors, ["file_name", "loi"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    main(ap.parse_args().jobs)
