"""BƯỚC 1. Tạo bộ dữ liệu giọng NAM có mã người nói thật từ Common Voice.

  1. Đọc train/dev/test.tsv, chỉ giữ clip có gender là nam và được cộng đồng xác nhận (up_votes > down_votes).
  2. Gom theo client_id (mã người nói), chọn N người, mỗi người K file.
  3. Mỗi file: mono 16 kHz, bỏ khoảng lặng, dài 3–5 giây, chuẩn hoá biên độ, lưu WAV PCM 16 bit.
  4. Để riêng file truy vấn: 1 câu khác của người đã có trong CSDL, và câu của người chưa có.
  5. Ghi dataset_v2/metadata.csv và ket_qua/bang/loc_du_lieu.csv (số clip sau từng bước lọc).
"""
import argparse
import csv
import os
import random
from collections import defaultdict

import numpy as np
import soundfile as sf

from xu_ly_tin_hieu import doc_am_thanh, cat_khoang_lang
from audio_config import (SR, TOP_DB, CLIPS_DIR, TSV_FILES, DATA_DIR, QUERY_DIR, META_CSV, TAB_DIR,
                          write_csv, ensure_out_dirs)

MIN_DURATION = 3.0
MAX_DURATION = 5.0
SEED = 42
MALE_LABELS = {"male", "male_masculine"}   # bản cũ ghi "male", bản mới ghi "male_masculine"
META_FIELDS = ["file_name", "role", "speaker_id", "client_id", "source_clip", "sentence",
               "age", "accent", "gender", "duration_s", "sr"]


def read_tsv_rows():
    csv.field_size_limit(10 ** 8)
    rows, seen = [], set()
    for path in TSV_FILES:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                if r.get("path") and r["path"] not in seen:
                    seen.add(r["path"])
                    rows.append(r)
    return rows


def to_int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return 0


def clean_clip(path):
    """Mono 16 kHz, bỏ lặng, cắt tối đa 5 s, chuẩn hoá biên độ. Trả None nếu < 3 s hoặc lỗi."""
    y = cat_khoang_lang(doc_am_thanh(path, SR), TOP_DB, 2048, 512)   # khung 128 ms: chỉ bỏ đoạn lặng dài ở đầu, cuối, giữa câu
    if len(y) < MIN_DURATION * SR:
        return None
    y = y[: int(MAX_DURATION * SR)]
    peak = np.max(np.abs(y))
    return y / peak * 0.95 if peak > 0 else None


def take_clips(clips, n, stats):
    out = []
    for r in clips:
        try:
            y = clean_clip(os.path.join(CLIPS_DIR, r["path"]))
        except Exception as e:
            print(f"  Lỗi {r['path']}: {e}")
            stats["loi_doc"] += 1
            continue
        if y is None:
            stats["qua_ngan"] += 1
            continue
        out.append((r, y))
        if len(out) == n:
            break
    return out


def record(name, role, spk, r, y):
    accent = r.get("accents", r.get("accent", ""))
    return {"file_name": name, "role": role, "speaker_id": spk, "client_id": r["client_id"],
            "source_clip": r["path"], "sentence": r.get("sentence", ""), "age": r.get("age", ""),
            "accent": accent, "gender": r.get("gender", ""), "duration_s": round(len(y) / SR, 3), "sr": SR}


def main(n_speakers=200, per_speaker=5, n_known=20, n_unknown=20):
    ensure_out_dirs()
    os.makedirs(QUERY_DIR, exist_ok=True)
    rng = random.Random(SEED)

    all_rows = read_tsv_rows()
    male = [r for r in all_rows if r.get("gender", "").strip() in MALE_LABELS]
    voted = [r for r in male if to_int(r.get("up_votes")) > to_int(r.get("down_votes"))]
    by_spk = defaultdict(list)
    for r in voted:
        by_spk[r["client_id"]].append(r)
    speakers = sorted(by_spk)
    rng.shuffle(speakers)
    for s in speakers:
        rng.shuffle(by_spk[s])
    rich = [s for s in speakers if len(by_spk[s]) >= per_speaker + 3]
    print(f"Tổng clip trong tsv: {len(all_rows)} | giọng nam: {len(male)} | đã xác nhận: {len(voted)} | "
          f"số người nói nam: {len(by_spk)} | người có >= {per_speaker + 3} clip: {len(rich)}")

    stats = {"qua_ngan": 0, "loi_doc": 0}
    records, used = [], set()
    spk_no = known = 0
    for cid in rich:
        if spk_no >= n_speakers:
            break
        need = per_speaker + (1 if known < n_known else 0)
        got = take_clips(by_spk[cid], need, stats)
        if len(got) < per_speaker:
            continue
        spk_no += 1
        used.add(cid)
        spk = f"M{spk_no:03d}"
        for i, (r, y) in enumerate(got):
            if i < per_speaker:
                name, role, folder = f"{spk}_{i + 1:02d}.wav", "database", DATA_DIR
            else:
                name, role, folder = f"Q_{spk}.wav", "query_known", QUERY_DIR
            sf.write(os.path.join(folder, name), y, SR, subtype="PCM_16")
            records.append(record(name, role, spk, r, y))
        if len(got) > per_speaker:
            known += 1
        if spk_no % 20 == 0:
            print(f"  Đã có {spk_no}/{n_speakers} người")

    unknown = 0
    for cid in speakers:
        if unknown >= n_unknown:
            break
        if cid in used:
            continue
        got = take_clips(by_spk[cid], 1, stats)
        if not got:
            continue
        unknown += 1
        used.add(cid)
        r, y = got[0]
        spk = f"U{unknown:03d}"
        name = f"Q_{spk}.wav"
        sf.write(os.path.join(QUERY_DIR, name), y, SR, subtype="PCM_16")
        records.append(record(name, "query_unknown", spk, r, y))

    write_csv(META_CSV, records, META_FIELDS)
    db = [r for r in records if r["role"] == "database"]
    log = [
        {"buoc": "Tất cả clip trong train/dev/test.tsv", "so_luong": len(all_rows)},
        {"buoc": "Giới tính ghi là nam", "so_luong": len(male)},
        {"buoc": "Được xác nhận đọc đúng (up_votes > down_votes)", "so_luong": len(voted)},
        {"buoc": "Số người nói nam (client_id khác nhau)", "so_luong": len(by_spk)},
        {"buoc": f"Người nói có từ {per_speaker + 3} clip trở lên", "so_luong": len(rich)},
        {"buoc": "Clip bị loại vì ngắn hơn 3 giây sau khi bỏ lặng", "so_luong": stats["qua_ngan"]},
        {"buoc": "Clip bị loại vì lỗi đọc file", "so_luong": stats["loi_doc"]},
        {"buoc": "File trong CSDL", "so_luong": len(db)},
        {"buoc": "Người nói trong CSDL", "so_luong": spk_no},
        {"buoc": "File truy vấn, người đã có trong CSDL", "so_luong": known},
        {"buoc": "File truy vấn, người chưa có trong CSDL", "so_luong": unknown},
    ]
    write_csv(os.path.join(TAB_DIR, "loc_du_lieu.csv"), log, ["buoc", "so_luong"])
    print(f"Xong: {len(db)} file CSDL của {spk_no} người, {known + unknown} file truy vấn -> {META_CSV}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--speakers", type=int, default=200)
    ap.add_argument("--per-speaker", type=int, default=5)
    ap.add_argument("--known-queries", type=int, default=20)
    ap.add_argument("--unknown-queries", type=int, default=20)
    a = ap.parse_args()
    main(a.speakers, a.per_speaker, a.known_queries, a.unknown_queries)
