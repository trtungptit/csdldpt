"""BƯỚC 4. Số liệu và hình cho NỘI DUNG 1: mô tả bộ dữ liệu, điểm giống và khác giữa các giọng.

Cần chạy sau extract_features.py (dùng features_raw.csv).
"""
import os
from collections import Counter, defaultdict

import numpy as np
import librosa
import librosa.display

from audio_config import (SR, N_FFT, WIN_LENGTH, HOP_LENGTH, META_CSV, FIG_DIR, TAB_DIR,
                          audio_path, read_csv, write_csv, ensure_out_dirs, load_audio, speech_only)
from features_time import f0_track
from plot_style import plt, save, INK, BLUE, RUST, GREY

AGE_VI = {"teens": "Dưới 20", "twenties": "20–29", "thirties": "30–39", "fourties": "40–49", "forties": "40–49",
          "fifties": "50–59", "sixties": "60–69", "seventies": "70–79", "eighties": "80–89", "nineties": "90+",
          "": "Không ghi"}


def describe(values):
    v = np.asarray(values, dtype=float)
    return {"nho_nhat": v.min(), "p5": np.percentile(v, 5), "trung_vi": np.median(v), "trung_binh": v.mean(),
            "p95": np.percentile(v, 95), "lon_nhat": v.max(), "do_lech_chuan": v.std()}


def ltas(y):
    """Phổ công suất trung bình dài hạn (LTAS) của phần có tiếng nói."""
    P = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)) ** 2
    return P.mean(axis=1)


def within_between(rows, feat):
    by = defaultdict(list)
    for r in rows:
        by[r["speaker_id"]].append(float(r[feat]))
    means = np.array([np.mean(v) for v in by.values()])
    within = np.mean([np.std(v, ddof=1) for v in by.values() if len(v) > 1])
    return within, means.std(ddof=1)


def plot_pair(rows_pair, title, path):
    fig, axs = plt.subplots(3, 2, figsize=(11, 7.2), sharex="col",
                            gridspec_kw={"height_ratios": [1, 2, 1.2]})
    for col, r in enumerate(rows_pair):
        y = speech_only(load_audio(audio_path(r)))
        t = np.arange(len(y)) / SR
        axs[0, col].plot(t, y, color=BLUE, lw=0.4)
        axs[0, col].set_title(f"{r['file_name']}  ·  người {r['speaker_id']}\n"
                              f"F0 TB {float(r['pitch_mean']):.0f} Hz · trọng tâm phổ {float(r['centroid_mean']):.0f} Hz")
        axs[0, col].set_ylabel("Biên độ")
        D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH,
                                                        win_length=WIN_LENGTH)), ref=np.max)
        librosa.display.specshow(D, sr=SR, hop_length=HOP_LENGTH, x_axis="time", y_axis="linear",
                                 ax=axs[1, col], cmap="magma", vmin=-70)
        axs[1, col].set_ylim(0, 5000)
        axs[1, col].set_ylabel("Tần số (Hz)")
        axs[1, col].set_xlabel("")
        f0 = f0_track(y)
        tf = librosa.times_like(f0, sr=SR, hop_length=HOP_LENGTH)
        axs[2, col].plot(tf, f0, color=RUST, lw=1.6)
        axs[2, col].set_ylim(60, 260)
        axs[2, col].axhspan(85, 180, color=GREY, alpha=0.12, lw=0)
        axs[2, col].set_ylabel("F0 (Hz)")
        axs[2, col].set_xlabel("Thời gian (s)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    save(fig, path)


def main():
    ensure_out_dirs()
    meta = read_csv(META_CSV)
    db_meta = [r for r in meta if r["role"] == "database"]
    feats = {r["file_name"]: r for r in read_csv(os.path.join(TAB_DIR, "features_raw.csv"))}
    db = [{**feats[r["file_name"]], **r} for r in db_meta if r["file_name"] in feats]

    # 1. Bảng tổng quan
    dur = [float(r["duration_s"]) for r in db_meta]
    per_spk = Counter(r["speaker_id"] for r in db_meta)
    overview = [
        ("Nguồn", "Mozilla Common Voice, tiếng Anh"),
        ("Số file trong CSDL", len(db_meta)),
        ("Số người nói", len(per_spk)),
        ("Số file mỗi người", f"{min(per_spk.values())}–{max(per_spk.values())}"),
        ("File truy vấn (người đã có / chưa có)",
         f"{sum(r['role'] == 'query_known' for r in meta)} / {sum(r['role'] == 'query_unknown' for r in meta)}"),
        ("Định dạng", "WAV, PCM 16 bit, mono"),
        ("Tần số lấy mẫu", f"{SR} Hz"),
        ("Độ dài nhỏ nhất / trung bình / lớn nhất (s)", f"{min(dur):.2f} / {np.mean(dur):.2f} / {max(dur):.2f}"),
        ("Tổng thời lượng", f"{sum(dur) / 60:.1f} phút"),
        ("Số người nói trong một file", "1"),
    ]
    write_csv(os.path.join(TAB_DIR, "thong_ke_tong_quan.csv"),
              [{"muc": k, "gia_tri": v} for k, v in overview], ["muc", "gia_tri"])

    # 2. Giọng vùng miền và độ tuổi (đếm theo người nói)
    spk_info = {}
    for r in db_meta:
        spk_info.setdefault(r["speaker_id"], r)
    acc = Counter((r["accent"] or "Không ghi").strip() or "Không ghi" for r in spk_info.values())
    top = acc.most_common(10)
    rest = sum(acc.values()) - sum(c for _, c in top)
    acc_rows = [{"giong_vung": k, "so_nguoi": c} for k, c in top] + ([{"giong_vung": "Khác", "so_nguoi": rest}] if rest else [])
    write_csv(os.path.join(TAB_DIR, "giong_vung.csv"), acc_rows, ["giong_vung", "so_nguoi"])
    age = Counter(AGE_VI.get((r["age"] or "").strip(), r["age"]) for r in spk_info.values())
    order = list(dict.fromkeys(AGE_VI.values()))
    write_csv(os.path.join(TAB_DIR, "do_tuoi.csv"),
              [{"do_tuoi": k, "so_nguoi": age[k]} for k in order if age.get(k)], ["do_tuoi", "so_nguoi"])

    # 3. Đặc điểm âm học: phân bố trên 1000 file, so sánh trong cùng người và giữa các người
    print("Tính phổ trung bình dài hạn của từng file...")
    spectra, low_ratio = [], []
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    for r in db:
        p = ltas(speech_only(load_audio(audio_path(r))))
        spectra.append(p / p.sum())
        low_ratio.append(p[freqs < 4000].sum() / p.sum())
    for r, lr in zip(db, low_ratio):
        r["energy_below_4k"] = lr
    acoustic = []
    for feat, name in [("pitch_mean", "F0 trung bình (Hz)"), ("pitch_std", "Độ lệch chuẩn F0 (Hz)"),
                       ("centroid_mean", "Trọng tâm phổ (Hz)"),
                       ("rolloff_mean", "Rolloff 85% (Hz)"), ("zcr_mean", "ZCR trung bình"),
                       ("energy_below_4k", "Tỉ lệ năng lượng dưới 4 kHz")]:
        d = describe([float(r[feat]) for r in db])
        w, b = within_between(db, feat)
        acoustic.append({"dac_trung": name, **{k: round(v, 4) for k, v in d.items()},
                         "lech_trong_cung_nguoi": round(w, 4), "lech_giua_cac_nguoi": round(b, 4)})
    write_csv(os.path.join(TAB_DIR, "dac_diem_am_hoc.csv"), acoustic, list(acoustic[0].keys()))
    pitch = np.array([float(r["pitch_mean"]) for r in db])
    in_band = float(np.mean((pitch >= 85) & (pitch <= 180)))
    write_csv(os.path.join(TAB_DIR, "ty_le_f0_85_180.csv"), [{"ty_le_file_co_F0_TB_trong_85_180Hz": round(in_band, 4)}],
              ["ty_le_file_co_F0_TB_trong_85_180Hz"])

    # 4. Hình
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.hist(dur, bins=20, color=BLUE, edgecolor="white")
    ax.set_xlabel("Độ dài sau tiền xử lý (giây)"); ax.set_ylabel("Số file")
    ax.set_title(f"Phân bố độ dài {len(dur)} file (trung bình {np.mean(dur):.2f} s)")
    save(fig, os.path.join(FIG_DIR, "h01_phan_bo_do_dai.png"))

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.axvspan(85, 180, color=GREY, alpha=0.15, lw=0, label="Dải F0 giọng nam điển hình 85–180 Hz")
    ax.hist(pitch, bins=30, color=RUST, edgecolor="white")
    ax.axvline(np.median(pitch), color=INK, ls="--", lw=1)
    ax.text(np.median(pitch) + 2, ax.get_ylim()[1] * 0.9, f"trung vị {np.median(pitch):.0f} Hz", color=INK, fontsize=9.5)
    ax.set_xlabel("F0 trung bình của file (Hz)"); ax.set_ylabel("Số file")
    ax.set_title(f"{in_band * 100:.1f}% file có F0 trung bình trong dải 85–180 Hz")
    ax.legend(frameon=False, loc="upper right")
    save(fig, os.path.join(FIG_DIR, "h02_phan_bo_f0.png"))

    cen = np.array([float(r["centroid_mean"]) for r in db])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.hist(cen, bins=30, color="#4d7c0f", edgecolor="white")
    ax.set_xlabel("Trọng tâm phổ trung bình của file (Hz)"); ax.set_ylabel("Số file")
    ax.set_title(f"Trọng tâm phổ dao động từ {np.percentile(cen, 5):.0f} đến {np.percentile(cen, 95):.0f} Hz (5%–95%)")
    save(fig, os.path.join(FIG_DIR, "h03_phan_bo_trong_tam_pho.png"))

    S = np.array(spectra)
    med = np.median(S, axis=0)
    lo, hi = np.percentile(S, 10, axis=0), np.percentile(S, 90, axis=0)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.fill_between(freqs, 10 * np.log10(lo + 1e-12), 10 * np.log10(hi + 1e-12), color=BLUE, alpha=0.2,
                    lw=0, label="80% số file nằm trong vùng này")
    ax.plot(freqs, 10 * np.log10(med + 1e-12), color=BLUE, lw=1.6, label=f"Trung vị của {len(db)} file")
    ax.axvline(4000, color=RUST, ls="--", lw=1)
    ax.text(4080, ax.get_ylim()[1] - 4, f"{np.mean(low_ratio) * 100:.1f}% năng lượng nằm dưới 4 kHz",
            color=RUST, fontsize=9.5, va="top")
    ax.set_xlabel("Tần số (Hz)"); ax.set_ylabel("Năng lượng tương đối (dB)")
    ax.set_title("Phổ trung bình dài hạn: năng lượng giọng nam dồn ở tần số thấp")
    ax.legend(frameon=False, loc="lower left")
    save(fig, os.path.join(FIG_DIR, "h04_pho_trung_binh.png"))

    by = defaultdict(list)
    for r in db:
        by[r["speaker_id"]].append(float(r["pitch_mean"]))
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(sorted(by), size=min(25, len(by)), replace=False), key=lambda s: np.mean(by[s]))
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, s in enumerate(pick):
        v = by[s]
        ax.plot([i, i], [min(v), max(v)], color=GREY, lw=1.2)
        ax.scatter([i] * len(v), v, color=RUST, s=16, zorder=3)
    ax.set_xticks(range(len(pick)), pick, rotation=60, fontsize=8.5)
    ax.set_ylabel("F0 trung bình của file (Hz)")
    w, b = within_between(db, "pitch_mean")
    ax.set_title(f"F0 của {len(pick)} người, mỗi chấm là một file: trong cùng người lệch {w:.1f} Hz, giữa các người lệch {b:.1f} Hz")
    save(fig, os.path.join(FIG_DIR, "h05_f0_theo_nguoi.png"))

    # 5. Ví dụ: cùng người và khác người
    spk_pitch_sd = {s: np.std(v) for s, v in by.items()}
    same = sorted(spk_pitch_sd, key=spk_pitch_sd.get)[len(spk_pitch_sd) // 2]
    same_rows = sorted([r for r in db if r["speaker_id"] == same], key=lambda r: r["file_name"])[:2]
    spk_mean = {s: np.mean(v) for s, v in by.items()}
    low_s, high_s = min(spk_mean, key=spk_mean.get), max(spk_mean, key=spk_mean.get)
    diff_rows = [sorted([r for r in db if r["speaker_id"] == s], key=lambda r: r["file_name"])[0] for s in (low_s, high_s)]
    plot_pair(same_rows, f"Hai câu khác nhau của cùng một người ({same})",
              os.path.join(FIG_DIR, "h06_vi_du_cung_nguoi.png"))
    plot_pair(diff_rows, f"Người có giọng trầm nhất ({low_s}) và cao nhất ({high_s}) trong bộ dữ liệu",
              os.path.join(FIG_DIR, "h07_vi_du_khac_nguoi.png"))
    write_csv(os.path.join(TAB_DIR, "vi_du_noi_dung_1.csv"),
              [{"vi_du": "cung_nguoi", "file": r["file_name"], "speaker": r["speaker_id"],
                "pitch_mean": round(float(r["pitch_mean"]), 1), "centroid_mean": round(float(r["centroid_mean"]))} for r in same_rows]
              + [{"vi_du": "khac_nguoi", "file": r["file_name"], "speaker": r["speaker_id"],
                  "pitch_mean": round(float(r["pitch_mean"]), 1), "centroid_mean": round(float(r["centroid_mean"]))} for r in diff_rows],
              ["vi_du", "file", "speaker", "pitch_mean", "centroid_mean"])
    print("Xong số liệu Nội dung 1.")


if __name__ == "__main__":
    main()
