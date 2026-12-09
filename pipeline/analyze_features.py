"""BƯỚC 5. Số liệu và hình cho NỘI DUNG 2: giá trị thông tin của đặc trưng, chuẩn hoá, độ tương đồng.

Cần chạy sau extract_features.py (dùng features_raw.csv và features_z.csv).
"""
import os
from collections import defaultdict

import numpy as np
import librosa
import librosa.display

from audio_config import (SR, N_FFT, WIN_LENGTH, HOP_LENGTH, FEATURES, GROUP_A, GROUP_B, GROUP_C, GROUP_OF,
                          FIG_DIR, TAB_DIR, audio_path, read_csv, write_csv, ensure_out_dirs, load_audio, speech_only)
from features_mfcc import mfcc_matrix
from features_spectral import spectral_tracks
from plot_style import plt, save, INK, BLUE, RUST, GREY, GROUP_COLOR, GROUP_NAME

VI_NAME = {"pitch_mean": "F0 trung bình", "pitch_std": "Độ lệch F0", "voiced_ratio": "Tỉ lệ hữu thanh",
           "zcr_mean": "ZCR trung bình", "zcr_std": "Độ lệch ZCR", "centroid_mean": "Trọng tâm phổ TB",
           "centroid_std": "Độ lệch trọng tâm", "rolloff_mean": "Rolloff TB", "rolloff_std": "Độ lệch rolloff",
           "bandwidth_mean": "Băng thông TB", "bandwidth_std": "Độ lệch băng thông"}


def matrix(rows, cols):
    return np.array([[float(r[c]) for c in cols] for r in rows])


def fisher_ratio(X, labels):
    """F = phương sai giữa các trung bình người nói / trung bình phương sai trong cùng người nói."""
    groups = defaultdict(list)
    for i, s in enumerate(labels):
        groups[s].append(i)
    means = np.array([X[idx].mean(axis=0) for idx in groups.values()])
    within = np.array([X[idx].var(axis=0, ddof=1) for idx in groups.values() if len(idx) > 1]).mean(axis=0)
    return means.var(axis=0, ddof=1) / within


def cosine_matrix(X):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return Xn @ Xn.T


def leave_one_out(X, labels, metric="cosine"):
    """Với mỗi file: lấy 5 file gần nhất trong 999 file còn lại, đếm số file cùng người nói."""
    labels = np.asarray(labels)
    if metric == "cosine":
        S = cosine_matrix(X)
    else:
        sq = (X ** 2).sum(axis=1)
        S = -np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0))
    np.fill_diagonal(S, -np.inf)
    top5 = np.argsort(-S, axis=1)[:, :5]
    same = labels[top5] == labels[:, None]
    possible = np.array([min(5, (labels == l).sum() - 1) for l in labels])
    return {"top1": same[:, 0].mean(), "p_at_5": same.mean(), "hits": same.sum(axis=1).mean(),
            "recall": (same.sum(axis=1) / possible).mean()}


def main():
    ensure_out_dirs()
    raw = read_csv(os.path.join(TAB_DIR, "features_raw.csv"))
    z = read_csv(os.path.join(TAB_DIR, "features_z.csv"))
    db_raw = [r for r in raw if r["role"] == "database"]
    db_z = [r for r in z if r["role"] == "database"]
    labels = [r["speaker_id"] for r in db_z]
    Xz, Xr = matrix(db_z, FEATURES), matrix(db_raw, FEATURES)

    # 1. Giá trị thông tin: F-ratio
    F = fisher_ratio(Xz, labels)
    order = np.argsort(-F)
    fr_rows = [{"hang": i + 1, "dac_trung": FEATURES[j], "nhom": GROUP_OF[FEATURES[j]], "f_ratio": round(float(F[j]), 3)}
               for i, j in enumerate(order)]
    write_csv(os.path.join(TAB_DIR, "f_ratio.csv"), fr_rows, ["hang", "dac_trung", "nhom", "f_ratio"])
    grp_rows = []
    for g, cols in (("A", GROUP_A), ("B", GROUP_B), ("C", GROUP_C)):
        vals = np.array([F[FEATURES.index(c)] for c in cols])
        best = cols[int(np.argmax(vals))]
        grp_rows.append({"nhom": GROUP_NAME[g], "so_chieu": len(cols), "f_ratio_trung_binh": round(vals.mean(), 3),
                         "f_ratio_cao_nhat": round(vals.max(), 3), "dac_trung_tot_nhat": best,
                         "so_dac_trung_trong_top20": sum(1 for r in fr_rows[:20] if r["nhom"] == g)})
    write_csv(os.path.join(TAB_DIR, "f_ratio_theo_nhom.csv"), grp_rows, list(grp_rows[0].keys()))

    top = fr_rows[:20][::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([VI_NAME.get(r["dac_trung"], r["dac_trung"]) for r in top], [r["f_ratio"] for r in top],
            color=[GROUP_COLOR[r["nhom"]] for r in top])
    for g in "ABC":
        ax.barh([0], [0], color=GROUP_COLOR[g], label=GROUP_NAME[g])
    ax.legend(frameon=False, loc="lower right")
    ax.set_xlabel("F-ratio (càng lớn càng phân biệt người nói tốt)")
    ax.set_title("20 đặc trưng phân biệt người nói tốt nhất")
    save(fig, os.path.join(FIG_DIR, "h08_f_ratio_top20.png"))

    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k, g in enumerate("ABC"):
        vals = [r["f_ratio"] for r in fr_rows if r["nhom"] == g]
        jitter = np.random.default_rng(k).uniform(-0.18, 0.18, len(vals))
        ax.scatter(np.full(len(vals), k) + jitter, vals, color=GROUP_COLOR[g], s=22, alpha=0.85)
        ax.hlines(np.mean(vals), k - 0.3, k + 0.3, color=INK, lw=1.5)
    ax.set_xticks(range(3), [f"{GROUP_NAME[g]}\n({len(c)} chiều)" for g, c in zip("ABC", (GROUP_A, GROUP_B, GROUP_C))])
    ax.set_ylabel("F-ratio"); ax.set_title("F-ratio của từng đặc trưng theo nhóm (vạch ngang: trung bình nhóm)")
    save(fig, os.path.join(FIG_DIR, "h09_f_ratio_theo_nhom.png"))

    # 2. Tương quan giữa các đặc trưng (thông tin trùng lặp)
    C = np.corrcoef(Xz.T)
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    for b in (len(GROUP_A), len(GROUP_A) + len(GROUP_B), len(GROUP_A) + len(GROUP_B) + 20, len(GROUP_A) + len(GROUP_B) + 40):
        ax.axhline(b - 0.5, color=INK, lw=0.6); ax.axvline(b - 0.5, color=INK, lw=0.6)
    ticks = [2, 7.5, 21, 41, 61]
    names = ["A", "B", "MFCC\nmean", "MFCC\nstd", "Delta\nstd"]
    ax.set_xticks(ticks, names, fontsize=8.5); ax.set_yticks(ticks, names, fontsize=8.5)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Hệ số tương quan")
    ax.set_title(f"Tương quan giữa {len(FEATURES)} đặc trưng")
    save(fig, os.path.join(FIG_DIR, "h10_tuong_quan.png"))
    pairs = [(abs(C[i, j]), C[i, j], FEATURES[i], FEATURES[j]) for i in range(len(FEATURES)) for j in range(i + 1, len(FEATURES))]
    pairs.sort(reverse=True)
    write_csv(os.path.join(TAB_DIR, "tuong_quan_cao.csv"),
              [{"dac_trung_1": a, "dac_trung_2": b, "he_so_tuong_quan": round(c, 3)} for _, c, a, b in pairs[:15]],
              ["dac_trung_1", "dac_trung_2", "he_so_tuong_quan"])

    # 3. So sánh các bộ đặc trưng (tìm 5 file gần nhất, đếm file cùng người)
    def cols_idx(cols):
        return [FEATURES.index(c) for c in cols]
    sets = [(f"Chỉ nhóm A ({len(GROUP_A)} chiều)", Xz[:, cols_idx(GROUP_A)], "cosine"),
            ("Chỉ nhóm B (6 chiều)", Xz[:, cols_idx(GROUP_B)], "cosine"),
            (f"Nhóm A + B ({len(GROUP_A) + len(GROUP_B)} chiều)", Xz[:, cols_idx(GROUP_A + GROUP_B)], "cosine"),
            ("Chỉ nhóm C, MFCC (60 chiều)", Xz[:, cols_idx(GROUP_C)], "cosine"),
            (f"Đủ {len(FEATURES)} chiều, chuẩn hoá z-score, Cosine", Xz, "cosine"),
            (f"Đủ {len(FEATURES)} chiều, chuẩn hoá z-score, Euclidean", Xz, "euclid"),
            (f"Đủ {len(FEATURES)} chiều, KHÔNG chuẩn hoá, Cosine", Xr, "cosine")]
    cmp_rows = []
    for name, X, m in sets:
        res = leave_one_out(X, labels, m)
        cmp_rows.append({"bo_dac_trung": name, "top1_dung_nguoi": round(res["top1"], 4),
                         "so_file_cung_nguoi_trong_top5": round(res["hits"], 3),
                         "precision_at_5": round(res["p_at_5"], 4), "recall_4_file_con_lai": round(res["recall"], 4)})
    write_csv(os.path.join(TAB_DIR, "so_sanh_bo_dac_trung.csv"), cmp_rows, list(cmp_rows[0].keys()))
    fig, ax = plt.subplots(figsize=(8.5, 4))
    names = [r["bo_dac_trung"] for r in cmp_rows][::-1]
    vals = [r["recall_4_file_con_lai"] * 100 for r in cmp_rows][::-1]
    colors = [RUST if "KHÔNG" in n else (BLUE if n.startswith("Đủ") else GREY) for n in names]
    ax.barh(names, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=9.5)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_xlabel("Tỉ lệ file cùng người được tìm thấy trong 5 kết quả gần nhất (%)")
    ax.set_title("Bộ đặc trưng nào tìm ra đúng người nói nhiều nhất")
    save(fig, os.path.join(FIG_DIR, "h11_so_sanh_bo_dac_trung.png"))

    # 4. Tỉ trọng độ lớn: vì sao phải chuẩn hoá
    share = []
    for name, X in (("Chưa chuẩn hoá", Xr), ("Sau z-score", Xz)):
        sq = (X ** 2).sum(axis=0)
        tot = sq.sum()
        share.append({"truong_hop": name,
                      **{GROUP_NAME[g]: round(sum(sq[FEATURES.index(c)] for c in cols) / tot * 100, 2)
                         for g, cols in (("A", GROUP_A), ("B", GROUP_B), ("C", GROUP_C))},
                      "rolloff_va_centroid_mean": round((sq[FEATURES.index("rolloff_mean")] + sq[FEATURES.index("centroid_mean")]) / tot * 100, 2)})
    write_csv(os.path.join(TAB_DIR, "ty_trong_do_lon.csv"), share, list(share[0].keys()))

    # 5. Ví dụ tính tay: cùng người và khác người
    by = defaultdict(list)
    for i, r in enumerate(db_z):
        by[r["speaker_id"]].append(i)
    spk = sorted(by)
    a, b = by[spk[0]][0], by[spk[0]][1]
    Sz = cosine_matrix(Xz)
    other = [i for i in range(len(db_z)) if labels[i] != labels[a]]
    c = other[int(np.argsort(Sz[a, other])[len(other) // 2])]      # một người khác ở mức "trung bình"
    def cos(x, y):
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
    ex_rows = []
    for name, (i, j) in (("Cùng người", (a, b)), ("Khác người", (a, c))):
        ex_rows.append({"cap": name, "file_1": db_z[i]["file_name"], "file_2": db_z[j]["file_name"],
                        "cosine_chua_chuan_hoa": round(cos(Xr[i], Xr[j]), 4),
                        "cosine_sau_z_score": round(cos(Xz[i], Xz[j]), 4),
                        "euclid_sau_z_score": round(float(np.linalg.norm(Xz[i] - Xz[j])), 3)})
    write_csv(os.path.join(TAB_DIR, "vi_du_cosine.csv"), ex_rows, list(ex_rows[0].keys()))
    show = ["pitch_mean", "zcr_mean", "centroid_mean", "rolloff_mean", "mfcc_mean_1", "mfcc_mean_2",
            "mfcc_std_1", "dmfcc_std_1"]
    val_rows = []
    for f in show:
        k = FEATURES.index(f)
        val_rows.append({"dac_trung": f, **{f"{db_z[i]['file_name']} (thô)": round(Xr[i, k], 4) for i in (a, b, c)},
                         **{f"{db_z[i]['file_name']} (z)": round(Xz[i, k], 3) for i in (a, b, c)}})
    write_csv(os.path.join(TAB_DIR, "vi_du_gia_tri_dac_trung.csv"), val_rows, list(val_rows[0].keys()))

    # 6. Hình minh hoạ đặc trưng trên một file thật
    r0 = db_z[a]
    y = speech_only(load_audio(audio_path(r0)))
    fig, axs = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    M = librosa.feature.melspectrogram(y=librosa.effects.preemphasis(y), sr=SR, n_fft=N_FFT, win_length=WIN_LENGTH,
                                       hop_length=HOP_LENGTH, n_mels=40, htk=True)
    librosa.display.specshow(librosa.power_to_db(M, ref=np.max), sr=SR, hop_length=HOP_LENGTH, x_axis="time",
                             y_axis="mel", htk=True, ax=axs[0], cmap="magma")
    axs[0].set_title(f"Mel-spectrogram (40 bộ lọc) của {r0['file_name']}"); axs[0].set_xlabel("")
    mf = mfcc_matrix(y)[1:]
    librosa.display.specshow(mf, sr=SR, hop_length=HOP_LENGTH, x_axis="time", ax=axs[1], cmap="coolwarm")
    axs[1].set_yticks([0.5, 4.5, 9.5, 14.5, 19.5], ["c1", "c5", "c10", "c15", "c20"])
    axs[1].set_title("Ma trận MFCC c1–c20 (mỗi cột là một khung 25 ms)"); axs[1].set_xlabel("")
    dl = librosa.feature.delta(mf, width=9)
    librosa.display.specshow(dl, sr=SR, hop_length=HOP_LENGTH, x_axis="time", ax=axs[2], cmap="coolwarm")
    axs[2].set_yticks([0.5, 4.5, 9.5, 14.5, 19.5], ["Δc1", "Δc5", "Δc10", "Δc15", "Δc20"])
    axs[2].set_title("Delta-MFCC: tốc độ thay đổi của MFCC theo thời gian"); axs[2].set_xlabel("Thời gian (s)")
    save(fig, os.path.join(FIG_DIR, "h12_mfcc_mot_file.png"))

    cen, rol, bw = spectral_tracks(y)
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)), ref=np.max)
    t = librosa.times_like(cen, sr=SR, hop_length=HOP_LENGTH)
    fig, ax = plt.subplots(figsize=(9, 4))
    librosa.display.specshow(D, sr=SR, hop_length=HOP_LENGTH, x_axis="time", y_axis="linear", ax=ax, cmap="gray_r", vmin=-70)
    ax.fill_between(t, np.maximum(cen - bw, 0), cen + bw, color=GREY, alpha=0.25, lw=0, label="Trọng tâm ± băng thông")
    ax.plot(t, cen, color=BLUE, lw=1.5, label="Trọng tâm phổ")
    ax.plot(t, rol, color=RUST, lw=1.2, label="Rolloff 85%")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_title(f"Ba đặc trưng phổ theo từng khung của {r0['file_name']}")
    ax.set_xlabel("Thời gian (s)"); ax.set_ylabel("Tần số (Hz)")
    save(fig, os.path.join(FIG_DIR, "h13_dac_trung_pho_mot_file.png"))
    print("Xong số liệu Nội dung 2.")


if __name__ == "__main__":
    main()
