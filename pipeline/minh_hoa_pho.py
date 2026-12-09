"""Vẽ hình minh hoạ các bước tính nhóm B (đặc trưng phổ): trọng tâm phổ, rolloff 85%, độ rộng phổ.

Chạy:  python minh_hoa_pho.py [file.wav]
Không truyền file thì dùng giọng nam tổng hợp của minh_hoa_mfcc.py. Hình lưu vào ket_qua/hinh_pho/.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch
import librosa

from audio_config import SR, N_FFT, WIN_LENGTH, HOP_LENGTH, TOP_DB, OUT_DIR
from minh_hoa_mfcc import synth, _flow_helpers, INK, BLUE, ACC, GREY, GREEN

OUT = os.path.join(OUT_DIR, "hinh_pho")
PURPLE = "#6b4c9a"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), facecolor="white")
    plt.close(fig)
    print("  ", name)


def fig_so_do():
    fig, ax = plt.subplots(figsize=(12, 7.2)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 7.2)
    box, arrow = _flow_helpers(ax)
    W, H = 2.8, 1.05
    ax.text(0.1, 6.95, "A. Làm trên cả file", fontsize=11, color=BLUE, weight="bold")
    r1 = 5.65
    box(0.3, r1, W, H, "Dãy mẫu của file", "64 000 số", "#e8f1f5", BLUE)
    box(4.2, r1, W, H, "Chia khung,\nnhân cửa sổ Hann", "401 khung × 400 mẫu", "white", BLUE)
    arrow(0.3 + W, r1 + H / 2, 4.2, r1 + H / 2)
    ax.text(7.3, r1 + H / 2, "Khung 25 ms, bước 10 ms\nKhông nhấn tần số cao", fontsize=9.3, color=GREY, va="center")
    # B: một khung
    ax.add_patch(FancyBboxPatch((0.1, 1.95), 11.8, 3.3, boxstyle="round,pad=0.03", fc="none", ec=ACC, lw=1.4, ls="--"))
    ax.text(0.25, 5.0, "B. Làm riêng cho từng khung, lặp lại 401 lần (hình vẽ một khung)", fontsize=11, color=ACC, weight="bold")
    arrow(4.2 + W / 2, r1, 4.2 + W / 2, 5.28)
    fy = 3.05
    box(0.6, fy, 3.0, 1.15, "FFT 512 điểm", "257 giá trị biên độ", "#fbe9df", ACC)
    xf, wf, hf = 6.0, 3.3, 0.78
    ys = [4.0, 3.07, 2.14]
    items = [("Trọng tâm phổ", "1 số (Hz)"), ("Rolloff 85%", "1 số (Hz)"), ("Độ rộng phổ", "1 số (Hz)")]
    ax.plot([3.6, 5.1], [fy + 0.575, fy + 0.575], color=GREY, lw=1.6)
    ax.plot([5.1, 5.1], [ys[2] + hf / 2, ys[0] + hf / 2], color=GREY, lw=1.6)
    ax.plot([xf + wf + 0.5] * 2, [ys[2] + hf / 2, ys[0] + hf / 2], color=GREY, lw=1.6)
    for yb, (t, sb) in zip(ys, items):
        ax.add_patch(FancyBboxPatch((xf, yb), wf, hf, boxstyle="round,pad=0.03", fc="#f7d3bf", ec=ACC, lw=1.4))
        ax.text(xf + 0.2, yb + hf / 2, t, ha="left", va="center", fontsize=10.5, color=INK, weight="bold")
        ax.text(xf + wf - 0.2, yb + hf / 2, sb, ha="right", va="center", fontsize=9.3, color=INK)
        arrow(5.1, yb + hf / 2, xf, yb + hf / 2)
        ax.plot([xf + wf, xf + wf + 0.5], [yb + hf / 2] * 2, color=GREY, lw=1.6)
    xm = xf + wf + 0.5
    ax.text(xm + 0.15, ys[1] + hf / 2, "3 số\ncho khung này", fontsize=9.3, color=GREY, va="center")
    # C: tóm tắt
    ax.plot([xm, xm], [ys[2] + hf / 2, 1.7], color=GREY, lw=1.6)
    ax.plot([xm, 1.8], [1.7, 1.7], color=GREY, lw=1.6)
    arrow(1.8, 1.7, 1.8, 1.2)
    ax.text(3.6, 1.42, "C. Xếp 401 khung cạnh nhau và tóm tắt", fontsize=11, color=GREEN, weight="bold", va="center")
    box(0.3, 0.1, 3.0, H, "3 dãy theo thời gian", "3 × 401 số", "#e8f4ec", GREEN)
    box(4.4, 0.1, 3.4, H, "Trung bình và độ lệch chuẩn\ncủa từng dãy", "3 × 2 số", "white", GREEN)
    box(8.9, 0.1, 2.9, H, "6 số", "đầu ra của nhóm B", "#cfe8d8", GREEN)
    arrow(3.3, 0.62, 4.4, 0.62); arrow(7.8, 0.62, 8.9, 0.62)
    save(fig, "p00_so_do.png")


def fig_khung_hann(y, k):
    s0 = k * HOP_LENGTH - WIN_LENGTH // 2
    fr = y[s0:s0 + WIN_LENGTH]; n = np.arange(WIN_LENGTH)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    w = np.hanning(WIN_LENGTH)
    ax.plot(n, fr, color=GREY, lw=0.8, label="Khung 400 mẫu chưa nhân cửa sổ")
    ax.plot(n, w * np.max(np.abs(fr)), color=ACC, ls="--", lw=1.2, label="Cửa sổ Hann")
    ax.plot(n, fr * w, color=BLUE, lw=1, label="Sau khi nhân: hai đầu giảm về đúng 0")
    ax.set_xlabel("Chỉ số mẫu trong khung (0–399)")
    ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "p01_khung_hann.png")


def fig_fft(frame_w, S):
    f = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.5]})
    axs[0].plot(np.arange(WIN_LENGTH) / SR * 1000, frame_w, color=BLUE, lw=0.9)
    axs[0].set_xlabel("Thời gian (ms)"); axs[0].set_title("Đầu vào: 1 khung, 400 mẫu", fontsize=10.5, loc="left")
    axs[1].plot(f, S, color=BLUE, lw=1)
    axs[1].fill_between(f, S, color=BLUE, alpha=0.15)
    axs[1].set_xlim(0, 8000); axs[1].set_xlabel("Tần số (Hz)"); axs[1].set_ylabel("Biên độ |X(k)|")
    axs[1].set_title("Đầu ra: 257 giá trị biên độ, từ 0 đến 8000 Hz", fontsize=10.5, loc="left")
    save(fig, "p02_fft.png")


def fig_centroid(S, c):
    f = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.fill_between(f, S, color=BLUE, alpha=0.25, lw=0); ax.plot(f, S, color=BLUE, lw=0.9)
    ax.axvline(c, color=ACC, lw=2)
    ax.plot([c], [0], marker="^", ms=16, color=ACC, clip_on=False)
    ax.text(c + 120, S.max() * 0.8, "Trọng tâm phổ: điểm cân bằng của phổ.\nNếu coi phổ là một tấm có khối lượng,\nđặt điểm tựa ở đây thì tấm thăng bằng.", color=ACC, fontsize=9.5, va="top")
    ax.set_xlim(0, 8000); ax.set_ylim(0, S.max() * 1.05); ax.set_xlabel("Tần số (Hz)"); ax.set_ylabel("Biên độ")
    ax.set_title("Trọng tâm phổ của một khung", fontsize=10.5, loc="left")
    save(fig, "p03_trong_tam.png")


def fig_rolloff(S, r):
    f = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    cs = np.cumsum(S) / S.sum()
    fig, axs = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True)
    axs[0].fill_between(f, S, where=f <= r, color=GREEN, alpha=0.35, lw=0, label="85% đầu tiên của tổng phổ")
    axs[0].fill_between(f, S, where=f >= r, color=GREY, alpha=0.3, lw=0, label="15% còn lại")
    axs[0].plot(f, S, color=INK, lw=0.7); axs[0].axvline(r, color=ACC, lw=2)
    axs[0].legend(frameon=False, fontsize=9); axs[0].set_ylabel("Biên độ")
    axs[0].set_title("Phổ của khung: phần xanh chiếm 85% tổng phổ", fontsize=10.5, loc="left")
    axs[1].plot(f, cs * 100, color=GREEN, lw=1.8); axs[1].axhline(85, color=GREY, ls=":", lw=1)
    axs[1].axvline(r, color=ACC, lw=2)
    axs[1].text(r + 120, 40, "Rolloff: tần số đầu tiên mà phần cộng dồn\nđạt 85% tổng phổ", color=ACC, fontsize=9.5)
    axs[1].set_ylabel("Cộng dồn (%)"); axs[1].set_xlabel("Tần số (Hz)"); axs[1].set_xlim(0, 8000); axs[1].set_ylim(0, 105)
    axs[1].set_title("Cộng dồn phổ từ 0 Hz trở lên", fontsize=10.5, loc="left")
    save(fig, "p04_rolloff.png")


def fig_bandwidth(S, c, b):
    f = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.axvspan(max(c - b, 0), c + b, color=PURPLE, alpha=0.12, label="Trọng tâm ± độ rộng phổ")
    ax.fill_between(f, S, color=BLUE, alpha=0.25, lw=0); ax.plot(f, S, color=BLUE, lw=0.9)
    ax.axvline(c, color=ACC, lw=2, label="Trọng tâm phổ")
    ax.annotate("", (c + b, S.max() * 0.9), (c, S.max() * 0.9), arrowprops=dict(arrowstyle="<->", color=PURPLE, lw=1.5))
    ax.text(c + b / 2, S.max() * 0.93, "độ rộng phổ", color=PURPLE, ha="center", fontsize=9.5)
    ax.set_xlim(0, 8000); ax.set_ylim(0, S.max() * 1.05); ax.set_xlabel("Tần số (Hz)"); ax.set_ylabel("Biên độ")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("Độ rộng phổ: phổ trải ra hai bên trọng tâm bao xa", fontsize=10.5, loc="left")
    save(fig, "p05_do_rong.png")


def fig_ba_day(y, C, R, B, k):
    t = np.arange(len(C)) * HOP_LENGTH / SR
    fig, axs = plt.subplots(4, 1, figsize=(11, 7.2), sharex=True, gridspec_kw={"height_ratios": [0.6, 1, 1, 1]})
    axs[0].plot(np.arange(len(y)) / SR, y, color=GREY, lw=0.4); axs[0].set_yticks([])
    for ax, v, lab, col in ((axs[1], C, "Trọng tâm (Hz)", ACC), (axs[2], R, "Rolloff (Hz)", GREEN), (axs[3], B, "Độ rộng (Hz)", PURPLE)):
        ax.plot(t, v, color=col, lw=1); ax.set_ylabel(lab)
    for ax in axs:
        ax.axvline(k * HOP_LENGTH / SR, color="black", lw=0.8, ls=":")
    axs[0].set_title("Sóng âm (trên) và ba dãy, mỗi dãy 401 số; đường chấm là khung của các hình trước", fontsize=10.5, loc="left")
    axs[3].set_xlabel("Thời gian (giây)")
    axs[3].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    save(fig, "p06_ba_day.png")


def fig_tom_tat(C):
    v = C; tt = np.arange(len(v)); mu, sd = v.mean(), v.std()
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(tt, v, color=GREY, lw=0.9)
    ax.axhline(mu, color=ACC, lw=1.8); ax.axhspan(mu - sd, mu + sd, color=ACC, alpha=0.12)
    ax.text(len(v) * 1.05, mu - sd * 0.15, "trung bình", color=ACC, va="top", fontsize=9.3)
    ax.annotate("", (len(v) * 1.03, mu + sd), (len(v) * 1.03, mu), arrowprops=dict(arrowstyle="<->", color=ACC))
    ax.text(len(v) * 1.05, mu + sd / 2, "độ lệch\nchuẩn", color=ACC, va="center", fontsize=9.3)
    ax.set_xlim(0, len(v) * 1.17); ax.set_xlabel("Số thứ tự khung t"); ax.set_ylabel("Trọng tâm (Hz)")
    ax.set_title("Dãy trọng tâm phổ (401 số) thu về 2 số: trung bình (đường đậm) và độ lệch chuẩn (nửa bề rộng vùng tô)", fontsize=10.5, loc="left")
    save(fig, "p07_tom_tat.png")


def main():
    os.makedirs(OUT, exist_ok=True)
    if len(sys.argv) > 1:
        raw, _ = librosa.load(sys.argv[1], sr=SR, mono=True)
    else:
        raw = synth()
    raw = raw / np.max(np.abs(raw))
    iv = librosa.effects.split(raw, top_db=TOP_DB, frame_length=WIN_LENGTH, hop_length=HOP_LENGTH)
    y = np.concatenate([raw[s:e] for s, e in iv])[:5 * SR]
    if len(sys.argv) == 1: y = y[:4 * SR]
    y = y / np.max(np.abs(y))
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH, window="hann"))
    C = librosa.feature.spectral_centroid(S=S, sr=SR, n_fft=N_FFT)[0]
    R = librosa.feature.spectral_rolloff(S=S, sr=SR, n_fft=N_FFT, roll_percent=0.85)[0]
    B = librosa.feature.spectral_bandwidth(S=S, sr=SR, n_fft=N_FFT, p=2)[0]
    # các công thức trong báo cáo phải khớp librosa
    f = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    assert np.allclose(C, (f[:, None] * S).sum(0) / S.sum(0), rtol=1e-4)
    assert np.allclose(B, np.sqrt((S * (f[:, None] - C) ** 2).sum(0) / S.sum(0)), rtol=1e-3)
    k = 30; s0 = k * HOP_LENGTH - WIN_LENGTH // 2
    fig_so_do(); fig_khung_hann(y, k)
    fig_fft(y[s0:s0 + WIN_LENGTH] * np.hanning(WIN_LENGTH), S[:, k])
    fig_centroid(S[:, k], C[k]); fig_rolloff(S[:, k], R[k]); fig_bandwidth(S[:, k], C[k], B[k])
    fig_ba_day(y, C, R, B, k); fig_tom_tat(C)


if __name__ == "__main__":
    main()
