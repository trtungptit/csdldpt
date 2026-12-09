"""Vẽ hình minh hoạ từng bước: tiền xử lý dùng chung, chia khung và 8 bước tính MFCC.

Chạy:  python minh_hoa_mfcc.py ..\\dataset_v2\\M001_01.wav
Không truyền file thì dùng một giọng nam tổng hợp (nguyên âm a, i, u, e, o và phụ âm s, sh).
Hình lưu vào ket_qua/hinh_mfcc/ (đổi bằng biến môi trường CV_OUT).
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import librosa
import scipy.fftpack
from scipy.signal import lfilter

from audio_config import SR, N_FFT, WIN_LENGTH, HOP_LENGTH, TOP_DB, OUT_DIR

OUT = os.path.join(OUT_DIR, "hinh_mfcc")
INK, BLUE, ACC, GREY, GREEN = "#1d2a3a", "#1f6f8b", "#c2410c", "#8a94a3", "#2f7d4f"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def vn(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), facecolor="white")
    plt.close(fig)
    print("  ", name)


# ---------- giọng nam tổng hợp (khi không có file thật) ----------
def _vowel(dur, f0a, f0b, forms, rng):
    n = int(dur * SR); t = np.arange(n) / SR
    f0 = np.linspace(f0a, f0b, n) * (1 + 0.02 * np.sin(2 * np.pi * 5 * t))
    ph = np.cumsum(2 * np.pi * f0 / SR)
    y = (np.diff(np.floor(ph / (2 * np.pi)), prepend=0) > 0).astype(float)
    y = lfilter([1], [1, -0.95], y)                     # nguồn thanh môn: năng lượng giảm dần ở tần số cao
    y += 0.02 * rng.standard_normal(n)
    for F, B in forms:
        r = np.exp(-np.pi * B / SR); th = 2 * np.pi * F / SR
        y = lfilter([1], [1, -2 * r * np.cos(th), r * r], y)
    y = y / np.max(np.abs(y)) + 0.004 * rng.standard_normal(n)   # hơi thở: một ít năng lượng ở mọi tần số
    env = np.minimum(1, np.minimum(t / 0.03, (dur - t) / 0.03))
    return y / np.max(np.abs(y)) * env


def _noise(dur, lo, hi, amp, rng):
    n = int(dur * SR); s = rng.standard_normal(n)
    S = np.fft.rfft(s); fr = np.fft.rfftfreq(n, 1 / SR); S *= (fr > lo) & (fr < hi)
    s = np.fft.irfft(S, n); t = np.arange(n) / SR
    return s / np.max(np.abs(s)) * amp * np.minimum(1, np.minimum(t / 0.02, (dur - t) / 0.02))


def synth():
    rng = np.random.default_rng(0)
    V = {"a": [(730, 90), (1090, 110), (2440, 170), (3400, 250)],
         "i": [(270, 60), (2290, 100), (3010, 150), (3700, 250)],
         "u": [(300, 60), (870, 90), (2240, 150), (3300, 250)],
         "e": [(530, 70), (1840, 110), (2480, 160), (3500, 250)],
         "o": [(570, 80), (840, 90), (2410, 160), (3400, 250)]}
    sil = lambda d: 1e-4 * rng.standard_normal(int(d * SR))
    parts = [sil(0.35), _vowel(0.6, 132, 126, V["a"], rng), _noise(0.25, 4000, 7800, 0.3, rng),
             _vowel(0.6, 128, 120, V["i"], rng), sil(0.25), _vowel(0.6, 125, 118, V["u"], rng),
             _noise(0.25, 2000, 6000, 0.3, rng), _vowel(0.7, 122, 112, V["e"], rng),
             _vowel(0.5, 115, 108, V["o"], rng), _vowel(0.5, 110, 100, V["a"], rng), sil(0.35)]
    return np.concatenate(parts).astype(np.float32)


# ---------- các hình ----------
def fig_so_do():
    fig, ax = plt.subplots(figsize=(11, 6.2)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 6.2)

    def box(x, y, w, h, text, fc, ec, fs=9.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=fc, ec=ec, lw=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.3))

    common = ["File gốc (mp3 của Common Voice)", "Đọc lại: 16 000 mẫu/giây, 1 kênh",
              "Cắt khoảng lặng, giữ 3–5 giây", "Chuẩn hoá biên độ đỉnh",
              "Dãy số: 48 000–80 000 mẫu\n(file 4 giây = 64 000 mẫu)"]
    y = 5.5
    for i, t in enumerate(common):
        box(0.2, y - 0.45, 3.2, 0.62, t, "#e8f1f5", BLUE)
        if i: arrow(1.8, y + 0.4, 1.8, y + 0.2)
        y -= 1.05
    ax.text(1.8, 6.05, "PHẦN DÙNG CHUNG (tiền xử lý)", ha="center", fontsize=10.5, color=BLUE, weight="bold")

    rows = [("Nhóm A: F0", "Khung 64 ms (1024 mẫu), bước 10 ms\n→ pYIN tìm chu kỳ → F0 từng khung", 5.0),
            ("Nhóm A: ZCR", "Khung 25 ms (400 mẫu), bước 10 ms\n→ đếm số lần tín hiệu đổi dấu", 3.85),
            ("Nhóm B", "Khung 25 ms, bước 10 ms, cửa sổ Hann\n→ FFT 512 → trọng tâm, rolloff, độ rộng phổ", 2.7),
            ("Nhóm C", "Nhấn tần số cao → khung 25 ms, bước 10 ms,\ncửa sổ Hamming → FFT 512 → Mel → log → DCT", 1.55)]
    for name, text, yy in rows:
        box(4.4, yy - 0.42, 1.25, 0.84, name, "#fbe9df", ACC, 10)
        box(5.85, yy - 0.42, 4.95, 0.84, text, "white", GREY, 9.3)
        arrow(3.45, 1.05, 4.38, yy)
    ax.text(7.6, 6.05, "PHẦN RIÊNG của từng nhóm", ha="center", fontsize=10.5, color=ACC, weight="bold")
    ax.text(7.6, 0.55, "Mọi nhóm cùng bước 10 ms, nên khung thứ t của các nhóm cùng ứng với thời điểm t × 10 ms.",
            ha="center", fontsize=9.3, color=INK, style="italic")
    save(fig, "h00_so_do_dung_chung.png")


def fig_lay_mau(y):
    t0 = int(0.30 * SR); n = 48                                     # 3 ms
    seg = y[t0:t0 + n]; tt = (np.arange(n)) / SR * 1000
    fig, ax = plt.subplots(figsize=(10, 3.6))
    tf = np.linspace(0, tt[-1], 600)
    ax.plot(tf, np.interp(tf, tt, seg), color=GREY, lw=1, label="Sóng âm (liên tục)")
    ax.vlines(tt, 0, seg, color=BLUE, lw=0.8); ax.plot(tt, seg, "o", color=BLUE, ms=4, label="Mẫu: giá trị máy lưu lại")
    ax.axhline(0, color=INK, lw=0.6)
    ax.annotate("", (tt[11], seg.max() * 1.15), (tt[10], seg.max() * 1.15), arrowprops=dict(arrowstyle="<->", color=ACC))
    ax.text(tt[10], seg.max() * 1.22, "  1/16 000 s = 0,0625 ms", color=ACC, fontsize=9.5)
    ax.set_xlabel("Thời gian (ms), một đoạn 3 ms = 48 mẫu"); ax.set_ylabel("Biên độ")
    ax.set_ylim(seg.min() * 1.2, seg.max() * 1.45); ax.legend(frameon=False, loc="lower right")
    save(fig, "h01_lay_mau.png")


def fig_cat_lang(raw, y):
    fig, axs = plt.subplots(2, 1, figsize=(10, 4.6), sharey=True)
    tr = np.arange(len(raw)) / SR
    axs[0].plot(tr, raw, color=GREY, lw=0.5)
    for s, e in librosa.effects.split(raw, top_db=TOP_DB, frame_length=WIN_LENGTH, hop_length=HOP_LENGTH):
        axs[0].plot(tr[s:e], raw[s:e], color=BLUE, lw=0.5)
    iv = librosa.effects.split(raw, top_db=TOP_DB, frame_length=WIN_LENGTH, hop_length=HOP_LENGTH)
    edges = [0] + [v for se in iv for v in se] + [len(raw)]
    for a, b in zip(edges[::2], edges[1::2]):
        if b > a: axs[0].axvspan(a / SR, b / SR, color=GREY, alpha=0.25, lw=0)
    axs[0].set_title(f"Trước: {vn(len(raw) / SR)} giây. Vùng xám là khoảng lặng (nhỏ hơn đỉnh quá {TOP_DB} dB), bị cắt bỏ", fontsize=10.5, loc="left")
    axs[1].plot(np.arange(len(y)) / SR, y, color=BLUE, lw=0.5)
    axs[1].set_title(f"Sau khi cắt lặng và chuẩn hoá: {vn(len(y) / SR)} giây = " + f"{len(y):,} mẫu".replace(",", " "), fontsize=10.5, loc="left")
    axs[1].set_xlabel("Thời gian (giây)")
    for a in axs: a.set_xlim(0, len(raw) / SR)
    save(fig, "h02_cat_khoang_lang.png")


def fig_chia_khung(y, k):
    s0 = k * HOP_LENGTH - WIN_LENGTH // 2
    seg = y[s0:s0 + 1000]; tt = (np.arange(len(seg))) / SR * 1000
    fig, axs = plt.subplots(2, 1, figsize=(10, 5.6), gridspec_kw={"height_ratios": [1.1, 1]})
    axs[0].plot(tt, seg, color=GREY, lw=0.7)
    for j, c in enumerate([BLUE, ACC, GREEN]):
        a, b = j * 10, j * 10 + 25; top = 1.05 + j * 0.28
        axs[0].axvspan(a, b, color=c, alpha=0.08)
        axs[0].annotate("", (b, top), (a, top), arrowprops=dict(arrowstyle="<->", color=c))
        axs[0].text(a + 0.5, top + 0.06, f"khung {j + 1}: {a}–{b} ms", color=c, fontsize=9)
    axs[0].set_ylim(-1.1, 2.0); axs[0].set_xlabel("Thời gian (ms)")
    axs[0].set_title("Khung dài 25 ms (400 mẫu), khung sau dịch 10 ms (160 mẫu), hai khung liền nhau chồng 15 ms", fontsize=10.5, loc="left")
    fr = y[s0:s0 + WIN_LENGTH]; w = np.hamming(WIN_LENGTH); n = np.arange(WIN_LENGTH)
    axs[1].plot(n, fr, color=GREY, lw=0.8, label="Khung 1 (400 mẫu) chưa nhân cửa sổ")
    axs[1].plot(n, w * np.max(np.abs(fr)), color=ACC, ls="--", lw=1.2, label="Cửa sổ Hamming")
    axs[1].plot(n, fr * w, color=BLUE, lw=1, label="Sau khi nhân: hai đầu giảm về gần 0")
    axs[1].set_xlabel("Chỉ số mẫu trong khung (0–399)")
    axs[1].legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "h03_chia_khung.png")


def spec_db(fr):
    X = np.fft.rfft(fr * np.hamming(len(fr)), N_FFT)
    return 10 * np.log10(np.abs(X) ** 2 + 1e-10)


def fig_nhan_tan_cao(y, yp, k):
    s0 = k * HOP_LENGTH - WIN_LENGTH // 2; f = np.arange(N_FFT // 2 + 1) * SR / N_FFT
    a, b = spec_db(y[s0:s0 + WIN_LENGTH]), spec_db(yp[s0:s0 + WIN_LENGTH])
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    n = np.arange(160) / SR * 1000
    axs[0].plot(n, y[s0:s0 + 160], color=GREY, lw=1, label="Trước: x[n]")
    axs[0].plot(n, yp[s0:s0 + 160], color=BLUE, lw=1, label="Sau: x[n] − 0,97·x[n−1]")
    axs[0].set_xlabel("Thời gian (ms)"); axs[0].legend(frameon=False, fontsize=9); axs[0].set_title("Tín hiệu (10 ms đầu khung)", fontsize=10.5, loc="left")
    axs[1].plot(f, a - a.max(), color=GREY, lw=1, label="Trước")
    axs[1].plot(f, b - b.max(), color=BLUE, lw=1, label="Sau")
    axs[1].set_xlabel("Tần số (Hz)"); axs[1].set_ylabel("Năng lượng (dB)"); axs[1].set_ylim(-90, 5)
    axs[1].legend(frameon=False, fontsize=9); axs[1].set_title("Phổ: vùng tần số cao được nâng lên", fontsize=10.5, loc="left")
    save(fig, "h04_nhan_tan_so_cao.png")


def fig_fft(frame_w, P, f0):
    f = np.arange(len(P)) * SR / N_FFT; db = 10 * np.log10(P + 1e-10)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1, 1.5]})
    axs[0].plot(np.arange(WIN_LENGTH) / SR * 1000, frame_w, color=BLUE, lw=0.9)
    axs[0].set_xlabel("Thời gian (ms)"); axs[0].set_title("Đầu vào: 1 khung, 400 mẫu", fontsize=10.5, loc="left")
    axs[1].plot(f, db, color=BLUE, lw=1); axs[1].plot(f, db, ".", color=BLUE, ms=2.5)
    axs[1].set_xlim(0, 4000); axs[1].set_xlabel("Tần số (Hz)"); axs[1].set_ylabel("Năng lượng (dB)")
    axs[1].set_title("Đầu ra: 257 giá trị từ 0 đến 8000 Hz (hình chỉ vẽ đến 4000 Hz)", fontsize=10.5, loc="left")
    top = db[:130].max()
    for h in range(1, 9):
        axs[1].axvline(h * f0, color=ACC, ls=":", lw=0.8, alpha=0.6)
    axs[1].annotate("", (7 * f0, top + 6), (6 * f0, top + 6), arrowprops=dict(arrowstyle="<->", color=ACC))
    axs[1].text(6.5 * f0, top + 8, f"các đỉnh cách nhau F0 ≈ {f0:.0f} Hz (do cao độ tạo ra)", color=ACC, ha="left", fontsize=9)
    axs[1].set_ylim(db.max() - 70, top + 14)
    axs[1].text(2700, top - 2, "Mỗi chấm là một tần số,\nhai chấm cách nhau 31,25 Hz", fontsize=9, color=INK)
    save(fig, "h05_fft.png")


def fig_mel(P, fb, E, hl=12):
    f = np.arange(len(P)) * SR / N_FFT
    fig, axs = plt.subplots(2, 1, figsize=(11, 6))
    db = 10 * np.log10(P / P.max() + 1e-12)
    axs[0].fill_between(f, np.clip((db + 70) / 70, 0, 1), color=GREY, alpha=0.45, lw=0, label="Phổ của khung (257 giá trị, thang dB)")
    for m in range(len(fb)):
        tri = fb[m] / fb[m].max()
        axs[0].plot(f, tri * 1.0, color=ACC if m == hl else BLUE, lw=1.6 if m == hl else 0.6, alpha=1 if m == hl else 0.6)
    axs[0].set_xlim(0, 8000); axs[0].set_ylim(0, 1.08); axs[0].set_xlabel("Tần số (Hz)")
    lo, hi = f[fb[hl] > 0][[0, -1]]
    axs[0].set_title(f"40 bộ lọc tam giác: hẹp ở tần số thấp, rộng ở tần số cao. Bộ lọc {hl + 1} (đỏ) lấy dải {lo:.0f}–{hi:.0f} Hz", fontsize=10.5, loc="left")
    axs[0].legend(frameon=False, fontsize=9, loc="upper right")
    c = [ACC if m == hl else BLUE for m in range(len(E))]
    axs[1].bar(np.arange(1, len(E) + 1), E / E.max(), color=c)
    axs[1].set_xlabel("Số thứ tự bộ lọc m (1–40)"); axs[1].set_ylabel("E(m) (tương đối)")
    axs[1].set_title("Đầu ra: 40 giá trị, mỗi giá trị là tổng năng lượng phổ nằm trong một bộ lọc", fontsize=10.5, loc="left")
    save(fig, "h06_loc_mel.png")


def fig_log(E, L):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    m = np.arange(1, len(E) + 1)
    axs[0].bar(m, E / E.max(), color=GREY); axs[0].set_title("Trước: E(m), vài dải lớn lấn át, các dải khác gần 0", fontsize=10, loc="left")
    axs[1].bar(m, L - L.min(), bottom=L.min(), color=BLUE); axs[1].set_title("Sau: 10·log10 E(m) (dB), mọi dải đều thấy rõ", fontsize=10, loc="left")
    for a in axs: a.set_xlabel("Bộ lọc m")
    axs[1].set_ylabel("dB")
    save(fig, "h07_logarit.png")


def fig_dct(L, c):
    m = np.arange(1, len(L) + 1)
    def rec(k):
        cc = np.zeros(len(L)); cc[:k] = c[:k]
        return scipy.fftpack.idct(cc, type=2, norm="ortho")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.3, 1]})
    axs[0].plot(m, L, "o", color=GREY, ms=4, label="40 giá trị log (đầu vào)")
    axs[0].plot(m, rec(2), color=GREEN, lw=1.5, label="Dựng lại từ c0, c1: độ nghiêng")
    axs[0].plot(m, rec(21), color=ACC, lw=1.8, label="Dựng lại từ c0…c20: dáng phổ")
    axs[0].set_xlabel("Bộ lọc m"); axs[0].set_ylabel("dB"); axs[0].legend(frameon=False, fontsize=9)
    axs[0].set_title("20 hệ số đã đủ vẽ lại dáng chung của phổ", fontsize=10.5, loc="left")
    axs[1].bar(np.arange(1, 21), c[1:21], color=[ACC if v < 0 else BLUE for v in c[1:21]])
    axs[1].axhline(0, color=INK, lw=0.6); axs[1].set_xticks([1, 5, 10, 15, 20])
    axs[1].set_xlabel("Hệ số n"); axs[1].set_title("Đầu ra: 20 hệ số MFCC c1…c20 của khung", fontsize=10.5, loc="left")
    save(fig, "h08_dct.png")


def fig_bang(y, M, k):
    T = M.shape[1]; t = np.arange(T) * HOP_LENGTH / SR
    fig, ax2 = plt.subplots(2, 2, figsize=(11, 5.4), gridspec_kw={"height_ratios": [0.6, 1.4], "width_ratios": [60, 1]})
    axs = ax2[:, 0]; ax2[0, 1].axis("off"); axs[0].sharex(axs[1])
    axs[0].plot(np.arange(len(y)) / SR, y, color=GREY, lw=0.4); axs[0].set_yticks([])
    axs[0].axvline(k * HOP_LENGTH / SR, color=ACC, lw=1.2)
    axs[1].set_yticks([1, 5, 10, 15, 20])
    im = axs[1].imshow(M, aspect="auto", origin="lower", cmap="coolwarm", extent=[0, t[-1], 0.5, 20.5],
                       vmin=-np.abs(M).max(), vmax=np.abs(M).max())
    axs[1].axvline(k * HOP_LENGTH / SR, color="black", lw=1.2)
    axs[1].text(k * HOP_LENGTH / SR + 0.03, 19, f"khung {k}", fontsize=9)
    axs[1].set_ylabel("Hệ số c1…c20"); axs[1].set_xlabel("Thời gian (giây)")
    axs[1].set_title(f"Bảng MFCC {M.shape[0]} × {T}: mỗi cột là 20 hệ số MFCC của một khung", fontsize=10.5, loc="left")
    fig.colorbar(im, cax=ax2[1, 1])
    save(fig, "h09_bang_mfcc.png")


def fig_delta(M, D, n=0):
    t = np.arange(M.shape[1]) * HOP_LENGTH / SR
    fig, axs = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True)
    axs[0].plot(t, M[n], color=BLUE, lw=1); axs[0].set_ylabel(f"c{n + 1}")
    axs[0].set_title(f"Hàng c{n + 1} của bảng MFCC: đổi mạnh ở chỗ chuyển âm", fontsize=10.5, loc="left")
    axs[1].plot(t, D[n], color=ACC, lw=1); axs[1].axhline(0, color=INK, lw=0.5)
    axs[1].set_ylabel(f"Δc{n + 1}"); axs[1].set_xlabel("Thời gian (giây)")
    axs[1].set_title("Delta: gần 0 khi phổ đứng yên, lớn khi phổ thay đổi nhanh", fontsize=10.5, loc="left")
    save(fig, "h10_delta.png")


def fig_tom_tat(M, D, n=0):
    t = np.arange(M.shape[1]) * HOP_LENGTH / SR
    fig, axs = plt.subplots(2, 1, figsize=(11, 5.6), gridspec_kw={"height_ratios": [1, 1.1]})
    mu, sd = M[n].mean(), M[n].std()
    axs[0].plot(t, M[n], color=GREY, lw=0.9)
    axs[0].axhline(mu, color=BLUE, lw=1.8); axs[0].axhspan(mu - sd, mu + sd, color=BLUE, alpha=0.12)
    axs[0].text(t[-1] * 1.02, mu, f"trung bình\n= {vn(mu, 1)}", color=BLUE, va="center", fontsize=9.5)
    axs[0].text(t[-1] * 1.02, mu - sd, f"vùng xanh: ± độ\nlệch chuẩn = {vn(sd, 1)}", color=BLUE, va="center", fontsize=9)
    axs[0].set_title(f"Hàng c{n + 1} ({M.shape[1]} giá trị) thu về 2 số: mfcc_mean_{n + 1} và mfcc_std_{n + 1}", fontsize=10.5, loc="left")
    axs[0].set_xlabel("Thời gian (giây)"); axs[0].set_xlim(0, t[-1] * 1.18)
    v = np.concatenate([M.mean(1), M.std(1), D.std(1)])
    cols = [BLUE] * 20 + [GREEN] * 20 + [ACC] * 20
    axs[1].bar(np.arange(1, 61), v, color=cols)
    for x, lab, c in ((10.5, "mfcc_mean_1…20", BLUE), (30.5, "mfcc_std_1…20", GREEN), (50.5, "dmfcc_std_1…20", ACC)):
        axs[1].text(x, v.max() * 1.05, lab, ha="center", color=c, fontsize=9.5)
    axs[1].axhline(0, color=INK, lw=0.5); axs[1].set_xlabel("Vị trí trong vector (1–60)")
    axs[1].set_title("Đầu ra của nhóm C: 60 số cho cả file", fontsize=10.5, loc="left")
    axs[1].set_ylim(min(v.min() * 1.1, 0), v.max() * 1.18)
    save(fig, "h11_tom_tat_60_so.png")


def _flow_helpers(ax):
    def box(x, y, w, h, title, sub, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03", fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=10.5, color=INK, weight="bold")
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=9.3, color=INK)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6))
    return box, arrow


def fig_quy_trinh():
    """Sơ đồ 1: từ dãy mẫu của file đến bảng MFCC (file 4 giây)."""
    fig, ax = plt.subplots(figsize=(12, 5.6)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 5.6)
    box, arrow = _flow_helpers(ax)
    W, H = 2.55, 1.05
    ax.text(0.1, 5.3, "A. Làm trên cả file", fontsize=11, color=BLUE, weight="bold")
    r1 = 4.0; xs = [0.2, 3.65, 7.1]
    box(xs[0], r1, W, H, "Dãy mẫu của file", "64 000 số", "#e8f1f5", BLUE)
    box(xs[1], r1, W, H, "Nhấn tần số cao", "64 000 số", "white", BLUE)
    box(xs[2], r1, W, H, "Chia khung,\nnhân cửa sổ Hamming", "401 khung × 400 mẫu", "white", BLUE)
    arrow(xs[0] + W, r1 + H / 2, xs[1], r1 + H / 2); arrow(xs[1] + W, r1 + H / 2, xs[2], r1 + H / 2)
    ax.text(10.25, r1 + H / 2, "Khung 25 ms\nbước 10 ms", fontsize=9.3, color=GREY, va="center")
    ax.add_patch(FancyBboxPatch((0.1, 1.55), 11.8, 1.95, boxstyle="round,pad=0.03", fc="none", ec=ACC, lw=1.4, ls="--"))
    ax.text(0.25, 3.28, "B. Làm riêng cho từng khung, lặp lại 401 lần (hình vẽ một khung)", fontsize=11, color=ACC, weight="bold")
    r2 = 1.8; gap = 0.5; w2 = (11.4 - 3 * gap) / 4
    items = [("FFT 512 điểm", "257 giá trị\nnăng lượng"), ("Lọc qua 40 bộ lọc Mel", "40 giá trị"),
             ("Lấy logarit", "40 giá trị"), ("DCT, giữ c1–c20", "20 hệ số MFCC")]
    for i, (t, sb) in enumerate(items):
        x = 0.3 + i * (w2 + gap)
        box(x, r2, w2, 1.2, t, sb, "#fbe9df" if i < 3 else "#f7d3bf", ACC)
        if i: arrow(x - gap, r2 + 0.6, x, r2 + 0.6)
    arrow(xs[2] + W / 2, r1, xs[2] + W / 2, 3.5)
    xb = 0.3 + 3 * (w2 + gap) + w2 / 2
    ax.plot([xb, xb], [r2, 1.2], color=GREY, lw=1.6)
    arrow(xb, 1.2, xb, 0.95)
    ax.text(0.3, 0.9, "C. Xếp 401 khung cạnh nhau", fontsize=11, color=GREEN, weight="bold")
    box(xb - 1.3, 0.05, 2.6, 0.85, "Bảng MFCC", "20 hàng × 401 cột", "#e8f4ec", GREEN)
    ax.text(0.3, 0.35, "Mỗi cột là 20 hệ số của một khung.", fontsize=9.3, color=INK, va="center")
    save(fig, "h12_so_do_quy_trinh.png")


def fig_delta_tom_tat():
    """Sơ đồ 2: từ bảng MFCC đến 60 số (3 nhóm 20 số)."""
    fig, ax = plt.subplots(figsize=(12, 5.6)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 5.6)
    box, arrow = _flow_helpers(ax)
    W, H = 2.6, 1.05
    box(0.2, 2.3, 2.2, H, "Bảng MFCC", "20 hàng × 401 cột", "#e8f4ec", GREEN)
    box(3.5, 4.2, W, H, "Trung bình\ncủa từng hàng", "mfcc_mean: 20 số", "white", BLUE)
    box(3.5, 2.3, W, H, "Độ lệch chuẩn\ncủa từng hàng", "mfcc_std: 20 số", "white", BLUE)
    box(3.5, 0.3, W, H, "Tính Delta", "Bảng Delta 20 × 401", "white", ACC)
    box(7.0, 0.3, W, H, "Độ lệch chuẩn\ncủa từng hàng Delta", "dmfcc_std: 20 số", "white", ACC)
    box(10.2, 2.3, 1.7, H, "60 số", "20 + 20 + 20", "#cfe8d8", GREEN)
    ym = 2.3 + H / 2
    arrow(2.4, ym + 0.2, 3.5, 4.2 + H / 2); arrow(2.4, ym, 3.5, ym); arrow(2.4, ym - 0.2, 3.5, 0.3 + H / 2)
    arrow(3.5 + W, 4.2 + H / 2, 10.2, ym + 0.3); arrow(3.5 + W, ym, 10.2, ym)
    arrow(3.5 + W, 0.3 + H / 2, 7.0, 0.3 + H / 2); arrow(7.0 + W, 0.3 + H / 2, 10.2, ym - 0.3)
    ax.text(3.5, 5.45, "Tính trên bảng MFCC", fontsize=9.3, color=BLUE)
    ax.text(3.5, 1.5, "Tính trên bảng Delta (Delta tính từ bảng MFCC)", fontsize=9.3, color=ACC)
    save(fig, "h13_so_do_delta_tom_tat.png")


def fig_tach_hang(M, n=0):
    T = M.shape[1]
    fig, axs = plt.subplots(2, 1, figsize=(11, 5.6), gridspec_kw={"height_ratios": [1.3, 1]})
    lim = np.abs(M).max()
    axs[0].imshow(M, aspect="auto", origin="lower", cmap="coolwarm", extent=[-0.5, T - 0.5, 0.5, 20.5], vmin=-lim, vmax=lim)
    axs[0].add_patch(plt.Rectangle((-0.5, n + 0.5), T, 1, fill=False, ec="black", lw=2))
    axs[0].set_yticks([1, 5, 10, 15, 20]); axs[0].set_ylabel("Hệ số c1…c20")
    axs[0].set_title(f"Đầu vào: bảng MFCC 20 × {T}. Khung đen là hàng c{n + 1}", fontsize=10.5, loc="left")
    axs[1].plot(np.arange(T), M[n], color=BLUE, lw=1)
    axs[1].set_xlim(-0.5, T - 0.5); axs[1].set_xlabel("Số thứ tự khung t (0–400)"); axs[1].set_ylabel(f"c{n + 1}")
    axs[1].set_title(f"Đầu ra: hàng c{n + 1} tách ra thành một dãy {T} số theo thời gian", fontsize=10.5, loc="left")
    save(fig, "h14_tach_hang.png")


def fig_delta_mot_khung(M, D, t=60, n=0):
    c = M[n]; fr = np.arange(t - 10, t + 11)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(fr, c[fr], "o-", color=GREY, ms=4, lw=0.8)
    ax.axvspan(t - 4.5, t + 4.5, color=ACC, alpha=0.1)
    w = np.arange(t - 4, t + 5)
    ax.plot(w, c[w], "o", color=BLUE, ms=6)
    ax.plot(t, c[t], "o", color=ACC, ms=9)
    line = c[w].mean() + D[n, t] * (w - t)
    ax.plot(w, line, color=ACC, lw=2, ls="--")
    ax.text(t - 4, c[w].min() - 5, "khung t−4", fontsize=8.5, color=INK, ha="center", va="top")
    ax.text(t + 4, c[w].max() + 12, "khung t+4", fontsize=8.5, color=INK, ha="center", va="bottom")
    ax.annotate(f"khung t = {t}", (t, c[t]), xytext=(12, 10), textcoords="offset points", color=ACC, fontsize=9.5)
    ax.text(t + 5.5, c[w].max() * 0.55, f"Đường đỏ: đường thẳng khớp nhất\nqua 9 điểm xanh.\nĐộ dốc của nó chính là Δc{n + 1}\ntại khung t", fontsize=9.3, color=ACC, va="center")
    ax.set_xlabel("Số thứ tự khung"); ax.set_ylabel(f"c{n + 1}")
    ax.set_title(f"Cửa sổ 9 khung quanh khung t = {t} (vùng tô đỏ) trên hàng c{n + 1}", fontsize=10.5, loc="left")
    save(fig, "h15_delta_mot_khung.png")


def fig_bang_delta(D):
    T = D.shape[1]; lim = np.abs(D).max()
    fig, ax = plt.subplots(figsize=(11, 3.9))
    im = ax.imshow(D, aspect="auto", origin="lower", cmap="coolwarm", extent=[0, T * HOP_LENGTH / SR, 0.5, 20.5], vmin=-lim, vmax=lim)
    ax.set_yticks([1, 5, 10, 15, 20]); ax.set_ylabel("Hàng Δc1…Δc20"); ax.set_xlabel("Thời gian (giây)")
    ax.set_title(f"Bảng Delta 20 × {T}: gần 0 (màu nhạt) khi phổ đứng yên, đậm ở chỗ chuyển âm", fontsize=10.5, loc="left")
    fig.colorbar(im, ax=ax, pad=0.01)
    save(fig, "h16_bang_delta.png")


def _row_band(ax, v, label, color):
    t = np.arange(len(v)); mu, sd = v.mean(), v.std()
    ax.plot(t, v, color=GREY, lw=0.9)
    ax.axhline(mu, color=color, lw=1.8); ax.axhspan(mu - sd, mu + sd, color=color, alpha=0.12)
    ax.text(len(v) * 1.01, mu, "trung bình", color=color, va="top", fontsize=9.3)
    ax.annotate("", (len(v) * 1.03, mu + sd), (len(v) * 1.03, mu), arrowprops=dict(arrowstyle="<->", color=color))
    ax.text(len(v) * 1.05, mu + sd / 2, "độ lệch\nchuẩn", color=color, va="center", fontsize=9.3)
    ax.set_xlim(0, len(v) * 1.17); ax.set_xlabel("Số thứ tự khung t"); ax.set_ylabel(label)


def fig_tb_dlc_mfcc(M, n=0):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    _row_band(ax, M[n], f"c{n + 1}", BLUE)
    ax.set_title(f"Hàng c{n + 1} ({M.shape[1]} số) → mfcc_mean_{n + 1} (đường đậm) và mfcc_std_{n + 1} (nửa bề rộng vùng xanh)", fontsize=10.5, loc="left")
    save(fig, "h17_tb_dlc_mfcc.png")


def fig_dlc_delta(D, n=0):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    _row_band(ax, D[n], f"Δc{n + 1}", ACC)
    ax.set_title(f"Hàng Δc{n + 1} → dmfcc_std_{n + 1}; trung bình gần 0 nên không dùng", fontsize=10.5, loc="left")
    save(fig, "h18_dlc_delta.png")


def fig_60_so(M, D):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    v = np.concatenate([M.mean(1), M.std(1), D.std(1)])
    ax.bar(np.arange(1, 61), v, color=[BLUE] * 20 + [GREEN] * 20 + [ACC] * 20)
    for x, lab, c in ((10.5, "mfcc_mean_1…20", BLUE), (30.5, "mfcc_std_1…20", GREEN), (50.5, "dmfcc_std_1…20", ACC)):
        ax.text(x, v.max() * 1.05, lab, ha="center", color=c, fontsize=9.5)
    ax.axhline(0, color=INK, lw=0.5); ax.set_xlabel("Vị trí trong vector (1–60)")
    ax.set_ylim(min(v.min() * 1.1, 0), v.max() * 1.18)
    ax.set_title("Đầu ra của nhóm C: 60 số cho cả file", fontsize=10.5, loc="left")
    save(fig, "h19_60_so.png")


def main():
    os.makedirs(OUT, exist_ok=True)
    if len(sys.argv) > 1:
        raw, _ = librosa.load(sys.argv[1], sr=SR, mono=True)
        print("File:", sys.argv[1])
    else:
        raw = synth(); print("Dùng giọng nam tổng hợp")
    raw = raw / np.max(np.abs(raw))
    iv = librosa.effects.split(raw, top_db=TOP_DB, frame_length=WIN_LENGTH, hop_length=HOP_LENGTH)
    y = np.concatenate([raw[s:e] for s, e in iv])[:5 * SR]
    if len(sys.argv) == 1: y = y[:4 * SR]                           # giọng tổng hợp: lấy đúng 4 giây cho khớp Bảng 2.3
    y = y / np.max(np.abs(y))

    yp = librosa.effects.preemphasis(y, coef=0.97)
    S = np.abs(librosa.stft(yp, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH, window="hamming")) ** 2
    fb = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=40, fmin=20, fmax=SR // 2, htk=True)
    E = fb @ S
    L = librosa.power_to_db(E)
    C = scipy.fftpack.dct(L, axis=0, type=2, norm="ortho")[:21]
    ref = librosa.feature.mfcc(y=yp, sr=SR, n_mfcc=21, n_fft=N_FFT, win_length=WIN_LENGTH, hop_length=HOP_LENGTH,
                               window="hamming", n_mels=40, fmin=20, fmax=SR // 2, htk=True)
    assert np.allclose(C, ref, atol=1e-3), "các bước tự tính phải khớp librosa.feature.mfcc"
    M = C[1:]; D = librosa.feature.delta(M, width=9)

    k = 30                                                         # khung minh hoạ: 0,30 s
    s0 = k * HOP_LENGTH - WIN_LENGTH // 2
    f0 = np.nanmedian(librosa.pyin(y[max(s0 - 600, 0):s0 + 1400], fmin=60, fmax=300, sr=SR, frame_length=1024)[0])
    print(f"{len(y)} mẫu, {S.shape[1]} khung, F0 khung minh hoạ ≈ {f0:.0f} Hz")

    fig_quy_trinh(); fig_delta_tom_tat(); fig_so_do(); fig_lay_mau(y); fig_cat_lang(raw, y); fig_chia_khung(y, k)
    fig_nhan_tan_cao(y, yp, k)
    fig_fft(yp[s0:s0 + WIN_LENGTH] * np.hamming(WIN_LENGTH), S[:, k], f0)
    fig_mel(S[:, k], fb, E[:, k]); fig_log(E[:, k], L[:, k]); fig_dct(L[:, k], C[:, k])
    fig_bang(y, M, k); fig_delta(M, D); fig_tom_tat(M, D)
    fig_tach_hang(M); fig_delta_mot_khung(M, D); fig_bang_delta(D)
    fig_tb_dlc_mfcc(M); fig_dlc_delta(D); fig_60_so(M, D)

if __name__ == "__main__":
    main()
