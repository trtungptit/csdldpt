"""Vẽ sơ đồ tổng: phần chung và phần riêng của ba nhóm đặc trưng (A, B, C) đến vector 70 số.

Chạy:  python minh_hoa_chung.py      Hình lưu vào ket_qua/hinh_chung/.
"""
import os

import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from audio_config import SR, WIN_LENGTH, HOP_LENGTH, TOP_DB, OUT_DIR
from minh_hoa_mfcc import synth, INK, BLUE, ACC, GREY, GREEN

OUT = os.path.join(OUT_DIR, "hinh_chung")


def box(ax, x, y, w, h, title, sub, fc, ec, fs=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03", fc=fc, ec=ec, lw=1.4))
    if sub:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=fs, color=INK, weight="bold")
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=9, color=INK)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, color=INK, weight="bold")


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.5))


def fig_so_do_tong():
    fig, ax = plt.subplots(figsize=(13, 7)); ax.axis("off"); ax.set_xlim(0, 13); ax.set_ylim(-0.2, 7)
    ax.text(1.6, 6.75, "PHẦN CHUNG", ha="center", fontsize=11, color=BLUE, weight="bold")
    ax.text(6.05, 6.75, "PHẦN RIÊNG của từng nhóm", ha="center", fontsize=11, color=ACC, weight="bold")
    ax.text(10.85, 6.75, "PHẦN CHUNG", ha="center", fontsize=11, color=GREEN, weight="bold")
    # cột 1: đầu vào chung
    box(ax, 0.2, 4.1, 2.8, 1.5, "Dãy mẫu của file", "16 000 mẫu/giây, đã cắt\nkhoảng lặng, 3–5 giây\n(file 4 giây = 64 000 số)", "#e8f1f5", BLUE)
    box(ax, 0.2, 1.7, 2.8, 1.5, "Chia khung", "bước 10 ms\nF0: khung dài hơn (40 ms)\nZCR, B, C: khung 25 ms", "#e8f1f5", BLUE)
    arrow(ax, 1.6, 4.1, 1.6, 3.2)
    # cột 2: phần riêng
    rows = [("Nhóm A: F0", "tìm chu kỳ T0 trong khung hữu thanh\n→ F0 = 1 / T0"),
            ("Nhóm A: ZCR", "đếm số lần tín hiệu đổi dấu trong khung"),
            ("Nhóm B", "cửa sổ Hann → FFT → trọng tâm,\nrolloff, độ rộng phổ của khung"),
            ("Nhóm C", "nhấn tần số cao, cửa sổ Hamming → FFT\n→ Mel → log → DCT → 20 hệ số; Delta")]
    ys = [5.35, 3.95, 2.55, 1.15]; h = 1.05
    outs = ["2 số", "2 số", "6 số", "60 số"]
    for y, (t, s), o in zip(ys, rows, outs):
        ax.add_patch(FancyBboxPatch((3.7, y), 1.45, h, boxstyle="round,pad=0.03", fc="#fbe9df", ec=ACC, lw=1.4))
        ax.text(3.7 + 0.725, y + h / 2, t, ha="center", va="center", fontsize=10, color=INK, weight="bold")
        ax.add_patch(FancyBboxPatch((5.3, y), 3.3, h, boxstyle="round,pad=0.03", fc="white", ec=ACC, lw=1.2))
        ax.text(5.3 + 1.65, y + h / 2, s, ha="center", va="center", fontsize=9, color=INK)
        ax.plot([3.25, 3.7], [y + h / 2] * 2, color=GREY, lw=1.5)
        # cột 3: tóm tắt
        box(ax, 9.25, y, 2.1, h, "Trung bình,\nđộ lệch chuẩn", None, "#e8f4ec", GREEN, fs=9.5)
        arrow(ax, 8.6, y + h / 2, 9.25, y + h / 2)
        ax.text(11.5, y + h / 2, o, ha="left", va="center", fontsize=10, color=GREEN, weight="bold")
    ax.plot([3.25, 3.25], [ys[3] + h / 2, ys[0] + h / 2], color=GREY, lw=1.5)
    ax.plot([3.0, 3.25], [2.45, 2.45], color=GREY, lw=1.5)
    # ghép
    box(ax, 9.25, 0.0, 3.6, 0.85, "Ghép 4 + 6 + 60 = 70 số, chuẩn hoá z-score", None, "#cfe8d8", GREEN, fs=9.5)
    ax.plot([12.4, 12.4], [ys[0] + h / 2, 1.1], color=GREY, lw=1.5)
    for y in ys:
        ax.plot([12.15, 12.4], [y + h / 2] * 2, color=GREY, lw=1.5)
    arrow(ax, 12.4, 1.1, 12.4, 0.9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "t00_so_do_tong.png"), facecolor="white"); plt.close(fig)
    print("   t00_so_do_tong.png")


def fig_chia_khung(y, k):
    s0 = k * HOP_LENGTH - WIN_LENGTH // 2
    seg = y[s0:s0 + 1000]; tt = np.arange(len(seg)) / SR * 1000
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(tt, seg, color=GREY, lw=0.7)
    for j, c in enumerate([BLUE, ACC, GREEN]):
        a, b = j * 10, j * 10 + 25; top = 1.05 + j * 0.28
        ax.axvspan(a, b, color=c, alpha=0.08)
        ax.annotate("", (b, top), (a, top), arrowprops=dict(arrowstyle="<->", color=c))
        ax.text(a + 0.5, top + 0.06, f"khung {j + 1}: {a}–{b} ms", color=c, fontsize=9)
    ax.set_ylim(-1.1, 2.0); ax.set_yticks([]); ax.set_xlabel("Thời gian (ms)")
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.set_title("Khung dài 25 ms (400 mẫu), khung sau dịch 10 ms (160 mẫu), hai khung liền nhau chồng 15 ms", fontsize=10.5, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "t01_chia_khung.png"), facecolor="white"); plt.close(fig)
    print("   t01_chia_khung.png")


def fig_cua_so():
    n = np.arange(WIN_LENGTH)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(n, np.hanning(WIN_LENGTH), color=ACC, lw=1.6, label="Hann (nhóm B): hai đầu về đúng 0")
    ax.plot(n, np.hamming(WIN_LENGTH), color=BLUE, lw=1.6, ls="--", label="Hamming (nhóm C): hai đầu dừng ở 0,08")
    ax.set_xlabel("Chỉ số mẫu trong khung (0–399)"); ax.set_ylabel("Hệ số nhân")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower center")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "t02_cua_so.png"), facecolor="white"); plt.close(fig)
    print("   t02_cua_so.png")


if __name__ == "__main__":
    import matplotlib.ticker
    os.makedirs(OUT, exist_ok=True)
    raw = synth(); raw = raw / np.max(np.abs(raw))
    iv = librosa.effects.split(raw, top_db=TOP_DB, frame_length=WIN_LENGTH, hop_length=HOP_LENGTH)
    y = np.concatenate([raw[a:b] for a, b in iv])[:4 * SR]; y = y / np.max(np.abs(y))
    fig_so_do_tong(); fig_chia_khung(y, 30); fig_cua_so()
