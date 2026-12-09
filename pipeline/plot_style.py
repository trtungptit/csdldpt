"""Màu và kiểu chữ chung cho mọi hình trong báo cáo."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#1d2a3a"
BLUE = "#1f6f8b"
RUST = "#c2410c"
GREY = "#8a94a3"
GREEN = "#4d7c0f"
GROUP_COLOR = {"A": RUST, "B": GREEN, "C": BLUE}
GROUP_NAME = {"A": "Nhóm A: cao độ, thời gian", "B": "Nhóm B: phổ", "C": "Nhóm C: MFCC"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "axes.titlesize": 11, "axes.titlelocation": "left",
})


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
