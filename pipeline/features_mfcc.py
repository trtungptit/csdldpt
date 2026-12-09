"""Module C: MFCC và Delta-MFCC, 60 giá trị mỗi file (tự viết, xem xu_ly_tin_hieu.py).

  mfcc_mean_1..20, mfcc_std_1..20 : hệ số c1..c20 (bỏ c0 vì c0 chủ yếu phản ánh âm lượng)
  dmfcc_std_1..20                 : độ lệch chuẩn của Delta (trung bình của Delta luôn xấp xỉ 0 nên không dùng)
"""
import numpy as np

from audio_config import SR, N_FFT, WIN_LENGTH, HOP_LENGTH, load_audio, speech_only
from xu_ly_tin_hieu import mfcc, delta

N_MFCC = 20
N_MELS = 40


def mfcc_matrix(y):
    """Ma trận (21, số khung): c0..c20."""
    return mfcc(y, SR, N_MFCC + 1, N_MELS, N_FFT, WIN_LENGTH, HOP_LENGTH, 0.97)


def extract_mfcc_features(path):
    y = speech_only(load_audio(path))
    C = mfcc_matrix(y)[1:]                                  # bỏ c0 -> (20, số khung)
    D = delta(C, 9)
    out = {}
    for i in range(N_MFCC):
        out[f"mfcc_mean_{i + 1}"] = float(np.mean(C[i]))
    for i in range(N_MFCC):
        out[f"mfcc_std_{i + 1}"] = float(np.std(C[i]))
    for i in range(N_MFCC):
        out[f"dmfcc_std_{i + 1}"] = float(np.std(D[i]))
    return out
