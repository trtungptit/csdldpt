"""Module A: đặc trưng cao độ và miền thời gian, 4 giá trị mỗi file (tự viết, xem xu_ly_tin_hieu.py).

  pitch_mean, pitch_std : trung bình và độ lệch chuẩn F0 trên các khung hữu thanh (Hz), đo bằng YIN
  zcr_mean, zcr_std     : tỉ lệ qua điểm không trung bình và độ lệch chuẩn (lần đổi dấu / mẫu)
"""
import numpy as np

from audio_config import SR, WIN_LENGTH, HOP_LENGTH, F0_MIN, F0_MAX, F0_FRAME, load_audio, speech_only
from xu_ly_tin_hieu import f0_yin, zcr


def f0_track(y):
    """Đường F0 theo thời gian; khung vô thanh là NaN."""
    return f0_yin(y, SR, F0_MIN, F0_MAX, F0_FRAME, HOP_LENGTH)


def extract_time_features(path):
    y = speech_only(load_audio(path))
    f0 = f0_track(y)
    voiced = f0[~np.isnan(f0)]
    if len(voiced) < 10:
        raise ValueError("không đủ khung hữu thanh để đo F0")   # không gán 0: số 0 làm sai phép so sánh
    z = zcr(y, WIN_LENGTH, HOP_LENGTH)
    return {
        "pitch_mean": float(np.mean(voiced)),
        "pitch_std": float(np.std(voiced)),
        "zcr_mean": float(np.mean(z)),
        "zcr_std": float(np.std(z)),
    }
