"""Module B: đặc trưng phổ, 6 giá trị mỗi file (tự viết, xem xu_ly_tin_hieu.py).

  centroid  : trọng tâm phổ (Hz), độ "sáng" của giọng
  rolloff   : tần số dưới nó chứa 85% tổng biên độ phổ (Hz)
  bandwidth : độ rộng phổ, độ trải của phổ quanh trọng tâm (Hz)
  mỗi đặc trưng lấy mean và std theo các khung
"""
import numpy as np

from audio_config import SR, N_FFT, WIN_LENGTH, HOP_LENGTH, load_audio, speech_only
from xu_ly_tin_hieu import pho_bien_do, tan_so_cac_bin, trong_tam_pho, rolloff, do_rong_pho


def spectral_tracks(y):
    S = pho_bien_do(y, N_FFT, WIN_LENGTH, HOP_LENGTH)        # (257, số khung), cửa sổ Hann
    f = tan_so_cac_bin(N_FFT, SR)
    C = trong_tam_pho(S, f)
    return C, rolloff(S, f, 0.85), do_rong_pho(S, f, C)


def extract_spectral_features(path):
    y = speech_only(load_audio(path))
    centroid, roll, bandwidth = spectral_tracks(y)
    out = {}
    for name, v in (("centroid", centroid), ("rolloff", roll), ("bandwidth", bandwidth)):
        out[f"{name}_mean"] = float(np.mean(v))
        out[f"{name}_std"] = float(np.std(v))
    return out
