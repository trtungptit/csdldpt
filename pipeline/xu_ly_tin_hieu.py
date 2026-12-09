"""Các phép xử lý tín hiệu tự viết bằng NumPy (không dùng librosa).

Mọi đặc trưng của hệ thống được tính từ các hàm trong file này:

    doc_am_thanh      đọc file, đưa về mono, đổi tần số lấy mẫu về 16 kHz
    cat_khoang_lang   bỏ các đoạn im lặng
    chia_khung        cắt tín hiệu thành các khung ngắn chồng lên nhau
    cua_so_hann, cua_so_hamming
    pho_bien_do      |FFT| của từng khung (phổ)
    zcr               tỉ lệ qua điểm không (Bài 10, tr. 7)
    f0_yin            tần số cơ bản bằng thuật toán YIN
    trong_tam_pho, rolloff, do_rong_pho
    bo_loc_mel, dct_ortho, mfcc, delta

Thư viện duy nhất ngoài NumPy là soundfile, chỉ dùng để giải mã file (đọc byte WAV/MP3/FLAC ra mảng số).
"""
import numpy as np

SR = 16000


# =====================================================================  1. Đọc file
def doi_tan_so_mau(y, sr_cu, sr_moi=SR):
    """Đổi tần số lấy mẫu bằng biến đổi Fourier: giữ các tần số dưới sr_moi/2, bỏ phần cao hơn."""
    if sr_cu == sr_moi:
        return y
    n_moi = int(round(len(y) * sr_moi / sr_cu))
    Y = np.fft.rfft(y)
    k = n_moi // 2 + 1
    Y = Y[:k] if len(Y) >= k else np.concatenate([Y, np.zeros(k - len(Y), dtype=complex)])
    return np.fft.irfft(Y, n=n_moi) * (n_moi / len(y))


def doc_am_thanh(duong_dan, sr=SR):
    """Đọc file âm thanh, trả về mảng số thực một kênh ở tần số sr."""
    import soundfile as sf
    y, sr_goc = sf.read(duong_dan, dtype="float64", always_2d=True)
    y = y.mean(axis=1)                       # nhiều kênh -> một kênh: lấy trung bình
    return doi_tan_so_mau(y, sr_goc, sr)


def chuan_hoa_bien_do(y, dinh=1.0):
    """Chia cho biên độ lớn nhất để đỉnh bằng `dinh`: độ to của micro không ảnh hưởng tới đặc trưng."""
    m = np.max(np.abs(y)) if len(y) else 0.0
    return y / m * dinh if m > 0 else y


# =====================================================================  2. Chia khung, cửa sổ
def chia_khung(y, do_dai_khung, buoc, dem_giua=True):
    """Cắt y thành các khung dài do_dai_khung, khung sau cách khung trước `buoc` mẫu.

    dem_giua=True: thêm số 0 vào hai đầu (mỗi đầu nửa khung) để khung thứ t có tâm tại mẫu t*buoc.
    Trả về ma trận (số khung, do_dai_khung).
    """
    if dem_giua:
        y = np.pad(y, do_dai_khung // 2)
    if len(y) < do_dai_khung:
        y = np.pad(y, (0, do_dai_khung - len(y)))
    so_khung = 1 + (len(y) - do_dai_khung) // buoc
    chi_so = np.arange(do_dai_khung)[None, :] + buoc * np.arange(so_khung)[:, None]
    return y[chi_so]


def cua_so_hann(n):
    """w[i] = 0,5 - 0,5 cos(2*pi*i/n): hai mép khung về 0, tránh 'tiếng cắt' khi tính phổ."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def cua_so_hamming(n):
    """w[i] = 0,54 - 0,46 cos(2*pi*i/n): giống Hann nhưng mép không hẳn bằng 0."""
    return 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / n)


def pho_bien_do(y, n_fft=512, do_dai_cua_so=400, buoc=160, cua_so=cua_so_hann):
    """Phổ biên độ |X(k)| của từng khung. Trả về ma trận (n_fft/2 + 1, số khung).

    Mỗi khung dài n_fft mẫu, cửa sổ dài do_dai_cua_so đặt ở giữa khung (phần còn lại bằng 0).
    """
    w = np.zeros(n_fft)
    lech = (n_fft - do_dai_cua_so) // 2
    w[lech:lech + do_dai_cua_so] = cua_so(do_dai_cua_so)
    khung = chia_khung(y, n_fft, buoc) * w
    return np.abs(np.fft.rfft(khung, axis=1)).T


def tan_so_cac_bin(n_fft=512, sr=SR):
    """Tần số (Hz) ứng với từng bin của FFT: f_k = k * sr / n_fft."""
    return np.arange(n_fft // 2 + 1) * sr / n_fft


# =====================================================================  3. Cắt khoảng lặng
def cat_khoang_lang(y, nguong_db=30, do_dai_khung=400, buoc=160):
    """Giữ các đoạn có năng lượng không thấp hơn đỉnh quá nguong_db, ghép lại.

    Năng lượng mỗi khung đo bằng RMS = căn(trung bình y^2). Đổi sang dB so với khung to nhất:
    dB = 20 log10(RMS / RMS_max). Khung có dB < -nguong_db coi là im lặng.
    """
    khung = chia_khung(y, do_dai_khung, buoc)
    rms = np.sqrt(np.mean(khung ** 2, axis=1))
    if rms.max() <= 0:
        return y
    db = 20 * np.log10(np.maximum(rms, 1e-10) / rms.max())
    co_tieng = db > -nguong_db
    if not co_tieng.any():
        return y
    # Khung t phủ các mẫu quanh t*buoc; nối các khung có tiếng liền nhau thành đoạn [bat_dau, ket_thuc)
    doan, bat_dau = [], None
    for t, c in enumerate(np.append(co_tieng, False)):
        if c and bat_dau is None:
            bat_dau = t
        elif not c and bat_dau is not None:
            doan.append((bat_dau * buoc, min(len(y), t * buoc)))
            bat_dau = None
    return np.concatenate([y[a:b] for a, b in doan])


# =====================================================================  4. Nhóm A
def zcr(y, do_dai_khung=400, buoc=160):
    """Tỉ lệ qua điểm không của từng khung (Bài 10, tr. 7):

        ZCR = sum_{n=1}^{N-1} |sgn(x[n]) - sgn(x[n-1])| / (2N)

    sgn nhận 1, 0, -1. Mỗi lần đổi dấu làm hiệu bằng 2, nên chia 2N để ra "số lần đổi dấu trên một mẫu".
    """
    khung = chia_khung(y, do_dai_khung, buoc)
    s = np.sign(khung)
    return np.sum(np.abs(np.diff(s, axis=1)), axis=1) / (2 * do_dai_khung)


def f0_yin(y, sr=SR, fmin=60, fmax=300, do_dai_khung=1024, buoc=160, nguong=0.1, nguong_vo_thanh=0.3, nguong_lang_db=-40):
    """Tần số cơ bản F0 của từng khung bằng thuật toán YIN (de Cheveigné và Kawahara, 2002).

    Ý tưởng: âm hữu thanh lặp lại sau mỗi chu kỳ T0. Dịch khung đi tau mẫu rồi so với chính nó:
        d(tau) = sum_j (x[j] - x[j + tau])^2          (hàm sai khác)
    d nhỏ nhất khi tau = T0. Chuẩn hoá để bỏ thiên lệch về tau nhỏ:
        d'(tau) = d(tau) / [ (1/tau) * sum_{j=1}^{tau} d(j) ],  d'(0) = 1
    Chọn tau đầu tiên trong [sr/fmax, sr/fmin] có d' < nguong và là cực tiểu địa phương,
    tinh chỉnh bằng nội suy parabol, rồi F0 = sr / tau.
    Không có tau nào dưới ngưỡng thì lấy tau có d' nhỏ nhất (như bài báo gốc); nếu d' nhỏ nhất vẫn
    từ nguong_vo_thanh trở lên, hoặc khung quá nhỏ tiếng, thì coi là khung vô thanh: trả NaN.
    """
    khung = chia_khung(y, do_dai_khung, buoc)
    W = do_dai_khung // 2                      # cửa sổ tích phân của YIN
    tau_min = int(np.floor(sr / fmax))
    tau_max = int(np.ceil(sr / fmin))
    tau_max = min(tau_max, W)

    # Hàm sai khác cho mọi tau cùng lúc, dùng FFT: d(tau) = r(0) + r_tau(0) - 2 r(tau)
    x = khung
    nang_luong = np.cumsum(np.concatenate([np.zeros((len(x), 1)), x ** 2], axis=1), axis=1)
    e0 = nang_luong[:, W] - nang_luong[:, 0]                                   # sum_{j<W} x[j]^2
    tau = np.arange(tau_max + 1)
    e_tau = nang_luong[:, tau + W] - nang_luong[:, tau]                         # sum_{j<W} x[j+tau]^2
    n = 1 << int(np.ceil(np.log2(do_dai_khung + W)))
    a = np.fft.rfft(x, n, axis=1)
    b = np.fft.rfft(x[:, :W], n, axis=1)
    tuong_quan = np.fft.irfft(a * np.conj(b), n, axis=1)[:, :tau_max + 1]      # sum_{j<W} x[j] x[j+tau]
    d = np.maximum(e0[:, None] + e_tau - 2 * tuong_quan, 0)

    # Chuẩn hoá tích luỹ
    d_chuan = np.ones_like(d)
    tong = np.cumsum(d[:, 1:], axis=1)
    d_chuan[:, 1:] = d[:, 1:] * np.arange(1, tau_max + 1) / np.maximum(tong, 1e-12)

    rms = np.sqrt(np.mean(khung ** 2, axis=1))
    lang = 20 * np.log10(np.maximum(rms, 1e-10) / max(rms.max(), 1e-10)) < nguong_lang_db

    f0 = np.full(len(khung), np.nan)
    for i in range(len(khung)):
        if lang[i]:
            continue
        dc = d_chuan[i]
        duoi = np.flatnonzero(dc[tau_min:tau_max] < nguong)
        if len(duoi):
            t = tau_min + duoi[0]                               # hố đầu tiên dưới ngưỡng
        else:
            t = tau_min + int(np.argmin(dc[tau_min:tau_max]))   # không có: lấy điểm thấp nhất
            if dc[t] >= nguong_vo_thanh:
                continue                                        # vẫn quá cao: khung vô thanh
        while t + 1 < tau_max and dc[t + 1] < dc[t]:           # trượt xuống đáy của hố đầu tiên
            t += 1
        # Nội suy parabol qua 3 điểm quanh đáy để tau không bị làm tròn về số nguyên
        # (chỉ khi t là đáy thật, s1 không lớn hơn hai bên; khi đó độ dịch luôn nằm trong ±0,5 mẫu)
        if tau_min < t < tau_max:
            s0, s1, s2 = dc[t - 1], dc[t], dc[t + 1]
            mau = s0 - 2 * s1 + s2
            if s1 <= s0 and s1 <= s2 and mau > 0:
                t = t + float(np.clip(0.5 * (s0 - s2) / mau, -0.5, 0.5))
        f0[i] = min(max(sr / t, fmin), fmax)                    # giữ F0 trong khoảng tìm kiếm
    return f0


# =====================================================================  5. Nhóm B
def trong_tam_pho(S, f):
    """Trọng tâm phổ (độ sáng) của từng khung: C = sum f_k S_k / sum S_k  (Hz)."""
    return (f[:, None] * S).sum(axis=0) / np.maximum(S.sum(axis=0), 1e-12)


def rolloff(S, f, ty_le=0.85):
    """Tần số nhỏ nhất mà phần phổ nằm dưới nó chiếm ty_le tổng biên độ của khung (Hz)."""
    tich_luy = np.cumsum(S, axis=0)
    nguong = ty_le * tich_luy[-1]
    k = np.argmax(tich_luy >= nguong[None, :], axis=0)
    return f[k]


def do_rong_pho(S, f, C=None):
    """Độ rộng phổ: độ lệch chuẩn có trọng số của tần số quanh trọng tâm,
    B = căn( sum S_k (f_k - C)^2 / sum S_k )  (Hz).
    Khác 'băng thông' của Bài 10, tr. 12 (max - min các tần số trên mức câm): độ rộng đo độ tản, ít nhạy với nhiễu lẻ.
    """
    if C is None:
        C = trong_tam_pho(S, f)
    return np.sqrt((S * (f[:, None] - C[None, :]) ** 2).sum(axis=0) / np.maximum(S.sum(axis=0), 1e-12))


# =====================================================================  6. Nhóm C
def hz_sang_mel(f):
    """Thang Mel (công thức HTK): m = 2595 log10(1 + f/700)."""
    return 2595 * np.log10(1 + np.asarray(f) / 700)


def mel_sang_hz(m):
    return 700 * (10 ** (np.asarray(m) / 2595) - 1)


def bo_loc_mel(so_bo_loc=40, n_fft=512, sr=SR, fmin=20, fmax=SR // 2):
    """Ma trận (so_bo_loc, n_fft/2+1) gồm các bộ lọc tam giác cách đều trên thang Mel.

    Bộ lọc m có đỉnh tại tần số giữa thứ m, chân tại hai tần số giữa kề bên.
    Mỗi bộ lọc chia cho độ rộng của nó (2 / (f_phải - f_trái)) để bộ lọc rộng không gom quá nhiều năng lượng.
    """
    f = tan_so_cac_bin(n_fft, sr)
    diem = mel_sang_hz(np.linspace(hz_sang_mel(fmin), hz_sang_mel(fmax), so_bo_loc + 2))
    H = np.zeros((so_bo_loc, len(f)))
    for m in range(so_bo_loc):
        trai, giua, phai = diem[m], diem[m + 1], diem[m + 2]
        len_ = (f - trai) / (giua - trai)
        xuong = (phai - f) / (phai - giua)
        H[m] = np.maximum(0, np.minimum(len_, xuong)) * 2 / (phai - trai)
    return H


def dct_ortho(n_ra, n_vao):
    """Ma trận DCT loại II chuẩn trực giao: c_k = a_k sum_m x_m cos(pi k (2m+1) / (2M))."""
    k = np.arange(n_ra)[:, None]
    m = np.arange(n_vao)[None, :]
    D = np.cos(np.pi * k * (2 * m + 1) / (2 * n_vao)) * np.sqrt(2 / n_vao)
    D[0] /= np.sqrt(2)
    return D


def mfcc(y, sr=SR, so_he_so=21, so_bo_loc=40, n_fft=512, do_dai_cua_so=400, buoc=160, he_so_nhan=0.97):
    """Ma trận MFCC (so_he_so, số khung). Các bước:

    1. Nhấn tần số cao: y'[n] = y[n] - 0,97 y[n-1]
    2. Chia khung 25 ms, bước 10 ms, cửa sổ Hamming, FFT 512 điểm -> phổ công suất |X|^2
    3. Qua 40 bộ lọc Mel -> 40 năng lượng mỗi khung
    4. Lấy log: 10 log10(năng lượng) (dB), chặn dưới ở mức cao nhất - 80 dB
    5. DCT -> các hệ số c0, c1, ... (c0 phản ánh độ to, sẽ bỏ ở bước sau)
    """
    y = np.append(y[0], y[1:] - he_so_nhan * y[:-1])
    P = pho_bien_do(y, n_fft, do_dai_cua_so, buoc, cua_so_hamming) ** 2
    E = bo_loc_mel(so_bo_loc, n_fft, sr) @ P
    log_E = 10 * np.log10(np.maximum(E, 1e-10))
    log_E = np.maximum(log_E, log_E.max() - 80)
    return dct_ortho(so_he_so, so_bo_loc) @ log_E


def delta(C, rong=9):
    """Delta theo công thức hồi quy: d_t = sum_{n=1}^{N} n (c_{t+n} - c_{t-n}) / (2 sum n^2), N = (rong-1)/2.

    Hai đầu ma trận được lặp lại giá trị biên để khung đầu và cuối cũng có đủ hàng xóm.
    """
    N = (rong - 1) // 2
    Cp = np.pad(C, ((0, 0), (N, N)), mode="edge")
    T = C.shape[1]
    tu = sum(n * (Cp[:, N + n:N + n + T] - Cp[:, N - n:N - n + T]) for n in range(1, N + 1))
    return tu / (2 * sum(n * n for n in range(1, N + 1)))
