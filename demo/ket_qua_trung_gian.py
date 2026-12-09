"""Kết quả trung gian của một truy vấn: tín hiệu, F0, MFCC, 70 đặc trưng, cách tính cosine, 5 kết quả.

Chạy (trong thư mục demo):  streamlit run ket_qua_trung_gian.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

import tim_kiem as tk
from audio_config import FEATURES, SR, WIN_LENGTH, HOP_LENGTH, load_audio, speech_only
from preprocess_v2 import clean_clip
from features_time import f0_track
from features_mfcc import mfcc_matrix
from extract_features import extract_all

st.set_page_config(page_title="Kết quả trung gian", layout="wide")


@st.cache_resource(show_spinner="Đang nạp CSDL...")
def lay_nguon(loai):
    return tk.mo_nguon(loai)


@st.cache_data
def doc_meta():
    return {r["file_name"]: r for r in tk.doc_csv(tk.META_CSV)}


def vector_z_cua_file_csdl(nguon, ten_file):
    """Vector z đã lưu của một file trong CSDL."""
    if isinstance(nguon, tk.NguonPostgres):
        with nguon.conn.cursor() as cur:
            cur.execute("""SELECT d.vec_z FROM dac_trung d JOIN file_am_thanh f USING (ma_file)
                           WHERE f.ten_file = %s""", (ten_file,))
            r = cur.fetchone()
        return None if r is None else np.array(r[0], dtype=np.float64)
    if ten_file in nguon.files:
        return nguon.Z[nguon.files.index(ten_file)]
    return None


# ---------------------------------------------------------------- Thanh bên
with st.sidebar:
    st.header("Cấu hình")
    loai = st.radio("Nguồn dữ liệu", ["postgres", "csv"],
                    format_func=lambda v: {"csv": "File CSV", "postgres": "PostgreSQL (CSDL giong_noi)"}[v])
    if loai == "postgres":
        mk = st.text_input("Mật khẩu PostgreSQL (user postgres)", type="password",
                           value=os.environ.get("PGPASSWORD", ""))
        if mk:
            os.environ["PGPASSWORD"] = mk
        if not os.environ.get("PGPASSWORD") and not os.environ.get("PGHOST", "").startswith("/"):
            st.info("Nhập mật khẩu để kết nối.")
            st.stop()
    try:
        nguon = lay_nguon(loai)
    except Exception as e:
        st.error(f"Không mở được nguồn dữ liệu: {e}")
        st.stop()
    co_san = sorted(os.listdir(tk.QUERY_DIR))
    q_ten = st.selectbox("File truy vấn", co_san, index=co_san.index("Q_M001.wav") if "Q_M001.wav" in co_san else 0)
    so_sanh = st.text_input("File trong CSDL để tính cosine từng bước (để trống: lấy file đứng đầu)", "")

meta = doc_meta()
q_path = os.path.join(tk.QUERY_DIR, q_ten)
nguoi_q = meta.get(q_ten, {}).get("speaker_id", "")
st.title(f"Kết quả trung gian của truy vấn {q_ten}")
st.write(f"Người nói: **{nguoi_q}**. Câu đọc: *{meta.get(q_ten, {}).get('sentence', '')}*")

# ---------------------------------------------------------------- 1. Tín hiệu sau tiền xử lý
st.subheader("1. Tín hiệu sau tiền xử lý")
info = sf.info(q_path)
y_clean = clean_clip(q_path)
y = speech_only(load_audio(q_path))
so_khung = 1 + len(y) // HOP_LENGTH
st.table(pd.DataFrame([
    ["File đưa vào", f"{info.frames:,}".replace(",", " "), f"{info.frames / info.samplerate:.3f} giây"],
    ["Sau tiền xử lý (cắt đoạn lặng dài, giữ tối đa 5 giây)", f"{len(y_clean):,}".replace(",", " "), f"{len(y_clean) / SR:.3f} giây"],
    ["Sau khi cắt cả những chỗ ngừng ngắn giữa các từ", f"{len(y):,}".replace(",", " "), f"{len(y) / SR:.3f} giây"],
    [f"Số khung {WIN_LENGTH * 1000 // SR} ms, bước {HOP_LENGTH * 1000 // SR} ms", f"{so_khung} khung", ""],
], columns=["Bước", "Số mẫu", "Thời lượng"]))

# ---------------------------------------------------------------- 2. F0 và MFCC theo khung
st.subheader("2. Các dãy đặc trưng theo khung")
f0 = f0_track(y)
huu = f0[~np.isnan(f0)]
C = mfcc_matrix(y)[1:]
st.write(f"F0 tìm được ở **{len(huu)} trong {len(f0)} khung**. "
         f"F0 trung bình **{huu.mean():.2f} Hz**, độ lệch chuẩn **{huu.std():.2f} Hz**. "
         f"Bảng MFCC có **{C.shape[0]} hàng × {C.shape[1]} cột**.")
c1, c2 = st.columns(2)
with c1:
    t = np.arange(len(f0)) * HOP_LENGTH / SR
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(t, f0, "o", ms=3, color="#444")
    ax.axhline(huu.mean(), ls="--", color="#888")
    ax.set_xlabel("Thời gian (giây)"); ax.set_ylabel("F0 (Hz)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    st.pyplot(fig)
with c2:
    fig, ax = plt.subplots(figsize=(7, 3))
    v = np.percentile(np.abs(C), 98)
    im = ax.imshow(C, aspect="auto", origin="lower", cmap="coolwarm", vmin=-v, vmax=v,
                   extent=[0, C.shape[1] * HOP_LENGTH / SR, 0.5, C.shape[0] + 0.5])
    ax.set_xlabel("Thời gian (giây)"); ax.set_ylabel("Hệ số MFCC")
    fig.colorbar(im, ax=ax)
    st.pyplot(fig)

# ---------------------------------------------------------------- 3. Tìm 5 file giống nhất
x_tim, _, _ = tk.vector_truy_van(q_path)
_, kq = nguon.tim(x_tim, k=5, bo_qua=q_ten)
d_ten = so_sanh.strip() or kq[0]["ten_file"]

# ---------------------------------------------------------------- 4. 70 đặc trưng
st.subheader(f"3. 70 đặc trưng của {q_ten} và tích với {d_ten}")
f = extract_all(q_path)
x = np.array([f[k] for k in FEATURES])
zq = (x - nguon.mean) / nguon.std
zd = vector_z_cua_file_csdl(nguon, d_ten)
if zd is None:
    st.error(f"Không tìm thấy {d_ten} trong CSDL.")
    st.stop()
tich = zq * zd
bang = pd.DataFrame({
    "STT": range(1, 71), "Đặc trưng": FEATURES,
    "Giá trị thô": x, "Trung bình CSDL": nguon.mean, "Độ lệch chuẩn CSDL": nguon.std,
    f"z của {q_ten[:-4]}": zq, f"z của {d_ten[:-4]}": zd, "Tích hai z": tich,
})
cfg = {c: st.column_config.NumberColumn(format="%.4f") for c in ["Giá trị thô", "Trung bình CSDL", "Độ lệch chuẩn CSDL"]}
cfg.update({c: st.column_config.NumberColumn(format="%.3f") for c in [f"z của {q_ten[:-4]}", f"z của {d_ten[:-4]}", "Tích hai z"]})
st.dataframe(bang, column_config=cfg, hide_index=True, height=35 * 71 + 3, use_container_width=True)

# ---------------------------------------------------------------- 5. Tính cosine từng bước
st.subheader(f"4. Cosine giữa {q_ten} và {d_ten}")
nq, nd = np.linalg.norm(zq), np.linalg.norm(zd)
st.table(pd.DataFrame([
    ["Tích vô hướng q · d", "Tổng cột Tích hai z", f"{tich.sum():.3f}"],
    ["trong đó nhóm A (4 số)", "Dòng 1 đến 4", f"{tich[:4].sum():.3f}"],
    ["trong đó nhóm B (6 số)", "Dòng 5 đến 10", f"{tich[4:10].sum():.3f}"],
    ["trong đó nhóm C (60 số)", "Dòng 11 đến 70", f"{tich[10:].sum():.3f}"],
    ["Độ dài ‖q‖", "Căn bậc hai tổng bình phương z của file truy vấn", f"{nq:.3f}"],
    ["Độ dài ‖d‖", "Căn bậc hai tổng bình phương z của file trong CSDL", f"{nd:.3f}"],
    ["Cosine", "q · d / (‖q‖ × ‖d‖)", f"{tich.sum() / (nq * nd):.3f}"],
], columns=["Đại lượng", "Cách tính", "Giá trị"]))

# ---------------------------------------------------------------- 6. Bảng 5 kết quả
st.subheader(f"5. 5 file giống {q_ten} nhất ({nguon.ten})")
dong = []
for i, r in enumerate(kq, 1):
    d = {"Hạng": i, "File": r["ten_file"], "Người nói": r["ma_nguoi"], "Cosine": f"{r['cosine']:.4f}"}
    if nguoi_q.startswith("M"):
        d["Đúng người?"] = "Đúng" if r["ma_nguoi"] == nguoi_q else "Sai"
    dong.append(d)
st.table(pd.DataFrame(dong).set_index("Hạng"))
