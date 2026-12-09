"""DEMO: tìm 5 giọng nói đàn ông giống nhất với một file âm thanh.

Chạy (trong thư mục demo):  streamlit run app.py
Trình duyệt tự mở trang http://localhost:8501
"""
import os
import tempfile

import pandas as pd
import streamlit as st

import tim_kiem as tk

st.set_page_config(page_title="Tìm giọng nói giống nhất", page_icon="🎙️", layout="wide")


@st.cache_resource(show_spinner="Đang nạp CSDL...")
def lay_nguon(loai, _lan):
    return tk.mo_nguon(loai)


if "lan_nap" not in st.session_state:
    st.session_state.lan_nap = 0

# ---------------------------------------------------------------- Thanh bên: chọn nguồn dữ liệu
with st.sidebar:
    st.header("Cấu hình")
    loai = "postgres"
    mk = st.text_input("Mật khẩu PostgreSQL (user postgres)", type="password",
                       value=os.environ.get("PGPASSWORD", ""))
    if mk:
        os.environ["PGPASSWORD"] = mk
    if not os.environ.get("PGPASSWORD") and not os.environ.get("PGHOST", "").startswith("/"):
        st.info("Nhập mật khẩu để kết nối.")
        st.stop()
    try:
        nguon = lay_nguon(loai, st.session_state.lan_nap)
        so_file, so_nguoi = nguon.so_file()
        st.success(f"Đã nạp **{so_file} file** của **{so_nguoi} người**")
    except Exception as e:
        st.error(f"Không mở được nguồn dữ liệu: {e}")
        st.stop()
    st.caption("Vector 70 đặc trưng (F0, ZCR, phổ, MFCC), chuẩn hoá z-score, đo giống nhau bằng cosine.")

# ---------------------------------------------------------------- Chọn file truy vấn
st.title("🎙️ Tìm 5 giọng nói giống nhất")
st.write("Tải lên một file âm thanh giọng nam (WAV, MP3, FLAC, OGG; ít nhất 3 giây tiếng nói). "
         "Hệ thống trả về 5 file trong CSDL có giọng giống nhất, xếp giảm dần theo độ tương đồng.")

tab_tai, tab_san = st.tabs(["📂 Tải file lên", "📁 Chọn file truy vấn có sẵn"])
with tab_tai:
    tai_len = st.file_uploader("Chọn file âm thanh", type=["wav", "mp3", "flac", "ogg", "m4a"])
with tab_san:
    co_san = sorted(os.listdir(tk.QUERY_DIR)) if os.path.isdir(tk.QUERY_DIR) else []
    chon = st.selectbox("File trong dataset_v2/queries (Q_Mxxx: người đã có trong CSDL, Q_Uxxx: người chưa có)",
                        ["(không chọn)"] + co_san)

duong_dan, ten_goc = None, None
if tai_len is not None:
    duoi = os.path.splitext(tai_len.name)[1] or ".wav"
    fd, duong_dan = tempfile.mkstemp(suffix=duoi, prefix="tai_len_")
    with os.fdopen(fd, "wb") as f:
        f.write(tai_len.getbuffer())
    ten_goc = tai_len.name
elif chon != "(không chọn)":
    duong_dan, ten_goc = os.path.join(tk.QUERY_DIR, chon), chon

if not duong_dan:
    st.stop()

# ---------------------------------------------------------------- Tìm kiếm
st.subheader(f"File truy vấn: {ten_goc}")
st.audio(duong_dan)

khoa = (ten_goc, os.path.getsize(duong_dan), loai, st.session_state.lan_nap)
if st.session_state.get("khoa") != khoa:
    with st.spinner("Đang tiền xử lý và trích 70 đặc trưng (vài giây)..."):
        try:
            x, thoi_luong, wav = tk.vector_truy_van(duong_dan)
        except Exception as e:
            st.error(f"Không xử lý được file: {e}")
            st.stop()
    st.session_state.update(khoa=khoa, x=x, thoi_luong=thoi_luong, wav=wav)
x, wav = st.session_state.x, st.session_state.wav

z, kq = nguon.tim(x, k=5, bo_qua=ten_goc)
st.caption(f"Sau tiền xử lý còn {st.session_state.thoi_luong:.2f} giây tiếng nói. "
           f"F0 trung bình {x[0]:.1f} Hz, trọng tâm phổ {x[4]:.0f} Hz.")

st.subheader("Kết quả: 5 người giống nhất")
bang = pd.DataFrame([{"Hạng": i, "Người nói": r["ma_nguoi"], "File": r["ten_file"],
                      "Độ tương đồng (cosine)": round(r["cosine"], 4), "Câu đọc": r["cau_doc"]}
                     for i, r in enumerate(kq, 1)])
st.dataframe(bang, hide_index=True,
             column_config={"Độ tương đồng (cosine)": st.column_config.ProgressColumn(
                 "Độ tương đồng (cosine)", format="%.4f", min_value=0.0, max_value=1.0)})

st.markdown("**Nghe từng kết quả**")
for i, r in enumerate(kq, 1):
    c1, c2, c3 = st.columns([1, 2, 4])
    c1.markdown(f"**#{i} · {r['ma_nguoi']}**")
    c2.markdown(f"`{r['ten_file']}`  \ncosine = **{r['cosine']:.4f}**")
    if r["duong_dan"] and os.path.exists(r["duong_dan"]):
        c3.audio(r["duong_dan"])
    else:
        c3.caption("Không thấy file WAV trên máy")

# Gợi ý đúng/sai khi dùng file truy vấn có sẵn của người đã có trong CSDL
ten = os.path.splitext(ten_goc)[0]
if ten.startswith("Q_M"):
    dung = ten[2:]
    so_dung = sum(r["ma_nguoi"] == dung for r in kq)
    (st.success if kq and kq[0]["ma_nguoi"] == dung else st.warning)(
        f"Người thật của file này là **{dung}**. Top-1 là {kq[0]['ma_nguoi']}; "
        f"{so_dung}/5 kết quả đúng người.")
elif ten.startswith("Q_U"):
    st.info("Người nói của file này KHÔNG có trong CSDL, nên kết quả là những giọng gần nhất chứ không có kết quả đúng.")

with st.expander("Xem chi tiết: vector đặc trưng và câu truy vấn"):
    st.dataframe(pd.DataFrame({"Đặc trưng": tk.FEATURES, "Giá trị thô": x.round(4), "z-score": z.round(4)}),
                 hide_index=True, height=300)
    if loai == "postgres":
        st.code(tk.SQL_TOP5, language="sql")

# ---------------------------------------------------------------- Thêm file vào CSDL
with st.expander("➕ Thêm file này vào CSDL làm file mẫu"):
    st.write("File đã tiền xử lý được lưu lại, vector z (dùng đúng mean/std cũ) được ghi vào CSDL. "
             "Lần tìm sau sẽ thấy file này.")
    ma_nguoi = st.text_input("Mã người nói (ví dụ M300 cho người mới, hoặc M001 nếu là người đã có)", key="ma_nguoi")
    if st.button("Thêm vào CSDL", disabled=not ma_nguoi.strip()):
        try:
            ten_moi = nguon.them(wav, x, ma_nguoi.strip())
        except Exception as e:
            st.error(f"Không thêm được: {e}")
        else:
            st.session_state.lan_nap += 1
            lay_nguon.clear()
            st.success(f"Đã thêm {ten_moi} của người {ma_nguoi.strip()}. Lần tìm tiếp theo sẽ có file này.")
