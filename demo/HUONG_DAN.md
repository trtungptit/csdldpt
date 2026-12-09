# Hướng dẫn chạy Demo tìm 5 giọng nói giống nhất (nội dung 5)

## 1. Đặt thư mục

Thư mục `demo` nằm trong `D:\TaiLieu\Dataset\fIle_TiengAnh_DanOng\`, cạnh `pipeline`, `csdl` và `dataset_v2`:

```
fIle_TiengAnh_DanOng\
    dataset_v2\     1289 file WAV của CSDL, queries\ (39 file truy vấn), metadata.csv
    pipeline\       code trích đặc trưng; ket_qua\bang\features_z.csv và scaler.json
    csdl\           code CSDL PostgreSQL
    demo\           <- thư mục này
```

## 2. Cài thư viện (làm một lần)

Mở Command Prompt:

```
cd D:\TaiLieu\Dataset\fIle_TiengAnh_DanOng\demo
pip install -r requirements.txt
```

## 3. Chạy

Bấm đúp vào `chay_demo.bat`, hoặc gõ trong Command Prompt:

```
cd D:\TaiLieu\Dataset\fIle_TiengAnh_DanOng\demo
python -m streamlit run app.py
```

Trình duyệt tự mở trang `http://localhost:8501`. Muốn tắt: đóng cửa sổ Command Prompt (hoặc bấm Ctrl+C).
Lần đầu Streamlit có thể hỏi email: cứ bấm Enter để bỏ qua.

## 4. Cách dùng

1. **Thanh bên trái**: nhập mật khẩu user postgres. Ứng dụng đọc CSDL `giong_noi` đã tạo bằng `csdl\tao_csdl.py`. Cosine được tính bằng câu SQL (xem trong mục "Xem chi tiết").
2. **Chọn file truy vấn**: tab "Tải file lên" (WAV, MP3, FLAC, OGG, M4A; cần ít nhất 3 giây tiếng nói), hoặc tab "Chọn file truy vấn có sẵn" trong `dataset_v2\queries`.
3. **Kết quả**: bảng 5 file giống nhất, xếp giảm dần theo cosine, có mã người nói, tên file, câu đọc. Bên dưới có nút nghe từng file.
   - Với file `Q_Mxxx`: hệ thống báo người thật là ai, top-1 có đúng không và mấy kết quả đúng người.
   - Với file `Q_Uxxx`: người này không có trong CSDL, kết quả chỉ là những giọng gần nhất.
4. **Thêm file vào CSDL** (mục "➕ Thêm file này vào CSDL"): nhập mã người (ví dụ M300) rồi bấm nút.
   - Dùng đúng hàm `them()` của `csdl\them_xoa_file.py` (lưu WAV vào `dataset_v2`, gán cụm K-means, ghi 3 bảng). Muốn xoá: `python ..\csdl\them_xoa_file.py xoa M300_01.wav`.

## 5. File truy vấn được xử lý thế nào

Giống hệt lúc xây CSDL, dùng lại code của `pipeline`:

1. Tiền xử lý (`preprocess_v2.clean_clip`): mono 16 kHz, cắt khoảng lặng (top_db 30), giữ tối đa 5 giây, chuẩn hoá đỉnh 0,95, lưu WAV 16 bit.
2. Trích 70 đặc trưng (`extract_features.extract_all`): nhóm A (F0, ZCR), nhóm B (phổ), nhóm C (MFCC, Delta).
3. Chuẩn hoá z-score bằng mean/std ĐÃ LƯU của 1289 file CSDL (`scaler.json` hoặc bảng `danh_muc_dac_trung`), không tính lại.
4. Tính cosine với từng file CSDL, sắp giảm dần, lấy 5 file đầu.

Nếu tải lên chính một file đã có trong CSDL (cùng tên), file đó được bỏ qua để kết quả không có chính nó.

## 6. Chạy thử không cần giao diện

```
python tim_kiem.py ..\dataset_v2\queries\Q_M001.wav
python tim_kiem.py ..\dataset_v2\queries\Q_M001.wav --nguon postgres
```

Kết quả mong đợi với Q_M001 (đã chạy thử, hai nguồn giống nhau):

| Hạng | File | Người | Cosine |
|---|---|---|---|
| 1 | M0003.wav | M001 | 0,7227 |
| 2 | M0002.wav | M001 | 0,5593 |
| 3 | M0001.wav | M001 | 0,5444 |
| 4 | M0464.wav | M094 | 0,5205 |
| 5 | M0298.wav | M061 | 0,5047 |

(Số có thể lệch ở chữ số thứ 4 nếu phiên bản librosa khác.)

## 7. Các file

| File | Việc |
|---|---|
| `app.py` | Giao diện web (Streamlit) |
| `tim_kiem.py` | Lõi: xử lý file truy vấn, tìm top 5 trên CSV hoặc PostgreSQL, thêm file |
| `chay_demo.bat` | Bấm đúp để chạy |
| `requirements.txt` | Danh sách thư viện |

## 8. Lỗi hay gặp

- `'streamlit' is not recognized`: dùng `python -m streamlit run app.py`.
- "Không xử lý được file: không đủ khung hữu thanh để đo F0": file quá nhiễu hoặc không có giọng nói rõ.
- "File quá ngắn": cần ít nhất 3 giây tiếng nói sau khi cắt lặng.
- MP3 không đọc được: cập nhật `pip install -U soundfile librosa`.
- PostgreSQL báo sai mật khẩu hoặc không có database `giong_noi`: chạy lại `csdl\tao_csdl.py` theo `csdl\HUONG_DAN.md`.
