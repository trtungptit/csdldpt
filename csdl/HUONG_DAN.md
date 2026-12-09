# Hướng dẫn tạo CSDL PostgreSQL (nội dung 3)

## 1. Cài đặt (làm một lần)

1. Tải PostgreSQL bản Windows tại https://www.postgresql.org/download/windows/ (bấm "Download the installer").
2. Chạy bộ cài, để mặc định. Khi được hỏi **mật khẩu cho user postgres**, đặt một mật khẩu và ghi lại. Cổng để 5432. Bộ cài có kèm **pgAdmin** (giao diện xem bảng).
3. Cài thư viện Python:
   `pip install psycopg2-binary numpy librosa soundfile`

## 2. Đặt thư mục

Chép cả thư mục `csdl` vào `D:\TaiLieu\Dataset\fIle_TiengAnh_DanOng\`, nằm cạnh `pipeline` và `dataset_v2`:

```
fIle_TiengAnh_DanOng\
    dataset_v2\            file WAV + metadata.csv
    pipeline\              code trích đặc trưng, ket_qua\bang\features_raw.csv
    csdl\                  <- thư mục này
```

## 3. Chạy

Mở Command Prompt:

```
cd D:\TaiLieu\Dataset\fIle_TiengAnh_DanOng\csdl
set PGPASSWORD=mat_khau_cua_ban
python tao_csdl.py
python kiem_tra_csdl.py
```

- `tao_csdl.py`: tạo database `giong_noi`, 5 bảng, nạp 1289 file CSDL + 39 file truy vấn + các file lỗi. Mất vài giây vì đọc lại `features_raw.csv`.
  - Thêm `--trich-lai` để trích lại đặc trưng từ file WAV (10–20 phút), dùng khi muốn chứng minh công cụ trích chạy được từ đầu.
  - Chạy lại lệnh này sẽ xoá và tạo lại toàn bộ bảng.
- `kiem_tra_csdl.py`: đếm bản ghi, kiểm tra z-score, in một bản ghi mẫu, chạy top 5 bằng SQL, so sánh duyệt hết với K-means. Ghi kết quả vào `ket_qua_csdl.md` để chép vào báo cáo.
- Kết quả đúng: top-1 đúng người **74,5%**, precision@5 **45,0%**, khớp Bảng 6.2 của báo cáo.

Thêm hoặc xoá một file:

```
python them_xoa_file.py them D:\duong\dan\file_moi.mp3 --nguoi M300
python them_xoa_file.py xoa M300_01.wav
```

## 4. Xem bảng trong pgAdmin

Mở pgAdmin, nhập mật khẩu, vào Servers > PostgreSQL > Databases > giong_noi > Schemas > public > Tables. Bấm chuột phải vào bảng > View/Edit Data để xem. Chụp màn hình các bảng này cho báo cáo mục 3.3 và 3.7.

Vài câu SQL để chụp (mở Query Tool):

```sql
-- Số file theo vai trò
SELECT vai_tro, trang_thai, COUNT(*) FROM file_am_thanh GROUP BY 1, 2;

-- 5 file của người M001 và F0 trung bình
SELECT f.ten_file, d.pitch_mean, d.centroid_mean
FROM file_am_thanh f JOIN dac_trung d USING (ma_file)
WHERE f.ma_nguoi = 'M001';

-- mean/std của 10 đặc trưng đầu (thay cho scaler.json)
SELECT stt, ten, nhom, trung_binh, do_lech_chuan FROM danh_muc_dac_trung ORDER BY stt LIMIT 10;
```

## 5. Các file trong thư mục

| File | Việc |
|---|---|
| `schema.sql` | Lược đồ 5 bảng |
| `chung.py` | Kết nối CSDL, tên 70 đặc trưng, K-means |
| `tao_csdl.py` | Tạo bảng và nạp dữ liệu |
| `kiem_tra_csdl.py` | Kiểm tra và so sánh cách tìm |
| `them_xoa_file.py` | Thêm, xoá một file |
| `ket_qua_csdl.md` | Kết quả kiểm tra (bản chạy thử trên features_raw.csv của nhóm) |
