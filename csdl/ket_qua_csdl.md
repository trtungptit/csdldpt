# Kết quả kiểm tra CSDL (nội dung 3)

## 1. Số bản ghi

| Bảng | Số dòng |
|---|---|
| nguoi_noi | 280 |
| file_am_thanh | 1328 |
| dac_trung | 1328 |
| danh_muc_dac_trung | 70 |
| cum | 36 |

| Vai trò | Trạng thái | Số file |
|---|---|---|
| csdl | ok | 1289 |
| truy_van_chua_co | ok | 20 |
| truy_van_da_co | ok | 19 |

Số người có file trong CSDL: 260

## 2. Kiểm tra chuẩn hoá z-score trên các file CSDL

Trung bình của 70 cột: lệch khỏi 0 nhiều nhất 2.2e-09
Độ lệch chuẩn của 70 cột: lệch khỏi 1 nhiều nhất 4.1e-09

## 3. Bản ghi mẫu: M0001.wav

Người nói M001, vai trò csdl, dài 3.264 giây, câu đọc: Old Mr. Wardle foamed with rage and excitement.

| Đặc trưng | Giá trị gốc | z-score |
|---|---|---|
| pitch_mean | 88.0472 | -1.4337 |
| pitch_std | 7.2608 | -1.5841 |
| zcr_mean | 0.1473 | 0.0439 |
| zcr_std | 0.1405 | -0.2943 |
| centroid_mean | 1505.8495 | -0.1407 |
| centroid_std | 1072.6471 | -0.3454 |
| rolloff_mean | 2628.9753 | -0.0926 |
| rolloff_std | 1559.3380 | -0.5552 |
| bandwidth_mean | 1231.5121 | -0.2444 |
| bandwidth_std | 396.4557 | -0.5041 |
| ... (60 cột nhóm C) | | |

## 4. Top 5 của M0001.wav tính bằng SQL trong PostgreSQL

Thời gian: 42 ms

| Hạng | File | Người | Cosine |
|---|---|---|---|
| 1 | M0004.wav | M001 | 0.7695 |
| 2 | M0003.wav | M001 | 0.7291 |
| 3 | M0002.wav | M001 | 0.6415 |
| 4 | M0881.wav | M178 | 0.5404 |
| 5 | M0879.wav | M178 | 0.5093 |

## 5. So sánh duyệt hết và chỉ mục K-means (mỗi file CSDL làm truy vấn, so với các file còn lại)

Số cụm K = 36.

| Cách tìm | Số file phải so (trung bình) | Thời gian / truy vấn (ms) | Top-1 đúng người | Precision@5 | Top 5 trùng với duyệt hết |
|---|---|---|---|---|---|
| Duyệt hết | 1288 | 0.038 | 74.6% | 44.9% | 100% |
| K-means, tìm trong 1 cụm gần nhất | 49 | 0.060 | 60.0% | 30.5% | 55.6% |
| K-means, tìm trong 2 cụm gần nhất | 95 | 0.083 | 68.0% | 36.3% | 74.5% |
| K-means, tìm trong 3 cụm gần nhất | 139 | 0.103 | 70.4% | 38.7% | 83.0% |
| K-means, tìm trong 5 cụm gần nhất | 219 | 0.108 | 72.4% | 41.3% | 91.0% |

Ghi chú: với 1289 file, duyệt hết chỉ mất phần trăm mili giây mỗi truy vấn. K-means phải so thêm với các tâm cụm và lọc ứng viên, nên ở cỡ dữ liệu này không nhanh hơn, mà còn mất một phần file đúng. Thời gian đo bằng Python/NumPy, số tuyệt đối thay đổi theo máy.
