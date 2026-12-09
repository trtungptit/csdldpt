# Kết quả Nội dung 1 và 2

Tạo lúc 22/10/2026 12:08. Hình nằm trong thư mục `hinh/`.



## Bước 1. Lọc dữ liệu từ Common Voice

| buoc | so_luong |
| --- | --- |
| Tất cả clip trong train/dev/test.tsv | 295808 |
| Giới tính ghi là nam | 295808 |
| Được xác nhận đọc đúng (up_votes > down_votes) | 295808 |
| Số người nói nam (client_id khác nhau) | 5705 |
| Người nói có từ 8 clip trở lên | 3736 |
| Clip bị loại vì ngắn hơn 3 giây sau khi bỏ lặng | 1793 |
| Clip bị loại vì lỗi đọc file | 0 |
| File trong CSDL | 1300 |
| Người nói trong CSDL | 260 |
| File truy vấn, người đã có trong CSDL | 20 |
| File truy vấn, người chưa có trong CSDL | 20 |



## Nội dung 1. Bộ dữ liệu



### Bảng 1. Thống kê tổng quan

| muc | gia_tri |
| --- | --- |
| Nguồn | Mozilla Common Voice, tiếng Anh |
| Số file trong CSDL | 1300 |
| Số người nói | 260 |
| Số file mỗi người | 5–5 |
| File truy vấn (người đã có / chưa có) | 20 / 20 |
| Định dạng | WAV, PCM 16 bit, mono |
| Tần số lấy mẫu | 16000 Hz |
| Độ dài nhỏ nhất / trung bình / lớn nhất (s) | 3.01 / 4.06 / 5.00 |
| Tổng thời lượng | 88.0 phút |
| Số người nói trong một file | 1 |



### Bảng 2. Giọng vùng miền (đếm theo người nói)

| giong_vung | so_nguoi |
| --- | --- |
| United States English | 260 |



### Bảng 3. Độ tuổi (đếm theo người nói)

| do_tuoi | so_nguoi |
| --- | --- |
| Dưới 20 | 38 |
| 20–29 | 106 |
| 30–39 | 62 |
| 40–49 | 26 |
| 50–59 | 19 |
| 60–69 | 7 |
| 70–79 | 2 |



### Bảng 4. Đặc điểm âm học của các file trong CSDL

Hai cột cuối: độ lệch chuẩn trung bình giữa các file của CÙNG một người, và độ lệch chuẩn giữa trung bình của CÁC người khác nhau.

| dac_trung | nho_nhat | p5 | trung_vi | trung_binh | p95 | lon_nhat | do_lech_chuan | lech_trong_cung_nguoi | lech_giua_cac_nguoi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F0 trung bình (Hz) | 60.0978 | 91.2004 | 120.5572 | 123.5768 | 173.6692 | 271.6324 | 26.6595 | 8.6487 | 24.4426 |
| Độ lệch chuẩn F0 (Hz) | 0.3199 | 7.1081 | 17.355 | 19.2575 | 38.877 | 75.4922 | 10.0748 | 5.8373 | 7.9035 |
| Trọng tâm phổ (Hz) | 532.5026 | 943.9651 | 1537.081 | 1565.0218 | 2272.6479 | 4178.2177 | 420.4697 | 219.0538 | 373.1506 |
| Rolloff 85% (Hz) | 776.4495 | 1636.5069 | 2656.8561 | 2692.1568 | 3844.9068 | 5879.5927 | 682.0827 | 329.0232 | 615.7433 |
| ZCR trung bình | 0.0249 | 0.0711 | 0.1418 | 0.145 | 0.2319 | 0.4773 | 0.0507 | 0.0284 | 0.0439 |
| Tỉ lệ năng lượng dưới 4 kHz | 0.0137 | 0.8262 | 0.9836 | 0.9566 | 0.9992 | 1.0 | 0.0808 | 0.0268 | 0.0766 |



### Tỉ lệ file có F0 trung bình trong dải 85–180 Hz

| ty_le_file_co_F0_TB_trong_85_180Hz |
| --- |
| 0.9418 |



### Ví dụ dùng cho hình h06 và h07

| vi_du | file | speaker | pitch_mean | centroid_mean |
| --- | --- | --- | --- | --- |
| cung_nguoi | M0611.wav | M124 | 108.7 | 1079 |
| cung_nguoi | M0612.wav | M124 | 106.2 | 1236 |
| khac_nguoi | M0865.wav | M175 | 71.8 | 2070 |
| khac_nguoi | M0676.wav | M137 | 246.9 | 1959 |



## Nội dung 2. Bộ đặc trưng



### Bảng 5. Giá trị thông tin theo nhóm (F-ratio)

F-ratio = phương sai giữa các người nói / phương sai trong cùng một người nói. Càng lớn càng phân biệt người tốt.

| nhom | so_chieu | f_ratio_trung_binh | f_ratio_cao_nhat | dac_trung_tot_nhat | so_dac_trung_trong_top20 |
| --- | --- | --- | --- | --- | --- |
| Nhóm A: cao độ, thời gian | 4 | 2.128 | 4.072 | pitch_mean | 1 |
| Nhóm B: phổ | 6 | 2.449 | 4.378 | bandwidth_mean | 3 |
| Nhóm C: MFCC | 60 | 1.679 | 4.083 | mfcc_mean_2 | 16 |



### Bảng 6. F-ratio của 70 đặc trưng

| hang | dac_trung | nhom | f_ratio |
| --- | --- | --- | --- |
| 1 | bandwidth_mean | B | 4.378 |
| 2 | mfcc_mean_2 | C | 4.083 |
| 3 | pitch_mean | A | 4.072 |
| 4 | mfcc_mean_1 | C | 3.512 |
| 5 | mfcc_mean_9 | C | 3.066 |
| 6 | rolloff_mean | B | 3.004 |
| 7 | mfcc_mean_4 | C | 2.915 |
| 8 | mfcc_mean_5 | C | 2.677 |
| 9 | mfcc_mean_6 | C | 2.64 |
| 10 | mfcc_mean_14 | C | 2.578 |
| 11 | mfcc_mean_8 | C | 2.571 |
| 12 | mfcc_mean_7 | C | 2.498 |
| 13 | centroid_mean | B | 2.464 |
| 14 | mfcc_mean_3 | C | 2.342 |
| 15 | mfcc_mean_11 | C | 2.311 |
| 16 | mfcc_mean_12 | C | 2.309 |
| 17 | mfcc_mean_10 | C | 2.28 |
| 18 | dmfcc_std_2 | C | 2.242 |
| 19 | mfcc_mean_13 | C | 2.242 |
| 20 | mfcc_std_2 | C | 2.223 |
| 21 | zcr_mean | A | 1.992 |
| 22 | mfcc_mean_19 | C | 1.869 |
| 23 | bandwidth_std | B | 1.827 |
| 24 | mfcc_mean_15 | C | 1.758 |
| 25 | mfcc_std_1 | C | 1.749 |
| 26 | rolloff_std | B | 1.732 |
| 27 | mfcc_mean_17 | C | 1.707 |
| 28 | mfcc_std_18 | C | 1.633 |
| 29 | mfcc_mean_16 | C | 1.616 |
| 30 | dmfcc_std_1 | C | 1.6 |
| 31 | mfcc_std_19 | C | 1.599 |
| 32 | dmfcc_std_5 | C | 1.576 |
| 33 | mfcc_mean_18 | C | 1.525 |
| 34 | mfcc_std_5 | C | 1.511 |
| 35 | dmfcc_std_4 | C | 1.5 |
| 36 | dmfcc_std_3 | C | 1.492 |
| 37 | mfcc_std_20 | C | 1.452 |
| 38 | dmfcc_std_7 | C | 1.437 |
| 39 | mfcc_std_17 | C | 1.36 |
| 40 | dmfcc_std_6 | C | 1.344 |
| 41 | mfcc_mean_20 | C | 1.343 |
| 42 | dmfcc_std_18 | C | 1.337 |
| 43 | dmfcc_std_9 | C | 1.316 |
| 44 | mfcc_std_9 | C | 1.311 |
| 45 | centroid_std | B | 1.286 |
| 46 | mfcc_std_7 | C | 1.284 |
| 47 | dmfcc_std_8 | C | 1.246 |
| 48 | pitch_std | A | 1.246 |
| 49 | dmfcc_std_19 | C | 1.245 |
| 50 | mfcc_std_3 | C | 1.212 |
| 51 | dmfcc_std_17 | C | 1.204 |
| 52 | dmfcc_std_15 | C | 1.201 |
| 53 | zcr_std | A | 1.201 |
| 54 | mfcc_std_6 | C | 1.184 |
| 55 | dmfcc_std_20 | C | 1.174 |
| 56 | mfcc_std_11 | C | 1.168 |
| 57 | mfcc_std_16 | C | 1.16 |
| 58 | mfcc_std_12 | C | 1.158 |
| 59 | mfcc_std_15 | C | 1.154 |
| 60 | mfcc_std_14 | C | 1.149 |
| 61 | dmfcc_std_14 | C | 1.145 |
| 62 | dmfcc_std_10 | C | 1.142 |
| 63 | dmfcc_std_11 | C | 1.098 |
| 64 | mfcc_std_8 | C | 1.095 |
| 65 | mfcc_std_10 | C | 1.081 |
| 66 | dmfcc_std_12 | C | 1.081 |
| 67 | dmfcc_std_16 | C | 1.07 |
| 68 | mfcc_std_13 | C | 1.022 |
| 69 | dmfcc_std_13 | C | 0.988 |
| 70 | mfcc_std_4 | C | 0.984 |



### Bảng 7. Các cặp đặc trưng tương quan cao nhất

| dac_trung_1 | dac_trung_2 | he_so_tuong_quan |
| --- | --- | --- |
| zcr_std | centroid_std | 0.977 |
| zcr_mean | centroid_mean | 0.965 |
| centroid_mean | rolloff_mean | 0.963 |
| rolloff_mean | mfcc_mean_1 | -0.918 |
| centroid_mean | mfcc_mean_1 | -0.895 |
| mfcc_std_1 | dmfcc_std_1 | 0.874 |
| zcr_mean | rolloff_mean | 0.873 |
| centroid_std | rolloff_std | 0.872 |
| bandwidth_mean | mfcc_mean_1 | -0.866 |
| mfcc_std_2 | dmfcc_std_2 | 0.862 |
| mfcc_std_19 | dmfcc_std_19 | 0.851 |
| mfcc_std_20 | dmfcc_std_20 | 0.85 |
| mfcc_std_5 | dmfcc_std_5 | 0.846 |
| mfcc_std_15 | dmfcc_std_15 | 0.844 |
| mfcc_std_18 | dmfcc_std_18 | 0.844 |



### Bảng 8. Tỉ trọng độ lớn (%) của từng nhóm trong vector

Cho thấy trước khi chuẩn hoá, nhóm nào chiếm phần lớn độ dài vector và vì thế quyết định phép so sánh.

| truong_hop | Nhóm A: cao độ, thời gian | Nhóm B: phổ | Nhóm C: MFCC | rolloff_va_centroid_mean |
| --- | --- | --- | --- | --- |
| Chưa chuẩn hoá | 0.1 | 99.87 | 0.04 | 61.02 |
| Sau z-score | 5.71 | 8.57 | 85.71 | 2.86 |



### Bảng 9. So sánh các bộ đặc trưng (mỗi file tìm 5 file gần nhất trong 990 file còn lại)

top1_dung_nguoi: file gần nhất là cùng người. recall_4_file_con_lai: tỉ lệ trong 4 file còn lại của cùng người được tìm thấy trong top 5.

| bo_dac_trung | top1_dung_nguoi | so_file_cung_nguoi_trong_top5 | precision_at_5 | recall_4_file_con_lai |
| --- | --- | --- | --- | --- |
| Chỉ nhóm A (4 chiều) | 0.0613 | 0.251 | 0.0501 | 0.0631 |
| Chỉ nhóm B (6 chiều) | 0.0768 | 0.285 | 0.0571 | 0.0732 |
| Nhóm A + B (10 chiều) | 0.1691 | 0.531 | 0.1061 | 0.1343 |
| Chỉ nhóm C, MFCC (60 chiều) | 0.7393 | 2.229 | 0.4458 | 0.5614 |
| Đủ 70 chiều, chuẩn hoá z-score, Cosine | 0.7448 | 2.25 | 0.45 | 0.5671 |
| Đủ 70 chiều, chuẩn hoá z-score, Euclidean | 0.7634 | 2.198 | 0.4396 | 0.5539 |
| Đủ 70 chiều, KHÔNG chuẩn hoá, Cosine | 0.1071 | 0.321 | 0.0642 | 0.0819 |



### Bảng 10. Ví dụ tính độ tương đồng

| cap | file_1 | file_2 | cosine_chua_chuan_hoa | cosine_sau_z_score | euclid_sau_z_score |
| --- | --- | --- | --- | --- | --- |
| Cùng người | M0001.wav | M0002.wav | 0.9982 | 0.643 | 5.68 |
| Khác người | M0001.wav | M0422.wav | 0.9941 | 0.0265 | 11.45 |



### Bảng 11. Giá trị đặc trưng của 3 file trong ví dụ (thô và sau z-score)

| dac_trung | M0001.wav (thô) | M0002.wav (thô) | M0422.wav (thô) | M0001.wav (z) | M0002.wav (z) | M0422.wav (z) |
| --- | --- | --- | --- | --- | --- | --- |
| pitch_mean | 86.5859 | 92.1247 | 101.8113 | -1.388 | -1.18 | -0.816 |
| zcr_mean | 0.1472 | 0.1477 | 0.1967 | 0.043 | 0.052 | 1.018 |
| centroid_mean | 1505.8495 | 1478.8232 | 1917.3847 | -0.141 | -0.205 | 0.838 |
| rolloff_mean | 2628.9753 | 2458.75 | 3044.4712 | -0.093 | -0.342 | 0.517 |
| mfcc_mean_1 | 12.2071 | 13.1592 | 15.4274 | -0.319 | -0.271 | -0.158 |
| mfcc_mean_2 | -7.2951 | -4.8785 | -20.6829 | -0.003 | 0.175 | -0.989 |
| mfcc_std_1 | 48.0298 | 50.1803 | 65.0998 | 0.25 | 0.464 | 1.951 |
| dmfcc_std_1 | 8.6459 | 8.2241 | 11.1676 | 0.706 | 0.456 | 2.202 |



## Lỗi khi trích đặc trưng

Các file này bị loại khỏi bảng đặc trưng.

| file_name | loi |
| --- | --- |
| M011_03.wav | không đủ khung hữu thanh để đo F0 |
| M011_05.wav | không đủ khung hữu thanh để đo F0 |
| Q_M011.wav | không đủ khung hữu thanh để đo F0 |
| M057_04.wav | không đủ khung hữu thanh để đo F0 |
| M118_01.wav | không đủ khung hữu thanh để đo F0 |
| M123_03.wav | không đủ khung hữu thanh để đo F0 |
| M150_02.wav | không đủ khung hữu thanh để đo F0 |
| M175_01.wav | không đủ khung hữu thanh để đo F0 |
| M175_04.wav | không đủ khung hữu thanh để đo F0 |
| M179_03.wav | không đủ khung hữu thanh để đo F0 |
| M223_03.wav | không đủ khung hữu thanh để đo F0 |
| M256_04.wav | không đủ khung hữu thanh để đo F0 |



## Danh sách hình

- `hinh/h01_phan_bo_do_dai.png`

- `hinh/h02_phan_bo_f0.png`

- `hinh/h03_phan_bo_trong_tam_pho.png`

- `hinh/h04_pho_trung_binh.png`

- `hinh/h05_f0_theo_nguoi.png`

- `hinh/h06_vi_du_cung_nguoi.png`

- `hinh/h07_vi_du_khac_nguoi.png`

- `hinh/h08_f_ratio_top20.png`

- `hinh/h09_f_ratio_theo_nhom.png`

- `hinh/h10_tuong_quan.png`

- `hinh/h11_so_sanh_bo_dac_trung.png`

- `hinh/h12_mfcc_mot_file.png`

- `hinh/h13_dac_trung_pho_mot_file.png`
