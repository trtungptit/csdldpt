# Cách chạy pipeline Nội dung 1 và 2

Thư mục `pipeline` phải nằm trong `fIle_TiengAnh_DanOng`, cạnh `clips/` và `train.tsv`.

1. Mở Command Prompt hoặc PowerShell, vào thư mục:
   `cd D:\TaiLieu\Dataset\fIle_TiengAnh_DanOng\pipeline`
2. Cài thư viện (nếu chưa có): `pip install librosa soundfile numpy matplotlib`
3. Chạy một lệnh duy nhất: `python run_all.py`

Thời gian ước tính 10–20 phút, tuỳ máy. Lâu nhất là bước đo F0 (pYIN) cho 1040 file.
Nếu bước trích đặc trưng báo lỗi liên quan đến tiến trình (process), chạy lại bằng `python run_all.py --jobs 1`.

## Kết quả nằm ở đâu

- `..\dataset_v2\`: 1000 file CSDL (200 người × 5 file), `queries\` 40 file truy vấn, `metadata.csv`.
- `ket_qua\KET_QUA.md`: tất cả bảng số liệu cho báo cáo, gom trong một file.
- `ket_qua\bang\`: từng bảng dạng CSV (mở bằng Excel), kèm `features_raw.csv`, `features_z.csv`, `scaler.json`.
- `ket_qua\hinh\`: 13 hình h01–h13 để chèn vào báo cáo.

## Mỗi file làm gì

| File | Bước | Người phụ trách |
| --- | --- | --- |
| `audio_config.py` | Cấu hình chung: 16 kHz, khung 25 ms, bước 10 ms, F0 60–300 Hz | Cả nhóm |
| `preprocess_v2.py` | Bước 1: lọc giọng nam, tạo `dataset_v2` và `metadata.csv` | C |
| `features_time.py` | Module A: F0 (pYIN), ZCR | A |
| `features_spectral.py` | Module B: Centroid, Rolloff, Bandwidth | B |
| `features_mfcc.py` | Module C: MFCC c1–c20, Delta-MFCC | C |
| `extract_features.py` | Bước 3: ghép 70 chiều, chuẩn hoá z-score | C |
| `stats_dataset.py` | Bước 4: bảng và hình cho Nội dung 1 | C |
| `analyze_features.py` | Bước 5: F-ratio, tương quan, so sánh bộ đặc trưng, ví dụ Cosine | C |
| `write_summary.py` | Gom bảng thành `KET_QUA.md` | C |
| `run_all.py` | Chạy tất cả theo thứ tự | C |
