-- Lược đồ CSDL giọng nói đàn ông (nội dung 3), PostgreSQL
-- Chạy lại file này sẽ XOÁ và tạo lại toàn bộ bảng.

DROP TABLE IF EXISTS dac_trung, cum, file_am_thanh, nguoi_noi, danh_muc_dac_trung CASCADE;

-- 1. Người nói: siêu dữ liệu lấy từ nhãn Common Voice
CREATE TABLE nguoi_noi (
    ma_nguoi      TEXT PRIMARY KEY,          -- M001..M260 (trong CSDL), U001..U020 (chỉ có file truy vấn)
    client_id     TEXT,                      -- mã ẩn danh gốc của Common Voice
    gioi_tinh     TEXT,
    do_tuoi       TEXT,
    giong_vung    TEXT,
    co_trong_csdl BOOLEAN NOT NULL DEFAULT TRUE
);

-- 2. File âm thanh: mỗi file một dòng, kể cả file truy vấn và file lỗi
CREATE TABLE file_am_thanh (
    ma_file       SERIAL PRIMARY KEY,
    ten_file      TEXT NOT NULL UNIQUE,
    ma_nguoi      TEXT REFERENCES nguoi_noi(ma_nguoi),
    vai_tro       TEXT NOT NULL CHECK (vai_tro IN ('csdl', 'truy_van_da_co', 'truy_van_chua_co')),
    duong_dan     TEXT,                      -- đường dẫn tương đối tới file WAV đã tiền xử lý
    clip_goc      TEXT,                      -- tên clip MP3 gốc trong Common Voice
    cau_doc       TEXT,                      -- câu người đó đọc
    thoi_luong_s  REAL,
    tan_so_mau    INTEGER DEFAULT 16000,
    trang_thai    TEXT NOT NULL DEFAULT 'ok' CHECK (trang_thai IN ('ok', 'loi')),
    ghi_chu       TEXT,
    ngay_nhap     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX idx_file_nguoi  ON file_am_thanh(ma_nguoi);
CREATE INDEX idx_file_vaitro ON file_am_thanh(vai_tro);

-- 3. Danh mục 70 đặc trưng, kèm trung bình và độ lệch chuẩn dùng cho z-score
CREATE TABLE danh_muc_dac_trung (
    stt            INTEGER PRIMARY KEY CHECK (stt BETWEEN 1 AND 70),
    ten            TEXT NOT NULL UNIQUE,
    nhom           CHAR(1) NOT NULL CHECK (nhom IN ('A', 'B', 'C')),
    y_nghia        TEXT,
    don_vi         TEXT,
    trung_binh     DOUBLE PRECISION,         -- mean trên 1289 file CSDL
    do_lech_chuan  DOUBLE PRECISION          -- std trên 1289 file CSDL
);

-- 4. Chỉ mục phân cụm K-means (bài 8): tâm của từng cụm
CREATE TABLE cum (
    ma_cum   INTEGER PRIMARY KEY,
    tam      REAL[] NOT NULL,                -- vector 70 số, độ dài 1
    so_file  INTEGER NOT NULL DEFAULT 0
);

-- 5. Đặc trưng của từng file
CREATE TABLE dac_trung (
    ma_file  INTEGER PRIMARY KEY REFERENCES file_am_thanh(ma_file) ON DELETE CASCADE,
    -- Nhóm A (4)
    pitch_mean DOUBLE PRECISION, pitch_std DOUBLE PRECISION,
    zcr_mean DOUBLE PRECISION, zcr_std DOUBLE PRECISION,
    -- Nhóm B (6)
    centroid_mean DOUBLE PRECISION, centroid_std DOUBLE PRECISION,
    rolloff_mean DOUBLE PRECISION, rolloff_std DOUBLE PRECISION,
    bandwidth_mean DOUBLE PRECISION, bandwidth_std DOUBLE PRECISION,
    -- Nhóm C (60)
    mfcc_mean_1 DOUBLE PRECISION, mfcc_mean_2 DOUBLE PRECISION, mfcc_mean_3 DOUBLE PRECISION, mfcc_mean_4 DOUBLE PRECISION,
    mfcc_mean_5 DOUBLE PRECISION, mfcc_mean_6 DOUBLE PRECISION, mfcc_mean_7 DOUBLE PRECISION, mfcc_mean_8 DOUBLE PRECISION,
    mfcc_mean_9 DOUBLE PRECISION, mfcc_mean_10 DOUBLE PRECISION, mfcc_mean_11 DOUBLE PRECISION, mfcc_mean_12 DOUBLE PRECISION,
    mfcc_mean_13 DOUBLE PRECISION, mfcc_mean_14 DOUBLE PRECISION, mfcc_mean_15 DOUBLE PRECISION, mfcc_mean_16 DOUBLE PRECISION,
    mfcc_mean_17 DOUBLE PRECISION, mfcc_mean_18 DOUBLE PRECISION, mfcc_mean_19 DOUBLE PRECISION, mfcc_mean_20 DOUBLE PRECISION,
    mfcc_std_1 DOUBLE PRECISION, mfcc_std_2 DOUBLE PRECISION, mfcc_std_3 DOUBLE PRECISION, mfcc_std_4 DOUBLE PRECISION,
    mfcc_std_5 DOUBLE PRECISION, mfcc_std_6 DOUBLE PRECISION, mfcc_std_7 DOUBLE PRECISION, mfcc_std_8 DOUBLE PRECISION,
    mfcc_std_9 DOUBLE PRECISION, mfcc_std_10 DOUBLE PRECISION, mfcc_std_11 DOUBLE PRECISION, mfcc_std_12 DOUBLE PRECISION,
    mfcc_std_13 DOUBLE PRECISION, mfcc_std_14 DOUBLE PRECISION, mfcc_std_15 DOUBLE PRECISION, mfcc_std_16 DOUBLE PRECISION,
    mfcc_std_17 DOUBLE PRECISION, mfcc_std_18 DOUBLE PRECISION, mfcc_std_19 DOUBLE PRECISION, mfcc_std_20 DOUBLE PRECISION,
    dmfcc_std_1 DOUBLE PRECISION, dmfcc_std_2 DOUBLE PRECISION, dmfcc_std_3 DOUBLE PRECISION, dmfcc_std_4 DOUBLE PRECISION,
    dmfcc_std_5 DOUBLE PRECISION, dmfcc_std_6 DOUBLE PRECISION, dmfcc_std_7 DOUBLE PRECISION, dmfcc_std_8 DOUBLE PRECISION,
    dmfcc_std_9 DOUBLE PRECISION, dmfcc_std_10 DOUBLE PRECISION, dmfcc_std_11 DOUBLE PRECISION, dmfcc_std_12 DOUBLE PRECISION,
    dmfcc_std_13 DOUBLE PRECISION, dmfcc_std_14 DOUBLE PRECISION, dmfcc_std_15 DOUBLE PRECISION, dmfcc_std_16 DOUBLE PRECISION,
    dmfcc_std_17 DOUBLE PRECISION, dmfcc_std_18 DOUBLE PRECISION, dmfcc_std_19 DOUBLE PRECISION, dmfcc_std_20 DOUBLE PRECISION,
    -- Vector đã chuẩn hoá z-score (70 số), dùng để so sánh cosine
    vec_z    REAL[] NOT NULL CHECK (array_length(vec_z, 1) = 70),
    do_dai_z REAL NOT NULL,                  -- độ dài vector z, để tính cosine nhanh
    ma_cum   INTEGER REFERENCES cum(ma_cum)
);
CREATE INDEX idx_dactrung_cum ON dac_trung(ma_cum);
