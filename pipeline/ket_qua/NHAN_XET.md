# Nhận xét kết quả Nội dung 1 và 2

Số liệu lấy từ lần chạy `python run_all.py` ngày 19/10/2026 (`KET_QUA.md`, các file trong `bang/`, các hình trong `hinh/`). Tên bảng (Bảng 1–11) theo đúng `KET_QUA.md`.

**Lưu ý trước khi đọc.** `metadata.csv` có đủ 1000 file CSDL. Nhưng có 9 file CSDL và 1 file truy vấn (`Q_M011.wav`) không trích được đặc trưng: mọi khung đều bị pYIN coi là vô thanh (xem mục 1.4). Vì vậy:
- Bảng 1–3 và hình h01 tính trên **1000 file / 200 người** (đọc từ metadata).
- Bảng 4, các bảng Nội dung 2 và hình h02–h13 tính trên **991 file / 200 người**. 193 người có đủ 5 file, 5 người còn 4 file, 2 người (M011, M175) còn 3 file.
- Chú thích của Bảng 9 ghi "999 file còn lại", nhưng thực tế mỗi file được so với **990** file còn lại. Cách tính recall trong code đã tự trừ đúng số file còn lại của từng người, nên con số vẫn đúng. Chỉ phần chữ trong chú thích là chưa khớp.

---

## NỘI DUNG 1. Bộ dữ liệu giọng nói đàn ông

### 1.1. Mô tả bộ dữ liệu

| Mục | Giá trị | Nguồn |
| --- | --- | --- |
| Nguồn | Mozilla Common Voice tiếng Anh, 295 808 clip trong train/dev/test.tsv | `loc_du_lieu.csv` |
| Số file CSDL | 1000 (200 người × 5 file) | Bảng 1 |
| File truy vấn | 40 (20 của người đã có trong CSDL, 20 của người chưa có) | Bảng 1 |
| Định dạng | WAV PCM 16 bit, mono, 16 000 Hz | Bảng 1 |
| Độ dài | nhỏ nhất 3,01 s, trung bình 4,06 s, lớn nhất 5,00 s; tổng 67,7 phút | Bảng 1, h01 |
| Giọng vùng | 200/200 người là "United States English" | Bảng 2 |
| Độ tuổi | dưới 20: 33; 20–29: 81; 30–39: 48; 40–49: 19; 50–59: 15; 60–69: 3; 70–79: 1 | Bảng 3 |

Quá trình lọc (`loc_du_lieu.csv`): 295 808 clip thuộc 5705 người nói. Có 3736 người có từ 8 clip trở lên, nên dư nhiều so với 200 người cần lấy. Có 1291 clip bị loại vì còn ngắn hơn 3 s sau khi bỏ khoảng lặng; không clip nào lỗi đọc file.

Nhận xét:
- **Hai bước lọc "giới tính nam" và "up_votes > down_votes" không loại clip nào** (vẫn 295 808 → 295 808 → 295 808). Mình kiểm tra lại các file TSV gốc: 100% clip ghi `male_masculine`, và 295 792/295 808 clip (99,99%) ghi giọng "United States English". Như vậy các file TSV này đã được lọc sẵn từ trước, không phải bản phát hành gốc của Common Voice. Khi viết báo cáo nên ghi rõ bước lọc thực sự diễn ra ở đâu.
- **Không có sự đa dạng về giọng vùng.** Bảng 2 chỉ có một dòng. Đây là hạn chế do dữ liệu nguồn, không phải lỗi pipeline. Mọi kết luận về "giọng nam" bên dưới thực chất là về giọng nam tiếng Anh–Mỹ.
- **Độ tuổi lệch về người trẻ.** 114/200 người (57%) dưới 30 tuổi; chỉ 4 người từ 60 tuổi trở lên. Không người nào thiếu thông tin tuổi.
- **Độ dài không đều** (h01). 188 file có độ dài đúng 5,00 s, tức là bị cắt ở mức tối đa, nên cột 5 s trên h01 cao vọt. Phần còn lại trải khá đều từ 3 đến 5 s (279 file dưới 3,5 s).

### 1.2. Các giọng nam GIỐNG nhau ở đâu

1. **Cao độ (F0) nằm trong một dải hẹp.** Trung vị F0 trung bình của các file là 121,8 Hz, trung bình 124,7 Hz. 90% file nằm trong khoảng 93,9–173,6 Hz (p5–p95, Bảng 4). **95,2%** file có F0 trung bình trong dải 85–180 Hz, dải thường được coi là điển hình của giọng nam (`ty_le_f0_85_180.csv`, h02). Phân bố có một đỉnh rõ, tập trung quanh 100–140 Hz.
2. **Năng lượng dồn ở tần số thấp.** Phổ trung bình dài hạn (h04) có đỉnh ở khoảng 100–500 Hz, sau đó giảm dần. Trung bình 95,7% năng lượng nằm dưới 4 kHz, và trung vị là 98,4% (Bảng 4, dòng "Tỉ lệ năng lượng dưới 4 kHz").
3. **Trọng tâm phổ nằm ở vùng thấp–trung.** Trung vị trọng tâm phổ là 1537 Hz; 90% file nằm trong khoảng 935–2317 Hz (Bảng 4, h03). Rolloff 85% có trung vị 2648 Hz.

### 1.3. Các giọng nam KHÁC nhau ở đâu

**Khác nhau giữa các người nói.** Dù cùng là giọng nam, F0 trung bình vẫn dao động rộng, độ lệch chuẩn giữa các người là 24,4 Hz. Hình h07 cho thấy hai thái cực: M137 có F0 khoảng 247 Hz, khoảng cách giữa các hài âm trên phổ rộng hẳn; còn M175 có F0 khoảng 72 Hz.

**So sánh độ lệch trong cùng một người với độ lệch giữa các người** (Bảng 4, hai cột cuối). Tỉ số giữa hai cột cho biết đặc trưng đó "ổn định trong người và khác biệt giữa người" đến mức nào:

| Đặc trưng | Lệch trong cùng người | Lệch giữa các người | Tỉ số giữa/trong |
| --- | --- | --- | --- |
| F0 trung bình (Hz) | 8,09 | 24,41 | **3,0** |
| Tỉ lệ năng lượng dưới 4 kHz | 0,0268 | 0,0822 | **3,1** |
| Rolloff 85% (Hz) | 336,9 | 637,9 | 1,9 |
| Trọng tâm phổ (Hz) | 224,5 | 389,6 | 1,7 |
| ZCR trung bình | 0,0292 | 0,0462 | 1,6 |
| Tỉ lệ khung hữu thanh | 0,1068 | 0,1600 | 1,5 |
| Độ lệch chuẩn F0 (Hz) | 5,74 | 8,02 | 1,4 |

- **F0 trung bình** là đặc trưng ổn định nhất trong cùng một người. Hai câu khác nhau của cùng một người chỉ lệch khoảng 8 Hz, trong khi giữa các người lệch khoảng 24 Hz. Hình h05 thể hiện rõ điều này: phần lớn 25 người có 5 chấm F0 dồn sát nhau. Ví dụ h06: hai câu của M149 có F0 là 123,8 và 129,9 Hz.
- **Đặc trưng phổ thay đổi nhiều theo nội dung câu.** Cũng trong h06, hai câu của M149 có trọng tâm phổ 1927 và 1389 Hz, chênh 538 Hz. Mức chênh này lớn hơn cả độ lệch giữa các người (389,6 Hz). Nguyên nhân là trọng tâm phổ phụ thuộc vào tỉ lệ âm xát (s, sh, f) trong câu, không chỉ vào giọng.
- **Độ lệch chuẩn F0 (ngữ điệu) phân biệt kém** (tỉ số 1,4). Ngữ điệu thay đổi theo câu nhiều hơn theo người.
- **Trái với dự đoán:** "tỉ lệ năng lượng dưới 4 kHz" phân biệt người tốt ngang F0 (tỉ số 3,1). Có lẽ đây không phải đặc điểm của giọng mà là của **thiết bị thu âm**: mỗi người trong Common Voice tự ghi bằng micro của mình, và các file của cùng một người thường dùng cùng micro, cùng phòng. Giá trị nhỏ nhất 0,0137 (năng lượng gần như toàn bộ nằm trên 4 kHz) là dấu hiệu của file nhiễu.

**Những điểm trái với dự đoán về F0** (h02, h05, h07):
- Có **39 file có F0 trung bình trên 180 Hz** và 9 file dưới 85 Hz, dù tất cả đều được ghi nhãn là nam. Có hai trường hợp khác nhau:
  - *Giọng thật sự cao, ổn định:* cả 5 file của M137 đều có F0 trong khoảng 239–247 Hz, và các hài âm trên h07 cách nhau rộng. Đây là giọng cao thật (hoặc nhãn giới tính của người này có thể sai), không phải lỗi đo.
  - *Lỗi đo F0:* M008 có 4 file với F0 81,5–94,4 Hz, riêng `M0038.wav` đo ra 271,6 Hz, gấp khoảng 3 lần (tỉ lệ hữu thanh của file này chỉ 0,14). Đây là lỗi pYIN bắt nhầm hài âm, tạo ra vạch dọc rất dài trên h05.
- **M175 không nên được gọi là "giọng trầm nhất".** Code chọn M175 vì F0 trung bình thấp nhất (61,6 / 71,8 / 90,2 Hz). Nhưng 2/5 file của người này không đo được F0. Trên h07, đường F0 chỉ xuất hiện ở khoảng 0,3 s cuối và nằm sát ngưỡng dưới 60 Hz của pYIN. Kết quả đo không đáng tin, nên khi chèn h07 vào báo cáo cần chú thích điều này.

### 1.4. Các file bị loại khi trích đặc trưng

Có 10 file lỗi, tất cả cùng một lý do: "không đủ khung hữu thanh để đo F0" (`loi_trich_dac_trung.csv`). Gồm M011_03, M011_05, Q_M011, M057_04, M118_01, M123_03, M150_02, M175_01, M175_04, M179_03.

Mình đã kiểm tra lại từng file:
- pYIN với dải 60–300 Hz cho **0 khung hữu thanh** ở cả 10 file. Xác suất hữu thanh cao nhất của từng file chỉ từ 0,06 đến 0,48.
- Nới dải lên 60–500 Hz cũng chỉ được 0–73 khung, và F0 đo được nhảy lung tung (khi ~61–90 Hz, khi ~456–500 Hz). Vậy lỗi không phải do giọng nằm ngoài dải F0.
- ZCR trung bình của các file này là 0,19–0,39, trong khi trung vị toàn bộ dữ liệu là 0,14; dải động chỉ 18–30 dB. Đây là dấu hiệu của **bản ghi nhiều nhiễu nền**.
- Một số file còn 1,4–3,0 s sau lần bỏ lặng thứ hai trong `speech_only` (ngưỡng 30 dB, khung 25 ms). Lần bỏ lặng này chặt hơn lần ở bước tiền xử lý.

Kết luận: loại các file này là đúng. Gán F0 = 0 sẽ làm sai phép so sánh, như chú thích trong `features_time.py` đã nêu.

---

## NỘI DUNG 2. Bộ đặc trưng và giá trị thông tin

### 2.1. Mỗi nhóm đặc trưng đo cái gì

Mỗi file được biểu diễn bằng một vector 71 chiều, gồm 3 nhóm:

| Nhóm | Đặc trưng | Đo cái gì |
| --- | --- | --- |
| **A** – cao độ, thời gian (5 chiều) | `pitch_mean`, `pitch_std` | F0 (pYIN, 60–300 Hz) trên các khung hữu thanh: độ cao trung bình của giọng và mức dao động ngữ điệu |
| | `voiced_ratio` | tỉ lệ khung hữu thanh (dây thanh rung) trên tổng số khung có tiếng nói |
| | `zcr_mean`, `zcr_std` | tỉ lệ tín hiệu đổi dấu trong một khung; cao ở âm xát vô thanh và ở nhiễu |
| **B** – phổ (6 chiều) | `centroid` | "trọng tâm" của phổ (Hz), cho biết giọng sáng hay tối |
| | `rolloff` | tần số mà dưới nó chứa 85% năng lượng |
| | `bandwidth` | độ trải rộng của phổ quanh trọng tâm |
| | (mỗi đặc trưng lấy mean và std theo khung) | minh hoạ theo từng khung ở h13 |
| **C** – MFCC (60 chiều) | `mfcc_mean_1..20` | hình dạng đường bao phổ trên thang Mel (40 bộ lọc), phản ánh cấu hình ống thanh quản của người nói; bỏ c0 vì c0 chủ yếu là âm lượng |
| | `mfcc_std_1..20` | mức đường bao phổ thay đổi trong câu |
| | `dmfcc_std_1..20` | mức biến động của tốc độ thay đổi MFCC (động học của phát âm); minh hoạ ở h12 |

### 2.2. Đặc trưng nào phân biệt người nói tốt nhất (F-ratio)

F-ratio = phương sai giữa trung bình của các người / phương sai trung bình trong cùng một người. Giá trị càng lớn thì đặc trưng càng phân biệt người tốt.

**Top 5** (`f_ratio.csv`, h08):

| Hạng | Đặc trưng | Nhóm | F-ratio |
| --- | --- | --- | --- |
| 1 | `pitch_mean` | A | 4,815 |
| 2 | `bandwidth_mean` | B | 4,339 |
| 3 | `mfcc_mean_2` | C | 4,241 |
| 4 | `mfcc_mean_1` | C | 3,517 |
| 5 | `mfcc_mean_9` | C | 3,411 |

**Theo nhóm** (Bảng 5, h09):

| Nhóm | Số chiều | F-ratio TB | Cao nhất | Số đặc trưng trong top 20 |
| --- | --- | --- | --- | --- |
| A | 5 | 2,259 | 4,815 (`pitch_mean`) | 2 |
| B | 6 | **2,443** | 4,339 (`bandwidth_mean`) | 3 |
| C | 60 | 1,686 | 4,241 (`mfcc_mean_2`) | 15 |

Nhận xét:
- **F0 trung bình là đặc trưng đơn lẻ tốt nhất**, đúng như dự đoán và khớp với Nội dung 1 (tỉ số giữa/trong bằng 3,0).
- **Trong nhóm C, ba nhóm con khác nhau rất xa.** F-ratio trung bình của `mfcc_mean` là 2,488, của `mfcc_std` là 1,297, của `dmfcc_std` là 1,272. 15 đặc trưng nhóm C trong top 20 gần như đều là `mfcc_mean`, chỉ có một ngoại lệ là `mfcc_std_2` ở hạng 19. Giá trị trung bình của đường bao phổ đặc trưng cho người nói; còn độ biến thiên (std, delta) phụ thuộc chủ yếu vào nội dung câu. Đứng cuối bảng là `mfcc_std_4` (0,867), `dmfcc_std_13` (0,949), `mfcc_std_13` (0,984).
- Các đặc trưng "độ lệch" của nhóm A và B cũng yếu: `pitch_std` 1,388 (hạng 41), `centroid_std` 1,28, `zcr_std` 1,223.
- Cách đọc mức F-ratio thấp: với 5 file mỗi người, một đặc trưng hoàn toàn ngẫu nhiên vẫn cho F-ratio khoảng 0,2, vì phương sai của trung bình 5 mẫu bằng 1/5 phương sai trong người. Như vậy cả 71 đặc trưng (thấp nhất 0,867) vẫn mang một ít thông tin về người nói.
- **Trái với dự đoán:** xét trung bình trên từng đặc trưng, nhóm B (2,443) và A (2,259) đứng **trên** nhóm MFCC (1,686). Vậy mà khi tìm kiếm, MFCC lại tốt hơn hẳn (mục 2.4). F-ratio đo từng chiều riêng lẻ nên không cho biết các chiều có trùng thông tin với nhau hay không; mục 2.3 giải thích điểm này.

### 2.3. Các cặp đặc trưng tương quan cao (thông tin trùng lặp)

Bảng 7, h10:

| Cặp | Hệ số tương quan |
| --- | --- |
| `zcr_std` – `centroid_std` | 0,977 |
| `zcr_mean` – `centroid_mean` | 0,968 |
| `centroid_mean` – `rolloff_mean` | 0,965 |
| `rolloff_mean` – `mfcc_mean_1` | −0,919 |
| `centroid_mean` – `mfcc_mean_1` | −0,897 |
| `zcr_mean` – `rolloff_mean` | 0,882 |
| `centroid_std` – `rolloff_std` | 0,872 |
| `bandwidth_mean` – `mfcc_mean_1` | −0,867 |
| `mfcc_std_k` – `dmfcc_std_k` (k = 1, 2, 15, 17, 18, 19, 20) | 0,843 – 0,862 |

Nhận xét:
- **ZCR, trọng tâm phổ và rolloff gần như đo cùng một thứ** (r = 0,88–0,98): đều đo lượng năng lượng ở tần số cao. `mfcc_mean_1` tương quan âm mạnh với cả ba (−0,87 đến −0,92), vì c1 mô tả độ nghiêng tổng thể của phổ. Nghĩa là 11 chiều của nhóm A + B chứa ít thông tin độc lập hơn nhiều so với con số 11.
- Mỗi `mfcc_std_k` tương quan cao với `dmfcc_std_k` cùng chỉ số (r khoảng 0,84–0,86). Trên h10, hai khối "MFCC std" và "Delta std" đều đỏ nhạt khắp nơi, nghĩa là các chiều này cùng tăng cùng giảm.
- Ngược lại, **khối `mfcc_mean` trên h10 gần như chỉ có đường chéo**: 20 hệ số gần như không tương quan với nhau, nhờ phép biến đổi DCT trong MFCC khử tương quan giữa các hệ số. Đây là lý do 60 chiều MFCC, dù F-ratio từng chiều thấp, khi gộp lại vẫn mạnh hơn nhiều so với 11 chiều A + B vốn trùng lặp nhau.

### 2.4. Bộ đặc trưng nào cho kết quả tìm kiếm tốt nhất

Cách đánh giá: với mỗi file CSDL, tìm 5 file gần nhất trong số các file còn lại, rồi đếm có bao nhiêu file cùng người (Bảng 9, h11).

| Bộ đặc trưng | Top-1 đúng người | TB số file đúng người trong top 5 | Recall |
| --- | --- | --- | --- |
| Chỉ A (5 chiều) | 8,68% | 0,349 | 8,85% |
| Chỉ B (6 chiều) | 9,69% | 0,338 | 8,70% |
| A + B (11 chiều) | 21,19% | 0,649 | 16,47% |
| Chỉ C – MFCC (60 chiều) | 77,50% | 2,351 | 59,22% |
| **71 chiều, z-score, Cosine** | 78,91% | **2,381** | **60,07%** |
| 71 chiều, z-score, Euclidean | **80,02%** | 2,321 | 58,54% |
| 71 chiều, KHÔNG chuẩn hoá, Cosine | 11,91% | 0,336 | 8,61% |

Nhận xét:
- **Tốt nhất là bộ đủ 71 chiều, chuẩn hoá z-score, đo bằng Cosine:** recall 60,07%, trung bình 2,381/5 kết quả là đúng người. Để so sánh, nếu chọn ngẫu nhiên thì chỉ khoảng 4/990, tức 0,4% số file là cùng người.
- **MFCC gánh gần như toàn bộ hiệu quả.** Riêng nhóm C đã đạt 59,22%. Thêm A + B vào chỉ tăng thêm 0,85 điểm phần trăm (lên 60,07%), và top-1 tăng từ 77,50% lên 78,91%. Mức tăng nhỏ vì A + B chỉ chiếm 11/71 chiều; sau z-score chúng chỉ chiếm 15,5% độ dài vector (7,04% + 8,45%, Bảng 8), và lại trùng thông tin với `mfcc_mean_1`.
- **Trái với dự đoán:** dùng riêng nhóm A, F0 là đặc trưng có F-ratio cao nhất nhưng recall chỉ 8,85%. Chỉ 5 con số (thực chất là 2–3 chiều độc lập, vì ZCR ≈ trọng tâm phổ) không đủ để tách 200 người.
- **Cosine hay Euclidean đều không thắng tuyệt đối.** Euclidean có top-1 cao hơn (80,02% so với 78,91%), nhưng recall thấp hơn (58,54% so với 60,07%). Chênh lệch nhỏ (khoảng 1–1,5 điểm), nên có thể chọn Cosine vì recall tốt hơn. Một cách giải thích có thể (chưa được kiểm chứng trong lần chạy này): Cosine không phụ thuộc độ dài vector, nên ít bị ảnh hưởng bởi các file có nhiều giá trị z lớn bất thường.
- **Cần thận trọng khi đọc kết quả:** một phần độ giống nhau "cùng người" có thể đến từ **cùng điều kiện thu âm**, không chỉ từ giọng. Ví dụ ở Bảng 11: hai file của M001 có `voiced_ratio` rất thấp và gần nhau (0,23 và 0,18, z = −2,19 và −2,44). Trên h12–h13, `M0001.wav` có khoảng 0,35 s đầu chỉ là nhiễu nền nhưng vẫn được giữ lại sau bước bỏ lặng. Đây là đặc điểm của buổi ghi âm, không phải của giọng. Trong Common Voice, mỗi người thường ghi tất cả câu bằng cùng một micro, nên kết quả tìm kiếm có thể cao hơn so với khi so giọng qua các thiết bị khác nhau.

### 2.5. Vì sao cần chuẩn hoá z-score

**Tỉ trọng độ lớn** (Bảng 8: phần trăm tổng bình phương của vector do mỗi nhóm đóng góp):

| Trường hợp | Nhóm A | Nhóm B | Nhóm C | Riêng `rolloff_mean` + `centroid_mean` |
| --- | --- | --- | --- | --- |
| Chưa chuẩn hoá | 0,10% | **99,87%** | 0,04% | **60,96%** |
| Sau z-score | 7,04% | 8,45% | 84,51% | 2,82% |

- Trước khi chuẩn hoá, các đặc trưng phổ có đơn vị Hz với giá trị hàng nghìn (trọng tâm phổ khoảng 1500 Hz, rolloff khoảng 2500 Hz). Trong khi đó MFCC chỉ cỡ hàng chục, ZCR khoảng 0,14, tỉ lệ hữu thanh từ 0 đến 1. Kết quả là nhóm B chiếm 99,87% độ dài vector; riêng hai đặc trưng `rolloff_mean` và `centroid_mean` đã chiếm 60,96%. Phép so sánh lúc này thực chất chỉ so "độ sáng của phổ", còn 60 chiều MFCC (0,04%) gần như không có tác dụng.
- Sau z-score, mỗi chiều có trung bình 0 và độ lệch chuẩn 1, nên đóng góp ngang nhau. Tỉ trọng mỗi nhóm khi đó xấp xỉ tỉ lệ số chiều (60/71 = 84,5%, đúng với 84,51% của nhóm C).
- **Hệ quả lên kết quả tìm kiếm** (Bảng 9): không chuẩn hoá thì recall chỉ còn **8,61%**, gần bằng dùng riêng nhóm B (8,70%). Đúng như dự đoán, vì nhóm B chiếm gần trọn vector. Sau chuẩn hoá, recall tăng lên **60,07%**, gấp khoảng 7 lần.

**Ví dụ Cosine** (Bảng 10, giá trị đặc trưng ở Bảng 11):

| Cặp | Cosine chưa chuẩn hoá | Cosine sau z-score | Euclid sau z-score |
| --- | --- | --- | --- |
| Cùng người: `M001_01` – `M001_02` | 0,9982 | **0,6843** | 5,689 |
| Khác người: `M001_01` – `M084_05` | 0,9889 | **0,0205** | 9,856 |

- **Chưa chuẩn hoá:** cả hai cặp đều có Cosine gần 1 và chỉ chênh nhau 0,0093. Lý do là vector nào cũng bị hai thành phần trọng tâm phổ và rolloff (khoảng 1450–2630 Hz) chi phối, nên mọi vector gần như cùng hướng. Bảng 11 cho thấy cụ thể: trọng tâm phổ của ba file là 1505,8 / 1478,8 / 1453,1 Hz, rất gần nhau. Ngược lại, F0 là 86,6 / 92,1 / **134,5** Hz và `voiced_ratio` là 0,23 / 0,18 / **0,81**, tức người M084 khác hẳn M001. Nhưng những khác biệt này quá nhỏ về độ lớn tuyệt đối nên không ảnh hưởng tới Cosine.
- **Sau z-score:** cặp cùng người có Cosine 0,6843, cặp khác người chỉ 0,0205 (gần như vuông góc). Khoảng cách Euclid cũng tách rõ: 5,689 so với 9,856. F0 sau chuẩn hoá thành z = −1,45 / −1,24 / +0,37, và `voiced_ratio` thành −2,19 / −2,44 / +0,87; những khác biệt này giờ được tính đúng vào kết quả.
- Lưu ý: file truy vấn phải dùng **cùng** giá trị mean/std tính trên CSDL (`scaler.json`), không tính lại mean/std riêng cho truy vấn. Code trong `extract_features.py` đã làm đúng như vậy.

---

## Tóm tắt các điểm kết quả trái với dự đoán

1. Hai bước lọc "nam" và "up_votes" không loại clip nào, vì TSV đã được lọc sẵn; toàn bộ 200 người đều giọng Mỹ.
2. 39/991 file có F0 trung bình trên 180 Hz dù được ghi nhãn nam. Một số là giọng cao thật (M137, khoảng 240–247 Hz), một số là lỗi pYIN (`M008_03`, 271,6 Hz).
3. "Tỉ lệ năng lượng dưới 4 kHz" phân biệt người tốt ngang F0, nhiều khả năng do micro của từng người chứ không do giọng.
4. Xét F-ratio trung bình từng chiều, nhóm A và B cao hơn MFCC, nhưng khi tìm kiếm thì MFCC tốt hơn khoảng 3,6 lần (59,22% so với 16,47% của A + B), vì các đặc trưng A và B trùng thông tin với nhau (r tới 0,98).
5. Euclidean có top-1 cao hơn Cosine nhưng recall thấp hơn; chênh lệch nhỏ.
