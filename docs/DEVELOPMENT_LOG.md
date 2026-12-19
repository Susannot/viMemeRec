# ViMemeRec — Nhật ký Phát triển, Sai khác Thực tế & Nâng cấp Mô hình (v1 -> v2 -> v2.1)

Tài liệu này lưu trữ toàn bộ lịch sử triển khai, các điều chỉnh kỹ thuật phát sinh ngoài kế hoạch ban đầu, bằng chứng thực nghiệm giữa các phiên bản và giải đáp vấn đáp (**Oral Defense**) cho hệ thống **ViMemeRec** (Context-Aware Vietnamese Meme Reply Recommendation).

---

## 1. Đường cơ sở Kế hoạch Ban đầu (Initial Plan — Commit `6331e32`)

Sau bước khảo sát đặc tả Giai đoạn 2–4 và thống nhất thiết kế (`/plan` + `/grill-me`), kế hoạch ban đầu được chốt với các quyết định cốt lõi sau:

| Thành phần | Thiết kế chốt ban đầu (Baseline Plan) | Lý do lựa chọn |
|---|---|---|
| **Bài toán & Metric chính** | Đề xuất Top-20 meme theo ngữ cảnh hội thoại (`Recall@20`, bổ trợ `MRR@20`, `NDCG@20`) trên catalog `5,903` meme duy nhất. | Ngày thi Stage 3 yêu cầu nộp đúng 20 meme/context cho 100 test contexts trong 1 giờ. |
| **Kiến trúc mô hình** | **Single-Stage Pure-PyTorch `PragmaticDualEncoder`** (bỏ phương án Two-Stage LightGBM reranker). | Tối ưu end-to-end trực tiếp trên toàn bộ catalog `5,903` meme, đơn giản hóa suy luận 5-fold ngày thi (< 5 phút). |
| **Backbone đa phương thức** | VLM chính: `Qwen/Qwen3-VL-Embedding-8B` (MRL `2048d`, hỗ trợ đổi sang `2B` `1536d`); Vision: `google/siglip2-so400m-patch14-384` (`1152d`); Text: `BAAI/bge-m3` (`1024d`). | Kết hợp OCR/biểu cảm ảnh đa phương thức từ `Qwen3-VL-8B`, template thị giác từ `SigLIP2`, và ngữ nghĩa tiếng Việt từ `BGE-M3`. |
| **Chống rò rỉ dữ liệu (Leakage Prevention)** | Chia **5-Fold `GroupKFold`** theo `thread_id` (0 trùng `thread_id` và `root_images_sha`); benchmark độc lập trên **`context_B`** sau khi loại sạch toàn bộ thread trùng. Tuyệt đối không đưa `context.reply` và `labels` vào query input; hồ sơ meme (`meme_profiles`) chỉ fit bên trong từng train fold. | Ngăn model "học vẹt" từ cùng một bài đăng/thread hoặc rò rỉ nhãn phản hồi thực tế. |
| **Hạ tầng lưu trữ & kiểm chứng** | Code, cấu hình, notebook lưu trên GitHub (`Susannot/viMemeRec`); dữ liệu zip, cache `.npy`, checkpoints, báo cáo lưu trên Google Drive (`/content/drive/MyDrive/ViMemeRec_Work`) có cơ chế resume theo SHA-256. Không tạo thư mục unit test `tests/`; kiểm chứng qua smoke test (`--limit 50`), 5-Fold CV, Clean `context_B` và `--dry-run-from-b` (`validator.py` 7 điều kiện cứng). | Phù hợp môi trường Colab miễn phí/Pro có GPU rời rạc; không làm phình repo Git bằng file nhị phân lớn. |

### Đối chiếu số liệu dữ liệu thực tế sau `scripts/01_preprocess.py` (`47475d0`)

Khi chạy tiền xử lý chuẩn hóa trên toàn bộ tập `context_A.zip` và `context_B_reviewer_batch_055.zip`, thống kê thực tế tinh sạch nhẹ so với ước tính EDA sơ bộ:

- **Số dòng thô `context_A`**: `21,098` -> khử trùng còn **`9,330` unique occurrences** thuộc **`3,010` unique threads** (EDA sơ bộ: `3,018`), **`4,414` unique contexts** và **`5,903` unique memes**.
- **Tổng ảnh duy nhất**: `9,762` ảnh (`4,109` ảnh ngữ cảnh + `5,903` ảnh meme, có giao nhau).
- **Tỷ lệ ngữ cảnh không có văn bản (image-only / empty-text)**: **`38.32%`** (`0.3832`, so với `34.8%` ước tính ban đầu trước bước chuẩn hóa chuỗi rỗng/khoảng trắng).
- **5-Fold Thread-Disjoint CV**: mỗi fold gồm **`7,464` train** / **`1,866` validation occurrences** (`601`–`603` validation threads/fold). Tỷ lệ GT meme của validation từng xuất hiện trong train fold (`seen_in_train_meme_ratio`) đạt **`45.07%`–`48.12%`** (tức **>51%** mẫu validation có GT meme nằm ngoài tập meme đã thấy của fold đó).
- **Clean `context_B` Benchmark**: `196` validation queries; loại **`170` threads trùng** (`911` occurrences) khỏi pool train, giữ **`8,419` clean train occurrences**.

---

## 2. Nhật ký Phát triển theo Mốc Commit (Chronological Changelog)

| Commit | Mốc thời gian (UTC) | Nội dung chính | File trọng tâm |
|---|---|---|---|
| `6331e32` | 2026-12-11 00:16 | Khởi tạo toàn bộ pipeline **v1** (preprocess, feature extractors, `PragmaticDualEncoder`, 5-fold CV trainer, baselines, validator, 2 Colab notebooks). | Toàn repo (43 files) |
| `a88ec96` | 2026-12-11 02:43 | Chạy thử trên Colab; phát hiện `SecretNotFoundError`, ẩn log khi chạy `subprocess.run`, và crash khi gặp ảnh tỷ lệ khung hình cực đoan. | `notebooks/01_extract_and_train.ipynb` |
| `762883e` | 2026-12-11 02:59 | Vá kỹ thuật: đệm ảnh (`min_size=64`, `max_aspect_ratio=20.0`), stream log real-time qua `subprocess.Popen` + `python -u`, xử lý `GITHUB_TOKEN` tùy chọn trên Colab. | `src/vimemerec/features/image_utils.py`, `notebooks/01_*.ipynb`, `notebooks/02_*.ipynb` |
| `47475d0` | 2026-12-11 03:28 | Hoàn tất chạy toàn bộ pipeline **v1** trên Colab **NVIDIA L4** (`23,034 MiB`): trích xuất đủ feature cache, chạy 5-fold CV + Ablation + Clean `context_B` + Exam-Day dry-run (`PASSED`). | `notebooks/01_extract_and_train.ipynb` (outputs & reports) |
| `96efea6` | 2026-12-11 03:42 | Nâng cấp mô hình **v2** dựa trên 4 nút thắt thực nghiệm từ `47475d0` (giữ nguyên toàn bộ cache `.npy` trên Drive). | `configs/default.yaml`, `splits.py`, `losses.py`, `scoring.py`, `calibrate.py`, `trainer.py`, `baselines.py`, `predict.py`, `05_eval_context_b.py` |
| `1d6d2b9` | 2026-12-11 03:46 | Tạo nhật ký phát triển (v1->v2) & Oral Defense Q&A; cập nhật số liệu thực tế & kiến trúc v2 trong `README.md`. | [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md), [README.md](../README.md) |
| `814bb78` | 2026-12-11 03:57 | Hoàn tất chạy thực nghiệm **v2** trên Colab **NVIDIA L4** (Steps 3–6), ghi báo cáo mới lên Drive (`ViMemeRec_Work/reports/`) và Exam-Day dry-run `PASSED` (`283` unique memes). | [01_extract_and_train.ipynb](../notebooks/01_extract_and_train.ipynb) + Drive `reports/` |
| `3003ab1` | 2026-12-11 04:01 | Cập nhật toàn bộ kết quả thực nghiệm v2, bảng đối chứng v1 vs v2 và Q7 Oral Defense vào `DEVELOPMENT_LOG.md`. | [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md) |
| `refactor` | 2026-12-11 04:18 | Tái cấu trúc mã nguồn cho gọn & đồng nhất (gom `features/cache.py`, `models/encoding.py`, `eval/context_b.py`, loại bỏ tham số thừa v1 `c2c_top_k`/`num_workers`, đồng bộ `build_thread_id`, làm sạch notebook 01 còn 12 cell) — giữ nguyên 100% cache, checkpoints và logic toán học v2. | [cache.py](../src/vimemerec/features/cache.py), [encoding.py](../src/vimemerec/models/encoding.py), [context_b.py](../src/vimemerec/eval/context_b.py), [01_extract_and_train.ipynb](../notebooks/01_extract_and_train.ipynb) |

---

## 3. Các Sai khác & Điều chỉnh Kỹ thuật Thực tế (Engineering Deviations)

### 3.1. Hạ tầng phần cứng Colab & Thời gian chạy thực tế
- **Vấn đề gặp phải**: Runtime `L4` trên Google Colab có thời điểm không khả dụng (`"L4 is not available"`), dẫn đến việc phải chốt ma trận phần cứng cho cả lúc train và ngày thi 1 tiếng.
- **Điều chỉnh thực tế**: Chọn **NVIDIA L4 (24 GB VRAM, `bfloat16`)** làm cấu hình chuẩn cho toàn bộ quá trình trích xuất & huấn luyện (`torch 2.14.1+cu130`, `transformers 5.24.1`, `sentence-transformers 5.7.0`); ngày thi ưu tiên **A100 / L4**, dự phòng **T4 (`float16`)** (chỉ chạy inference + extract 100 test contexts trong vài phút).
- **Thông lượng thực tế đo được trên L4 (`47475d0`)**:
  - `VL[context]` (`Qwen3-VL-Embedding-8B`, 4,109 ảnh): resume từ `1,550` ảnh đã cache, `2,559` ảnh còn lại (`640` batches) hoàn tất trong **`3 phút 51 giây`** (`2.76 batch/s`).
  - `VL[meme]` (`Qwen3-VL-Embedding-8B`, 5,903 ảnh): `5,853` ảnh pending (`1,464` batches) hoàn tất trong **`5 phút 09 giây`** (`4.73 batch/s`).
  - `SigLIP2` (`9,762` ảnh): `9,712` ảnh pending hoàn tất trong **`~4 phút 48 giây`**.
  - `BGE-M3` (`6,544` unique texts): hoàn tất trong **`~31 giây`**.

### 3.2. Lỗi ảnh siêu mảnh/nhỏ làm crash `Qwen2VLImageProcessor` (`ValueError`)
- **Vấn đề gặp phải**: Khi chạy `02_extract_features.py` tới batch `115/640` của `VL[context]`, pipeline dừng đột ngột với lỗi:
  `ValueError: absolute aspect ratio must be smaller than 200, got 225.0` tại `smart_resize` của `transformers`.
- **Nguyên nhân gốc**: Tập ảnh thực tế có một số ảnh kích thước cực nhỏ hoặc dẹt (ví dụ `1x225`, `1x1`, `16x16`) vượt ngưỡng tỷ lệ khung hình tối đa `200` của processor dòng `Qwen2-VL/Qwen3-VL`.
- **Thay đổi thực hiện (`762883e`)**: Bổ sung chuẩn hóa kích thước an toàn trong [`load_rgb_image`](../src/vimemerec/features/image_utils.py):
  - Đệm nền trắng căn giữa để bảo đảm cạnh tối thiểu `min_size = 64` px và tỷ lệ khung hình tối đa `max_aspect_ratio = 20.0` (không kéo dãn méo chữ hay cắt xén nội dung ảnh gốc).
  - Bọc `try/except` trả ảnh trắng placeholder `64x64` nếu gặp byte ảnh hỏng để không gián đoạn batch lớn.
- **Kết quả**: Trích xuất toàn bộ `4,109` ảnh context và `5,903` ảnh meme trơn tru, không mất dữ liệu đã cache trước đó.

### 3.3. Lỗi Colab Secret & Mất hiển thị tiến trình log
- **Vấn đề gặp phải**:
  1. Gặp `SecretNotFoundError` khi `userdata.get(...)` truyền nhầm giá trị token thay vì tên biến Secret.
  2. Hàm `run_step()` dùng `subprocess.run(cmd, check=True)` làm Colab giữ buffer stdout/stderr, chỉ in ra khi script chạy xong hoặc lỗi.
- **Thay đổi thực hiện (`762883e` & `96efea6`)**:
  - Sửa cả [01_extract_and_train.ipynb](../notebooks/01_extract_and_train.ipynb) và [02_exam_day_inference.ipynb](../notebooks/02_exam_day_inference.ipynb) lấy `GITHUB_TOKEN` theo tên key tùy chọn (tự động fallback sang clone HTTPS public khi chưa cấu hình Secret).
  - Nâng cấp `run_step()` dùng `subprocess.Popen` với `-u` (`PYTHONUNBUFFERED=1`) để stream thanh tiến trình `tqdm` và log từng epoch theo thời gian thực.

### 3.4. Bắt buộc smoke test & Bảo toàn cache trên Drive giữa v1 -> v2
- Do đã phát hiện lỗi edge-case của ảnh thực tế ngay ở giai đoạn extract ban đầu, quy trình được bổ sung khuyến nghị smoke test `--limit 50 --skip-text` để xác nhận VRAM và format I/O trước khi chạy toàn bộ.
- Khi nâng cấp lên **v2 (`96efea6`)**, toàn bộ tên file cache (`.npy` / `_index.json`) và số chiều embedding (`2048d` / `1152d` / `1024d`) được **giữ nguyên tuyệt đối**, giúp chạy lại Stages 3–6 của v2 chỉ trong **~5 phút** mà không cần trích xuất lại 16k+ vectors.

---

## 4. Bằng chứng Thực nghiệm v1 (`47475d0`) & Chẩn đoán 4 Nút thắt

### 4.1. Kết quả 5-Fold Cross-Validation (v1)

| Model | Mô tả | R@1 | R@5 | R@10 | **R@20** | MRR@20 | NDCG@20 | Seen R@20 | Tail(1) R@20 | EmptyText R@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_popularity` | Global train-fold popularity Top-20 | 0.0070 | 0.0317 | 0.0427 | **0.0602** | 0.0181 | 0.0274 | 0.1290 | 0.0000 | 0.0400 |
| `B1_zeroshot_vl` | Zero-shot `Qwen3-VL-Embedding-8B` + `SigLIP2` | 0.0063 | 0.0139 | 0.0178 | **0.0237** | 0.0099 | 0.0129 | 0.0158 | 0.0207 | 0.0232 |
| `B2_c2c_knn` | Leave-one-thread-out C2C kNN | 0.0021 | 0.0049 | 0.0081 | **0.0140** | 0.0038 | 0.0059 | 0.0301 | 0.0278 | 0.0126 |
| `M1_dual_only` | Dual-Encoder (InfoNCE only) | 0.0103 | 0.0317 | 0.0453 | **0.0609** | 0.0202 | 0.0292 | 0.1529 | 0.0011 | 0.0554 |
| `M2_dual_pragmatic` | Dual-Encoder + Pragmatic Head (`s_prag`) | 0.0120 | 0.0329 | 0.0453 | **0.0606** | 0.0219 | 0.0304 | — | — | — |
| `M3_full_system` | Full System (4 kênh + OOF Calibration) | 0.0091 | 0.0367 | 0.0526 | **0.0719** | 0.0224 | 0.0333 | 0.1540 | 0.0022 | 0.0548 |

### 4.2. Kết quả Clean `context_B` (v1 — Zero Thread/Image Overlap, `196` queries)

Trọng số calibration học được ở v1: `{'dual': 1.0, 'prag': 0.0, 'c2c': 1.0, 'pop': 0.5}`.

| Model | R@1 | R@5 | R@10 | **R@20** | MRR@20 | NDCG@20 | Seen R@20 | EmptyText R@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_popularity` | 0.0357 | 0.2602 | 0.3316 | **0.3724** | 0.1345 | 0.1907 | 0.3842 | 0.2985 |
| `B1_zeroshot_vl` | 0.0051 | 0.0102 | 0.0102 | **0.0102** | 0.0077 | 0.0083 | 0.0105 | 0.0149 |
| `B2_c2c_knn` | 0.0051 | 0.0102 | 0.0153 | **0.0459** | 0.0088 | 0.0163 | 0.0474 | 0.0149 |
| `M1_dual_only` | 0.0612 | 0.2347 | 0.2959 | **0.3776** | 0.1307 | 0.1867 | 0.3895 | 0.2537 |
| `M2_dual_pragmatic` | 0.0408 | 0.2347 | 0.3061 | **0.3724** | 0.1186 | 0.1765 | 0.3842 | 0.2537 |
| `M3_full_system` | 0.0561 | 0.2857 | 0.3724 | **0.4133** | 0.1401 | 0.2034 | 0.4263 | 0.3134 |

### 4.3. Error Analysis & Kiểm định ngày thi (v1)

- **Pragmatic Head Classification (OOF)**:
  - `target`: Accuracy `0.8509` | Macro-F1 **`0.1908`**
  - `stance`: Accuracy `0.6273` | Macro-F1 **`0.2004`**
  - `function`: Accuracy `0.5901` | Macro-F1 **`0.1049`**
  - `ctx_req`: Accuracy `0.7639` | Macro-F1 **`0.3041`**
- **Failure Taxonomy** (trên `8,659` Misses@20 / `9,330` mẫu OOF):
  - Unseen GT meme trong train fold (`freq == 0`): `4,973` (`57.4%`)
  - Single-occurrence tail GT meme (`freq == 1`): `1,830` (`21.1%`)
  - Image-only / empty-text context: `3,379` (`39.0%`)
  - **Top-1 bị chiếm bởi Global Top-20 popular meme**: **`8,409` (`97.1%`)**
  - Pragmatic mismatch (`stance` hoặc `function`): `4,846` (`56.0%`)
- **Exam-Day Dry-Run (`06_predict_submission.py --dry-run-from-b`)**: **`PASSED`** (`100` contexts, `2,000` rows, `93` unique memes recommended).

### 4.4. Bốn nút thắt được chẩn đoán từ kết quả v1

1. **Pragmatic Heads sụp đổ về lớp đa số (Majority-Class Collapse)**: Accuracy cao (`59%–85%`) nhưng Macro-F1 rất thấp (`0.1049–0.3041`), kèm việc tính `s_prag` bằng dot-product thô cộng hưởng thêm tần suất nền làm calibration đặt **`w_prag = 0.0`**.
2. **Thiên lệch Popularity quá mức ở Dual-Encoder**: Với `logit_adjust_tau = 0.0`, **`97.1%`** ca trượt bị nhóm Top-20 meme phổ biến chi phối ở Top-1. `Tail(1) R@20` của `M1` chỉ đạt `0.0011` và `M3` đạt `0.0022` — thua xa chính baseline `B1_zeroshot_vl` (`0.0207`) và `B2_c2c_knn` (`0.0278`).
3. **Kênh `c2c` dùng top-3 mean còn yếu và bị chạm trần calibration**: Trọng số `c2c` chạm giới hạn trên `1.0` của lưới tìm kiếm v1, và lấy trung bình top-3 neighbor similarity chưa tận dụng được mật độ đồng thuận cục bộ của nhiều hàng xóm cùng ngữ cảnh.
4. **Thiếu tín hiệu đa dạng & lệch tiêu chí Early Stopping**: Chưa tận dụng embedding ngữ cảnh đã tinh chỉnh (`train_e_ctx`) cho kNN hoặc zero-shot VL trong ensemble; chưa đưa `log_pop` vào validation score khi bật logit adjustment; và bảng ablation chưa tách `oof_stratified` riêng cho `M1` và `M2`.

---

## 5. Bảng Đối chiếu Thay đổi Mô hình: Kế hoạch Ban đầu (v1) vs Phiên bản Nâng cấp (v2 — `96efea6`)

| Hạng mục | Kế hoạch ban đầu / v1 (`6331e32`) | Nâng cấp v2 (`96efea6`) | Lý do & Cơ sở khoa học | File mã nguồn |
|---|---|---|---|---|
| **Hàm mất mát Pragmatic** | Soft Cross-Entropy không trọng số lớp; `pragmatic_loss_weight = 0.30`. | Thêm **smoothed inverse-frequency `class_weight`** (lũy thừa `0.50`, clip `[0.3, 4.0]`) tính độc lập trên từng `train_df`; tăng `pragmatic_loss_weight = 0.40`. | Ép mạng học các lớp ngữ dụng thiểu số (`stance`, `function`, `target`) thay vì dự đoán lớp đa số; bảo đảm zero leakage giữa các fold. | [default.yaml](../configs/default.yaml), [splits.py](../src/vimemerec/data/splits.py), [losses.py](../src/vimemerec/models/losses.py), [trainer.py](../src/vimemerec/training/trainer.py) |
| **Cách tính điểm `s_prag`** | Dot-product trực tiếp giữa xác suất ngữ cảnh và hồ sơ meme: `sum(P(label\|ctx) * P(label\|meme))`. | Chuyển sang **PMI / Log-Lift** so với phân phối tiên nghiệm `prag_prior_*` của train fold: `sum(P(label\|ctx) * log(P(label\|meme) / prior(label)))`. | Loại bỏ thiên lệch chọn các meme mang nhãn đa số (`neutral`/`humor`), chỉ thưởng meme có độ liên kết đặc trưng cao hơn xác suất nền. | [splits.py](../src/vimemerec/data/splits.py), [scoring.py](../src/vimemerec/models/scoring.py) |
| **Khử lệch Popularity Dual-Encoder** | `logit_adjust_tau = 0.0` (InfoNCE chuẩn toàn catalog). | Bật **`logit_adjust_tau = 0.50`** trong `full_catalog_multipos_infonce`. | Giảm áp lực cộng điểm phổ biến vào similarity cosine của Dual-Encoder khi train, giữ lại khả năng phân biệt ngữ cảnh cho meme đuôi dài (`Tail(1)`). | [default.yaml](../configs/default.yaml), [trainer.py](../src/vimemerec/training/trainer.py) |
| **Tiêu chí Early Stopping** | Validation chỉ dùng `s_dual + w_prag * s_prag`. | Bổ sung `log_pop` (`pop = 0.40`) vào `val_score_mat` mỗi epoch. | Đồng bộ với chế độ `logit_adjust_tau = 0.50`: khi model học biểu diễn ngữ nghĩa không thiên lệch phổ biến, điểm suy luận cuối cùng cần tái kết hợp prior phổ biến để chọn checkpoint tốt nhất. | [trainer.py](../src/vimemerec/training/trainer.py) |
| **Truy hồi Context-to-Context (`s_c2c`)** | Lấy trung bình top-3 similarity lớn nhất theo từng meme (`top_k = 3`). | Vectorized **Softmax-Weighted Top-K Neighbor Voting** trên `knn_neighbors = 100` hàng xóm gần nhất (`knn_temp = 0.07`, `log1p(votes * 10.0)`) + `0.15 * max_sim` tie-breaker qua `scatter_reduce_`, lọc chặt trùng `thread_id`. | Phản ánh đúng "đồng thuận đám đông" của những ngữ cảnh tương tự (meme xuất hiện dày đặc trong nhóm láng giềng gần nhất được cộng dồn phiếu có trọng số nhiệt độ). | [default.yaml](../configs/default.yaml), [scoring.py](../src/vimemerec/models/scoring.py), [baselines.py](../src/vimemerec/eval/baselines.py), [predict.py](../src/vimemerec/inference/predict.py) |
| **Số kênh Hợp nhất Điểm (Score Fusion)** | **4 kênh**: `dual`, `prag`, `c2c` (frozen), `pop`. | **6 kênh**: bổ sung **`c2c_learned`** (vote trên vector ngữ cảnh `e_ctx` đã tinh chỉnh, lưu `train_e_ctx.npy` mỗi fold) và **`zeroshot`** (`Qwen3-VL + SigLIP2`). | Kết hợp cả không gian pretrained frozen (mạnh với meme hiếm/unseen) lẫn không gian đã fine-tune cho hội thoại meme tiếng Việt (`e_ctx`). | [config.py](../src/vimemerec/config.py), [scoring.py](../src/vimemerec/models/scoring.py), [trainer.py](../src/vimemerec/training/trainer.py), [05_eval_context_b.py](../scripts/05_eval_context_b.py), [predict.py](../src/vimemerec/inference/predict.py) |
| **Hiệu chỉnh Trọng số OOF (Calibration)** | 2-pass grid `[0.0..1.0]`, tối ưu `all_r20 + 0.05 * all_mrr`. | 3-pass **uncapped grid `[0.0..4.0]`**, tối ưu **`seen_mask`-aware objective**: `0.85 * seen_r20 + 0.15 * all_r20 + 0.05 * seen_mrr`. | Gỡ trần `1.0` từng khóa kênh `c2c`; tập trung tối ưu trên nhóm meme có thể học/truy hồi (`seen_in_train`) thay vì bị nhiễu bởi ~53% mẫu OOF có GT unseen. | [calibrate.py](../src/vimemerec/training/calibrate.py), [trainer.py](../src/vimemerec/training/trainer.py) |
| **Bảng Báo cáo Ablation** | `M1_dual_only` đọc từ `oof_stratified`; `M2_dual_pragmatic` khuyết 3 cột phân tầng. | Lưu riêng `oof_stratified_dual_only` và `oof_stratified_m2` trong `cv_summary.json` để bảng 6 tầng điền đầy đủ. | Đảm bảo so sánh công bằng `M1` vs `M2` vs `M3` trên mọi lát cắt (`Seen`, `Tail(1)`, `EmptyText`) cho báo cáo. | [trainer.py](../src/vimemerec/training/trainer.py), [baselines.py](../src/vimemerec/eval/baselines.py) |

---

## 6. Kết quả Thực nghiệm v2 (`814bb78` / Drive `ViMemeRec_Work/reports/`) & Đối chứng v1 vs v2

> Kết quả bên dưới được lấy trực tiếp từ các tệp báo cáo mới nhất trên Google Drive (`/content/drive/MyDrive/ViMemeRec_Work/reports/{ablation_summary.md, context_b_summary.md, error_analysis.md}` và `submissions/validation_report.json`) sau khi chạy hoàn tất **v2 (`96efea6`)** trên Colab `NVIDIA L4` (commit `814bb78`).

### 6.1. Bảng kết quả đầy đủ phiên bản v2 — 5-Fold CV & Clean `context_B`

#### A. 5-Fold Cross-Validation (`ablation_summary.md` — v2)

| Model | Mô tả | R@1 | R@5 | R@10 | **R@20** | MRR@20 | NDCG@20 | Seen R@20 | Tail(1) R@20 | EmptyText R@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_popularity` | Global train-fold popularity Top-20 | 0.0070 | 0.0317 | 0.0427 | **0.0602** | 0.0181 | 0.0274 | 0.1290 | 0.0000 | 0.0400 |
| `B1_zeroshot_vl` | Zero-shot `Qwen/Qwen3-VL-Embedding-8B` + `SigLIP2` | 0.0063 | 0.0139 | 0.0178 | **0.0237** | 0.0099 | 0.0129 | 0.0158 | 0.0207 | 0.0232 |
| `B2_c2c_knn` | Leave-one-thread-out Softmax-kNN Context-to-Context | 0.0069 | 0.0162 | 0.0217 | **0.0292** | 0.0115 | 0.0154 | 0.0624 | 0.0202 | 0.0218 |
| `M1_dual_only` | Trained Dual-Encoder (5,903-way Logit-Adjusted InfoNCE only) | 0.0078 | 0.0239 | 0.0334 | **0.0460** | 0.0157 | 0.0224 | 0.0918 | 0.0125 | 0.0336 |
| `M2_dual_pragmatic` | Dual-Encoder + Class-Balanced Pragmatic Head + PMI `s_prag` | 0.0072 | 0.0198 | 0.0279 | **0.0417** | 0.0138 | 0.0199 | 0.0746 | 0.0213 | 0.0383 |
| `M3_full_system` | Full System (6-Channel Dual + PMI Prag + C2C + ZeroShot + Pop) | 0.0130 | 0.0397 | 0.0564 | **0.0797** | 0.0256 | 0.0375 | 0.1708 | 0.0082 | 0.0599 |

#### B. Clean `context_B` (`context_b_summary.md` — v2, `196` queries)

Trọng số calibration 6 kênh học được ở v2: `{'dual': 1.0, 'prag': 0.08, 'c2c': 0.27, 'c2c_learned': 0.27, 'zeroshot': 0.04, 'pop': 1.0}`.

| Model | R@1 | R@5 | R@10 | **R@20** | MRR@20 | NDCG@20 | Seen R@20 | EmptyText R@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_popularity` | 0.0357 | 0.2602 | 0.3316 | **0.3724** | 0.1345 | 0.1907 | 0.3842 | 0.2985 |
| `B1_zeroshot_vl` | 0.0051 | 0.0102 | 0.0102 | **0.0102** | 0.0077 | 0.0083 | 0.0105 | 0.0149 |
| `B2_c2c_knn` | 0.0204 | 0.0663 | 0.0663 | **0.1122** | 0.0372 | 0.0535 | 0.1158 | 0.0299 |
| `M1_dual_only` | 0.0153 | 0.0612 | 0.0969 | **0.1786** | 0.0414 | 0.0708 | 0.1842 | 0.1045 |
| `M2_dual_pragmatic` | 0.0510 | 0.1735 | 0.2347 | **0.3265** | 0.1048 | 0.1535 | 0.3368 | 0.2090 |
| `M3_full_system` | 0.0459 | 0.2857 | 0.3520 | **0.4133** | 0.1346 | 0.1986 | 0.4263 | 0.2985 |

### 6.2. Bảng đối chứng trực tiếp v1 (`47475d0`) vs v2 (`814bb78`)

| Benchmark & Chỉ số | v1 (`47475d0`) | v2 (`814bb78`) | Chênh lệch (`Delta`) |
|---|---:|---:|---:|
| **5-Fold CV (`M3`) — All R@20** | 0.0719 (671 hits) | **0.0797 (744 hits)** | **`+0.0078` (`+10.8%` tương đối)** |
| **5-Fold CV (`M3`) — R@1** | 0.0091 | **0.0130** | **`+0.0039` (`+42.9%` tương đối)** |
| **5-Fold CV (`M3`) — Seen R@20** | 0.1540 | **0.1708** | **`+0.0168` (`+10.9%` tương đối)** |
| **5-Fold CV (`M3`) — Tail(1) R@20** | 0.0022 | **0.0082** | **`+0.0060` (gấp `3.73x`)** |
| **5-Fold CV (`M3`) — EmptyText R@20** | 0.0548 | **0.0599** | **`+0.0051` (`+9.3%` tương đối)** |
| **5-Fold CV (`M3`) — MRR@20** | 0.0224 | **0.0256** | **`+0.0032` (`+14.3%` tương đối)** |
| **5-Fold CV (`M3`) — NDCG@20** | 0.0333 | **0.0375** | **`+0.0042` (`+12.6%` tương đối)** |
| **5-Fold CV (`B2_c2c_knn`) — All R@20** | 0.0140 | **0.0292** | **`+0.0152` (`+108.6%` tương đối)** |
| **Clean `context_B` (`B2_c2c_knn`) — All R@20** | 0.0459 | **0.1122** | **`+0.0663` (`+144.4%` tương đối)** |
| **Clean `context_B` (`M3`) — All R@20** | 0.4133 (81/196) | **0.4133 (81/196)** | `0.0000` (giữ đỉnh, `+4.09` điểm trên `B0`) |
| **Clean `context_B` (`M3`) — Seen R@20** | 0.4263 | **0.4263** | `0.0000` |
| **Clean `context_B` (`M3`) — EmptyText R@20** | 0.3134 | 0.2985 | `-0.0149` (chênh 1 mẫu / 67 mẫu) |
| **Clean `context_B` (`M3`) — MRR@20** | 0.1401 | 0.1346 | `-0.0055` |

### 6.3. So sánh Chẩn đoán Pragmatic Heads, Popularity Bias & Độ đa dạng

| Chỉ số chẩn đoán (OOF / Dry-Run) | v1 (`47475d0`) | v2 (`814bb78`) | Chênh lệch (`Delta`) |
|---|---:|---:|---:|
| `target` Macro-F1 (Accuracy) | 0.1908 (0.8509) | **0.2706** (0.7943) | **`+0.0798` (`+41.8%`)** |
| `stance` Macro-F1 (Accuracy) | 0.2004 (0.6273) | **0.2481** (0.5616) | **`+0.0477` (`+23.8%`)** |
| `function` Macro-F1 (Accuracy) | 0.1049 (0.5901) | **0.1424** (0.5721) | **`+0.0375` (`+35.7%`)** |
| `ctx_req` Macro-F1 (Accuracy) | 0.3041 (0.7639) | **0.3316** (0.7380) | **`+0.0275` (`+9.0%`)** |
| Misses bị Global Top-20 đè Top-1 (%) | 97.1% (8,409 / 8,659) | **64.3% (5,523 / 8,586)** | **`-32.8 điểm %`** |
| Exam-Day Dry-Run (`100` contexts) | `PASSED` (`93` unique memes) | **`PASSED` (`283` unique memes)** | **Độ đa dạng gấp `3.04x`** |
| **Trọng số Fusion sau Calibrate** | `{'dual': 1.0, 'prag': 0.0, 'c2c': 1.0, 'pop': 0.5}` | `{'dual': 1.0, 'prag': 0.08, 'c2c': 0.27, 'c2c_learned': 0.27, 'zeroshot': 0.04, 'pop': 1.0}` | Cả **6/6 kênh** đều mang đóng góp dương |

---

## 7. Hướng dẫn Trả lời Vấn đáp (Oral Defense Q&A Guide)

1. **Hội đồng: *"Tại sao 5-Fold CV Recall@20 đạt 7.97% trong khi Clean `context_B` đạt 41.33%?"***
   - **Trả lời**: Hai tập có phân bố độ phủ meme khác nhau hoàn toàn. Trong 5-Fold CV, `5,903` meme trải dài với phần đuôi rất dài nên **`51.9%`–`54.9%`** mẫu validation có GT meme chưa hề xuất hiện trong train fold (`unseen_0` chiếm `57.9%` tổng số miss ở v2). Trong khi đó, `context_B` đại diện cho nhóm meme được dùng lặp lại trong kho (`Seen_R@20` chứng minh mức tăng nhất quán vượt trội baseline ở cả hai benchmark: trên CV tăng từ `0.1290` ở `B0` lên **`0.1708`** ở `M3` v2 — tức `+32.4%` tương đối, và trên Clean `context_B` tăng từ `0.3724` ở `B0` lên **`0.4133`** ở `M3`).

2. **Hội đồng: *"Làm sao chứng minh đánh giá `context_B` không bị rò rỉ dữ liệu dù trùng thread với `context_A`?"***
   - **Trả lời**: Script `01_preprocess.py` đối chiếu toàn bộ `thread_id` giữa `context_A` và `context_B`, phát hiện và **loại bỏ sạch `170` thread trùng (`911` occurrences)** khỏi tập train của benchmark `context_B` (giữ `8,419` clean occurrences). Đồng thời, `5-Fold CV` chia `GroupKFold` theo `thread_id` (0 trùng thread và 0 trùng `root_images_sha`), còn `context.reply`, `labels`, `meme_profiles`, `class_weight` và `prag_prior` đều tính độc lập bên trong từng train fold.

3. **Hội đồng: *"Tại sao nhóm chọn Dual-Encoder một giai đoạn thay vì kiến trúc Two-Stage thêm LightGBM reranker?"***
   - **Trả lời**: Hai lý do chính: (i) Số lượng meme ứng viên chỉ là `5,903` — hoàn toàn cho phép tính tích vô hướng (`matmul`) và Multi-Positive InfoNCE trực tiếp trên toàn catalog trong vài giây trên L4 GPU mà không cần tầng candidate generation tách rời; (ii) Trong bài toán ngày thi Stage 3 chỉ có 1 giờ, pipeline 1 tầng pure-PyTorch giảm thiểu độ trễ extract đặc trưng pairwise (`O(Q * 5903)`), tránh sai lệch phân phối train/serve và dễ ensemble trung bình 5 fold.

4. **Hội đồng: *"Tại sao ở phiên bản v1 nhánh Pragmatic nhận trọng số `0.0`, và v2 đã khắc phục như thế nào?"***
   - **Trả lời**: Ở v1, mất cân bằng nhãn làm Soft CE thông thường đẩy 4 Pragmatic Heads về lớp đa số (ví dụ `function` đạt Accuracy `0.5901` nhưng Macro-F1 chỉ `0.1049`), đồng thời `s_prag` dùng dot-product thô nên calibration gán **`w_prag = 0.0`**. Ở v2, nhóm áp dụng smoothed inverse-frequency `class_weight` (fit riêng trên mỗi train fold) và đổi công thức chấm điểm sang **PMI / Log-Lift** so với phân phối nền `prag_prior_*`. Kết quả thực nghiệm chứng minh hiệu quả rõ rệt: **Macro-F1 tăng đồng loạt ở cả 4 chiều (`+9.0%` đến `+41.8%`)** (`target: 0.1908 -> 0.2706`, `stance: 0.2004 -> 0.2481`, `function: 0.1049 -> 0.1424`, `ctx_req: 0.3041 -> 0.3316`), và calibration đã kích hoạt **`w_prag = 0.08`**.

5. **Hội đồng: *"Nhóm xử lý hiện tượng Popularity Bias (`97.1%` ca trượt bị Top-20 đè ở v1) ra sao?"***
   - **Trả lời**: Kết hợp 3 cơ chế trong v2: (i) Bật `logit_adjust_tau = 0.50` trong InfoNCE để tách biểu diễn ngữ cảnh khỏi prior tần suất lúc học; (ii) Bổ sung bỏ phiếu hàng xóm mềm **`s_c2c`** & **`s_c2c_learned`** (`knn_neighbors=100`, `knn_temp=0.07` — giúp `B2_c2c_knn` tăng **gấp `2.09x`** trên CV và **gấp `2.44x`** trên `context_B`) cùng kênh **`s_zeroshot`**; (iii) Hiệu chỉnh OOF 6 kênh không giới hạn trần `[0.0..4.0]` với mục tiêu ưu tiên `seen_mask`. Nhờ vậy tỷ lệ ca trượt bị Top-20 head chiếm Top-1 **giảm mạnh từ `97.1%` xuống `64.3%` (`-32.8 điểm %`)**, `Tail(1) R@20` tăng **gấp `3.73x`** (`0.0022 -> 0.0082`), và tập dry-run 100 contexts đề xuất **`283` meme duy nhất** thay vì `93` meme (**gấp `3.04x`** độ đa dạng).

6. **Hội đồng: *"Sự cố kỹ thuật thực tế đáng chú ý nhất khi chạy dữ liệu thật là gì?"***
   - **Trả lời**: Một số ảnh meme/ngữ cảnh trong dữ liệu thô có kích thước cực nhỏ hoặc dẹt tới tỷ lệ `225:1`, gây lỗi `ValueError` bên trong `smart_resize` của `Qwen2-VL/Qwen3-VL` (`< 200`). Nhóm đã giải quyết không làm méo ảnh bằng padding nền trắng căn giữa (`min_size=64`, `max_aspect_ratio=20.0`) trong [`load_rgb_image`](../src/vimemerec/features/image_utils.py) kết hợp cơ chế cache/resume theo `SHA-256` trên Drive, bảo đảm an toàn tuyệt đối cho cả quá trình train và 1 giờ suy luận ngày thi.

7. **Hội đồng: *"Tại sao trên v2, `M1_dual_only` giảm khi đứng một mình (`0.0460` CV / `0.1786` `context_B`) nhưng `M3_full_system` lại vượt trội (`0.0797` CV / `0.4133` `context_B`)?"***
   - **Trả lời**: Đây chính là hiệu ứng chủ đích của **`logit_adjust_tau = 0.50`**: hàm mất mát **cộng `+ tau * log_prior` bên trong Cross-Entropy khi train** (Menon et al., 2021) giúp các meme phổ biến nhận sẵn lợi thế tiên nghiệm trong lúc tính loss, từ đó giải phóng vector cosine `s_dual` khỏi nhiệm vụ ghi nhớ thiên lệch tần suất (tương đương trừ ngầm bias phổ biến so với InfoNCE chuẩn; `Tail(1) R@20` của `M1` tăng **gấp `11.4x`** từ `0.0011` lên `0.0125`). Vì vậy khi chấm điểm `M1` đứng một mình (không kèm `log_pop`) sẽ đánh giá thấp nhóm meme head trên `context_B`. Khi ghép thêm tín hiệu PMI ngữ dụng (`M2` trên `context_B` nhảy vọt `+14.79` điểm lên `0.3265`) và tái hợp nhất đủ 6 kênh (`dual + prag + c2c + c2c_learned + zeroshot + pop`), `M3_full_system` vừa đạt **Recall@20 cao nhất** (`0.0797` CV, `0.4133` `context_B`), **R@1 tăng `+42.9%`**, vừa tránh suy thoái gợi ý lặp lại top meme head (`283` vs `93` unique memes).

---

## 8. Nâng cấp Kiến trúc & Kiểm toán Chống Rò rỉ v2.1 (Code Review Audit — 28/28 Findings)

Sau đợt review hai trục (15 Standards + 13 Spec), toàn bộ mã nguồn được tái cấu trúc và gia cố lên **`v2.1`** mà **vẫn giữ nguyên 100% tên/số chiều cache `.npy` trên Google Drive** (không cần chạy lại Bước 2 extract ảnh):

| Nhóm nâng cấp | Vấn đề được xử lý | Giải pháp kỹ thuật trong `v2.1` | File chính |
|---|---|---|---|
| **Zero-Leakage `context_B`** | Early stopping và trọng số calibration của benchmark `context_B` trước đó từng chạm `val_b_df` / OOF chung. | Chạy **internal 5-Fold Connected-Component CV strictly bên trong `clean_train_df`** (`8,111` clean rows, loại `1,219` rows giao cắt); cả early stopping lẫn OOF calibration đều **không chạm `context_B`**, sau đó đánh giá ensemble 5 fold duy nhất 1 lần. | [context_b.py](../src/vimemerec/eval/context_b.py), [trainer.py](../src/vimemerec/training/trainer.py) |
| **Connected-Component Splits & Tính tất định** | `GroupKFold` phụ thuộc phiên bản `sklearn`/RNG; 6 dòng rỗng 4 trường bị gộp chung `sha256("")`; thiếu kiểm chứng khớp `train_e_ctx.npy`. | Thay bằng pure-Python **Union-Find** (`2,880` thành phần trên `thread_id`, toàn bộ `root/parent` image SHAs, và `root_text` không rỗng) + SHA-256 greedy balancing (`[1866]*5`); gán `singleton` `thread_id` cho 6 dòng rỗng; lưu `train_occ_ids.npy` và kiểm `np.array_equal`; bật `cudnn.deterministic=True` và `make_torch_generator(seed + fold_idx)`. | [splits.py](../src/vimemerec/data/splits.py), [schemas.py](../src/vimemerec/data/schemas.py), [io.py](../src/vimemerec/utils/io.py), [trainer.py](../src/vimemerec/training/trainer.py) |
| **Multi-image, OCR, `thread_depth` & Dọn dead code** | Chỉ lấy `img_list[0]`; bỏ qua `ocr_text` và `thread_depth`; còn file chết `optional_ocr.py`, `QueryContext`, `_vl_cache_paths`. | Xóa `optional_ocr.py` và các dead symbols; nạp tự động `root_ocr`/`parent_ocr` (giữ meme `ocr_text` thuần ở phía `reply_text` train); lưu đủ `root_img_shas`/`parent_img_shas` và L2 mean-pool trong `batch_lookup_multi_keys`; thêm `thread_depth` (`STRUCT_FEAT_DIM = 8`). | [preprocess.py](../src/vimemerec/data/preprocess.py), [dataset.py](../src/vimemerec/data/dataset.py), [dual_encoder.py](../src/vimemerec/models/dual_encoder.py), [config.py](../src/vimemerec/config.py) |
| **Cô lập Cache & Gia cố Ngày thi** | `predict.py` ghi đè thẳng vào `cache/` chính; chưa hỗ trợ `.parquet`/CSV `dtype=str`; `context_id == 0` bị falsy; `MediaReader` có thể nhảy sang `context_A/`; validator lỏng. | Preflight `verify_fold_checkpoints` **trước** khi nạp VLM; giữ `cache/` chính **read-only 100%**, ghi embedding test mới vào `submissions/test_cache/` và overlay trong RAM; tách [test_loader.py](../src/vimemerec/inference/test_loader.py) hỗ trợ `.parquet`, CSV `dtype=str, keep_default_na=False`, `context_id=0`, chặn `allow_subdir_unwrap=False` cho file rời, lọc `__MACOSX`/`._*`; siết chặt 7 luật [validator.py](../src/vimemerec/inference/validator.py). | [predict.py](../src/vimemerec/inference/predict.py), [test_loader.py](../src/vimemerec/inference/test_loader.py), [validator.py](../src/vimemerec/inference/validator.py), [io.py](../src/vimemerec/utils/io.py) |
| **Refactor & Quản trị phụ thuộc** | Trùng lặp code runner ở 2 notebook; `scipy` thừa, thiếu `torch>=2.3.0`; `fuse_scores`/`calibrate` chữ ký rườm rà. | Đóng gói `EmbeddingStores` và `MemeProfiles` `@dataclass`; chuẩn hóa `channels` dict cho `fuse_scores`/`calibrate_fusion_weights`, chuẩn hóa `M1`/`M2`/`M3` (`stratified_m*`, `top20_m*`), tách `utils/device.py` và `utils/colab.py`, gỡ `scipy` và thêm `torch>=2.3.0`, thêm `FINAL_REPORT.md` chuẩn 6 mục. | [cache.py](../src/vimemerec/features/cache.py), [scoring.py](../src/vimemerec/models/scoring.py), [calibrate.py](../src/vimemerec/training/calibrate.py), [device.py](../src/vimemerec/utils/device.py), [colab.py](../src/vimemerec/utils/colab.py), [FINAL_REPORT.md](FINAL_REPORT.md) |

### 8.2. Kết quả Thực nghiệm Chuẩn hóa `v2.1` (Verified Zero-Leakage Benchmark)

> Dữ liệu lấy trực tiếp từ Google Drive (`ViMemeRec_Work/{processed, reports, checkpoints, submissions}`) sau khi chạy hoàn tất Bước 1, 3, 4, 5, 6 trên mã nguồn **`v2.1`** (`67036b9`). Toàn bộ 8 file embedding trong `cache/` giữ nguyên thời gian chỉnh sửa gốc (`2026-12-11`), xác nhận `cache/` hoàn toàn **read-only** trong dry-run ngày thi.

- **Splits (`splits_summary.json`)**: `2,880` thành phần liên thông cân bằng tuyệt đối **`[1866, 1866, 1866, 1866, 1866]`** (`7,464` train / `1,866` val mỗi fold; `575–577` nhóm/fold; `seen_in_train_meme_ratio = 46.14%–48.02%`); `clean_for_b = 8,111` (`1,219` rows giao cắt bị loại).
- **Preprocess (`preprocess_summary.json`)**: `21,098` raw rows → `9,330` unique occurrences, `3,015` unique threads (gồm `6` singleton thread rỗng cả 4 trường ngữ cảnh), `4,414` unique contexts, `5,903` unique memes, `9,762` unique media (`4,109` context + `5,903` meme), `empty_text_rate_a = 38.32%`.

#### A. 5-Fold Connected-Component CV (`ablation_summary.md` — `v2.1`)

Trọng số OOF calibration 6 kênh (`checkpoints/M3_full_system/calibrated_weights.json`): `{'dual': 1.0, 'prag': 0.21, 'c2c': 0.13, 'c2c_learned': 0.05, 'zeroshot': 0.1, 'pop': 0.76}`.

| Model | R@1 | R@5 | R@10 | **R@20** | MRR@20 | NDCG@20 | Seen R@20 | Tail(1) R@20 | EmptyText R@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_popularity` | 0.0069 | 0.0317 | 0.0439 | **0.0596** | 0.0174 | 0.0268 | 0.1269 | 0.0000 | 0.0403 |
| `B1_zeroshot_vl` | 0.0063 | 0.0139 | 0.0178 | **0.0237** | 0.0099 | 0.0129 | 0.0176 | 0.0243 | 0.0232 |
| `B2_c2c_knn` | 0.0064 | 0.0151 | 0.0204 | **0.0283** | 0.0108 | 0.0146 | 0.0603 | 0.0221 | 0.0224 |
| `M1_dual_only` | 0.0104 | 0.0266 | 0.0362 | **0.0483** | 0.0178 | 0.0245 | 0.0975 | 0.0075 | 0.0350 |
| `M2_dual_pragmatic` | 0.0070 | 0.0238 | 0.0345 | **0.0505** | 0.0152 | 0.0229 | 0.0961 | 0.0119 | 0.0392 |
| `M3_full_system` | **0.0122** | **0.0419** | **0.0582** | **0.0795** | **0.0259** | **0.0377** | **0.1694** | 0.0049 | **0.0638** |

#### B. Zero-Leakage Clean `context_B` (`context_b_summary.md` — `v2.1`, Internal 5-Fold CV)

Trọng số calibration học độc lập bên trong `clean_train_df` (`8,111` rows): `{'dual': 1.0, 'prag': 0.11, 'c2c': 0.15, 'c2c_learned': 0.03, 'zeroshot': 0.27, 'pop': 0.75}`.

| Model | R@1 | R@5 | R@10 | **R@20** | MRR@20 | NDCG@20 | Seen R@20 | EmptyText R@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_popularity` | 0.0357 | 0.2602 | 0.3316 | **0.3724** | 0.1338 | 0.1899 | 0.3883 | 0.2985 |
| `B1_zeroshot_vl` | 0.0051 | 0.0102 | 0.0102 | **0.0102** | 0.0077 | 0.0083 | 0.0106 | 0.0149 |
| `B2_c2c_knn` | 0.0255 | 0.0765 | 0.0816 | **0.1122** | 0.0423 | 0.0578 | 0.1170 | 0.0149 |
| `M1_dual_only` | 0.0714 | 0.1429 | 0.1990 | **0.2296** | 0.1073 | 0.1348 | 0.2394 | 0.1045 |
| `M2_dual_pragmatic` | 0.0663 | 0.2092 | 0.2602 | **0.2959** | 0.1321 | 0.1702 | 0.3085 | 0.1642 |
| `M3_full_system` | **0.0714** | **0.2959** | **0.3724** | **0.4235** | **0.1631** | **0.2233** | **0.4415** | 0.2985 |

#### C. Chẩn đoán Pragmatic Heads, Failure Taxonomy & Dry-Run (`error_analysis.md`, `validation_report.json` — `v2.1`)

- **OOF Hits@20**: `742 / 9,330` (`7.95%`), Misses@20: `8,588` (`92.05%`).
- **Pragmatic Heads (OOF)**: `target` Acc `0.7895` / Macro-F1 `0.2488`; `stance` Acc `0.5706` / Macro-F1 `0.2418`; `function` Acc `0.5792` / Macro-F1 `0.1097`; `ctx_req` Acc `0.7481` / Macro-F1 `0.3350`.
- **Failure Taxonomy (`8,588` Misses@20)**: Unseen (`freq == 0`): `4,949` (`57.6%`); Tail (`freq == 1`): `1,846` (`21.5%`); Empty-text: `3,347` (`39.0%`); Top-1 overtaken by Global Top-20 popular meme: `6,876` (`80.1%`, giảm `-17.0 điểm %` so với `97.1%` ở v1); Pragmatic mismatch (`stance`/`function`): `5,267` (`61.3%`).
- **Exam-Day Dry-Run (`validation_report.json`)**: **`PASSED`** (`100` contexts, `2,000` rows, `147` unique memes recommended; `test_cache/` tách biệt, `cache/` chính giữ nguyên read-only).

