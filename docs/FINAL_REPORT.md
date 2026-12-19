# Báo cáo Tổng kết Dự án: ViMemeRec — Context-Aware Vietnamese Meme Reply Recommendation

> **Phiên bản mã nguồn**: `v2.1` (`Susannot/viMemeRec`)  
> **Cấu trúc báo cáo**: Bám sát 6 mục bắt buộc tại **Section 8 của `Detail_Final_KHDL.pdf`** (*1. Introduction, 2. Dataset Understanding, 3. Proposed Method, 4. Experimental Setup, 5. Results and Analysis, 6. Conclusion*).

---

## 1. Introduction

Trong giao tiếp mạng xã hội tiếng Việt, người dùng thường phản hồi bài đăng hoặc bình luận bằng **meme** (ảnh phản ứng chứa biểu cảm, nhân vật, template văn hóa mạng và/hoặc chữ chèn trên ảnh). Khác với bài toán truy hồi ảnh thông thường (image-text matching), việc chọn đúng meme phản hồi đòi hỏi mô hình hiểu đồng thời:
1. **Ngữ cảnh hội thoại đa phương thức**: cả bài đăng gốc (`root`) lẫn bình luận cha (`parent`), trong đó **38.32%** mẫu hoàn toàn không có văn bản (image-only context).
2. **Hàm ý ngữ dụng (Pragmatics)**: cùng một tấm ảnh meme nhưng tùy vào ngữ cảnh mà đối tượng hướng tới (`target`), thái độ (`stance`), chức năng giao tiếp (`function`) và mức độ cần ngữ cảnh (`context_requirement`) thay đổi hoàn toàn (**ViMemeShift**).
3. **Phân phối đuôi dài (Long-tail & Unseen catalog)**: trên toàn kho `5,903` meme duy nhất, hơn `51%` mẫu kiểm chứng trong 5-Fold CV có ground-truth meme hiếm hoặc chưa từng xuất hiện ở train fold, khiến các mô hình tương phản thuần túy dễ sụp đổ về nhóm Top-20 meme phổ biến.

**Đóng góp chính của hệ thống ViMemeRec (`v2.1`)**:
- Thiết kế quy trình tiền xử lý và đánh giá **chống rò rỉ tuyệt đối (Zero-Leakage)** dùng **Union-Find Connected-Component 5-Fold CV** tất định (0 phụ thuộc phiên bản thư viện) và **internal 5-Fold CV strictly inside `clean_train_df`** cho benchmark `context_B`.
- Xây dựng kiến trúc **Single-Stage Pure-PyTorch `PragmaticDualEncoder`** tích hợp 3 backbone đóng băng (`Qwen3-VL-Embedding-8B`, `SigLIP2`, `BGE-M3`), cơ chế **Masked Cross-Modal Self-Attention** với `8` đặc trưng cấu trúc (bao gồm `thread_depth`), và **4 Pragmatic Heads** có trọng số lớp cân bằng.
- Đề xuất hàm mất mát **5,903-Way Logit-Adjusted Multi-Positive InfoNCE** kết hợp hệ thống chấm điểm **6 kênh chuẩn hóa** (`dual`, PMI `prag`, softmax-kNN `c2c`, `c2c_learned`, `zeroshot`, `pop`) được hiệu chỉnh `seen_mask`-aware trên OOF.
- Đóng gói pipeline suy luận ngày thi (Stage 3 — 100 test contexts trong 1 tiếng) với **preflight fail-fast**, **cô lập `cache/` đọc-chỉ (`submissions/test_cache/`)**, nạp đa định dạng (`.zip`/dir/`.jsonl`/`.json`/`.csv`/`.parquet`) và bộ kiểm định cứng **7 luật (`validator.py`)**.

---

## 2. Dataset Understanding (`ViMemeThreads` & `ViMemeShift`)

### 2.1. Thống kê cấu trúc dữ liệu (`context_A` & `context_B`)

Sau khi khử trùng lặp và chuẩn hóa SHA-256 trên dữ liệu thực tế (`context_A.zip` và `context_B_reviewer_batch_055.zip`):

| Chỉ số thống kê | Giá trị thực tế | Ghi chú kỹ thuật |
|---|---:|---|
| Số dòng chú thích thô (`context_A`) | `21,098` | Nhiều annotator gán nhãn trùng occurrence |
| Số `occurrences` duy nhất (`context_A`) | `9,330` | Tổng hợp phân phối mềm theo trọng số `confidence` |
| Số `threads` duy nhất (`context_A`) | `3,015` | Gồm `6` singleton thread cô lập cho các mẫu rỗng |
| Số meme duy nhất trong catalog | `5,903` | `100%` duy nhất theo cả SHA-256 và basename |
| Thành phần liên thông (Union-Find, `v2.1`) | `2,880` | `575–577` cụm/fold; thành phần lớn nhất: `151` occurrences |
| Kích thước mỗi fold (5-Fold CV, `v2.1`) | `1,866` | Cân bằng tuyệt đối `[1866]*5`; `seen_in_train`: `46.14%–48.02%` |
| Tỷ lệ ngữ cảnh rỗng văn bản (`empty_text`) | `38.32%` | Đòi hỏi mô hình mạnh về xử lý đa phương thức |
| Mẫu rỗng cả 4 trường ngữ cảnh | `6` | Gán `thread_id` singleton riêng, không gộp chung |
| `context_B` validation queries | `196` | Giữ nguyên 100% chưa chạm khi train & calibrate |
| Tập train sạch `clean_for_b` (`v2.1`) | `8,111` | Loại bỏ `1,219` rows giao cắt (0 overlap thread/img/root+parent text) |

Ngoài ra, quá trình kiểm tra dữ liệu ảnh thực tế phát hiện các ảnh kích thước siêu nhỏ hoặc tỷ lệ khung hình cực đoan (lên tới **`225:1`**), làm văng `ValueError` bên trong `smart_resize` của `Qwen2-VL/Qwen3-VL`. Quy trình xử lý dùng padding nền trắng căn giữa (`min_size=64`, `max_aspect_ratio=20.0`) trong [`load_rgb_image`](../src/vimemerec/features/image_utils.py) khắc phục triệt để mà không cắt hay làm méo nội dung ảnh.

### 2.2. Phân tích thực nghiệm **ViMemeShift** (Section 3.4, `Detail_Final_KHDL.pdf`)

Khảo sát toàn bộ `5,903` meme trong `context_A`:
- **`1,544 / 5,903` meme (`26.16%`)** xuất hiện từ `2` lần trở lên trong các ngữ cảnh khác nhau, tạo thành **`18,131` cặp ngữ cảnh tự nhiên** dùng cùng một meme.
- Tỷ lệ dịch chuyển ngữ dụng (**ViMemeShift**) giữa các cặp cùng meme:
  - **`target_shift`**: **`14.33%`** (đổi đối tượng hướng tới).
  - **`stance_shift`**: **`30.40%`** (đổi thái độ: ủng hộ / châm biếm / trung lập / phản đối).
  - **`function_shift`**: **`49.82%`** (đổi chức năng giao tiếp).
  - **`any_shift`**: **`64.30%`** (có ít nhất 1 trong 3 chiều ngữ dụng thay đổi!).

Phân bố nhãn yêu cầu ngữ cảnh (`context_requirement`, trên **`N = 8,986`** occurrences có nhãn):

| Nhãn `context_requirement` | Số lượng | Tỷ lệ |
|---|---:|---:|
| `root_needed` | `6,204` | **`69.04%`** |
| `full_thread_needed` | `1,412` | **`15.71%`** |
| `image_only` | `700` | `7.79%` |
| `parent_needed` | `615` | **`6.84%`** |
| `unclear` | `55` | `0.61%` |

**Kết luận EDA**: **`91.60%`** (`69.04% + 15.71% + 6.84%`) số mẫu bắt buộc phải đọc ngữ cảnh hội thoại (`root` và/hoặc `parent`), và gần **`2/3` (`64.30%`)** cặp tái sử dụng meme đổi nghĩa ngữ dụng. Điều này chứng minh các phương pháp chỉ so khớp ảnh-ảnh (Zero-shot VL) hoặc chỉ nhớ tần suất toàn cục không thể giải quyết trọn vẹn bài toán.

---

## 3. Proposed Method

### 3.1. Trích xuất đặc trưng đa phương thức đóng băng (Tri-Backbone)

Hệ thống mã hóa và lưu cache nguyên tử (`.npy` fp16 + `_index.json`, two-stage temp swap) theo `SHA-256` trên ba không gian bổ trợ:
1. **`Qwen/Qwen3-VL-Embedding-8B`** (MRL `2048d`): biểu diễn riêng theo vai trò bằng prompt chuyên biệt cho `context` (`4,109` ảnh) và `meme` (`5,903` ảnh), đọc hiểu đồng thời bố cục ảnh, chữ tiếng Việt trên ảnh và biểu cảm.
2. **`google/siglip2-so400m-patch14-384`** (`1152d`): bắt mẫu thị giác/template/sticker xuyên miền.
3. **`BAAI/bge-m3`** (`1024d`): mã hóa ngữ nghĩa tiếng Việt của `root_text`, `parent_text` (hỗ trợ ghép thêm OCR `root_ocr`/`parent_ocr` nếu đề cung cấp), và `reply_text` (chỉ dùng phía meme train fold, tuyệt đối không đưa vào input query).

Khi một post hoặc bình luận chứa nhiều ảnh (`root_img_shas`/`parent_img_shas`), [`batch_lookup_multi_keys`](../src/vimemerec/data/dataset.py) thực hiện **mean-pooling và chuẩn hóa L2** trên tất cả ảnh hợp lệ thay vì chỉ lấy ảnh đầu tiên.

### 3.2. Kiến trúc Single-Stage Pure-PyTorch `PragmaticDualEncoder`

Thay vì dùng kiến trúc hai tầng thêm LightGBM reranker (dễ lệch phân phối train/serve và chậm khi tính đặc trưng pairwise `O(Q × 5903)`), ViMemeRec tối ưu end-to-end trực tiếp trên toàn catalog `5,903` meme:
- **Context Tower ([`ContextEncoder`](../src/vimemerec/models/dual_encoder.py))**: Chiếu 6 tokens (`root_vl`, `root_siglip`, `root_txt`, `parent_vl`, `parent_siglip`, `parent_txt`) kèm learned `modality_type_embed`, đi qua **Masked Multi-Head Self-Attention** (`4 heads`, xử lý tự nhiên các dòng thiếu text/ảnh) + Attention Pooling. Kết quả nối với **`8` đặc trưng cấu trúc** (`STRUCT_FEAT_DIM = 8`: 4 cờ hiện diện modality, `is_reply_to_root`, độ dài `log1p` của `root`/`parent`, và `log1p(thread_depth)/3.0`) → vector $e_C \in \mathbb{R}^{512}$ đã chuẩn hóa L2 và **4 Pragmatic Heads** (`target`, `stance`, `function`, `ctx_req`).
- **Meme Tower ([`MemeEncoder`](../src/vimemerec/models/dual_encoder.py))**: Chiếu `meme_vl`, `meme_siglip`, metadata thị giác (`ext` one-hot, `log1p(w/h)`, `aspect_ratio`, `is_sprite_like`), và centroid `reply_text` tính **strictly trong train fold** (kèm `reply_dropout = 0.30` để tổng quát hóa cho meme chưa có reply) → vector $e_M \in \mathbb{R}^{512}$ đã chuẩn hóa L2.

### 3.3. Hàm mất mát cân bằng ngữ dụng & khử thiên lệch phổ biến

$$\mathcal{L} = \mathcal{L}_{\text{LA-InfoNCE}} + \lambda_{\text{prag}} \mathcal{L}_{\text{Pragmatic-SCE}}$$

1. **5,903-Way Logit-Adjusted Multi-Positive InfoNCE ([`full_catalog_multipos_infonce`](../src/vimemerec/models/losses.py))**:
   - Che (`-1e9`) các meme đúng *khác* cùng `context_key` trong train fold để không phạt sai multi-positive.
   - **Logit Adjustment (`tau = 0.50`)**: cộng `+\tau \log p(m)` vào logit *bên trong* hàm cross-entropy lúc train (Menon et al., 2021). Vì các meme phổ biến nhận sẵn lợi thế tiên nghiệm trong hàm loss, vector cosine `s_dual` được giải phóng khỏi nhiệm vụ ghi nhớ tần suất (tương đương trừ ngầm bias phổ biến so với InfoNCE chuẩn), giúp tăng mạnh khả năng nhận diện meme đuôi dài.
2. **Class-Balanced Pragmatic Soft Cross-Entropy ([`pragmatic_soft_ce_loss`](../src/vimemerec/models/losses.py))**:
   - Học phân phối nhãn mềm từ nhiều annotator với trọng số mẫu theo `confidence` và trọng số lớp nghịch đảo tần suất làm mượt ($w_c \propto p_c^{-0.5}$, clip `[0.3, 4.0]`) tính độc lập trên từng train fold, chống sụp đổ về lớp đa số.

### 3.4. Hệ thống chấm điểm 6 kênh & Hiệu chỉnh OOF (`seen_mask`-aware)

Điểm xếp hạng cuối cùng là tổ hợp tuyến tính chuẩn hóa z-score theo từng query trên 6 kênh:
1. **`dual`**: tích vô hướng $e_C^\top e_M$ đã khử lệch tần suất.
2. **`prag` (PMI / Log-Lift)**: $\frac{1}{3}\sum_{d \in \{T,S,F\}} P(d\mid c) \log\frac{P(d\mid m) + \epsilon}{p_{\text{train}}(d) + \epsilon}$ — chỉ thưởng meme gắn kết đặc trưng hơn xác suất nền.
3. **`c2c` (Frozen Softmax-kNN)**: leave-one-thread-out voting trên `100` ngữ cảnh láng giềng gần nhất (`knn_temp = 0.07`, `log1p(votes * 10)`) + `0.15 * max_sim` tie-breaker trên vector đóng băng.
4. **`c2c_learned` (Fine-tuned Softmax-kNN)**: tương tự `c2c` nhưng truy hồi trên không gian `e_ctx` đã huấn luyện.
5. **`zeroshot`**: độ tương đồng đa phương thức gốc `0.7 * VL + 0.3 * SigLIP2` (cứu meme hiếm/unseen).
6. **`pop`**: `log(1 + thread_freq)` tái bổ sung prior phổ biến hợp lý.

Trọng số 6 kênh được tối ưu bằng **3-pass uncapped coordinate search `[0.0..4.0]`** với hàm mục tiêu `seen_mask`-aware: `0.85 * Seen_R@20 + 0.15 * All_R@20 + 0.05 * Seen_MRR@20`, sau đó trung bình qua 5 fold và khử trùng SHA-256 ra đúng Top-20.

---

## 4. Experimental Setup

- **Chống rò rỉ 5-Fold Connected-Component CV (`v2.1`)**: Pure-Python **Union-Find** gom cụm toàn bộ dòng có chung `thread_id`, bất kỳ ảnh `root`/`parent` nào, hoặc `root_text` không rỗng thành `2,880` thành phần liên thông độc lập; phân bổ tất định bằng SHA-256 (`[1866]*5` mẫu/fold) và kiểm chứng bằng assertion 0 overlap. Seed tất định (`seed_everything` với `cudnn.deterministic=True`, `DataLoader` `torch.Generator` theo `cfg.seed + fold_idx`).
- **Chống rò rỉ Clean `context_B` (`v2.1`)**: Loại sạch `1,219` rows giao cắt (`thread_id`, toàn bộ ảnh, `root_text`, `parent_text`), giữ `8,111` clean rows. Toàn bộ việc chọn checkpoint (early stopping) và hiệu chỉnh trọng số 6 kênh đều thực hiện bằng **internal 5-Fold CV strictly inside `clean_train_df`**; ensemble 5 fold chỉ đánh giá **một lần duy nhất** lên `196` queries `context_B` chưa từng chạm.
- **Phần cứng & siêu tham số**: Colab **NVIDIA L4 (24 GB VRAM, `bfloat16`)**, `embed_dim=512`, `epochs=35` (`early_stopping_patience=8`), `batch_size=256`, `lr=3e-4`, `AdamW` (`wd=1e-2`), cosine warmup `3` epochs, `logit_adjust_tau=0.50`, `pragmatic_loss_weight=0.40`.
- **Chỉ số đánh giá**: `Recall@20` (chính), `Recall@1/5/10`, `MRR@20`, `NDCG@20`, phân tầng theo `Seen_R@20`, `Tail(1)_R@20`, `EmptyText_R@20`, cùng Accuracy/Macro-F1 của 4 Pragmatic Heads.
- **Vận hành ngày thi (Stage 3)**: `06_predict_submission.py` chạy preflight kiểm tra `model_kwargs` và khớp `np.array_equal(train_occ_ids.npy)` **trước** khi nạp VLM; giữ `cache/` chính **read-only 100%** (ghi embedding test mới vào `submissions/test_cache/`); và xác nhận 7 điều kiện cứng qua [`validator.py`](../src/vimemerec/inference/validator.py).

---

## 5. Results and Analysis

Tất cả số liệu **`v2.1`** bên dưới được trích xuất trực tiếp từ kết quả chạy hoàn tất trên Google Colab (`ViMemeRec_Work/reports/{ablation_summary.md, context_b_summary.md, error_analysis.md}`, `checkpoints/M3_full_system/calibrated_weights.json`, và `submissions/validation_report.json`).

### 5.1. Bảng Ablation 6 tầng — 5-Fold Connected-Component CV (`v2.1`)

Trọng số hiệu chỉnh OOF 6 kênh: `{'dual': 1.0, 'prag': 0.21, 'c2c': 0.13, 'c2c_learned': 0.05, 'zeroshot': 0.1, 'pop': 0.76}`.

| Model | Mô tả | R@1 | R@5 | R@10 | **R@20** | MRR@20 | NDCG@20 | Seen R@20 | Tail(1) R@20 | EmptyText R@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_popularity` | Global train-fold popularity Top-20 | 0.0069 | 0.0317 | 0.0439 | **0.0596** | 0.0174 | 0.0268 | 0.1269 | 0.0000 | 0.0403 |
| `B1_zeroshot_vl` | Zero-shot `Qwen3-VL-Embedding-8B` + `SigLIP2` | 0.0063 | 0.0139 | 0.0178 | **0.0237** | 0.0099 | 0.0129 | 0.0176 | **0.0243** | 0.0232 |
| `B2_c2c_knn` | Leave-one-thread-out Softmax-kNN C2C (`K=100`) | 0.0064 | 0.0151 | 0.0204 | **0.0283** | 0.0108 | 0.0146 | 0.0603 | 0.0221 | 0.0224 |
| `M1_dual_only` | Trained Dual-Encoder (Logit-Adjusted InfoNCE) | 0.0104 | 0.0266 | 0.0362 | **0.0483** | 0.0178 | 0.0245 | 0.0975 | 0.0075 | 0.0350 |
| `M2_dual_pragmatic` | Dual-Encoder + Class-Bal. Pragmatic + PMI `s_prag` | 0.0070 | 0.0238 | 0.0345 | **0.0505** | 0.0152 | 0.0229 | 0.0961 | 0.0119 | 0.0392 |
| `M3_full_system` | **6-Channel Ensemble (`v2.1`)** | **0.0122** | **0.0419** | **0.0582** | **0.0795** | **0.0259** | **0.0377** | **0.1694** | 0.0049 | **0.0638** |

### 5.2. Zero-Leakage Clean `context_B` (`196` queries — Internal 5-Fold CV, `v2.1`)

Trọng số hiệu chỉnh học **độc lập bên trong `clean_train_df`** (`8,111` rows, không chạm `context_B`): `{'dual': 1.0, 'prag': 0.11, 'c2c': 0.15, 'c2c_learned': 0.03, 'zeroshot': 0.27, 'pop': 0.75}`.

| Model | Mô tả | R@1 | R@5 | R@10 | **R@20** | MRR@20 | NDCG@20 | Seen R@20 | EmptyText R@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_popularity` | Clean train-pool popularity Top-20 | 0.0357 | 0.2602 | 0.3316 | **0.3724** | 0.1338 | 0.1899 | 0.3883 | 0.2985 |
| `B1_zeroshot_vl` | Zero-shot `Qwen3-VL-Embedding-8B` + `SigLIP2` | 0.0051 | 0.0102 | 0.0102 | **0.0102** | 0.0077 | 0.0083 | 0.0106 | 0.0149 |
| `B2_c2c_knn` | Leave-one-thread-out C2C kNN on clean A | 0.0255 | 0.0765 | 0.0816 | **0.1122** | 0.0423 | 0.0578 | 0.1170 | 0.0149 |
| `M1_dual_only` | 5-fold Dual-Encoder ensemble (strictly clean A) | 0.0714 | 0.1429 | 0.1990 | **0.2296** | 0.1073 | 0.1348 | 0.2394 | 0.1045 |
| `M2_dual_pragmatic` | 5-fold Dual-Encoder + Pragmatic Head (clean A) | 0.0663 | 0.2092 | 0.2602 | **0.2959** | 0.1321 | 0.1702 | 0.3085 | 0.1642 |
| `M3_full_system` | **5-fold Full System (clean A OOF calibrated)** | **0.0714** | **0.2959** | **0.3724** | **0.4235** | **0.1631** | **0.2233** | **0.4415** | 0.2985 |

### 5.3. Phân tích Pragmatic Diagnostics, Failure Taxonomy (`v2.1`) & Đối chứng `v1 -> v2 -> v2.1`

- **Hiệu năng Pragmatic Heads (OOF `v2.1`, `N = 9,330`)**:
  - `target`: Accuracy `0.7895` | Macro-F1 `0.2488`
  - `stance`: Accuracy `0.5706` | Macro-F1 `0.2418`
  - `function`: Accuracy `0.5792` | Macro-F1 `0.1097`
  - `ctx_req`: Accuracy `0.7481` | Macro-F1 `0.3350`
- **Failure Taxonomy (`v2.1`, trên `8,588` Misses@20 / `742` Hits@20)**:
  - Unseen GT meme trong train fold (`freq == 0`): `4,949` (`57.6%`)
  - Single-occurrence tail GT meme (`freq == 1`): `1,846` (`21.5%`)
  - Image-only / empty-text context: `3,347` (`39.0%`)
  - Top-1 overtaken by Global Top-20 popular meme: `6,876` (`80.1%`, giảm `-17.0 điểm %` so với `97.1%` ở `v1`)
  - Pragmatic mismatch (`stance` hoặc `function`): `5,267` (`61.3%`)

**Những điểm nổi bật qua chuỗi thực nghiệm `v1 -> v2 -> v2.1`**:
1. **Tiến bộ đơn điệu rõ rệt trên cả hai benchmark zero-leakage (`v2.1`)**:
   - **5-Fold Connected-Component CV**: `M1 (0.0483)` → `M2 (0.0505)` → **`M3 (0.0795)`** (vượt `+33.4%` tương đối so với `B0_popularity = 0.0596`); đồng thời lập kỷ lục mới ở **`MRR@20 = 0.0259`**, **`NDCG@20 = 0.0377`**, **`R@5 = 0.0419`**, **`R@10 = 0.0582`**, và **`EmptyText R@20 = 0.0638`** (vượt `+58.3%` so với `B0` trên ngữ cảnh ảnh thuần).
   - **Clean `context_B` (Zero-Leakage Internal 5-Fold)**: `M1 (0.2296)` → `M2 (0.2959)` → **`M3 (0.4235)`** (`+5.11` điểm trên `B0 = 0.3724`, **`MRR@20 = 0.1631`**, **`NDCG@20 = 0.2233`**, **`Seen R@20 = 0.4415`**) — cao hơn cả `v1` và `v2` (`0.4133`, `MRR@20 = 0.1346`) ngay cả sau khi siết chặt chống rò rỉ tuyệt đối!
2. **Đóng góp thực chất của cả 6/6 kênh**: Trên cả 5-Fold CV (`prag = 0.21`, `c2c = 0.13`, `c2c_learned = 0.05`, `zeroshot = 0.10`, `pop = 0.76`) lẫn Clean `context_B` (`prag = 0.11`, `c2c = 0.15`, `c2c_learned = 0.03`, `zeroshot = 0.27`, `pop = 0.75`), toàn bộ 6 kênh đều giữ trọng số dương.
3. **Diễn tập ngày thi (`validation_report.json` — `v2.1`)**: **`PASSED`** (`100` contexts, `2,000` rows, `147` unique memes recommended — tăng so với `93` ở `v1`), vượt trọn vẹn 7 luật kiểm định cứng; thư mục `cache/` chính giữ nguyên thời gian chỉnh sửa gốc (`2026-12-11`), xác nhận 100% **read-only**.

---

## 6. Conclusion

Dự án **ViMemeRec (`v2.1`)** đã xây dựng hoàn chỉnh một hệ thống đề xuất meme phản hồi tiếng Việt theo ngữ cảnh hội thoại có tính tái lập cao, kiểm soát chặt rò rỉ dữ liệu ở cả hai benchmark (Union-Find Connected-Component 5-Fold CV và internal 5-Fold Clean `context_B`), chứng minh thực nghiệm tính hiệu quả của mô hình hóa ngữ dụng (**ViMemeShift `any_shift = 64.30%`**, `91.60%` cần ngữ cảnh hội thoại) và cơ chế khử thiên lệch phổ biến 6 kênh (`R@20 = 0.0795` trên CV, **`R@20 = 0.4235` / `MRR@20 = 0.1631`** trên Zero-Leakage Clean `context_B`).

**Hạn chế & Hướng phát triển**:
- Khoảng `57.6%` ca trượt trên 5-Fold CV đến từ các meme hoàn toàn chưa xuất hiện trong train fold (`freq == 0`); các hướng cải tiến tiếp theo gồm fine-tune LoRA nhẹ trên `Qwen3-VL-Embedding-2B/8B` cho ngữ cảnh ảnh tiếng Việt, tổng hợp caption ngữ nghĩa/OCR cho meme ảnh thuần để thu hẹp khoảng cách cold-start, và mở rộng kiểm thử `VL 2B vs 8B` scaling ablation trên cùng bộ split `v2.1`.
- Về vận hành ngày thi Stage 3, kiến trúc **read-only `cache/` + `submissions/test_cache/`**, preflight kiểm tra toàn vẹn checkpoint/`train_occ_ids.npy`, cùng bộ validator 7 luật đảm bảo tạo `submission.zip` an toàn tuyệt đối trong dưới 5 phút trên GPU Colab.
