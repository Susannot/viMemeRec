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
| Số meme duy nhất trong catalog | `5,903` | `100%` duy nhất theo cả SHA-256 và basename |
| Thành phần liên thông (Union-Find, `v2.1`) | `2,880` | Thành phần lớn nhất: `151` occurrences |
| Kích thước mỗi fold (5-Fold CV, `v2.1`) | `1,866` | Cân bằng tuyệt đối `[1866, 1866, 1866, 1866, 1866]` |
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

> [!NOTE]
> Các bảng bên dưới ghi nhận kết quả thực nghiệm đầy đủ **v1 (`47475d0`) -> v2 (`814bb78`)** trên NVIDIA L4. Sau khi chạy lại 5 phút các bước `01, 03, 04, 05, 06` trên Colab với mã nguồn **v2.1** (connected-component splits, `STRUCT_FEAT_DIM=8`, internal 5-Fold Clean `context_B`), cập nhật số liệu mới nhất từ `ViMemeRec_Work/reports/{ablation_summary.md, context_b_summary.md, error_analysis.md}` vào cột **v2.1**.

### 5.1. Bảng Ablation 6 tầng (5-Fold CV)

| Model | Mô tả | R@1 | R@5 | R@10 | **R@20** | MRR@20 | NDCG@20 | Seen R@20 | Tail(1) R@20 | EmptyText R@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_popularity` | Popularity Top-20 (v2) | 0.0070 | 0.0317 | 0.0427 | **0.0602** | 0.0181 | 0.0274 | 0.1290 | 0.0000 | 0.0400 |
| `B1_zeroshot_vl` | Zero-shot `Qwen3-VL-8B` + `SigLIP2` (v2) | 0.0063 | 0.0139 | 0.0178 | **0.0237** | 0.0099 | 0.0129 | 0.0158 | 0.0207 | 0.0232 |
| `B2_c2c_knn` | Softmax-kNN C2C (`K=100`, v2) | 0.0069 | 0.0162 | 0.0217 | **0.0292** | 0.0115 | 0.0154 | 0.0624 | 0.0202 | 0.0218 |
| `M1_dual_only` | Logit-Adjusted Dual-Encoder only (v2) | 0.0078 | 0.0239 | 0.0334 | **0.0460** | 0.0157 | 0.0224 | 0.0918 | 0.0125 | 0.0336 |
| `M2_dual_pragmatic` | Dual-Encoder + Class-Bal. Pragmatic + PMI (v2) | 0.0072 | 0.0198 | 0.0279 | **0.0417** | 0.0138 | 0.0199 | 0.0746 | 0.0213 | 0.0383 |
| `M3_full_system` | **6-Channel Ensemble (v2)** | **0.0130** | **0.0397** | **0.0564** | **0.0797** | **0.0256** | **0.0375** | **0.1708** | 0.0082 | **0.0599** |
| `M3_full_system` | **v2.1 (Connected-Comp. CV)** | *(chờ Colab)* | *(chờ Colab)* | *(chờ Colab)* | *(chờ Colab)* | *(chờ Colab)* | *(chờ Colab)* | *(chờ Colab)* | *(chờ Colab)* | *(chờ Colab)* |

### 5.2. Clean `context_B` (`196` queries)

| Benchmark | v1 (`47475d0`) | v2 (`814bb78`) | v2.1 (Internal 5-Fold Zero-Leakage) |
|---|---:|---:|---:|
| `B0_popularity` R@20 | 0.3724 | 0.3724 | *(chờ Colab)* |
| `B1_zeroshot_vl` R@20 | 0.0102 | 0.0102 | *(chờ Colab)* |
| `B2_c2c_knn` R@20 | 0.0459 | **0.1122** | *(chờ Colab)* |
| `M3_full_system` R@20 | 0.4133 | **0.4133** | *(chờ Colab)* |
| `M3_full_system` MRR@20 | 0.1401 | 0.1346 | *(chờ Colab)* |

### 5.3. Phân tích chuyên sâu các cải tiến (`v1 -> v2`)

1. **Khử Popularity Bias rõ rệt**: Tỷ lệ ca trượt bị Global Top-20 meme chiếm Top-1 giảm mạnh từ **`97.1%`** xuống **`64.3%` (`-32.8 điểm %`)**; `Tail(1) R@20` của `M3` tăng **gấp `3.73x`** (`0.0022 -> 0.0082`); độ đa dạng tập dự đoán dry-run 100 contexts tăng **gấp `3.04x`** (`93 -> 283` unique memes).
2. **Phục hồi nhánh Pragmatic Heads**: Kết hợp class-weighted Soft CE và điểm **PMI / Log-Lift** nâng Macro-F1 đồng loạt ở cả 4 chiều: `target` **`0.1908 -> 0.2706` (`+41.8%`)**, `stance` **`0.2004 -> 0.2481` (`+23.8%`)**, `function` **`0.1049 -> 0.1424` (`+35.7%`)**, `ctx_req` **`0.3041 -> 0.3316` (`+9.0%`)**, giúp calibration kích hoạt đủ **6/6 kênh** dương (`{'dual': 1.0, 'prag': 0.08, 'c2c': 0.27, 'c2c_learned': 0.27, 'zeroshot': 0.04, 'pop': 1.0}`).
3. **Sức mạnh Softmax-kNN Voting**: Đổi từ top-3 mean sang bỏ phiếu `K=100` láng giềng mềm giúp `B2_c2c_knn` tăng **gấp `2.09x`** trên 5-Fold CV (`0.0140 -> 0.0292`) và **gấp `2.44x`** trên `context_B` (`0.0459 -> 0.1122`).
4. **Hiệu ứng Logit Adjustment trên `M1` vs `M3`**: Vì `+\tau \log p(m)` được cộng trong cross-entropy khi train, `M1` đứng một mình không còn thiên vị meme phổ biến (`Tail(1) R@20` tăng gấp `11.4x`: `0.0011 -> 0.0125`); khi tái kết hợp đủ 6 kênh ở `M3`, hệ thống đạt đỉnh đồng thời ở `R@20` (`0.0797`, `+10.8%`), `R@1` (`0.0130`, `+42.9%`), `MRR@20` (`0.0256`, `+14.3%`) và `EmptyText R@20` (`0.0599`, `+9.3%`).
5. **Diễn tập ngày thi (Dry-Run `100` contexts)**: **`PASSED`** (`2,000` rows, `283` unique memes, vượt trọn vẹn 7 luật kiểm định cứng).

---

## 6. Conclusion

Dự án **ViMemeRec (`v2.1`)** đã xây dựng hoàn chỉnh một hệ thống đề xuất meme phản hồi tiếng Việt theo ngữ cảnh hội thoại có tính tái lập cao, kiểm soát chặt rò rỉ dữ liệu ở cả hai benchmark (Union-Find Connected-Component 5-Fold CV và internal 5-Fold Clean `context_B`), chứng minh thực nghiệm tính hiệu quả của mô hình hóa ngữ dụng (**ViMemeShift `any_shift = 64.30%`**, `91.60%` cần ngữ cảnh hội thoại) và cơ chế khử thiên lệch phổ biến 6 kênh.

**Hạn chế & Hướng phát triển**:
- Khoảng `57.9%` ca trượt trên 5-Fold CV đến từ các meme hoàn toàn chưa xuất hiện trong train fold (`freq == 0`); các hướng cải tiến tiếp theo gồm fine-tune LoRA nhẹ trên `Qwen3-VL-Embedding-2B/8B` cho ngữ cảnh ảnh tiếng Việt, tổng hợp caption ngữ nghĩa/OCR cho meme ảnh thuần để thu hẹp khoảng cách cold-start, và mở rộng kiểm thử `VL 2B vs 8B` scaling ablation trên cùng bộ split `v2.1`.
- Về vận hành ngày thi Stage 3, kiến trúc **read-only `cache/` + `submissions/test_cache/`**, preflight kiểm tra toàn vẹn checkpoint/`train_occ_ids.npy`, cùng bộ validator 7 luật đảm bảo tạo `submission.zip` an toàn tuyệt đối trong dưới 5 phút trên GPU Colab.
