# ViMemeRec — Context-Aware Vietnamese Meme Reply Recommendation

Hệ thống đề xuất meme phản hồi theo ngữ cảnh hội thoại tiếng Việt (**ViMemeThreads**) cho Giai đoạn 2 (Model Development), Giai đoạn 3 (Hidden Recommendation Challenge — Recall@20 trên 100 test contexts) và Giai đoạn 4 (Báo cáo & Oral Defense).

## Kiến trúc tổng thể (v2.1)

1. **Tiền xử lý, Connected-Component Splits & Chống rò rỉ (`data/`)**:
   - Khử trùng lặp `context_A` (`21,098` dòng → `9,330` unique occurrences & `5,903` ảnh meme duy nhất, 0 trùng SHA-256). Giữ lại toàn bộ `6` dòng rỗng cả 4 trường ngữ cảnh với `thread_id` singleton riêng biệt để không bao giờ gộp nhầm vào chung một thread.
   - Tổng hợp nhãn annotator trùng bằng phân phối mềm có trọng số `confidence`.
   - Chia **5-Fold Connected-Component CV** tất định bằng pure-Python **Union-Find** + SHA-256 greedy balancing (0 phụ thuộc phiên bản `numpy`/`sklearn`): `2,880` thành phần liên thông (trên `thread_id`, toàn bộ `root_img_shas`/`parent_img_shas` và `root_text` không rỗng) cân bằng đều **`[1866, 1866, 1866, 1866, 1866]`** qua 5 fold.
   - **Clean `context_B` Zero-Leakage**: loại sạch toàn bộ thành phần liên thông có giao cắt `thread_id`, ảnh hoặc văn bản (`root_text`/`parent_text`) với `context_B` (`196` queries), giữ **`8,111` clean occurrences** (`1,219` bị loại); chạy **internal 5-Fold CV** strictly bên trong `clean_train_df` (cả early stopping lẫn OOF calibration đều **không chạm** `context_B`).
   - Hỗ trợ nạp `root_ocr`/`parent_ocr` (và giữ `ocr_text` của meme thuần ở phía `reply_text` train) cùng `thread_depth` (`STRUCT_FEAT_DIM = 8`).
   - `context.reply` và `labels` (`target`, `stance`, `function`, `context_requirement`) **không bao giờ** đi vào input query; hồ sơ meme (`MemeProfiles`: tần suất, phân phối nhãn Dirichlet-smoothed, `prag_prior_*`, `class_weight_*`, centroid `reply` text) được tính độc lập bên trong từng train fold.

2. **Trích xuất đặc trưng đa phương thức có cache theo SHA-256 (`features/`)**:
   - **`Qwen/Qwen3-VL-Embedding-8B`** (MRL `2048d`, hỗ trợ đổi sang `Qwen/Qwen3-VL-Embedding-2B` bằng 1 dòng config): đọc trực tiếp ảnh bài đăng/bình luận + chữ tiếng Việt trên ảnh + biểu cảm meme (đệm an toàn ảnh siêu nhỏ/dẹt `min_size=64`, `max_aspect_ratio=20.0`, mean-pool L2 tất cả ảnh trên mỗi post/comment).
   - **`google/siglip2-so400m-patch14-384`** (`1152d`): biểu diễn thị giác & template/sticker.
   - **`BAAI/bge-m3`** (`1024d`): mã hóa văn bản tiếng Việt (`root`, `parent`, và `reply` trong train fold).
   - Tự động chọn `bfloat16` (Colab **L4 / A100 / G4**) hoặc `float16` (**T4**), không rơi về `float32` thô trên model 8B, có atomic checkpoint/resume lên Google Drive (`tmp` swap hai bước & slice recovery).

3. **Mô hình Single-Stage Pure-PyTorch `PragmaticDualEncoder` (`models/`)**:
   - **Context Tower**: Chiếu 6 modality tokens (`root_vl`, `root_siglip`, `root_txt`, `parent_vl`, `parent_siglip`, `parent_txt`) → Masked Multi-Head Self-Attention Pooling (xử lý tự nhiên `38.32%` mẫu rỗng text) + `8` đặc trưng cấu trúc (gồm `thread_depth`) → $e_C \in \mathbb{R}^{512}$ + **4 Pragmatic Heads** (`target`, `stance`, `function`, `context_requirement`).
   - **Meme Tower**: Kết hợp `meme_vl`, `meme_siglip`, centroid `reply` text của train fold (có `reply_dropout = 0.30`) và metadata ảnh (`ext`, kích thước, tỷ lệ khung, `is_sprite_like`) → $e_M \in \mathbb{R}^{512}$ cho toàn bộ 5,903 meme.
   - **Loss (v2/v2.1)**: Full-Catalog **5,903-Way Logit-Adjusted Multi-Positive InfoNCE** (`logit_adjust_tau = 0.50`, cộng `+tau * log_prior` trong CE để giải phóng cosine `s_dual` khỏi thiên lệch phổ biến) + **Class-Weighted Confidence Pragmatic Soft Cross-Entropy** (`pragmatic_loss_weight = 0.40`, `class_weight_power = 0.50`).
   - **Scoring & Ensemble (6 kênh chuẩn hóa)**: Kết hợp chuẩn hóa z-score theo query giữa `dual`, `prag` (PMI / log-lift), `c2c` và `c2c_learned` (leave-one-thread-out Softmax-Weighted Top-K Voting trên `100` láng giềng), `zeroshot`, và `pop` (`log(1 + thread_freq)`), hiệu chỉnh OOF `seen_mask`-aware (`[0.0..4.0]`), trung bình 5 fold và khử trùng SHA-256 ra đúng Top-20.

4. **Suy luận ngày thi cô lập & kiểm định cứng (`inference/`)**:
   - **Preflight fail-fast**: kiểm tra checkpoint, `model_kwargs` (`vl_dim`, `siglip_dim`, `text_dim`, `struct_dim`), và đối chiếu chính xác `train_occ_ids.npy` **trước** khi nạp VLM.
   - **Cô lập cache đọc-chỉ**: thư mục `cache/` chính giữ **read-only 100%**; mọi embedding test mới được ghi riêng vào `submissions/test_cache/` và overlay trong RAM.
   - **Hardened Test Loader (`test_loader.py`)**: hỗ trợ `.zip`, thư mục, `.jsonl`, `.json`, `.csv` (`dtype=str, keep_default_na=False`), `.parquet`, `context_id == 0`, multi-image, OCR, chặn nhảy sang thư mục anh em `context_A/`.
   - **Validator 7 luật cứng (`validator.py`)**: chỉ cho phép duy nhất `submission.csv` ở gốc zip, từ chối mọi ô rỗng, kiểm tra block liên tiếp, chuỗi rank chính xác `"1".."20"`, map tên file ↔ SHA-256 không trùng và không nhập nhằng.

## Cấu trúc thư mục

```text
viMemeRec/
├── configs/default.yaml              # Cấu hình toàn pipeline & siêu tham số (v2.1)
├── docs/
│   ├── DEVELOPMENT_LOG.md            # Nhật ký phát triển, sai khác thực tế (v1->v2->v2.1) & Oral Defense Q&A
│   └── FINAL_REPORT.md               # Báo cáo tổng kết 6 mục theo Section 8 của Detail_Final_KHDL.pdf
├── src/vimemerec/
│   ├── config.py                     # Load YAML + dotted CLI overrides
│   ├── utils/                        # io.py (MediaReader), device.py, colab.py, logging.py
│   ├── data/                         # schemas.py, preprocess.py, splits.py (Union-Find + MemeProfiles), dataset.py
│   ├── features/                     # cache.py (EmbeddingStores), image_utils.py, extract_{vl,siglip2,text}.py
│   ├── models/                       # dual_encoder.py, encoding.py, losses.py, scoring.py
│   ├── training/                     # trainer.py (CV + score_fold_ensemble), calibrate.py
│   ├── eval/                         # metrics.py, baselines.py, context_b.py, error_analysis.py
│   └── inference/                    # test_loader.py, predict.py, validator.py
├── scripts/                          # CLI scripts (01..06)
└── notebooks/                        # Colab notebooks cho huấn luyện & ngày thi (dùng run_cli_step)
```

## Chạy nhanh trên Google Colab (Khuyến nghị: `L4 GPU`)

1. Mở [notebooks/01_extract_and_train.ipynb](notebooks/01_extract_and_train.ipynb) trên Google Colab, chọn **Runtime → Change runtime type → `L4 GPU`** (hoặc `A100` / `T4`).
2. Chạy lần lượt các cell để:
   - Mount Google Drive và trỏ `DATA_DIR` tới thư mục `ViMemeData/`.
   - Cài đặt dependencies (`pip install -r requirements.txt && pip install -e . --no-deps`).
   - Tiền xử lý (`scripts/01_preprocess.py`) → Extract & cache embeddings (`scripts/02_extract_features.py`) → Baselines (`scripts/03_run_baselines.py`) → Train 5-Fold CV & Ablation (`scripts/04_train_cv.py --ablation`) → Đánh giá Zero-Leakage trên `context_B` sạch (`scripts/05_eval_context_b.py`).
3. Vào **ngày thi (1 tiếng)**: mở [notebooks/02_exam_day_inference.ipynb](notebooks/02_exam_day_inference.ipynb), trỏ `TEST_PATH` tới tập 100 test contexts, chạy `scripts/06_predict_submission.py` để tạo và kiểm định `submission.zip` trong < 5 phút.

## Chạy qua CLI

```bash
# 1. Tiền xử lý & tạo connected-component 5-fold + clean context_B split
python scripts/01_preprocess.py --config configs/default.yaml

# 2. Extract & cache embeddings lên Drive (có resume; thêm --limit 50 để smoke test)
python scripts/02_extract_features.py --config configs/default.yaml

# 3. Baselines (B0 Popularity, B1 Zero-Shot, B2 C2C kNN)
python scripts/03_run_baselines.py --config configs/default.yaml

# 4. Train 5-Fold CV (+ --ablation để chạy đủ bảng M1/M2/M3 & error_analysis.md)
python scripts/04_train_cv.py --config configs/default.yaml --ablation

# 5. Đánh giá zero-leakage trên context_B (internal 5-fold CV strictly inside clean_train_df)
python scripts/05_eval_context_b.py --config configs/default.yaml

# 6. Suy luận & kiểm định submission.zip ngày thi (main cache/ giữ read-only)
python scripts/06_predict_submission.py --config configs/default.yaml \
  --test-path /content/drive/MyDrive/ViMemeData/test_contexts.zip
```

## Tài liệu Báo cáo & Vấn đáp

- Báo cáo tổng kết đầy đủ 6 phần (chuẩn Mục 8 `Detail_Final_KHDL.pdf`): [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md).
- Nhật ký phát triển, bảng đối chứng v1 → v2 → v2.1 và hướng dẫn Oral Defense: [docs/DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md).
