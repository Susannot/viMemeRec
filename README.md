# ViMemeRec — Context-Aware Vietnamese Meme Reply Recommendation

Hệ thống đề xuất meme phản hồi theo ngữ cảnh hội thoại tiếng Việt (**ViMemeThreads**) cho Giai đoạn 2 (Model Development), Giai đoạn 3 (Hidden Recommendation Challenge — Recall@20 trên 100 test contexts) và Giai đoạn 4 (Báo cáo & Oral Defense).

## Kiến trúc tổng thể

1. **Tiền xử lý & Chống rò rỉ dữ liệu (`data/`)**:
   - Khử trùng lặp `context_A` (`21,098` dòng → `9,330` unique occurrences trên `3,010` threads & `5,903` ảnh meme duy nhất, 0 trùng SHA-256).
   - Tổng hợp nhãn annotator trùng bằng phân phối mềm có trọng số `confidence`.
   - Chia **5-Fold `GroupKFold`** theo `thread_id` (0 trùng `thread_id` và 0 trùng `root_images_sha` giữa train/val) + benchmark sạch trên **`context_B`** (`196` queries, loại bỏ toàn bộ `170` thread trùng = `911` occurrences khỏi train pool).
   - `context.reply` và `labels` (`target`, `stance`, `function`, `context_requirement`) **không bao giờ** đi vào input query; hồ sơ meme (tần suất, phân phối nhãn Dirichlet-smoothed, `prag_prior_*`, `class_weight_*`, centroid `reply` text) được tính riêng bên trong từng train fold.

2. **Trích xuất đặc trưng đa phương thức có cache theo SHA-256 (`features/`)**:
   - **`Qwen/Qwen3-VL-Embedding-8B`** (MRL `2048d`, hỗ trợ đổi sang `Qwen/Qwen3-VL-Embedding-2B` bằng 1 dòng config): đọc trực tiếp ảnh bài đăng/bình luận + chữ tiếng Việt trên ảnh + biểu cảm meme (có đệm an toàn ảnh siêu nhỏ/dẹt `min_size=64`, `max_aspect_ratio=20.0`).
   - **`google/siglip2-so400m-patch14-384`** (`1152d`): biểu diễn thị giác & template/sticker.
   - **`BAAI/bge-m3`** (`1024d`): mã hóa văn bản tiếng Việt (`root`, `parent`, và `reply` trong train fold).
   - Tự động chọn `bfloat16` (Colab **L4 / A100 / G4**) hoặc `float16` (**T4**), có checkpoint/resume lên Google Drive.

3. **Mô hình Single-Stage Pure-PyTorch `PragmaticDualEncoder` (`models/`)**:
   - **Context Tower**: Chiếu 6 modality tokens (`root_vl`, `root_siglip`, `root_txt`, `parent_vl`, `parent_siglip`, `parent_txt`) → Masked Multi-Head Self-Attention Pooling (xử lý tự nhiên `38.32%` mẫu rỗng text) + 7 đặc trưng cấu trúc → $e_C \in \mathbb{R}^{512}$ + **4 Pragmatic Heads** (`target`, `stance`, `function`, `context_requirement`).
   - **Meme Tower**: Kết hợp `meme_vl`, `meme_siglip`, centroid `reply` text của train fold (có `reply_dropout = 0.30`) và metadata ảnh (`ext`, kích thước, tỷ lệ khung, `is_sprite_like`) → $e_M \in \mathbb{R}^{512}$ cho toàn bộ 5,903 meme.
   - **Loss (v2)**: Full-Catalog **5,903-Way Logit-Adjusted Multi-Positive InfoNCE** (`logit_adjust_tau = 0.50`, che các meme đúng khác cùng context) + **Class-Weighted Confidence Pragmatic Soft Cross-Entropy** (`pragmatic_loss_weight = 0.40`, `class_weight_power = 0.50`).
   - **Scoring & Ensemble (v2 — 6 kênh)**: Kết hợp chuẩn hóa z-score theo query giữa `s_dual`, `s_prag` (PMI / log-lift), `s_c2c` và `s_c2c_learned` (leave-one-thread-out Softmax-Weighted Top-K Voting trên `100` láng giềng), `s_zeroshot`, và `log(1 + thread_freq)` được hiệu chỉnh trọng số trên OOF `seen_mask`-aware Recall@20 (`[0.0..4.0]`), trung bình 5 fold và khử trùng SHA-256 ra đúng Top-20.

## Cấu trúc thư mục

```text
viMemeRec/
├── configs/default.yaml              # Cấu hình toàn pipeline & siêu tham số (v2)
├── docs/DEVELOPMENT_LOG.md           # Nhật ký phát triển, sai khác thực tế (v1->v2) & Oral Defense Q&A
├── src/vimemerec/
│   ├── config.py                     # Load YAML + dotted CLI overrides
│   ├── utils/                        # I/O zip/dir, SHA-256, seed, logging
│   ├── data/                         # Schemas, preprocess, leak-free splits, PyTorch Dataset
│   ├── features/                     # Qwen3-VL-Embedding, SigLIP2, BGE-M3, optional OCR hook
│   ├── models/                       # Dual-Encoder, Logit-Adjusted InfoNCE, 6-Channel Scoring & Fusion
│   ├── training/                     # 5-Fold CV trainer & uncapped 6-channel OOF calibration
│   ├── eval/                         # Metrics phân tầng, 6-tier baseline ladder, error analysis
│   └── inference/                    # Suy luận ngày thi & bộ validator 7 điều kiện cứng
├── scripts/                          # CLI scripts (01..06)
└── notebooks/                        # Colab notebooks cho huấn luyện & ngày thi
```

## Chạy nhanh trên Google Colab (Khuyến nghị: `L4 GPU`)

1. Mở [notebooks/01_extract_and_train.ipynb](notebooks/01_extract_and_train.ipynb) trên Google Colab, chọn **Runtime → Change runtime type → `L4 GPU`** (hoặc `A100` / `T4`).
2. Chạy lần lượt các cell để:
   - Mount Google Drive và trỏ `DATA_DIR` tới thư mục `ViMemeData/`.
   - Cài đặt dependencies (`pip install -r requirements.txt && pip install -e . --no-deps`).
   - Tiền xử lý (`scripts/01_preprocess.py`) → Extract & cache embeddings (`scripts/02_extract_features.py`) → Baselines (`scripts/03_run_baselines.py`) → Train 5-Fold CV & Ablation (`scripts/04_train_cv.py --ablation`) → Đánh giá trên `context_B` sạch (`scripts/05_eval_context_b.py`).
3. Vào **ngày thi (1 tiếng)**: mở [notebooks/02_exam_day_inference.ipynb](notebooks/02_exam_day_inference.ipynb), trỏ `TEST_PATH` tới tập 100 test contexts, chạy `scripts/06_predict_submission.py` để tạo và kiểm định `submission.zip` trong < 5 phút.

## Chạy qua CLI

```bash
# 1. Tiền xử lý & tạo 5-fold thread-disjoint + clean context_B split
python scripts/01_preprocess.py --config configs/default.yaml

# 2. Extract & cache embeddings lên Drive (có resume; thêm --limit 100 để smoke test)
python scripts/02_extract_features.py --config configs/default.yaml

# (Tùy chọn) Đổi sang Qwen3-VL-Embedding-2B để chạy ablation scaling
python scripts/02_extract_features.py --config configs/default.yaml \
  --override features.vl_model=Qwen/Qwen3-VL-Embedding-2B features.vl_mrl_dim=1536

# 3. Baselines (B0 Popularity, B1 Zero-Shot, B2 C2C kNN)
python scripts/03_run_baselines.py --config configs/default.yaml

# 4. Train 5-Fold CV (+ --ablation để chạy đủ bảng M1/M2/M3 & error_analysis.md)
python scripts/04_train_cv.py --config configs/default.yaml --ablation

# 5. Đánh giá zero-leak trên context_B (196 queries)
python scripts/05_eval_context_b.py --config configs/default.yaml

# 6. Suy luận & kiểm định submission.zip ngày thi
python scripts/06_predict_submission.py --config configs/default.yaml \
  --test-path /content/drive/MyDrive/ViMemeData/test_contexts.zip
```

## Nhật ký Phát triển & Tài liệu Báo cáo / Vấn đáp

- Xem toàn bộ lịch sử triển khai, các sai khác thực tế (phần cứng, lỗi ảnh tỷ lệ cực đoan, thay đổi kiến trúc v1 → v2), bảng đối chứng thực nghiệm và gợi ý trả lời vấn đáp tại [docs/DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md).
