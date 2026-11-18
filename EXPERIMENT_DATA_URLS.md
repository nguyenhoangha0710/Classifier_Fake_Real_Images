# EXPERIMENT_DATA_URLS: dữ liệu, checkpoint, notebook và input (cập nhật 18/11/2026)

Nơi tra nhanh mọi dataset / checkpoint / output Kaggle của dự án CAPD, notebook tạo ra chúng và **các input cần Add** cho từng notebook. Bản sao lưu trong claude.ai Project: `claude/EXPERIMENT_DATA_URLS.md`.

- Đường dẫn khi Add Input trên Kaggle: `/kaggle/input/datasets/<owner>/<slug>/...`.
- Mọi notebook nằm trong repo `HoangHa_Code/baselines/capd/` (heatmap: `baselines/capd/heatmap/`).
- Import notebook xong **phải chọn lại GPU** trong Settings (Import làm mất GPU → lỗi `GPU: 0 x none`).

## 1. Dataset đầu vào (mã ngắn dùng ở mục 3)

| Mã | Tên | URL | Dùng cho | Ghi chú |
|---|---|---|---|---|
| **D-TINY** | Tiny-GenImage | https://www.kaggle.com/datasets/yangsangtai/tiny-genimage | Train TN1, test Tiny 10 case | 7 generator × (real ImageNet JPEG / fake PNG). File lớn (Midjourney) tải qua API bị nén zip. |
| **D-MAN** | Manifest GSD All7 seed 42 | https://www.kaggle.com/datasets/hadinho0710/mainfest-train-genimage | Split Tiny train 25.200 / val 2.800 / test 7.000 | Cùng file với `baselines/clip_gsd_tiny_kaggle/gsd_all7_manifests_seed42.zip` |
| **D-BFREE** | B-Free training data (GRIP-UNINA) | https://www.kaggle.com/datasets/baopv051/b-free-training-data | Train TN2 / ablation, test B-Free valid 6 nhánh, mask cho L_pix | PNG 512×512; `valid_list.csv` md5 `72e7b4be2d049029dbedca7e75af91b0`; mask `mask/mask/<id>.png` (0 / 255, mép mềm < 1 %) |
| **D-DINO** | DINOv3 ViT-L/16 weight + repo | https://www.kaggle.com/datasets/hadinho0710/dinov3-weight | Backbone DINOv3 | **PRIVATE** (DINOv3 License). `dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`, repo `dinov3/dinov3_repo` |
| **D-GSD** | GSD-P2 (CLIP full FT + GSD, train B-Free samecat_origBG) | https://www.kaggle.com/datasets/hoangha071005/check-point-gsd-train-bfee-samecat-ori | Dùng lại audit → split TN2 trùng GSD-P2; checkpoint baseline | `gsd_bfree_samecat_origbg_v1/` (audit_train.csv, split_summary.json, best.pt = VE2) |

## 2. Checkpoint và kết quả test

| Model | Run | Thành phần | Checkpoint (train) | Kết quả test | Kết quả chính | Tài liệu |
|---|---|---|---|---|---|---|
| TN1 (train Tiny) | `r2_dinov3` | CAPD, DINOv3 | https://www.kaggle.com/datasets/hadinho0710/checkpoin-capd-train-tiny (PRIVATE, chứa weight DINOv3) | https://www.kaggle.com/datasets/hadinho0710/eval-capd-test-tiny-bfree | Tiny native 99,90; B-Free macro BA 82,5 / AUC 0,870 | `claude/capd_TN1_results.md` |
| **CAPD** (TN2) | `b2_dinov3` | DINOv3 + LoRA + PatchHead + LSE + L_neg + GAP phụ | https://www.kaggle.com/datasets/hadinho0710/check-point-train-capd-bfree | https://www.kaggle.com/datasets/hadinho0710/eval-train-capd-bfee-test-tiny-and-bfree | B-Free 94,9 / 0,988; Tiny 90,3 / 0,985; inner BA 50 | `claude/capd_TN2_eval_results.md` |
| C3 | `b4_dinov3_nogap` | CAPD bỏ GAP phụ + L_gap | https://www.kaggle.com/datasets/hadinho0710/checkpoint-traincapd-no-gap | https://www.kaggle.com/datasets/hadinho0710/test-capd-c3-nogap | B-Free 94,7 / 0,987; Tiny 89,9 / 0,976 | `claude/capd_ablation_results.md` |
| A2 | `b3_dinov3_gap` | DINOv3 + LoRA + GAP + Linear (BCE) | https://www.kaggle.com/datasets/hoangha071005/checkpoint-train-capd-not-patchhead | https://www.kaggle.com/datasets/hoangha071005/test-capd-a2-gap | B-Free 94,7 / 0,992; Tiny 88,1 / 0,986 | `claude/capd_ablation_results.md` |
| A1 | `b5_dinov3_frozen` | DINOv3 đóng băng + GAP + Linear | https://www.kaggle.com/datasets/hadinho0710/checkpoint-train-cadp-frozen | https://www.kaggle.com/datasets/hadinho0710/test-capd-a1-v1335 | B-Free 80,3 / 0,871; Tiny 84,9 / 0,921 | `claude/capd_ablation_results.md` |
| A3 | `b6_dinov3_patchfrozen` | DINOv3 đóng băng + PatchHead + loss đầy đủ | https://www.kaggle.com/datasets/hoangha071005/check-point-train-capd-patchfrozen | https://www.kaggle.com/datasets/hoangha071005/test-eval-capd-a3-kaggle-v1410 | B-Free 79,1 / 0,864; Tiny 80,1 / 0,859 | `claude/capd_ablation_results.md` |
| A2-CLIP | `b7_clip_gap` | CLIP ViT-L/14 + LoRA + GAP + Linear | https://www.kaggle.com/datasets/hadinho0710/check-point-capd-clip-gap | https://www.kaggle.com/datasets/hadinho0710/test-capd-a2clip-gap | B-Free 92,5 / 0,996; Tiny 86,3 / 0,990 | `claude/capd_ablation_results.md` |
| **A2-pix** (đề xuất mô hình chính) | `b8_dinov3_gap_pix` | A2 + head patch + L_pix (mask B-Free) | https://www.kaggle.com/datasets/hoangha071005/checkpoint-capd-gap-fix (đang Private) | https://www.kaggle.com/datasets/hoangha071005/test-capd-a2pix | B-Free **96,6 / 0,996**; Tiny 90,3 / 0,988; định vị samecat_origBG AUC 0,999 / IoU 0,95 | `claude/capd_ablation_results.md` (Bảng 12) |
| GSD-P2 (baseline) | – | CLIP full FT + GSD | https://www.kaggle.com/datasets/hoangha071005/check-point-gsd-train-bfee-samecat-ori | (số do chủ dự án cung cấp 16/11) | B-Free 91,2 / 0,991; Tiny 81,3 / 0,978 | `claude/capd_ablation_results.md` (Bảng 5, 6) |
| Heatmap GSD-P2 | – | điểm patch của GSD-P2 | – | (chưa chạy: `heatmap_gsdp2_kaggle_v1420.ipynb`) | – | – |

Kết quả test ghi theo dạng BA % / AUC ở ngưỡng 0,5, case native.

## 3. Notebook và input cần Add

Thư mục con của checkpoint trong mỗi dataset: `capd_tn2` (CAPD), `capd_tn2_nogap` (C3), `capd_tn2_gap` (A2), `capd_tn2_frozen` (A1), `capd_tn2_patchfrozen` (A3), `capd_tn2_clip_gap` (A2-CLIP), `capd_tn2_gap_pix` (A2-pix). Notebook eval tự tìm `<run>/seed42/best.pt` trong mọi input.

### 3.1 Train (B-Free samecat_origBG, giao thức GSD-P2)

| Model | Notebook | Input cần Add | Settings | Thời gian |
|---|---|---|---|---|
| CAPD | `train_capd_bfree_kaggle_v1750.ipynb` | D-BFREE, D-DINO, D-GSD | GPU T4, Internet ON | khoảng 7 h |
| C3 | `train_capd_bfree_nogap_kaggle_v2300.ipynb` | D-BFREE, D-DINO, D-GSD | GPU T4, Internet ON | khoảng 7,3 h |
| A2 | `train_capd_bfree_gap_kaggle_v2245.ipynb` | D-BFREE, D-DINO, D-GSD | GPU T4, Internet ON | khoảng 7,2 h |
| A1 | `train_capd_bfree_frozen_kaggle_v1130.ipynb` | D-BFREE, D-DINO, D-GSD | GPU T4, Internet ON | khoảng 2,1 h |
| A3 | `train_capd_bfree_patchfrozen_kaggle_v1140.ipynb` | D-BFREE, D-DINO, D-GSD | GPU T4, Internet ON | khoảng 2,1 h |
| A2-CLIP | `train_capd_bfree_clip_gap_kaggle_v1700.ipynb` | D-BFREE, D-GSD (không cần D-DINO) | GPU T4, **Internet ON** (tải CLIP) | khoảng 8,9 h |
| A2-pix | `train_capd_bfree_gap_pix_kaggle_v1420.ipynb` | D-BFREE (cần `mask/mask`), D-DINO, D-GSD | GPU T4, Internet ON | khoảng 6,8 h |
| TN1 (Tiny) | `train_capd_tn1_kaggle_v1830.ipynb` | D-TINY, D-MAN, D-DINO | GPU T4 | – |

Cách chạy chung: `SMOKE=True` → Run All (kiểm tra `[exit] complete`) → `SMOKE=False` → Save & Run All. Hết giờ: Add output phiên trước làm Input, điền `RESUME_FROM`, chạy lại.

### 3.2 Test (Tiny 10 case + B-Free valid 6 nhánh)

Mọi notebook eval dùng chung một code; chỉ khác `EVAL_RUN` mặc định. Bản mới nhất `eval_capd_A2pix_kaggle_v1005.ipynb` chạy được cho mọi run (đổi `EVAL_RUN`).

| Model | Notebook | `EVAL_RUN` | Input cần Add | Settings |
|---|---|---|---|---|
| CAPD | `eval_capd_kaggle_v2300.ipynb` | `b2_dinov3` | D-TINY, D-MAN, D-BFREE, D-DINO, checkpoint CAPD | GPU T4 x2, Internet ON |
| C3 | `eval_capd_C3_kaggle_v0815.ipynb` | `b4_dinov3_nogap` | D-TINY, D-MAN, D-BFREE, D-DINO, checkpoint C3 | GPU T4 x2, Internet ON |
| A2 | `eval_capd_A2_kaggle_v0810.ipynb` | `b3_dinov3_gap` | D-TINY, D-MAN, D-BFREE, D-DINO, checkpoint A2 | GPU T4 x2, Internet ON |
| A1 | `eval_capd_A1_kaggle_v1355.ipynb` | `b5_dinov3_frozen` | D-TINY, D-MAN, D-BFREE, D-DINO, checkpoint A1 | GPU T4 x2, Internet ON |
| A3 | `eval_capd_A3_kaggle_v1410.ipynb` | `b6_dinov3_patchfrozen` | D-TINY, D-MAN, D-BFREE, D-DINO, checkpoint A3 | GPU T4 x2, Internet ON |
| A2-CLIP | `eval_capd_A2clip_kaggle_v0810.ipynb` | `b7_clip_gap` | D-TINY, D-MAN, D-BFREE, checkpoint A2-CLIP (không cần D-DINO) | GPU T4 x2, **Internet ON** |
| A2-pix | `eval_capd_A2pix_kaggle_v1005.ipynb` | `b8_dinov3_gap_pix` | D-TINY, D-MAN, D-BFREE (cần `mask/mask`), D-DINO, checkpoint A2-pix | GPU T4 x2, Internet ON |
| TN1 | `eval_capd_kaggle_v2300.ipynb` | `r2_dinov3` | D-TINY, D-MAN, D-BFREE, D-DINO, checkpoint TN1 | GPU T4 x2 |

GPU 0 test Tiny (`/kaggle/working/capd_eval_tiny`), GPU 1 test B-Free (`/kaggle/working/capd_eval_bfree`). Xong thì tạo dataset **Public** từ output để phân tích.

### 3.3 Heatmap / phân tích

| Việc | Notebook / script | Input cần Add | Ghi chú |
|---|---|---|---|
| Heatmap GSD-P2 | `heatmap/heatmap_gsdp2_kaggle_v1420.ipynb` | D-GSD, D-BFREE, D-TINY | GPU T4, Internet ON. B-Free 100 ID × 4 ảnh + Tiny 280 ảnh (20 real + 20 fake mỗi generator), khoảng 10–15 phút. `FULL_LOC=True` để đo định vị trên toàn bộ B-Free (thêm 1,5–2 h). Output `gsd_heatmaps/` |
| Vẽ heatmap B-Free (6 model) | `heatmap/ablation_17-11/more20/render_ablation_heatmaps.py`, `summary_patch_auc.py` | (chạy ngoài Kaggle) | Đọc `smaps_*.npz` từ output test + ảnh / mask B-Free |
| Vẽ heatmap Tiny | `heatmap/tiny_18-11/render_tiny.py` | (chạy ngoài Kaggle) | Đọc `smaps_native.npz` (mỗi model chỉ lưu 200 ảnh đầu) |
| Heatmap cũ (TN1 / TN2) | `heatmap/render_heatmaps.py`, `heatmap/render_bfree_archive.py` | (chạy ngoài Kaggle) | |
| Tải DINOv3 → dataset private | `dinov3_download_kaggle.ipynb` | – | Link tải từ email Meta là link cá nhân, không chia sẻ |
| Kiểm tra checkpoint | `check_capd_checkpoint.py` | checkpoint cần kiểm | Chạy trong một cell Kaggle, CPU |

Mã nguồn chung: `capd_runtime.py` (model / loss / eval), `capd_bfree.py` (train B-Free), `build_capd_notebooks.py` (sinh lại toàn bộ notebook train / eval).

## 4. Lưu ý bảo mật / license
- D-DINO (`dinov3-weight`) phải **Private**.
- `checkpoin-capd-train-tiny` (TN1) có file `.pt` 1,2 GB **chứa weight DINOv3** (lỗi `state_of` đã sửa 31/10) → phải để **Private**.
- Checkpoint từ 31/10 trở đi (TN2, A1, A2, A3, C3, A2-CLIP, A2-pix) và các output test chỉ chứa LoRA + head (A1: chỉ head, vài KB; còn lại khoảng 12–60 MB), không chứa weight DINOv3 → có thể để Public.
- Checkpoint GSD-P2 là CLIP fine-tune toàn bộ (khoảng 1,2 GB), license CLIP (MIT).
