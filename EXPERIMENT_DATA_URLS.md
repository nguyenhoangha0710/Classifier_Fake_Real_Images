# EXPERIMENT_DATA_URLS: dữ liệu, checkpoint, notebook và input (cập nhật 30/11/2026, 20:30)

Nơi tra nhanh mọi dataset / checkpoint / output Kaggle của dự án CAPD, notebook tạo ra chúng và **các input cần Add** cho từng notebook. Bản sao lưu trong claude.ai Project: `claude/EXPERIMENT_DATA_URLS.md`.

- Đường dẫn khi Add Input trên Kaggle: `/kaggle/input/datasets/<owner>/<slug>/...`.
- Mọi notebook nằm trong repo `HoangHa_Code/baselines/capd/` (heatmap: `baselines/capd/heatmap/`).
- Import notebook xong **phải chọn lại GPU** trong Settings (Import làm mất GPU → lỗi `GPU: 0 x none`).
- **Mới 26/11:** mọi output train / eval đều có log train theo bước (`<run>/seed42/train_steps.csv`, 9.450 dòng) và `history.json` (theo VE). Output eval chép lại cả thư mục train, nên checkpoint Private vẫn lấy được log từ output eval Public. Cách tải không cần đăng nhập: mục 5.

## 1. Dataset đầu vào (mã ngắn dùng ở mục 3)

| Mã | Tên | URL | Dùng cho | Ghi chú |
|---|---|---|---|---|
| **D-TINY** | Tiny-GenImage | https://www.kaggle.com/datasets/yangsangtai/tiny-genimage | Train TN1, test Tiny 10 case | 7 generator × (real ImageNet JPEG / fake PNG). File lớn (Midjourney) tải qua API bị nén zip. |
| **D-MAN** | Manifest GSD All7 seed 42 | https://www.kaggle.com/datasets/hadinho0710/mainfest-train-genimage | Split Tiny train 25.200 / val 2.800 / test 7.000 | Cùng file với `baselines/clip_gsd_tiny_kaggle/gsd_all7_manifests_seed42.zip` |
| **D-BFREE** | B-Free training data (GRIP-UNINA) | https://www.kaggle.com/datasets/baopv051/b-free-training-data | Train TN2 / ablation, test B-Free valid 6 nhánh, mask cho L_pix | PNG 512×512; `valid_list.csv` md5 `72e7b4be2d049029dbedca7e75af91b0`; mask `mask/mask/<id>.png` (0 / 255, mép mềm < 1 %) |
| **D-DINO** | DINOv3 ViT-L/16 weight + repo | https://www.kaggle.com/datasets/hadinho0710/dinov3-weight | Backbone DINOv3 | **Phải PRIVATE** (DINOv3 License). ⚠️ Kiểm 26/11: **đang Public** (API trả 200 khi chưa đăng nhập). `dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`, repo `dinov3/dinov3_repo` |
| **D-DINO-BS** | DINOv3 ViT-B/16 và ViT-S/16 weight (26/11) | https://www.kaggle.com/datasets/hoangha071005/dinov3-vitb16 · https://www.kaggle.com/datasets/hoangha071005/dinov3-vits16 | Backbone A2-pix ViT-B / ViT-S | **Phải PRIVATE** (DINOv3 License). ⚠️ Kiểm 26/11 14:30: vẫn **Public**. File ở gốc dataset: `/kaggle/input/datasets/hoangha071005/dinov3-vitb16/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` (343 MB), `/kaggle/input/datasets/hoangha071005/dinov3-vits16/dinov3_vits16_pretrain_lvd1689m-08c60483.pth` (87 MB) |
| **D-GSD** | GSD-P2 (CLIP full FT + GSD, train B-Free samecat_origBG) | https://www.kaggle.com/datasets/hoangha071005/check-point-gsd-train-bfee-samecat-ori | Dùng lại audit → split TN2 trùng GSD-P2; checkpoint baseline | `gsd_bfree_samecat_origbg_v1/` (audit_train.csv, split_summary.json, best.pt = VE2) |

## 2. Checkpoint và kết quả test

| Model | Run | Thành phần | Checkpoint (train) | Kết quả test | Kết quả chính | Tài liệu |
|---|---|---|---|---|---|---|
| TN1 (train Tiny) | `r2_dinov3` | CAPD, DINOv3 | https://www.kaggle.com/datasets/hadinho0710/checkpoin-capd-train-tiny (chứa weight DINOv3 → phải Private; ⚠️ 26/11 đang Public) | https://www.kaggle.com/datasets/hadinho0710/eval-capd-test-tiny-bfree | Tiny native 99,90; B-Free macro BA 82,5 / AUC 0,870 | `claude/capd_TN1_results.md` |
| **CAPD** (TN2) | `b2_dinov3` | DINOv3 + LoRA + PatchHead + LSE + L_neg + GAP phụ | https://www.kaggle.com/datasets/hadinho0710/check-point-train-capd-bfree | https://www.kaggle.com/datasets/hadinho0710/eval-train-capd-bfee-test-tiny-and-bfree | B-Free 94,9 / 0,988; Tiny 90,3 / 0,985; inner BA 50 | `claude/capd_TN2_eval_results.md` |
| C3 | `b4_dinov3_nogap` | CAPD bỏ GAP phụ + L_gap | https://www.kaggle.com/datasets/hadinho0710/checkpoint-traincapd-no-gap | https://www.kaggle.com/datasets/hadinho0710/test-capd-c3-nogap | B-Free 94,7 / 0,987; Tiny 89,9 / 0,976 | `claude/capd_ablation_results.md` |
| A2 | `b3_dinov3_gap` | DINOv3 + LoRA + GAP + Linear (BCE) | https://www.kaggle.com/datasets/hoangha071005/checkpoint-train-capd-not-patchhead | https://www.kaggle.com/datasets/hoangha071005/test-capd-a2-gap | B-Free 94,7 / 0,992; Tiny 88,1 / 0,986 | `claude/capd_ablation_results.md` |
| A1 | `b5_dinov3_frozen` | DINOv3 đóng băng + GAP + Linear | https://www.kaggle.com/datasets/hadinho0710/checkpoint-train-cadp-frozen | https://www.kaggle.com/datasets/hadinho0710/test-capd-a1-v1335 | B-Free 80,3 / 0,871; Tiny 84,9 / 0,921 | `claude/capd_ablation_results.md` |
| A3 | `b6_dinov3_patchfrozen` | DINOv3 đóng băng + PatchHead + loss đầy đủ | https://www.kaggle.com/datasets/hoangha071005/check-point-train-capd-patchfrozen | https://www.kaggle.com/datasets/hoangha071005/test-eval-capd-a3-kaggle-v1410 | B-Free 79,1 / 0,864; Tiny 80,1 / 0,859 | `claude/capd_ablation_results.md` |
| A2-CLIP | `b7_clip_gap` | CLIP ViT-L/14 + LoRA + GAP + Linear | https://www.kaggle.com/datasets/hadinho0710/check-point-capd-clip-gap | https://www.kaggle.com/datasets/hadinho0710/test-capd-a2clip-gap | B-Free 92,5 / 0,996; Tiny 86,3 / 0,990 | `claude/capd_ablation_results.md` |
| **A2-pix** (mô hình chính, ViT-L/16) | `b8_dinov3_gap_pix` | A2 + head patch + L_pix (mask B-Free) | https://www.kaggle.com/datasets/hoangha071005/checkpoint-capd-gap-fix (**Private**, kiểm 26/11: API 403) | https://www.kaggle.com/datasets/hoangha071005/test-capd-a2pix (Public, có cả best.pt, ve_00X.pt, train_steps.csv, history.json) | B-Free **96,6 / 0,996**; Tiny 90,3 / 0,988; định vị samecat_origBG AUC 0,999 / IoU 0,95 | `claude/capd_ablation_results.md` (Bảng 12) |
| **A2-pix ViT-S/16** (26/11) | `b10_dinov3s_gap_pix` | A2-pix, backbone DINOv3 ViT-S/16 | https://www.kaggle.com/datasets/hadinho0710/checkpoint-absolute-capdbfree-pix-vits-dino (thư mục `capd_tn2_gap_pix_vits/b10_dinov3s_gap_pix/seed42/`) | https://www.kaggle.com/datasets/hadinho0710/test-capd-a2pix-vits (notebook `eval_capd_A2pix_vits_kaggle_v1450.ipynb`) | **Test:** B-Free macro 93,6 / 0,990 (FPR5 93,9); Tiny native 81,3 / 0,886 (real recall 85%). Train 2,56 h, best = VE3 (val_loss 0,0701); trainable 590.594 / tổng 22,2M. Val VE3: native BA 99,33 / AUC 0,99995; processed BA 95,35 / AUC 0,9939 (ViT-L A2-pix VE2: 99,92 / 99,23) | `claude/capd_ablation_plan.md` |
| **A2-pix ViT-B/16** (26/11) | `b9_dinov3b_gap_pix` | A2-pix, backbone DINOv3 ViT-B/16 | https://www.kaggle.com/datasets/hoangha071005/checkpoint-absolute-capd-bree-pix-vitb16-dino (thư mục `capd_tn2_gap_pix_vitb/b9_dinov3b_gap_pix/seed42/`) | https://www.kaggle.com/datasets/hoangha071005/test-capda2pixel-vitb16-dino (notebook `eval_capd_A2pix_vitb_kaggle_v1500.ipynb`) | **Test:** B-Free macro 93,8 / 0,996 (FPR5 96,9); Tiny native 82,0 / 0,956. Train 2,90 h, best = VE2 (val_loss 0,0272); trainable 1.181.186; best.pt 9,5 MB. Val VE2: native BA 99,83 / AUC 0,999995; processed BA 98,28 / AUC 0,9983; pix AUC 0,997 / IoU@0 0,90 | `claude/capd_ablation_plan.md` |
| A2-pix LoRA rank 4 (27/11) | `p5_gap_pix_r4` | A2-pix ViT-L, LoRA r=4 (alpha 4) | https://www.kaggle.com/datasets/hadinho0710/check-point-test-bfree-a2pix-r4 (`capd_a2pix_abl/p5_gap_pix_r4/seed42/`) | https://www.kaggle.com/datasets/hadinho0710/test-capd-a2pix-r4 (`capd_eval_{bfree,tiny}/p5_gap_pix_r4/seed42/`; notebook `eval_capd_A2pix_r4_kaggle_v1345.ipynb`) | **Test:** B-Free macro 96,6 / 0,995 (FPR5 97,5, τ = −5,37); Tiny native **91,7** / 0,991 (FPR5 95,0). Train 6,84 h, best VE2 val_loss 0,0115; trainable 1.574.914 | `claude/capd_ablation_results.md` (Bảng 15) |
| A2-pix LoRA rank 16 (27/11) | `p5_gap_pix_r16` | A2-pix ViT-L, LoRA r=16 (alpha 16) | https://www.kaggle.com/datasets/hoangha071005/checkpoint-capd-bfree-a2pix-r16 (`capd_a2pix_abl/p5_gap_pix_r16/seed42/`) | https://www.kaggle.com/datasets/hoangha071005/test-capd-a2pix-r16 (`capd_eval_{bfree,tiny}/p5_gap_pix_r16/seed42/`; notebook `eval_capd_A2pix_r16_kaggle_v1345.ipynb`) | **Test:** B-Free macro 95,8 / **0,996** (FPR5 97,7, τ = −5,78); Tiny native 89,1 / **0,992** (FPR5 94,6). Train 7,15 h, best VE2 val_loss 0,0072; trainable 6.293.506 | `claude/capd_ablation_results.md` (Bảng 15) |
| A2-pix LoRA last-6 (28/11) | `p6_gap_pix_last6` | A2-pix ViT-L r=8, LoRA chỉ block 19–24 | https://www.kaggle.com/datasets/hadinho0710/test-capd-a2pix-last6 (output **train**, dù tên là test: `capd_a2pix_abl/p6_gap_pix_last6/seed42/`) | https://www.kaggle.com/datasets/hadinho0710/output-test-a2pix-last6 (notebook `eval_capd_A2pix_last6_kaggle_v2340.ipynb`) | **Test:** B-Free macro 88,7 / 0,956 (FPR5 90,1); selfcond_origBG AUC 0,785; Tiny native 90,4 / 0,980. Train 3,27 h, best VE2 val_loss 0,0532; trainable 788.482; val VE2 native BA 98,68 / AUC 0,9987, processed BA 97,90; pix AUC 0,989 / IoU@0 0,84 | `claude/capd_ablation_results.md` (Bảng 16) |
| A2-pix LoRA last-12 (28/11) | `p6_gap_pix_last12` | A2-pix ViT-L r=8, LoRA chỉ block 13–24 | https://www.kaggle.com/datasets/hoangha071005/test-capd-last12 (output **train**: `capd_a2pix_abl/p6_gap_pix_last12/seed42/`) | https://www.kaggle.com/datasets/hoangha071005/output-test-a2pix-last12 (notebook `eval_capd_A2pix_last12_kaggle_v2340.ipynb`) | **Test:** B-Free macro 91,9 / 0,977 (FPR5 93,9); selfcond_origBG AUC 0,871; Tiny native 90,5 / 0,988. Train 4,42 h, best VE2 val_loss 0,0266; trainable 1.574.914; val VE2 native BA 99,68 / AUC 0,9999, processed BA 98,75; pix AUC 0,995 / IoU@0 0,89 | `claude/capd_ablation_plan.md` |
| Ablation A2-pix P0–P5 (25/11) | `p0_…`–`p5_…` | xem `capd_ablation_plan.md` | (chưa có dataset output public) | – | – | `claude/capd_ablation_plan.md` |
| GSD-LoRA G1 / G2 (25/11) | `g1` / `g2` | CLIP + LoRA (G2 thêm L_pix) trên pipeline GSD-P2 | (chưa có dataset output public) | – | – | `claude/capd_ablation_plan.md` |
| GSD-P2 (baseline) | – | CLIP full FT + GSD | https://www.kaggle.com/datasets/hoangha071005/check-point-gsd-train-bfee-samecat-ori | https://www.kaggle.com/datasets/hoangha071005/test-gsd-train-bfree-test-bfree (B-Free), https://www.kaggle.com/datasets/hoangha071005/gsd-train-bfree-test-tiny (Tiny) | B-Free 91,2 / 0,991; Tiny 81,3 / 0,978 | `claude/capd_ablation_results.md` (Bảng 5, 6) |
| Heatmap GSD-P2 | – | điểm patch của GSD-P2 | – | package `heatmap/gsd_heatmaps_package` (chạy 18/11) | AUC patch samecat_origBG trung vị 0,22 | `claude/capd_ablation_results.md` |

Kết quả test ghi theo dạng BA % / AUC ở ngưỡng 0,5, case native.

**Log train (train_steps.csv) đã kiểm 26/11 trong output eval Public**, đường dẫn `capd_eval_bfree/<run>/seed42/train_steps.csv`: CAPD `b2_dinov3`, C3 `b4_dinov3_nogap`, A2 `b3_dinov3_gap`, A1 `b5_dinov3_frozen`, A3 `b6_dinov3_patchfrozen`, A2-CLIP `b7_clip_gap`, A2-pix `b8_dinov3_gap_pix` (đều 9.450 bước). ViT-S: trong checkpoint, `capd_tn2_gap_pix_vits/b10_dinov3s_gap_pix/seed42/train_steps.csv`.
Cột: `ve, step, global_step, loss, l_img, l_neg, l_gap, l_pix, lambda_gap, lr_lora, lr_head, grad_norm, amp_scale, amp_skipped, nonfinite_total, sec_per_img, peak_vram_gb`.
**LR thực tế:** warmup tuyến tính 500 bước rồi **cố định** (LoRA 1e-4, head 1e-3), không cosine (khác `model_de_xuat_CAPD.md`).

## 3. Notebook và input cần Add

Thư mục con của checkpoint trong mỗi dataset: `capd_tn2_gap_pix_vitb` / `capd_tn2_gap_pix_vits` (A2-pix ViT-B / ViT-S, 26/11), `capd_a2pix_abl` (ablation P0–P5, 25/11), `gsd_lora_bfree_v1` / `gsd_lora_pix_bfree_v1` (G1 / G2), `capd_tn2` (CAPD), `capd_tn2_nogap` (C3), `capd_tn2_gap` (A2), `capd_tn2_frozen` (A1), `capd_tn2_patchfrozen` (A3), `capd_tn2_clip_gap` (A2-CLIP), `capd_tn2_gap_pix` (A2-pix). Notebook eval tự tìm `<run>/seed42/best.pt` trong mọi input.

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
| **Ablation A2-pix P0–P5** (25/11) | `train_capd_bfree_a2pix_ablation_kaggle_v1530.ipynb` (chọn `VARIANT`) | D-BFREE (cần `mask/mask`), D-DINO, D-GSD | GPU T4 (T4 x2 nếu 2 variant), Internet ON | P0/P2/P4/P5 ~7 h, P1 ~3–4 h, P3 ~7–8 h |
| **A2-pix DINOv3 ViT-B/16** (26/11) ✅ xong | `train_capd_bfree_gap_pix_vitb_kaggle_v1145.ipynb` (run `b9_dinov3b_gap_pix`) | D-BFREE (cần `mask/mask`), **D-DINO-BS**, D-DINO (repo), D-GSD | GPU T4, Internet ON | **2,90 h** (đo thật) → output `hoangha071005/checkpoint-absolute-capd-bree-pix-vitb16-dino` |
| **A2-pix DINOv3 ViT-S/16** (26/11) ✅ xong | `train_capd_bfree_gap_pix_vits_kaggle_v1145.ipynb` (run `b10_dinov3s_gap_pix`) | D-BFREE (cần `mask/mask`), **D-DINO-BS**, D-DINO (repo), D-GSD | GPU T4, Internet ON | **2,56 h** (đo thật) → output `hadinho0710/checkpoint-absolute-capdbfree-pix-vits-dino` |
| **A2-pix LoRA block cuối P6** (27/11) | `train_capd_bfree_a2pix_last6_kaggle_v1645.ipynb` (run `p6_gap_pix_last6`, LoRA block 19–24) · `train_capd_bfree_a2pix_last12_kaggle_v1645.ipynb` (run `p6_gap_pix_last12`, block 13–24) | D-BFREE (cần `mask/mask`), D-DINO, D-GSD | GPU T4 (T4 x2 nếu `VARIANT = ['P6_last6', 'P6_last12']`), Internet ON | ước tính ~3–4 h / ~4,5–5,5 h → output `/kaggle/working/capd_a2pix_abl/p6_gap_pix_last{6,12}/` |
| **A2-pix cosine LR P7** (29/11) | `train_capd_bfree_a2pix_cosine_kaggle_v1710.ipynb` (run `p7_gap_pix_cosine`: warmup 500 + cosine về 0,01 × LR; còn lại = A2-pix r8, 24 block) | D-BFREE (cần `mask/mask`), D-DINO, D-GSD | GPU T4, Internet ON | ước tính ~7 h → output `/kaggle/working/capd_a2pix_abl/p7_gap_pix_cosine/` (log có `lr_lora` / `lr_head`) |
| **A2-pix adapter Effort P8** (30/11) | `train_capd_bfree_a2pix_effort_kaggle_v2030.ipynb` (`VARIANT = ['P8_effort', 'P8_effort_lr2e4']`: SVD residual rank 1 trên q/k/v/proj × 24 thay LoRA, 198.754 tham số; LR adapter 1e-4 / 2e-4) | D-BFREE (cần `mask/mask`), D-DINO, D-GSD | GPU T4 (T4 x2 cho 2 variant), Internet ON | ước tính ~6–7 h / run → output `/kaggle/working/capd_a2pix_abl/p8_gap_pix_effort*/` |
| **GSD-LoRA G1 / G2** (25/11) | `baselines/clip_gsd_tiny_kaggle/train_gsd_lora_bfree_kaggle_v1600.ipynb` (`RUN = ['G1', 'G2']`) | D-BFREE (G2 cần `mask/mask`), D-GSD (dùng lại audit) | GPU T4 (x2 cho 2 run), **Internet ON** (tải CLIP) | ước tính 3 VE ≈ 11–13 h → có thể cần 2 phiên (tự resume) |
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
| A2-pix LoRA r4 / r16 (27/11) | `eval_capd_A2pix_r4_kaggle_v1345.ipynb` / `eval_capd_A2pix_r16_kaggle_v1345.ipynb` | `p5_gap_pix_r4` / `p5_gap_pix_r16` (đặt sẵn) | D-TINY, D-MAN, D-BFREE, D-DINO, checkpoint r4 / r16 (link mục 2) | GPU T4 x2, Internet ON |
| A2-pix LoRA last-6 / last-12 (28/11) | `eval_capd_A2pix_last6_kaggle_v2340.ipynb` / `eval_capd_A2pix_last12_kaggle_v2340.ipynb` | `p6_gap_pix_last6` / `p6_gap_pix_last12` (đặt sẵn, tự thêm `lora_last_n`) | D-TINY, D-MAN, D-BFREE, D-DINO, checkpoint last-6 / last-12 (link mục 2) | GPU T4 x2, Internet ON. Notebook eval cũ không load được (thiếu `lora_last_n`) |
| Ablation A2-pix P0–P5 | `eval_capd_A2pix_ablation_kaggle_v1530.ipynb` | `p0_gap_pix_s43`, `p0_gap_pix_s44`, `p1_gap_pix_frozen`, `p2_gap_pix_lam025/05/2`, `p3_gap_pix_diffmask`, `p4_gap_pix_pos025/075`, `p5_gap_pix_r4/r16` | D-TINY, D-MAN, D-BFREE, D-DINO, checkpoint của run | GPU T4 x2, Internet ON |
| **A2-pix ViT-S/16** (26/11 14:50) | `eval_capd_A2pix_vits_kaggle_v1450.ipynb` | `b10_dinov3s_gap_pix` (mặc định, SMOKE=True) | D-TINY, D-MAN, D-BFREE, `hoangha071005/dinov3-vits16`, D-DINO (repo), `hadinho0710/checkpoint-absolute-capdbfree-pix-vits-dino` | GPU T4 x2, Internet ON; ước tính B-Free ~1 h, Tiny ~30 phút |
| **A2-pix ViT-B/16** (26/11 15:00) | `eval_capd_A2pix_vitb_kaggle_v1500.ipynb` | `b9_dinov3b_gap_pix` (mặc định, SMOKE=True) | D-TINY, D-MAN, D-BFREE, `hoangha071005/dinov3-vitb16`, D-DINO (repo), `hoangha071005/checkpoint-absolute-capd-bree-pix-vitb16-dino` | GPU T4 x2, Internet ON; ước tính B-Free ~1–1,5 h, Tiny ~40 phút |
| A2-pix ViT-B / ViT-S | `eval_capd_A2pix_dino_sizes_kaggle_v1145.ipynb` | `b9_dinov3b_gap_pix`, `b10_dinov3s_gap_pix` | D-TINY, D-MAN, D-BFREE, D-DINO-BS, D-DINO (repo), checkpoint của run (ViT-S: **`hadinho0710/checkpoint-absolute-capdbfree-pix-vits-dino`**) | GPU T4 x2, Internet ON |
| GSD-LoRA G1 / G2 | `baselines/clip_gsd_tiny_kaggle/test_gsd_bfree_samecat_origbg_tiny9_and_bfree_kaggle.ipynb` (notebook GSD cũ) | – (tự tìm `best.pt` cạnh `run_state.json`) | output train G1 hoặc G2 (thay D-GSD), D-BFREE, D-TINY, D-MAN | GPU T4, Internet ON; mỗi lần chỉ Add 1 checkpoint |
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

### 3.4 Hình cho tiểu luận (26/11)

Danh sách hình và mục tương ứng: `claude/tieu_luan_hinh.md`.

| Việc | Notebook / script | Input | Ghi chú |
|---|---|---|---|
| Hình kết quả H1–H7 (bias codec, TN1 vs TN2, độ bền Tiny, ablation ΔAUC, hiệu chỉnh ngưỡng, so GSD-P2, kiến trúc A2-pix) | `make_figs.py` | không cần (số liệu nhập sẵn từ các file kết quả) | chạy local, matplotlib |
| Hình train theo VE T1, T2, T4 | `make_train_figs.py` | không cần | chạy local |
| Loss theo bước T5, train vs val T6, LR + chuẩn gradient T3 | `make_step_figs.py` | `a2pix_train_steps.csv` (lấy từ `test-capd-a2pix`, mục 5) | chạy local |
| Đường loss từ output Kaggle + phân bố z real/fake (K1–K3) | `hinh_tieu_luan_kaggle.ipynb` | `test-capd-a2pix`, `test-capd-a2-gap`, `eval-train-capd-bfee-test-tiny-and-bfree` (+ checkpoint nếu có quyền) | CPU, không cần GPU |

Mã nguồn chung: `capd_runtime.py` (model / loss / eval), `capd_bfree.py` (train B-Free), `build_capd_notebooks.py` (sinh lại toàn bộ notebook train / eval).

## 4. Lưu ý bảo mật / license
- ⚠️ **Kiểm 26/11 14:30 (API khi chưa đăng nhập):** `hadinho0710/dinov3-weight`, `hoangha071005/dinov3-vitb16`, `hoangha071005/dinov3-vits16` và `hadinho0710/checkpoin-capd-train-tiny` (chứa weight DINOv3) **đều đang Public** → cần chuyển **Private** (DINOv3 License).
- D-DINO, D-DINO-BS phải **Private**.
- `checkpoin-capd-train-tiny` (TN1) có file `.pt` 1,2 GB **chứa weight DINOv3** (lỗi `state_of` đã sửa 31/10) → phải để **Private**.
- Checkpoint từ 31/10 trở đi (TN2, A1, A2, A3, C3, A2-CLIP, A2-pix, A2-pix ViT-S / ViT-B) và các output test chỉ chứa LoRA + head (A1: chỉ head, vài KB; ViT-S best.pt 4,8 MB; còn lại khoảng 12–60 MB), không chứa weight DINOv3 → có thể để Public.
- Checkpoint GSD-P2 là CLIP fine-tune toàn bộ (khoảng 1,2 GB), license CLIP (MIT).

## 5. Tải file từ dataset Public không cần đăng nhập (dùng cho agent / máy không có kaggle.json)
- Liệt kê file: `https://www.kaggle.com/api/v1/datasets/list/<owner>/<slug>` (JSON, phân trang qua `nextPageTokenNullable` → `?pageToken=...`).
- Tải một file: `https://www.kaggle.com/api/v1/datasets/download/<owner>/<slug>/<đường dẫn file, URL-encode>`.
- Liệt kê dataset của một user: `https://www.kaggle.com/api/v1/datasets/list?user=<user>&sortBy=updated&page=1` (chỉ thấy Public).
- Dataset Private trả 403 (API) / 404 (trang web). Danh sách notebook (`/api/v1/kernels/list`) cần đăng nhập (401).
- Ví dụ log A2-pix: `.../download/hoangha071005/test-capd-a2pix/capd_eval_bfree%2Fb8_dinov3_gap_pix%2Fseed42%2Ftrain_steps.csv`.
