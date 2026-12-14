# Kế hoạch ablation CAPD (15/11/2026)

Mốc so sánh: **CAPD-TN2 `b2_dinov3`** (DINOv3 + LoRA r=8 + PatchHead + LSE r=5 + L_neg 0,5 + L_gap warmup; train B-Free `samecat_origBG`, giao thức GSD-P2, seed 42, best VE2). Mỗi run chỉ đổi đúng một thứ. Kết quả mốc: `claude/capd_TN2_eval_results.md`.

## Danh sách case
- **Nhóm 0 (chỉ test lại):**
  - 0.1: checkpoint VE1 / VE2 / VE3.
  - 0.2: các cách gộp điểm khi test (full / window / inner / nopad / max / mean).
  - 0.3: lật ảnh ngang (kiểm tra "ô đọc" ở cột phải).
  - 0.4: thêm viền / crop bỏ mép.
  - 0.5: ngưỡng chọn trên val so với ngưỡng 0,5.
- **Nhóm A (backbone / tinh chỉnh):**
  - A1: DINOv3 đóng băng + GAP + Linear.
  - **A2: DINOv3 + LoRA + GAP + Linear** (bỏ PatchHead; notebook xong 15/11).
  - A3: không LoRA + PatchHead + MIL.
  - A4: CAPD-CLIP (so với GSD-P2).
  - A5: LoRA rank 4 / 16.
- **Nhóm B (gộp điểm khi train):**
  - B1: mean.
  - B2: max.
  - B3: LSE r = 1 / 10 / 20.
  - B4: top-k mean.
- **Nhóm C (loss):**
  - C1: bỏ L_neg.
  - C2: λ_neg = 0,25 / 1,0.
  - **C3: bỏ nhánh phụ GAP + Linear + L_gap** (notebook xong 15/11).
  - C4: L_gap suốt quá trình train.
- **Nhóm D (head):**
  - D1: bỏ DWConv (chỉ Conv 1×1).
  - D2: DWConv đệm reflect.
- **Nhóm E (dữ liệu):**
  - E1: không augmentation.
  - E2: augment độc lập cho real và fake.
  - E3: không ghép cặp.
  - E4: train nhánh `samecat` (không origBG).
- **Nhóm F (mở rộng):**
  - F1: thêm L_pix.
  - F2: seed 43 / 44.
  - F3: baseline cùng dữ liệu: GSD-P2 (chỉ cần test), model B-Free chính thức.
- **Chỉ số cho mỗi case:**
  - B-Free 6 nhánh: macro BA/AUC, 3 nhánh origBG, tỉ lệ báo nhầm real.
  - Tiny: AUC `lse_nopad`, BA, JPEG80, resize256.
  - Chẩn đoán: `lse_inner` BA, vị trí argmax.
  - Chi phí: số tham số train, thời gian.
- **Ưu tiên đề xuất:** Nhóm 0 + F3 → A2, A1, C1, A4 → E2, E3, D1 → còn lại.
  - Mỗi run đầy đủ khoảng 8 h train + 2,5 h test.

## A2: bỏ PatchHead (chủ dự án chọn chạy đầu tiên, 15/11)
- **Bỏ:** PatchHead, LSE, L_img (trên LSE), L_neg, lịch L_gap.
- **Giữ:** nhánh GAP. z = Linear(mean token patch). **Loss duy nhất: BCE(z, y)**, 3 VE như TN2.
  - Tương đương: per-patch linear s_i = w·t_i + b, rồi gộp bằng mean. Nên A2 đổi cùng lúc: head (bỏ DWConv/lớp ẩn), pooling (mean thay LSE), bỏ L_neg.
- **Code (`baselines/capd/`):**
  - Thêm `head_mode='gap'`: `apply_head_mode` đặt lse_r=0 (= mean, giới hạn r→0 của LSE), lambda_neg=0, lambda_gap_max=0.
  - CAPD ở chế độ gap không tạo PatchHead; forward trả s_i = gap_head(t_i), z = mean(s_i).
  - Đã kiểm cú pháp và tên biến không xác định; chưa chạy GPU, phải chạy SMOKE trước.
- **Notebook:**
  - `train_capd_bfree_gap_kaggle_v2245.ipynb`: run `b3_dinov3_gap`, output `/kaggle/working/capd_tn2_gap`; input B-Free, dinov3-weight, GSD-P2 output.
  - Eval: `eval_capd_kaggle_v2300.ipynb` với `EVAL_RUN='b3_dinov3_gap'` (tự đặt `head_mode='gap'`). Tự tìm checkpoint nếu dataset đặt tên `hadinho0710/check-point-train-capd-gap` (thư mục `capd_tn2_gap`).
- **Đọc kết quả:**
  - A2 ≈ CAPD → PatchHead + MIL không đóng góp vào phân loại.
  - A2 < CAPD (đặc biệt ở origBG và mask nhỏ) → cụm PatchHead + MIL có đóng góp; tách tiếp bằng B1 / C1 / D1.
  - So thêm heatmap s_i của A2 xem có dồn về biên không.
- **Lưu ý khi chạy:** Import Notebook xong phải chọn lại GPU T4. Lần chạy đầu 15/11 lỗi `GPU: 0 x none` vì quên bước này.
- **KẾT QUẢ TRAIN (16/11):** checkpoint ở Kaggle `hoangha071005/checkpoint-train-capd-not-patchhead` (thư mục `capd_tn2_gap`).
  - 3 VE trong 7,2 h; trainable 3.146.753; split trùng GSD-P2; best = VE2 (val_loss 0,01515).
  - Validation (cùng 2.000 ID B-Free), VE2:

| | A2 | CAPD-TN2 VE2 |
|---|---|---|
| native BA / AUC | 99,88 / 1,0000 | 99,85 / 0,9998 |
| processed BA / AUC | 99,15 / 0,9996 | 99,03 / 0,9993 |
| fake recall theo diện tích mask nhỏ / vừa / lớn (processed) | 97,2 / 99,7 / 99,7 | 97,2 / 99,4 / 99,85 |

  - inner BA = BA đầy đủ (99,88): pooling trung bình nên không phụ thuộc biên.
  - Trên validation in-domain, A2 **ngang hoặc nhỉnh hơn** CAPD. Cần eval B-Free 6 nhánh và Tiny để kết luận.
- **Eval:** `eval_capd_A2_kaggle_v0810.ipynb` (EVAL_RUN mặc định `b3_dinov3_gap`, tự tìm checkpoint ở dataset trên). Input:
  - tiny-genimage
  - mainfest-train-genimage
  - dinov3-weight
  - B-Free
  - checkpoint-train-capd-not-patchhead

## C3: bỏ nhánh phụ GAP (chủ dự án chọn, 15/11)
- **Bỏ:** `gap_head` (GAP → Linear) và L_gap (trong TN2 là 0,5 → 0 trong 315 bước đầu).
- **Giữ:** PatchHead + LSE r=5. **Loss: L = L_img + 0,5·L_neg.** Mọi thứ khác như TN2.
- **Code:** `head_mode='patch_nogap'`: không tạo `gap_head`, đặt lambda_gap_max=0 và gap_warmup_steps=0; forward trả logit GAP giả = 0 với trọng số 0. Log sẽ in `gap≈0.693` cố định (BCE của logit 0), không có ý nghĩa.
- **Notebook:**
  - `train_capd_bfree_nogap_kaggle_v2300.ipynb`: run `b4_dinov3_nogap`, output `/kaggle/working/capd_tn2_nogap`.
  - Eval: `eval_capd_kaggle_v2300.ipynb` với `EVAL_RUN='b4_dinov3_nogap'` (tự đặt `head_mode='patch_nogap'`). Dataset checkpoint gợi ý tên `hadinho0710/check-point-train-capd-nogap` (thư mục `capd_tn2_nogap`).
- **Đọc kết quả:**
  - C3 ≈ CAPD → nhánh GAP warmup không cần, có thể bỏ cho gọn.
  - C3 kém hoặc train kém ổn định ở đầu → warmup có ích.
  - So thêm mức dồn biên (`lse_inner`) và VE1.
- Banner chung cho các notebook từ 23:00: `2026-11-15 23:00 (ablations A2 gap + C3 nogap)`.
- **KẾT QUẢ TRAIN (16/11):** checkpoint ở Kaggle `hadinho0710/checkpoint-traincapd-no-gap` (thư mục `capd_tn2_nogap`).
  - 3 VE trong 7,3 h; trainable 3.420.673; split trùng GSD-P2; best = VE2 (val_loss 0,02013).
  - Validation VE2:
    - native BA 99,80 / AUC 0,9996;
    - processed BA 98,95 / AUC 0,9992;
    - fake recall theo diện tích mask nhỏ / vừa / lớn (processed): 97,3 / 99,6 / 99,7.
  - **inner BA 50,0 ở VE2 và VE3: vẫn dồn biên.** Vậy nhánh GAP warmup không phải nguyên nhân dồn biên.
  - VE3 val_loss tăng lên 0,0508: real recall processed giảm (BA processed 97,75).
- **Eval:** `eval_capd_C3_kaggle_v0815.ipynb` (EVAL_RUN mặc định `b4_dinov3_nogap`). Input:
  - tiny-genimage
  - mainfest-train-genimage
  - dinov3-weight
  - B-Free
  - checkpoint-traincapd-no-gap

## So sánh validation (cùng 2.000 ID B-Free, best VE2)
| | CAPD-TN2 | A2 (bỏ PatchHead) | C3 (bỏ nhánh GAP) |
|---|---|---|---|
| val_loss | 0,0179 | 0,0152 | 0,0201 |
| native BA / AUC | 99,85 / 0,9998 | **99,88 / 1,0000** | 99,80 / 0,9996 |
| processed BA | 99,03 | **99,15** | 98,95 |
| inner BA (bỏ hàng/cột cuối) | 50,0 | **99,88** | 50,0 |

## A1: DINOv3 đóng băng, không LoRA (chủ dự án chọn, 16/11)
- **So với A2 chỉ bỏ LoRA.** Backbone DINOv3 ViT-L/16 đóng băng hoàn toàn; z = Linear(mean token patch); **loss duy nhất BCE(z, y)**. Tham số train 1.025.
- Giữ nguyên: dữ liệu/split GSD-P2, batch 4 cặp, aug chung cặp, LR head 1e-3, warmup 500, 3 VE, early stopping, seed 42.
- **Code:** `head_mode='gap_frozen'`:
  - `apply_head_mode`: như `gap` (lse_r=0, lambda_neg=0, lambda_gap_max=0) và `gradient_checkpointing=False`.
  - `CAPD.__init__` không gọi `inject_lora`; forward chạy backbone trong `torch.no_grad()`, rồi dùng nhánh `gap`.
  - Nhóm LR LoRA trong AdamW rỗng (giữ để log `lr_lora` không đổi chỉ số). Chưa chạy GPU: phải SMOKE trước, kiểm `[model] trainable params: 1,025`.
- **Notebook:** `train_capd_bfree_frozen_kaggle_v1130.ipynb` (run `b5_dinov3_frozen`, output `/kaggle/working/capd_tn2_frozen`). Eval: `eval_capd_A1_kaggle_v1130.ipynb` (`EVAL_RUN='b5_dinov3_frozen'`, tự tìm best.pt).
- **Đọc kết quả:** A2 − A1 = đóng góp của LoRA. A1 gần A2 → lợi thế chủ yếu do đặc trưng DINOv3; A1 kém xa → LoRA cần thiết. So thêm A1 với GSD-P2 (CLIP full FT).
- Ước tính nhanh hơn A2 (không backward qua backbone), khoảng 3–4 h.
- **KẾT QUẢ TRAIN (16/11):** checkpoint Kaggle `hadinho0710/checkpoint-train-cadp-frozen` (thư mục `capd_tn2_frozen`). 3 VE trong 2,1 h; trainable 1.025; split trùng GSD-P2; best = **VE3** (val_loss 0,4312, vẫn đang giảm: 0,478 → 0,448 → 0,431).
  - Validation VE3: native BA 81,7 / AUC 0,896 (fake rec 77,7, real rec 85,8); processed BA 80,4 / AUC 0,886; fake rec processed theo mask nhỏ / vừa / lớn 61,3 / 77,2 / 90,4.
  - So với A2 (cùng mọi thứ, có LoRA): native BA 99,88 / AUC 1,000 → **LoRA đóng góp khoảng +18 BA in-domain**. Đặc trưng DINOv3 đóng băng + linear probe chưa đủ.
  - Lưu ý: linear probe chưa hội tụ sau 3 VE với LR 1e-3, nên A1 là cận dưới.
  - Eval: `eval_capd_A1_kaggle_v1355.ipynb`.

## A3: DINOv3 đóng băng, không LoRA + PatchHead + loss đầy đủ (chủ dự án chọn, 16/11)
- **So với CAPD-TN2 chỉ bỏ LoRA.** Head + loss giữ nguyên: PatchHead, LSE r=5, L = L_img + 0,5·L_neg + L_gap warmup, nhánh phụ GAP. Tham số train 275.970.
- Cùng A1 tạo bảng 2×2 {LoRA, không LoRA} × {GAP + BCE, PatchHead + loss đầy đủ} = {A2, CAPD, A1, A3}.
- **Chẩn đoán dồn biên:** backbone đóng băng mà inner BA vẫn 50 → nguyên nhân ở head (DWConv đệm zero + LSE); hết dồn biên → do LoRA.
- **Code:** `head_mode='patch_frozen'` (cùng nhánh `self.frozen` với A1: không `inject_lora`, backbone dưới `no_grad`, tắt gradient checkpointing; head/loss như `patch`).
- **Notebook:** `train_capd_bfree_patchfrozen_kaggle_v1140.ipynb` (run `b6_dinov3_patchfrozen`, output `/kaggle/working/capd_tn2_patchfrozen`). Eval: `eval_capd_A3_kaggle_v1140.ipynb`.
- Notebook A1 v1130 đang chạy vẫn tương thích: code 11:40 không đổi hành vi của `gap_frozen`.
- **KẾT QUẢ TRAIN A3 (16/11):** checkpoint Kaggle `hoangha071005/check-point-train-capd-patchfrozen` (thư mục `capd_tn2_patchfrozen`). 3 VE trong 2,1 h; trainable 275.970; split trùng GSD-P2; best = **VE3** (val_loss 0,279, vẫn đang giảm: 0,386 → 0,343 → 0,279).
  - Validation VE3: native BA 89,3 / AUC 0,955 (fake rec 86,5, real rec 92,1); processed BA 88,2 / AUC 0,947; fake rec processed mask nhỏ / vừa / lớn 76,0 / 88,2 / 92,8.
  - **inner BA 89,4 ≈ BA đầy đủ 89,3: KHÔNG dồn biên** khi backbone đóng băng. Kết hợp C3 / CAPD (inner BA 50): **hiện tượng dồn biên do LoRA gây ra**, không do riêng DWConv đệm zero + LSE.
  - Bảng 2×2 validation native BA: A1 81,7 | A3 89,3 | A2 99,88 | CAPD 99,85. Khi không LoRA, PatchHead + loss đầy đủ giúp +7,6 BA; khi có LoRA thì không giúp.
  - Eval: `eval_capd_A3_kaggle_v1410.ipynb`.

## A2-CLIP: CLIP ViT-L/14 + LoRA + GAP + Linear (chủ dự án chọn, 16/11)
- **So với A2 chỉ đổi backbone DINOv3 → CLIP ViT-L/14** (`openai/clip-vit-large-patch14`, cùng backbone GSD-P2). LoRA r=8 trên q/k/v/out_proj/fc1/fc2 × 24 lớp; head GAP + Linear; chỉ BCE. Tham số train 3.539.969.
- Ảnh 512 pad replicate lên 518 (bội 14), lưới 37×37; real và fake pad như nhau. Cần Internet (tải CLIP từ HuggingFace); không cần dinov3-weight.
- **Code:** không đổi runtime; dùng sẵn `backbone='clip'` + `head_mode='gap'` (CLIP + LoRA từng chạy ở TN1 `r1_clip`).
- **Notebook:** `train_capd_bfree_clip_gap_kaggle_v1700.ipynb` (run `b7_clip_gap`, output `/kaggle/working/capd_tn2_clip_gap`). Eval: `eval_capd_A2clip_kaggle_v1700.ipynb`.
- **Đọc kết quả:** A2-CLIP ≈ A2 → lợi thế do LoRA; A2-CLIP ≈ GSD-P2 → lợi thế do DINOv3; nằm giữa → cả hai.
- Ước tính 8–10 h (1.369 token so với 1.024 của DINOv3); có thể cần resume.
- **KẾT QUẢ TRAIN A2-CLIP (17/11):** checkpoint Kaggle `hadinho0710/check-point-capd-clip-gap` (thư mục `capd_tn2_clip_gap`). 3 VE trong 8,9 h; trainable 3.539.969; split trùng GSD-P2; best = **VE3** (val_loss 0,0321).
  - Validation VE3: native BA 99,83 / AUC 0,9999 (fake rec 99,75, real rec 99,9); processed BA 97,78 / AUC 0,998; fake rec processed mask nhỏ / vừa / lớn 96,4 / 98,8 / 98,9; inner BA 99,85 (không dồn biên, đúng như mean pooling).
  - So sánh validation: A2 (DINOv3) 99,88 / processed 99,15, val_loss 0,0152; GSD-P2 (CLIP full FT) 99,70 / processed 97,35. A2-CLIP in-domain gần A2 → LoRA là yếu tố chính trong miền; khác biệt backbone sẽ thấy rõ ở eval ngoài miền.
  - Eval: `eval_capd_A2clip_kaggle_v0810.ipynb`.

## A2-pix: A2 + head patch + L_pix (chủ dự án chọn, 17/11)
- **Động cơ:** heatmap của model có LoRA (A2, CAPD) tô cả nền real; A3 định vị đúng nhưng phân loại kém. A2-pix ép model có LoRA giữ tính cục bộ.
- **Kiến trúc:** DINOv3 + LoRA r=8 dùng chung; head ảnh z = Linear_img(GAP(t)) (y như A2); head patch s_i = Linear_pix(t_i) (lưới 32×32). Tham số train = A2 + 1.025.
- **Nhãn patch:** mask chính thức `mask/mask/<id>.png` (> 127), gom về tỉ lệ m_i mỗi patch 16×16 trên cùng hình học crop/pad với ảnh. Real: mọi patch 0. Fake: m_i ≥ 0,5 → 1; m_i = 0 → 0 (nền real); còn lại bỏ qua. Không có mask → |fake − real| > 8 (luật audit GSD-P2).
- **Loss:** L = BCE(z, y) + λ_pix·L_pix; L_pix = ½·mean BCE(s_i, 1 | patch fake) + ½·mean BCE(s_i, 0 | patch real), đếm trên cả batch 8 ảnh. λ_pix = 1.
- **Code:** `head_mode='gap_pix'`; `image_logit()` (dùng g cho gap_pix, LSE cho các mode khác); `bfree_mask_path`, `patch_mask_fraction`, `patch_targets`, `localization_row` trong `capd_runtime.py`; dataset + loss + chỉ số pix validation trong `capd_bfree.py`. Chưa chạy GPU: phải SMOKE trước.
- **Notebook:** `train_capd_bfree_gap_pix_kaggle_v1420.ipynb` (run `b8_dinov3_gap_pix`, output `/kaggle/working/capd_tn2_gap_pix`); eval `eval_capd_A2pix_kaggle_v1420.ipynb` (cột loc_auc / loc_iou / loc_s_in / loc_s_bg cho ảnh fake origBG trong predictions_bfree.csv).
- **Đọc kết quả:** phân loại (B-Free, Tiny) không kém A2; AUC patch samecat_origBG > 0,92 (A2) và nền ảnh fake âm như ảnh real; kiểm tra thêm selfcond_origBG / diffcat_origBG (không có lúc train).

## Đợt 25/11: A2-pix là mô hình chính → cắt tỉa P0–P5 + baseline GSD-LoRA (G1, G2)

### Nhóm P: cắt tỉa quanh A2-pix (mỗi run đổi đúng một thứ so với `b8_dinov3_gap_pix`)
| VARIANT | run_name | Thay đổi | Câu hỏi | Ước tính T4 |
|---|---|---|---|--:|
| P0_s43 / P0_s44 | `p0_gap_pix_s43` / `_s44` | `train_seed` 43 / 44: khởi tạo LoRA + head, aug blur/JPEG, thứ tự ID trong mỗi VE. Split, 2.000 ID val, xử lý val giữ seed 42 (GSD-P2) | Ổn định qua seed? (bắt buộc cho paper) | ~7 h |
| P1_frozen | `p1_gap_pix_frozen` | `frozen_backbone=True`: DINOv3 đóng băng, không LoRA (= A1 + L_pix) | L_pix có cần LoRA mới định vị / phân loại tốt? | ~3–4 h |
| P2_lam025 / 05 / 2 | `p2_gap_pix_lam025` / `lam05` / `lam2` | λ_pix = 0,25 / 0,5 / 2 | Độ nhạy trọng số | ~7 h |
| P3_diffmask | `p3_gap_pix_diffmask` | `pix_mask_source='diff'`: nhãn patch từ \|fake − real\| > 8 thay mask chính thức | Có cần mask chuẩn? (chỉ cần cặp real/fake) | ~7–8 h |
| P4_pos025 / 075 | `p4_gap_pix_pos025` / `pos075` | `pix_pos_min` 0,25 / 0,75 (gốc 0,5) | Cách gán nhãn patch ở mép mask | ~7 h |
| P5_r4 / r16 | `p5_gap_pix_r4` / `r16` | LoRA rank 4 / 16 (alpha = rank) | Số tham số cần thiết | ~6–8 h |

- **Code (25/11):**
  - `capd_runtime.py`: khóa `frozen_backbone` (CAPD không inject LoRA, backbone dưới `no_grad`, tắt gradient checkpointing; áp dụng cho mọi head_mode).
  - `capd_bfree.py`: khóa `train_seed` (seed_all + loader train dùng train_seed, xáo thứ tự ID trong VE khi train_seed ≠ 42), `pix_mask_source` ('bfree_mask' | 'diff'), `frozen_backbone`; log in đủ các khóa.
  - Thư mục output vẫn là `<run_name>/seed42/` (seed42 = seed split GSD-P2), seed train nằm trong tên run và `config.json`.
- **Notebook:** `train_capd_bfree_a2pix_ablation_kaggle_v1530.ipynb`: biến `VARIANT` nhận 1 tên (GPU 0) hoặc 2 tên (T4 x2). Mặc định `['P0_s43', 'P0_s44']`. Output `/kaggle/working/capd_a2pix_abl/`.
- **Eval:** `eval_capd_A2pix_ablation_kaggle_v1530.ipynb`, `EVAL_RUN = '<run_name>'` (mặc định `p0_gap_pix_s43`); tự đặt head_mode=gap_pix và `frozen_backbone` (P1) / `lora_rank` (P5); tự tìm `<run_name>/seed42/best.pt` trong mọi input.
- Thứ tự đề xuất: P0 (T4 x2) → P1 → P3 → P2 / P4 / P5.

### Nhóm G: GSD-LoRA (baseline CLIP, trên chính code GSD-P2)
| Run | Fine-tune | Loss | LR | Output |
|---|---|---|---|---|
| G1 `g1` | LoRA r=8 (q/k/v/out_proj, fc1, fc2 × 24), CLIP gốc đóng băng | CE (như GSD-P2) | LoRA 1e-4, head 1e-3, a/b GSD 1e-6 | `/kaggle/working/gsd_lora_bfree_v1` |
| G2 `g2` | LoRA r=8 | CE + L_pix (λ=1; pix_head Linear(1024,1) trên lưới 37×37, mask B-Free, cân bằng lớp như A2-pix) | như G1, pix_head 1e-3 | `/kaggle/working/gsd_lora_pix_bfree_v1` |

- Giữ nguyên GSD-P2: dữ liệu, audit (copy từ D-GSD), split, batch 4 cặp, aug, crop560/pad14, GSD 4 block cuối k=64 (anchor = CLIP pretrained, không LoRA), head Linear(1024,2) trên mean token sau LN, validation, early stopping.
- **Code:** `baselines/clip_gsd_tiny_kaggle/gsd_lora.py` (LoRA, `GsdLoraDetector`, nhãn patch 14 px, L_pix, payload gộp LoRA) + `build_gsd_lora_notebook.py` (copy `run_bfree_training` → `run_gsd_lora_training` với 4 chỗ chèn có assert).
- **Checkpoint:** best.pt lưu LoRA **đã gộp** vào trọng số CLIP → đúng bộ khóa GSD-P2 → **test bằng notebook GSD cũ** `test_gsd_bfree_samecat_origbg_tiny9_and_bfree_kaggle.ipynb` (thay input checkpoint). pix_head (G2) ở `payload['pix_head']`.
- **Notebook:** `train_gsd_lora_bfree_kaggle_v1600.ipynb`; `RUN = ['G1', 'G2']` (T4 x2) hoặc 1 run.
- **Đọc kết quả:** G1 vs GSD-P2 = LoRA thay full FT trên cùng pipeline; G2 vs G1 = L_pix có giúp CLIP không (so với A2 → A2-pix trên DINOv3). Kết hợp A2-CLIP: tách ảnh hưởng của head/pipeline GSD.
- Chưa chạy GPU (máy local không có torch): phải SMOKE trước; kiểm `trainable=3,5…`, `pix=` (G2), `weights_only reload + evaluator checks OK`.

## Đợt 26/11: A2-pix với DINOv3 ViT-B/16 và ViT-S/16 (so sánh kích thước DINOv3)
Giữ nguyên A2-pix (LoRA r=8, GAP + Linear + BCE, pix_head + L_pix λ=1, dữ liệu / split / LR / 3 VE như `b8_dinov3_gap_pix`), chỉ đổi backbone.

| Run | Backbone | dim / block | Tham số backbone | Tham số train | Notebook train | Output | Ước tính T4 |
|---|---|---|--:|--:|---|---|--:|
| `b8_dinov3_gap_pix` (đã có) | DINOv3 ViT-L/16 | 1024 / 24 | 300M | 3.147.778 | `train_capd_bfree_gap_pix_kaggle_v1420.ipynb` | `capd_tn2_gap_pix` | ~7 h |
| `b9_dinov3b_gap_pix` | DINOv3 ViT-B/16 | 768 / 12 | 86M | 1.181.186 | `train_capd_bfree_gap_pix_vitb_kaggle_v1145.ipynb` | `capd_tn2_gap_pix_vitb` | ~3–4 h |
| `b10_dinov3s_gap_pix` | DINOv3 ViT-S/16 | 384 / 12 | 21M | 590.594 | `train_capd_bfree_gap_pix_vits_kaggle_v1145.ipynb` | `capd_tn2_gap_pix_vits` | ~2–3 h |

- **Code:** `capd_runtime.py`: `DINOV3_VARIANTS` ('dinov3' = ViT-L, 'dinov3_b', 'dinov3_s'); `resolve_dinov3` tìm `dinov3_vit{l,b,s}16_pretrain_lvd1689m-*.pth` theo backbone và từ chối file sai cỡ; `Dinov3Backbone` dựng đúng hub constructor, kiểm embed_dim / depth, LoRA = depth × 4; head dùng `backbone.dim`.
- **Weight:** cần dataset **Private** chứa `dinov3_vitb16_pretrain_lvd1689m-*.pth` (~0,34 GB) và `dinov3_vits16_pretrain_lvd1689m-*.pth` (~0,09 GB). Tạo bằng `dinov3_download_vitb_vits_kaggle.ipynb` (dán link cá nhân từ email Meta; không chia sẻ link). Notebook train / eval tự tìm file trong `/kaggle/input`; `dinov3_repo` vẫn lấy từ `hadinho0710/dinov3-weight` (hoặc git clone khi Internet ON).
- **Eval:** `eval_capd_A2pix_dino_sizes_kaggle_v1145.ipynb`, `EVAL_RUN = 'b9_dinov3b_gap_pix'` hoặc `'b10_dinov3s_gap_pix'`; Input: D-TINY, D-MAN, D-BFREE, dataset weight ViT-B/S, D-DINO (repo), checkpoint của run.
- Chưa chạy GPU: SMOKE trước, kiểm `backbone=dinov3_b/_s`, `[model] trainable params` đúng số trên, `pix=` khác 0.

- **Weight (26/11 11:45):** `hoangha071005/dinov3-vitb16`, `hoangha071005/dinov3-vits16` (file ở gốc dataset); notebook v1145 đọc thẳng path này, sai path thì tự tìm.
- **KẾT QUẢ TRAIN ViT-S (26/11):** checkpoint `hadinho0710/checkpoint-absolute-capdbfree-pix-vits-dino` (thư mục `capd_tn2_gap_pix_vits`). 3 VE trong 2,56 h; trainable 590.594; best = **VE3** (val_loss 0,0701, vẫn đang giảm: 0,100 → 0,077 → 0,070; ViT-L 0,0132).
  - Validation VE3: native BA 99,33 / AUC 0,99995; processed BA 95,35 / AUC 0,9939 (ViT-L 99,23 / 0,9998); fake rec processed mask nhỏ / vừa / lớn 95,7 / 98,1 / 99,7; pix AUC native / processed 0,996 / 0,986; IoU@0 0,89.
  - Test: `eval_capd_A2pix_vits_kaggle_v1450.ipynb` (EVAL_RUN `b10_dinov3s_gap_pix`, tự tìm checkpoint trong dataset trên).
- **KẾT QUẢ TRAIN ViT-B (26/11):** checkpoint `hoangha071005/checkpoint-absolute-capd-bree-pix-vitb16-dino` (thư mục `capd_tn2_gap_pix_vitb`). 3 VE trong 2,90 h; trainable 1.181.186; best = **VE2** (val_loss 0,0272; VE1 0,096, VE3 0,031).
  - Validation VE2: native BA 99,83 / AUC 0,999995; processed BA 98,28 / AUC 0,9983; fake rec processed mask nhỏ / vừa / lớn 95,8 / 99,0 / 100; pix AUC native / processed 0,997 / 0,993; IoU@0 0,90.
  - So validation (processed BA, val_loss): ViT-L 99,23 / 0,013 · ViT-B 98,28 / 0,027 · ViT-S 95,35 / 0,070.
  - Test: `eval_capd_A2pix_vitb_kaggle_v1500.ipynb` (EVAL_RUN `b9_dinov3b_gap_pix`).

## Đợt 26/11 17:15: chốt backbone DINOv3 ViT-L/16, quét LoRA rank (P5)
| Run | Rank / alpha | Trainable | Notebook train | Test |
|---|---|--:|---|---|
| `b8_dinov3_gap_pix` (đã có) | 8 / 8 | 3.147.778 | `train_capd_bfree_gap_pix_kaggle_v1420.ipynb` | `hoangha071005/test-capd-a2pix` |
| `p5_gap_pix_r4` | 4 / 4 | 1.574.914 | `train_capd_bfree_a2pix_r4_kaggle_v1715.ipynb` | `eval_capd_A2pix_ablation_kaggle_v1530.ipynb`, `EVAL_RUN='p5_gap_pix_r4'` |
| `p5_gap_pix_r16` | 16 / 16 | 6.293.506 | `train_capd_bfree_a2pix_r16_kaggle_v1715.ipynb` | `eval_capd_A2pix_ablation_kaggle_v1530.ipynb`, `EVAL_RUN='p5_gap_pix_r16'` |
- alpha = rank (alpha/r = 1) để chỉ đổi dung lượng. Output `/kaggle/working/capd_a2pix_abl/<run>/seed42/`. Input: D-BFREE, D-DINO (ViT-L), D-GSD. ~7 h / run.
- Chênh giữa rank cần so với nhiễu seed (chạy thêm `P0_s43`); tiêu chí chính: Tiny (native, JPEG80, resize256), selfcond_origBG, BA sau hiệu chỉnh FPR5, định vị.
- **KẾT QUẢ TRAIN rank 4 / 16 (27/11):**
  - r4: checkpoint `hadinho0710/check-point-test-bfree-a2pix-r4` (`capd_a2pix_abl/p5_gap_pix_r4`), 6,84 h, best **VE2** val_loss 0,0115; val VE2 native BA 99,95 / AUC 0,99999, processed BA 99,43 / AUC 0,9997; pix AUC 0,998 / IoU@0 0,93.
  - r16: checkpoint `hoangha071005/checkpoint-capd-bfree-a2pix-r16` (`capd_a2pix_abl/p5_gap_pix_r16`), 7,15 h, best **VE2** val_loss 0,0072; val VE2 native BA 99,98 / AUC 1,000, processed BA 99,58 / AUC 0,9999; pix AUC 0,999 / IoU@0 0,96.
  - So r8 (VE2): val_loss 0,0132, native 99,92, processed 99,23 → trên val in-domain: r16 > r4 > r8 (chênh nhỏ, 1 seed).
  - Test: `eval_capd_A2pix_r4_kaggle_v1345.ipynb` / `eval_capd_A2pix_r16_kaggle_v1345.ipynb` (EVAL_RUN đặt sẵn, tự tìm checkpoint).
- **KẾT QUẢ TEST rank 4 / 8 / 16 (27/11):** chi tiết ở `claude/capd_ablation_results.md` Bảng 15. Test r4 `hadinho0710/test-capd-a2pix-r4`, r16 `hoangha071005/test-capd-a2pix-r16`.
  - Mọi chênh ≤ 0,005 AUC; BA sau hiệu chỉnh FPR5 gần như bằng nhau (B-Free 97,5–97,7; Tiny native 94,6–95,0); định vị như nhau.
  - r4: BA @0,5 tốt nhất (Tiny native 91,7; selfcond 97,5) với một nửa tham số của r8. r16: AUC Tiny cao nhất (+0,004 so r8) nhưng BA @0,5 thấp hơn do lệch ngưỡng, và resize256 sau FPR5 kém (88,0 so 92,2).
  - **Quyết định:** giữ r8 làm cấu hình chính (đã có đủ heatmap / bảng); r4 là phương án nhẹ tương đương. Rank không phải yếu tố quan trọng. Cần `P0_s43` để biết chênh giữa các rank có vượt nhiễu seed hay không.

## Đợt 27/11 16:45: LoRA chỉ trên các block cuối (P6)
Câu hỏi: có cần LoRA trên cả 24 block không, hay chỉ cần các block cuối? Giữ nguyên A2-pix ViT-L r=8 (`b8_dinov3_gap_pix`), chỉ đổi vị trí gắn LoRA.

| VARIANT | run | Block có LoRA | Trainable | Notebook train | Ước tính T4 |
|---|---|---|--:|---|--:|
| (gốc) | `b8_dinov3_gap_pix` | 1–24 | 3.147.778 | `train_capd_bfree_gap_pix_kaggle_v1420.ipynb` | ~6,8 h |
| `P6_last12` | `p6_gap_pix_last12` | 13–24 | 1.574.914 | `train_capd_bfree_a2pix_last12_kaggle_v1645.ipynb` | ~4,5–5,5 h |
| `P6_last6` | `p6_gap_pix_last6` | 19–24 | 788.482 | `train_capd_bfree_a2pix_last6_kaggle_v1645.ipynb` | ~3–4 h |

- **Code:** khóa `lora_last_n` (0 = mọi block) trong `capd_runtime.py` (CAPD_DEFAULTS, `CAPD.__init__` chỉ inject LoRA vào `blocks[depth-n:]`, kiểm số lớp = 4n; `Dinov3Backbone.forward` chạy block 0..depth−n−1 dưới `no_grad`, không checkpoint) và `capd_bfree.py` (default, kiểm kiểu, log `lora_last_n=…`, `architecture.json` ghi `lora_blocks`). Khi `lora_last_n=0` chữ ký config không đổi (bỏ khỏi hash) → resume các run cũ không bị ảnh hưởng.
- Chưa chạy GPU (máy dựng notebook không có torch): phải SMOKE, kiểm `lora_last_n=6/12` và `[model] trainable params: 788,482 / 1,574,914`.
- **Test:** notebook eval cũ dựng LoRA trên 24 block nên `load_best` sẽ báo thiếu khóa → cần notebook eval mới (builder đã có `EXTRA` cho `p6_gap_pix_last6/12`).
- **Đọc kết quả:** so với r8 đầy đủ trên selfcond_origBG, Tiny (native / JPEG80 / resize256), IoU định vị; so thêm với r4 (cùng 1,57M tham số với last-12) để tách "ít tham số" khỏi "vị trí LoRA". Dự đoán: last-6 kém rõ ở định vị và nhánh chưa thấy; last-12 gần bản đầy đủ.
- **KẾT QUẢ TRAIN P6 (28/11):** cả hai chạy đủ 3 VE, best **VE2**. Output train: last-6 `hadinho0710/test-capd-a2pix-last6`, last-12 `hoangha071005/test-capd-last12` (tên "test" nhưng là checkpoint train).

| (val 2.000 ID, VE best) | last-6 (block 19–24) | last-12 (block 13–24) | đầy đủ 24 block (r8) | r4 (24 block) |
|---|--:|--:|--:|--:|
| Trainable | 788.482 | 1.574.914 | 3.147.778 | 1.574.914 |
| Thời gian train T4 | **3,27 h** | 4,42 h | ~6,8 h | 6,84 h |
| val_loss | 0,0532 | 0,0266 | 0,0132 | **0,0115** |
| native BA / AUC | 98,68 / 0,9987 | 99,68 / 0,9999 | 99,92 / 1,000 | **99,95** / 1,000 |
| processed BA / AUC | 97,90 / 0,9965 | 98,75 / 0,9991 | 99,23 / 0,9998 | **99,43** / 0,9997 |
| fake rec processed mask nhỏ | 93,9 | 95,1 | 99,1 | – |
| pix AUC / IoU@0 (native) | 0,989 / 0,84 | 0,995 / 0,89 | 0,999 / **0,95** | 0,998 / 0,93 |

  - Trong miền: thứ tự đầy đủ ≈ r4 > last-12 > last-6. Cùng 1,57M tham số, **r4 trên 24 block tốt hơn last-12** (val_loss 0,0115 so với 0,0266; IoU 0,93 so với 0,89) → vị trí LoRA quan trọng hơn số tham số; cần chỉnh cả các block đầu. Định vị giảm rõ khi bỏ LoRA ở block đầu (IoU 0,95 → 0,89 → 0,84).
  - Thời gian train giảm đúng như dự kiến (6,8 → 4,4 → 3,3 h).
  - Test: `eval_capd_A2pix_last6_kaggle_v2340.ipynb` / `eval_capd_A2pix_last12_kaggle_v2340.ipynb` (tự đặt `lora_last_n`; notebook eval cũ báo `Checkpoint mismatch`).
- **KẾT QUẢ TEST P6 (29/11):** chi tiết `claude/capd_ablation_results.md` Bảng 16. B-Free macro AUC: 24 block 0,996 · last-12 0,977 · last-6 0,956; selfcond_origBG AUC 0,977 · 0,871 · 0,785; IoU selfcond_origBG 0,66 · 0,29 · 0,22. Tiny native AUC gần như giữ (0,988 · 0,988 · 0,980) nhưng Midjourney giảm. Cùng 1,57M tham số, r4 (24 block) ≫ last-12 → **giữ LoRA trên cả 24 block**; dự đoán "last-12 gần bản đầy đủ" sai ở B-Free.

## Đợt 29/11 17:10: lịch LR warmup + cosine decay (P7)
Câu hỏi: bản gốc giữ LR cố định sau warmup (LoRA 1e-4, head 1e-3); ở VE3 recall ảnh thật đã xử lý tụt còn 84,3 % nên val_loss tăng. Hạ LR dần ở VE2–VE3 có giữ được VE3 và cải thiện test không? Giữ nguyên A2-pix ViT-L r=8, 24 block (`b8_dinov3_gap_pix`), chỉ đổi lịch LR.

| VARIANT | run | Lịch LR | Notebook train | Ước tính T4 |
|---|---|---|---|--:|
| (gốc) | `b8_dinov3_gap_pix` | warmup 500 → giữ cố định | `train_capd_bfree_gap_pix_kaggle_v1420.ipynb` | ~6,8 h |
| `P7_cosine` | `p7_gap_pix_cosine` | warmup 500 → cosine về `min_lr_ratio = 0,01` (LoRA 1e-4 → 1e-6, head 1e-3 → 1e-5) | `train_capd_bfree_a2pix_cosine_kaggle_v1710.ipynb` | ~7 h |

- Công thức (s ≥ 500, T = 9.450): η(s) = η_đỉnh · [0,01 + 0,99 · ½ · (1 + cos(π·(s − 500)/8.950))]. Hệ số ở bước 3.150 (hết VE1) 0,801; 6.300 (hết VE2) 0,283; 9.449 0,010 (đã kiểm bằng cách exec đúng đoạn code).
- **Code:** `capd_bfree.py` thêm khóa `lr_schedule` ('constant' mặc định | 'cosine') và `min_lr_ratio` (0,01); tổng bước = n_ve × ve_ids / pairs_per_batch; log `[sched] warmup 500 + cosine -> 0.01 x LR at step 9450 ...`. Khi `lr_schedule='constant'` hai khóa bị bỏ khỏi chữ ký → resume các run cũ không đổi. `capd_runtime.lr_lambda` (TN1) không đổi.
- Builder: VARIANT `P7_cosine`, hàm `tn2_cosine_notebook`; NOTEBOOK_VERSION `2026-11-29 17:10`.
- Input: D-BFREE, D-DINO (ViT-L), D-GSD. Output `/kaggle/working/capd_a2pix_abl/p7_gap_pix_cosine/seed42/`; `history.json` có `lr_lora` / `lr_head` mỗi 10 bước → vẽ hình LR thật.
- Test: kiến trúc không đổi → eval A2-pix với `EVAL_RUN='p7_gap_pix_cosine'` (cần thêm path checkpoint vào `_ck` khi có dataset).
- Hình LR minh họa (công thức, chưa phải log): `docs/capd/hinh_bao_cao/learning_rate_cosine.png` (script `lr_cosine.py`); lịch thật của bản gốc: `learning_rate_theo_buoc.png` (từ log train).
- Chưa chạy GPU: SMOKE trước, kiểm dòng `[sched] ... cosine`, `[model] trainable params: 3,147,778`, `pix=` khác 0.

## Đợt 30/11 20:30: adapter SVD-residual kiểu Effort thay LoRA (P8)
Câu hỏi: thay LoRA bằng adapter của Effort (Yan et al., ICML 2025: chỉ train không gian kỳ dị nhỏ nhất, trực giao với tri thức pretrain) có tổng quát hoá tốt hơn (Tiny, selfcond_origBG, resize256) với ít tham số hơn ~16 lần, và còn định vị tốt không? Giữ nguyên A2-pix ViT-L (head, L_pix, dữ liệu, split, 3 VE, LR cố định, seed 42), chỉ đổi adapter.

| VARIANT | run | Adapter | LR adapter | Trainable |
|---|---|---|---|--:|
| (gốc) | `b8_dinov3_gap_pix` | LoRA r8, qkv/proj/fc1/fc2 × 24 | 1e-4 | 3.147.778 |
| `P8_effort` | `p8_gap_pix_effort` | SVD residual rank 1, q/k/v/proj × 24 = 96 ma trận | 1e-4 | 198.754 |
| `P8_effort_lr2e4` | `p8_gap_pix_effort_lr2e4` | như trên | 2e-4 (LR của Effort) | 198.754 |

- **Cơ chế:** mỗi ma trận 1024×1024 (q, k, v tách từ qkv gộp; proj): SVD W = UΣVᵀ, đóng băng 1023 thành phần lớn (W_main), train (u, σ, v) của thành phần nhỏ nhất. Loss thêm L_orth = ‖[U_main,u]ᵀ[U_main,u] − I‖² + tương tự V, và L_ksv = |‖Ŵ‖_F² − ‖W‖_F²|, trung bình trên 96 ma trận; λ_orth = λ_ksv = 1 (bài báo không công bố λ — chưa kiểm chứng với code gốc vì GitHub của Effort không truy cập được từ phiên này).
- **Code (`capd_runtime.py`):** lớp `SVDResidualLinear` + `inject_svd`; khóa `adapter` ('lora' | 'svd'), `svd_rank`, `lambda_orth`, `lambda_ksv`; `CAPD.svd_regularizers()`; `svd_names` = ('qkv','proj') cho DINOv3, ('q_proj','k_proj','v_proj','out_proj') cho CLIP; `is_trainable_key` lưu `svd_U/S/V` + `svd_U0/S0/V0`.
  - Forward = base(x) + x·(u σ vᵀ − u₀ σ₀ v₀ᵀ)ᵀ (low-rank, không dựng W_main) → checkpoint không chứa weight DINOv3, load không phụ thuộc tính tất định của SVD.
  - L_orth tính không cần U_main nhờ khối vuông: ‖U_mainᵀu‖² = ‖u‖² − ‖U₀ᵀu‖². L_ksv tính chính xác ở dạng low-rank.
  - Đã kiểm bằng numpy (`test_svd_residual_numpy.py`): forward, L_orth, L_ksv khớp cách tính trực tiếp (sai số ~1e-15) và = 0 lúc khởi tạo.
- **Code (`capd_bfree.py`):** khóa `adapter`, `svd_rank`, `lambda_orth`, `lambda_ksv` (bỏ khỏi chữ ký khi adapter='lora' → run cũ không đổi); adapter không weight decay (Effort dùng Adam); regularizer backward một lần mỗi bước (fp32); `train_steps.csv` thêm cột `l_orth`, `l_ksv`; log `[model] adapter=svd (Effort) rank=1 ... adapted matrices=96`.
- **Notebook:** `train_capd_bfree_a2pix_effort_kaggle_v2030.ipynb`, `VARIANT = ['P8_effort', 'P8_effort_lr2e4']` (T4 x2) hoặc 1 tên. Input: D-BFREE, D-DINO (ViT-L), D-GSD. Output `/kaggle/working/capd_a2pix_abl/<run>/seed42/`. Ước tính ~6–7 h / run (SVD lúc khởi tạo ~30–60 s trên CPU).
- **Test:** EXTRA eval đã có `p8_gap_pix_effort` / `p8_gap_pix_effort_lr2e4` (adapter='svd'); cần notebook eval dựng từ builder hiện tại (notebook eval cũ không có lớp SVD) + path checkpoint khi có dataset.
- Chưa chạy GPU (máy dựng notebook không có torch): SMOKE trước, kiểm `adapted matrices=96`, `[model] trainable params: 198,754`, `l_orth`/`l_ksv` ≈ 0 lúc đầu, `pix=` khác 0.
- **Đọc kết quả:** so với A2-pix r8 trên Tiny 8 điều kiện, selfcond_origBG, B-Free macro, định vị (IoU), BA@FPR5. Effort ≥ LoRA với 6 % tham số → đóng góp "adapter trực giao" cho phát hiện + định vị; Effort < LoRA rõ ở định vị → không gian rank 1 trên attention không đủ cho tín hiệu cục bộ (thử thêm svd_rank lớn hơn hoặc mở rộng sang MLP).
- Bối cảnh: báo cáo khảo sát `claude/huong_dong_gop_moi_A2pix.md` (Effort 0,19M tham số là đối chứng reviewer sẽ hỏi).
