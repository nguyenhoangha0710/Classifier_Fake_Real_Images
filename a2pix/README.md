# A2-pix: phát hiện ảnh do AI tạo và định vị vùng bị chỉnh sửa

Mô hình đề xuất: DINOv3 ViT-L/16 đóng băng + LoRA (r = 8, gắn vào qkv, proj, fc1, fc2 của cả 24 block), sau đó là hai head tuyến tính:

- head ảnh: GAP các token patch rồi qua Linear, học bằng BCE với nhãn thật/giả;
- head patch: Linear trên từng token (lưới 32 x 32 với ảnh 512), học bằng L_pix theo mask chính thức của B-Free.

Loss: `L = BCE(z, y) + λ_pix · L_pix`, với λ_pix = 1. L_pix cân bằng hai lớp patch trên cả batch.

## Các file

Các file `.py` không import lẫn nhau. `build_notebooks.py` nối chúng theo thứ tự trong `A2PIX_FILES` thành một script và ghi vào notebook.

| File | Nội dung |
|---|---|
| `gsd_data.py` | các hàm dữ liệu lấy từ code GSD (manifest, split, augmentation, ghép cặp B-Free, chỉ số đánh giá), chỉ giữ phần có dùng |
| `config.py` | cấu hình mặc định cho Tiny, vài hàm tiện ích |
| `data.py` | đọc ảnh, các case test, crop/pad theo lưới patch, nhãn patch từ mask |
| `model.py` | LoRA, backbone CLIP / DINOv3, `FakeImageDetector` |
| `metrics.py` | thống kê điểm patch, chỉ số định vị, TPR@FPR, ECE |
| `evaluate.py` | test Tiny 10 case và B-Free valid 6 nhánh |
| `trainer.py` | phần chung khi train: optimizer, lưu / nạp trạng thái, một bước cập nhật |
| `train_tiny.py` | `TinyTrainer` (TN1) và `run_tiny`, hàm main cho cả notebook test |
| `train_bfree.py` | `BFreeTrainer` (A2-pix và các mô hình so sánh) và `run_bfree` |
| `build_notebooks.py` | sinh notebook trong `notebooks/` |
| `check_checkpoint.py` | xem nhanh checkpoint và log của run TN1 |

Sửa code xong thì chạy lại từ thư mục gốc repo: `python a2pix/build_notebooks.py`

## Notebook

Mỗi notebook chỉ làm một việc: train hoặc test một mô hình. Code dài đã được thu gọn, nên khi mở notebook chỉ thấy phần mô tả, cell cấu hình vài dòng, `launch(RUNS)` và `show_results()`.

- `notebooks/00_download_dinov3.ipynb`: tải weight DINOv3, tạo dataset Kaggle private.
- `notebooks/01_train/<tên>.ipynb`: train một mô hình.
- `notebooks/02_test/<tên>.ipynb`: test mô hình đó trên Tiny (10 case) và B-Free valid (6 nhánh).

Tên file chia theo nhóm:

| Nhóm | File | Nội dung |
|---|---|---|
| TN1 | `tn1_train_on_tiny_genimage`; test: `tn1_test_dinov3`, `tn1_test_clip` | train trên Tiny-GenImage, test trên Tiny và B-Free |
| Mô hình chính | `main_a2pix_dinov3_vitl` | A2-pix (DINOv3 ViT-L/16) |
| So sánh | `compare_a2_dinov3_lora_gap` | A2: bỏ head patch và L_pix |
| | `compare_a1_dinov3_frozen_linear` | A1: DINOv3 đóng băng + Linear |
| | `compare_a3_dinov3_frozen_patchhead` | A3: DINOv3 đóng băng + PatchHead |
| | `compare_capd_dinov3_lora_patchhead` | CAPD |
| | `compare_c3_capd_no_gap_branch` | C3: CAPD bỏ nhánh GAP |
| | `compare_a2_clip_lora_gap` | A2 với CLIP ViT-L/14 |
| Kích thước backbone | `backbone_a2pix_dinov3_vitb`, `backbone_a2pix_dinov3_vits` | A2-pix với ViT-B/16, ViT-S/16 |
| Ablation A2-pix | `ablation_seed43`, `ablation_seed44` | đổi seed train |
| | `ablation_no_lora` | bỏ LoRA |
| | `ablation_lambda_pix_0_25`, `_0_5`, `_2` | đổi λ_pix |
| | `ablation_mask_from_pixel_diff` | nhãn patch từ hiệu ảnh thay cho mask |
| | `ablation_patch_threshold_0_25`, `_0_75` | ngưỡng gán nhãn patch |
| | `ablation_lora_rank4`, `ablation_lora_rank16` | LoRA rank |
| | `ablation_lora_last6_blocks`, `ablation_lora_last12_blocks` | chỉ gắn LoRA vào các block cuối |

## Tên run và mô hình

| Mô hình | run_name | head_mode |
|---|---|---|
| A2-pix (đề xuất) | `b8_dinov3_gap_pix` | `gap_pix` |
| A2 (không có L_pix) | `b3_dinov3_gap` | `gap` |
| A1 (DINOv3 đóng băng) | `b5_dinov3_frozen` | `gap_frozen` |
| A3 (đóng băng + PatchHead) | `b6_dinov3_patchfrozen` | `patch_frozen` |
| CAPD | `b2_dinov3` | `patch` |
| C3 (CAPD bỏ nhánh GAP) | `b4_dinov3_nogap` | `patch_nogap` |
| A2-CLIP | `b7_clip_gap` | `gap` |
| A2-pix ViT-B / ViT-S | `b9_dinov3b_gap_pix` / `b10_dinov3s_gap_pix` | `gap_pix` |
| TN1 trên Tiny | `r1_clip`, `r2_dinov3` | `patch` |

Một số chuỗi cũ như `capd_tn1_v1` và `capd_bfree_single_branch_paired_v1`, cùng tên thư mục output `capd_*`, vẫn được giữ nguyên. Lý do là các checkpoint đã lưu trên Kaggle dùng những tên này để resume và tìm `best.pt`.

Link dataset, checkpoint và kết quả của từng run: `EXPERIMENT_DATA_URLS.md` ở thư mục gốc repo.
