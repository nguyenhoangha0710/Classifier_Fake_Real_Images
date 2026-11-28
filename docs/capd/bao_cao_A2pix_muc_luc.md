# Mục lục chương "Mô hình đề xuất A2-pix" (bản 2, 27/11/2026)

Chỉ là **một chương**, tập trung vào mô hình đề xuất. Phần tổng quan, dữ liệu, thực nghiệm và kết quả đã viết ở các chương khác (chủ dự án).
Ký hiệu: ✅ đã có số liệu / hình · ⏳ chờ run đang chạy. Nguồn: `capd_ablation_results.md` (Bảng 7–14), `capd_ablation_plan.md`, `tieu_luan_hinh.md`.

## X. Mô hình đề xuất A2-pix

**X.1 Động cơ thiết kế** ✅
- Ba yêu cầu: tổng quát ngoài miền, ít tham số train, chỉ ra vùng bị sửa.
- Quan sát dẫn tới thiết kế (phần thực nghiệm chỉ tham chiếu sang chương kết quả):
  - LoRA là yếu tố chính (+0,12 AUC).
  - DINOv3 bền với resize / JPEG.
  - PatchHead + MIL không giúp mà còn gây dồn biên.
  - A2 tô đỏ cả nền real, A3 định vị được nhưng phân loại kém.
- Hình: so sánh heatmap A2 / A3 / A2-pix trên cùng một ảnh.

**X.2 Tổng quan kiến trúc** ✅
- Sơ đồ (H7): ảnh 512 → DINOv3 + LoRA → token → hai head.
- Bảng ký hiệu: x, t_i, z, s_i, m_i, y.

**X.3 Backbone DINOv3 ViT-L/16 + LoRA** ✅
- X.3.1 DINOv3: lưới 32×32 patch, 4 register token, giữ đóng băng.
- X.3.2 LoRA r = 8, alpha = 8:
  - Gắn vào qkv / proj / fc1 / fc2 của 24 block.
  - Công thức W + (α/r)·B·A; khởi tạo B = 0.
  - 3,15M tham số, khoảng 1% backbone.
- X.3.3 Vì sao LoRA mà không fine-tune toàn bộ: giữ đặc trưng gốc nên bền ngoài miền; so với GSD-P2 khoảng 300M tham số.

**X.4 Hai đầu ra dùng chung token**
- X.4.1 Head ảnh: z = Linear(GAP(t)). Lý do bỏ PatchHead / LSE / L_neg.
- X.4.2 Head patch: s_i = Linear_pix(t_i) cho heatmap 32×32.
- X.4.3 Quan hệ giữa hai head:
  - Cùng biểu diễn nhưng tách nhiệm vụ.
  - Vì sao không lấy z = mean(s_i). Gợi ý: quyết định toàn cục lan khắp token, A2 bị như vậy.

**X.5 Hàm mất mát** ✅
- X.5.1 L_cls = BCE(z, y).
- X.5.2 Nhãn patch từ mask:
  - Tính m_i trên đúng hình học crop / pad của ảnh.
  - Gán nhãn: real → 0; m_i ≥ 0,5 → 1; m_i = 0 → 0; còn lại bỏ qua.
- X.5.3 L_pix là BCE cân bằng lớp ½–½ trên cả batch (công thức đầy đủ).
- X.5.4 L = L_cls + λ·L_pix với λ = 1.
- X.5.5 Lựa chọn thiết kế:
  - Tính theo patch thay vì pixel.
  - BCE cân bằng thay vì focal (rủi ro nhãn nhiễu ở selfcond_origBG).
  - Vùng bỏ qua ở mép mask.
  - Không có mask thì dùng |fake − real| > 8.

**X.6 Huấn luyện** ✅
- Dữ liệu ghép cặp real / fake cùng COCO ID; batch 4 cặp; augment blur / JPEG chung cho cả cặp.
- Learning rate: LoRA 1e-4, head 1e-3; warmup 500 bước rồi giữ cố định; AMP fp16; 3 VE.
- Chọn checkpoint theo val_loss (VE2).
- Thuật toán huấn luyện dạng pseudo-code (1 khung).
- Chi phí: T4 khoảng 6,8 h, VRAM khoảng 1,5 GB.
- Hình T5: loss L_cls / L_pix theo bước.

**X.7 Suy luận** ✅
- X.7.1 Quyết định ảnh bằng z.
- X.7.2 Hiệu chỉnh ngưỡng chỉ bằng ảnh real (FPR 5% trên val, z = −5,40). Lý do: điểm z dịch khi ra ngoài miền.
- X.7.3 Bản đồ vị trí: sigmoid(s_i), phóng lên kích thước ảnh. Cách đọc: đỏ = fake, xanh = real.

**X.8 Phân tích hành vi mô hình** ✅
- X.8.1 Điểm patch trong mask / nền ảnh fake / ảnh real (+7,3 / −7,0 / −10,1): nền ảnh fake được chấm như ảnh real.
- X.8.2 So sánh với A2, A3, CAPD, A2-CLIP, GSD-P2: L_pix biến điểm "lan toàn cục" thành điểm cục bộ.
- X.8.3 Trên ảnh sinh toàn phần (Tiny): vật thể đỏ, nền nhạt dần.
- X.8.4 Định vị gần như không phụ thuộc kích thước backbone (ViT-L / B / S), nghĩa là nó đến từ L_pix.

**X.9 Lựa chọn siêu tham số và biến thể**
- X.9.1 Kích thước backbone L / B / S ✅ (Bảng 14): chọn ViT-L; ViT-B làm bản nhẹ.
- X.9.2 LoRA rank 4 / 8 / 16 ⏳ (đã có số val, chờ test).
- X.9.3 λ_pix, pos_min, mask diff, L_pix không có LoRA ⏳ (P1–P4).
- X.9.4 Độ ổn định qua seed ⏳ (P0).

**X.10 Độ phức tạp và so sánh thiết kế** ✅
- Bảng: tham số train, tổng tham số, thời gian train, VRAM, khả năng định vị.
- So sánh A2-pix với GSD-P2, CAPD, A2, A2-CLIP.

**X.11 Hạn chế của mô hình** ✅
- Cần mask khi train.
- Train trên một generator (SD2.1).
- Định vị yếu hơn ở diffcat_origBG / selfcond_origBG (IoU khoảng 0,65).
- Độ phân giải chỉ ở mức patch 16 px.

**X.12 Tiểu kết chương**
