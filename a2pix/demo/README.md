# Demo A2-pix (chạy local)

Web nhỏ (FastAPI, cổng 8990): tải một ảnh lên, trả về nhãn thật / giả, xác suất giả và heatmap từng patch 16 x 16 (lấy từ pix_head).

## Cần chuẩn bị

1. Checkpoint A2-pix: `best.pt` trong output Kaggle của run `b8_dinov3_gap_pix` (`capd_tn2_gap_pix/b8_dinov3_gap_pix/seed42/best.pt`).
   Checkpoint chỉ chứa LoRA + head (khoảng 12 MB), cấu hình (backbone, rank LoRA) đọc thẳng từ file.
2. Weight DINOv3 ViT-L/16: `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` (dataset hadinho0710/dinov3-weight). Có thể đưa đường dẫn file hoặc thư mục chứa file.
3. Code DINOv3: `git clone https://github.com/facebookresearch/dinov3` (hoặc thư mục `dinov3_repo` trong dataset trên).
4. Thư viện: `pip install -r requirements.txt` (torch nên cài bản CUDA nếu máy có GPU NVIDIA).

## Chạy

```
python app.py --checkpoint path\to\best.pt --dinov3-weights path\to\dinov3_vitl16_...pth --dinov3-repo path\to\dinov3
```

hoặc sửa 3 đường dẫn trong `run_demo.bat` rồi bấm đúp. Sau đó mở http://127.0.0.1:8990

Có GPU thì chạy fp16, mỗi ảnh dưới 1 giây. Không có GPU thì chạy CPU, mất vài giây đến vài chục giây mỗi ảnh. Ép chạy CPU: thêm `--device cpu`. Đổi cổng: `--port <số>`.

## Ghi chú

- Mô hình xem nguyên ảnh (không cắt, không resize), chỉ pad lặp mép cho chia hết 16, chuẩn hoá ImageNet.
  Ảnh quá khoảng 1280 x 1280 thì chia ô 1024 px (ô cuối căn sát mép, phủ kín ảnh): nhãn lấy ô có logit cao nhất, heatmap ghép lại.
  `--mode center560` để crop giữa mỗi cạnh <= 560 như giao thức test trong báo cáo.
- Nhãn dùng logit của gap_head. Ngưỡng mặc định FPR 5% (phân vị 95% logit ảnh thật trên validation), có thanh trượt và nút về mặc định / P = 0,5.
- Heatmap = sigmoid(điểm pix_head), phóng từ lưới patch lên kích thước ảnh.
- Chỉ dùng cho checkpoint `head_mode='gap_pix'`, kể cả các bản ablation (ViT-B/S, rank 4/16, LoRA n block cuối).
- Nếu import dinov3 báo thiếu thư viện thì pip install đúng thư viện đó.
