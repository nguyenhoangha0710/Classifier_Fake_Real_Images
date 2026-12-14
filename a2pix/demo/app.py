# Web demo A2-pix chạy local (FastAPI): tải ảnh lên -> nhãn thật / giả + heatmap vùng nghi bị sửa.
#
# Chạy:
#   python app.py --checkpoint <best.pt> --dinov3-weights <file .pth hoặc thư mục chứa nó> --dinov3-repo <thư mục code dinov3>
# rồi mở http://127.0.0.1:8990
import argparse
import base64
import io
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from a2pix_infer import Predictor, heatmap_images, to_png_bytes

HERE = Path(__file__).resolve().parent
MAX_BYTES = 30 * 1024 * 1024   # tối đa 30 MB mỗi ảnh
app = FastAPI(title='A2-pix demo')
PREDICTOR = None
LOCK = threading.Lock()   # mỗi lúc chỉ chạy mô hình cho 1 ảnh


def b64png(image):
    return 'data:image/png;base64,' + base64.b64encode(to_png_bytes(image)).decode()


@app.get('/')
def index():
    return FileResponse(HERE / 'index.html')


@app.get('/api/info')
def info():
    return PREDICTOR.info


@app.post('/api/predict')
def predict(image: UploadFile = File(...)):
    # hàm thường (không async): FastAPI chạy trong thread riêng, không chặn server khi mô hình đang tính
    data = image.file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, 'Ảnh lớn quá (tối đa 30 MB)')
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, 'File không phải ảnh hợp lệ')
    t0 = time.time()
    with LOCK:
        result = PREDICTOR.predict(img)
    heat, overlay = heatmap_images(result)
    return dict(
        prob_fake=result['prob_fake'],
        logit=result['logit'],
        original_size=list(img.size),
        crop_size=list(result['crop'].size),
        grid=result['grid'],
        n_tiles=result['n_tiles'],
        mode=result['mode'],
        fake_patch_ratio=result['fake_patch_ratio'],
        max_patch_prob=float(result['heatmap'].max()),
        seconds=round(time.time() - t0, 2),
        crop=b64png(result['crop']),
        heatmap=b64png(heat),
        overlay=b64png(overlay),
    )


def main():
    ap = argparse.ArgumentParser(description='Web demo A2-pix')
    ap.add_argument('--checkpoint', required=True, help='best.pt của run A2-pix (vd b8_dinov3_gap_pix/seed42/best.pt)')
    ap.add_argument('--dinov3-weights', required=True, help='file dinov3_vitl16_pretrain_lvd1689m-*.pth hoặc thư mục chứa nó')
    ap.add_argument('--dinov3-repo', required=True, help='thư mục code DINOv3 (có dinov3/hub/backbones.py)')
    ap.add_argument('--device', default=None, help="'cuda' hoặc 'cpu' (mặc định: tự chọn)")
    ap.add_argument('--tau', type=float, default=None, help='ngưỡng logit mặc định (bỏ trống: FPR 5%% tính từ validation)')
    ap.add_argument('--mode', default='full', choices=['full', 'center560'],
                    help="full: nguyên ảnh (mặc định); center560: crop giữa <= 560 như giao thức test trong báo cáo")
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8990)
    args = ap.parse_args()

    global PREDICTOR
    repo = Path(args.dinov3_repo)
    if not (repo / 'dinov3' / 'hub' / 'backbones.py').is_file():
        raise SystemExit(f'Không thấy dinov3/hub/backbones.py trong {repo}. '
                         'Clone code: git clone https://github.com/facebookresearch/dinov3')
    print('Đang nạp mô hình...', flush=True)
    PREDICTOR = Predictor(args.checkpoint, args.dinov3_weights, repo, args.device, args.tau, args.mode)
    print('Xong:', PREDICTOR.info, flush=True)
    print(f'Mở trình duyệt: http://{args.host}:{args.port}', flush=True)
    uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == '__main__':
    main()
