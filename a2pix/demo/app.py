# Web demo A2-pix chạy local: tải ảnh lên -> nhãn thật / giả + heatmap vùng nghi bị sửa.
#
# Chạy:
#   python app.py --checkpoint <best.pt> --dinov3-weights <file .pth hoặc thư mục chứa nó> --dinov3-repo <thư mục code dinov3>
# rồi mở http://127.0.0.1:7860
import argparse
import base64
import io
import time
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError

HERE = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=None)
app.config['MAX_CONTENT_LENGTH'] = 30 * 1024 * 1024   # tối đa 30 MB mỗi ảnh
PREDICTOR = None


def b64png(image):
    from a2pix_infer import to_png_bytes
    return 'data:image/png;base64,' + base64.b64encode(to_png_bytes(image)).decode()


@app.get('/')
def index():
    return send_from_directory(HERE, 'index.html')


@app.get('/api/info')
def info():
    return jsonify(PREDICTOR.info)


@app.post('/api/predict')
def predict():
    from a2pix_infer import heatmap_images
    f = request.files.get('image')
    if f is None:
        return jsonify(error='Chưa chọn ảnh'), 400
    try:
        image = Image.open(io.BytesIO(f.read()))
        image.load()
    except (UnidentifiedImageError, OSError):
        return jsonify(error='File không phải ảnh hợp lệ'), 400
    t0 = time.time()
    result = PREDICTOR.predict(image)
    heat, overlay = heatmap_images(result)
    p = result['patch_prob']
    return jsonify(
        prob_fake=result['prob_fake'],
        original_size=list(image.size),
        crop_size=list(result['crop'].size),
        grid=list(result['grid']),
        fake_patch_ratio=float((p >= 0.5).mean()),
        max_patch_prob=float(p.max()),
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
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=7860)
    args = ap.parse_args()

    global PREDICTOR
    from a2pix_infer import Predictor
    repo = Path(args.dinov3_repo)
    if not (repo / 'dinov3' / 'hub' / 'backbones.py').is_file():
        raise SystemExit(f'Không thấy dinov3/hub/backbones.py trong {repo}. '
                         'Clone code: git clone https://github.com/facebookresearch/dinov3')
    print('Đang nạp mô hình...', flush=True)
    PREDICTOR = Predictor(args.checkpoint, args.dinov3_weights, repo, args.device)
    print('Xong:', PREDICTOR.info, flush=True)
    print(f'Mở trình duyệt: http://{args.host}:{args.port}', flush=True)
    app.run(host=args.host, port=args.port, debug=False, threaded=False)


if __name__ == '__main__':
    main()
