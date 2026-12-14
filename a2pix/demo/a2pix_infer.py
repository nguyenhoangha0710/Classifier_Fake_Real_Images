# Dựng lại mô hình A2-pix để chạy dự đoán trên một ảnh (không cần code GSD hay Kaggle).
# Kiến trúc và tên tham số giống model.py nên nạp thẳng được best.pt / ve_00x.pt đã train.
import io
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# tên backbone -> (hàm dựng trong dinov3.hub.backbones, số chiều token, số block)
DINOV3_VARIANTS = {'dinov3': ('dinov3_vitl16', 1024, 24),
                   'dinov3_b': ('dinov3_vitb16', 768, 12),
                   'dinov3_s': ('dinov3_vits16', 384, 12)}
PATCH = 16
MEAN, STD = (.485, .456, .406), (.229, .224, .225)
MAX_TOKENS = 6400      # nguyên ảnh quá số patch này (~1280 x 1280) thì chia ô cho khỏi tràn VRAM
TILE = 1024            # cạnh mỗi ô khi chia (bội của 16)


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.zeros(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = float(alpha) / float(r)

    in_features = property(lambda self: self.base.in_features)
    out_features = property(lambda self: self.base.out_features)
    weight = property(lambda self: self.base.weight)
    bias = property(lambda self: self.base.bias)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale


def add_lora_layers(root, names, r, alpha):
    targets = [(parent, name, child) for parent in root.modules()
               for name, child in parent.named_children()
               if name in names and isinstance(child, nn.Linear)]
    for parent, name, child in targets:
        setattr(parent, name, LoRALinear(child, r, alpha))
    return len(targets)


class Dinov3Backbone(nn.Module):
    def __init__(self, backbone, weights, repo):
        super().__init__()
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        import dinov3.hub.backbones as hub
        ctor, dim, depth = DINOV3_VARIANTS[backbone]
        m = getattr(hub, ctor)(pretrained=False)
        m.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
        self.m = m.requires_grad_(False)
        self.dim, self.depth = dim, depth
        self.prefix = 1 + int(m.n_storage_tokens)   # bỏ CLS + register token

    def forward(self, x):
        m = self.m
        t, (H, W) = m.prepare_tokens_with_masks(x, None)
        rope = m.rope_embed(H=H, W=W) if m.rope_embed is not None else None
        for blk in m.blocks:
            t = blk(t, rope)
        return m.norm(t[:, self.prefix:])


class A2Pix(nn.Module):
    """Backbone DINOv3 + LoRA, gap_head cho nhãn cả ảnh, pix_head cho điểm từng patch."""

    def __init__(self, cfg, weights, repo):
        super().__init__()
        self.backbone = Dinov3Backbone(cfg['backbone'], weights, repo)
        last_n = int(cfg.get('lora_last_n') or 0)
        blocks = self.backbone.m.blocks
        root = blocks[len(blocks) - last_n:] if last_n else blocks
        add_lora_layers(root, ('qkv', 'proj', 'fc1', 'fc2'), cfg['lora_rank'], cfg['lora_alpha'])
        d = self.backbone.dim
        self.gap_head = nn.Linear(d, 1)
        self.pix_head = nn.Linear(d, 1)

    def forward(self, x):
        tok = self.backbone(x)
        s = self.pix_head(tok).squeeze(-1)              # điểm từng patch
        g = self.gap_head(tok.mean(1)).squeeze(1)       # logit cả ảnh
        return s.float(), g.float()


TAU_REPORT_B8 = -5.40   # τ FPR5 của b8_dinov3_gap_pix trong báo cáo (dùng khi không có file validation)


def fpr5_threshold(checkpoint, virtual_epoch, run_name=None):
    """Ngưỡng logit chấp nhận 5% ảnh thật bị báo nhầm: phân vị 95% z của ảnh thật trên validation (native + processed)."""
    import csv
    f = Path(checkpoint).parent / f'validation_predictions_ve{virtual_epoch}.csv'
    if virtual_epoch and f.is_file():
        with open(f, newline='') as fh:
            rows = list(csv.DictReader(fh))
        z = np.array([float(r[k]) for r in rows for k in ('z_real_native', 'z_real_processed')])
        return float(np.quantile(z, 0.95)), f.name
    if run_name == 'b8_dinov3_gap_pix':
        return TAU_REPORT_B8, 'báo cáo, b8_dinov3_gap_pix'
    return 0.0, 'không có file validation, dùng P = 0,5'


def find_dinov3_weight(backbone, folder):
    prefix = f'{DINOV3_VARIANTS[backbone][0]}_pretrain_lvd1689m'
    hits = sorted(Path(folder).rglob(f'{prefix}*.pth'))
    if not hits:
        raise FileNotFoundError(f'Không thấy file {prefix}*.pth trong {folder}')
    return hits[0]


class Predictor:
    def __init__(self, checkpoint, dinov3_weights, dinov3_repo, device=None, tau=None, mode='full'):
        self.mode = mode   # 'full' (nguyên ảnh) hoặc 'center560' (giống giao thức test trong báo cáo)
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        cfg = ck.get('config', {})
        if cfg.get('head_mode', 'gap_pix') != 'gap_pix':
            raise ValueError(f"Checkpoint có head_mode={cfg.get('head_mode')}, demo này chỉ dùng cho A2-pix (gap_pix)")
        cfg = dict(backbone=cfg.get('backbone', 'dinov3'), lora_rank=cfg.get('lora_rank', 8),
                   lora_alpha=cfg.get('lora_alpha', 8.0), lora_last_n=cfg.get('lora_last_n', 0))
        weights = Path(dinov3_weights)
        if weights.is_dir():
            weights = find_dinov3_weight(cfg['backbone'], weights)
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        model = A2Pix(cfg, weights, dinov3_repo)
        state = {k: v for k, v in ck['model'].items() if not k.startswith('backbone.lora_root.')}   # bỏ key lặp
        missing, unexpected = model.load_state_dict(state, strict=False)
        bad_missing = [k for k in missing if k.endswith(('lora_A', 'lora_B')) or not k.startswith('backbone.')]
        if bad_missing or unexpected:
            raise RuntimeError(f'Checkpoint không khớp mô hình. Thiếu: {bad_missing[:5]}  Thừa: {list(unexpected)[:5]}')
        self.model = model.to(self.device).eval()
        run_name = ck.get('config', {}).get('run_name')
        if tau is None:
            tau, tau_source = fpr5_threshold(checkpoint, ck.get('virtual_epoch'), run_name)
        else:
            tau_source = 'tham số --tau'
        self.info = dict(checkpoint=str(checkpoint), backbone=cfg['backbone'], lora_rank=cfg['lora_rank'],
                         virtual_epoch=ck.get('virtual_epoch'), val_loss=ck.get('val_loss'), device=str(self.device),
                         run_name=run_name, tau=float(tau), tau_source=tau_source, mode=mode)

    def _to_tensor(self, img):
        # pad lặp mép cho chia hết 16 (không cắt, không resize), chuẩn hoá ImageNet
        w, h = img.size
        pw, ph = -(-w // PATCH) * PATCH, -(-h // PATCH) * PATCH
        x = torch.from_numpy(np.asarray(img, dtype=np.float32).copy()).permute(2, 0, 1) / 255.0
        x = F.pad(x[None], (0, pw - w, 0, ph - h), mode='replicate')
        x = (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
        return x, (ph // PATCH, pw // PATCH)

    @torch.no_grad()
    def _run(self, img):
        x, (gh, gw) = self._to_tensor(img)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == 'cuda'):
            s, g = self.model(x.to(self.device))
        grid = torch.sigmoid(s[0].float()).reshape(1, 1, gh, gw)
        heat = F.interpolate(grid, size=(gh * PATCH, gw * PATCH), mode='bilinear', align_corners=False)
        return float(g[0]), heat[0, 0, :img.size[1], :img.size[0]].cpu().numpy(), grid[0, 0].cpu().numpy()

    def predict(self, image):
        """Mặc định chạy nguyên ảnh; ảnh quá MAX_TOKENS patch thì chia ô TILE px (ô cuối căn sát mép), nhãn lấy ô cao nhất."""
        image = image.convert('RGB')
        w, h = image.size
        if self.mode == 'center560':
            cw, ch = min(w, 560), min(h, 560)
            left, top = (w - cw) // 2, (h - ch) // 2
            image = image.crop((left, top, left + cw, top + ch))
            w, h = cw, ch
        if -(-w // PATCH) * -(-h // PATCH) <= MAX_TOKENS:
            logit, heat, grid = self._run(image)
            n_tiles, fake_ratio = 1, float((grid >= 0.5).mean())
        else:
            heat, logit, n_tiles = np.zeros((h, w), np.float32), -1e9, 0
            for top in tile_starts(h):
                for left in tile_starts(w):
                    z, ht, _ = self._run(image.crop((left, top, min(left + TILE, w), min(top + TILE, h))))
                    sl = heat[top:top + ht.shape[0], left:left + ht.shape[1]]
                    np.maximum(sl, ht, out=sl)
                    logit, n_tiles = max(logit, z), n_tiles + 1
            fake_ratio = float((heat >= 0.5).mean())
        return dict(logit=logit, prob_fake=1 / (1 + math.exp(-logit)), heatmap=heat, crop=image,
                    fake_patch_ratio=fake_ratio, n_tiles=n_tiles, grid=[-(-h // PATCH), -(-w // PATCH)], mode=self.mode)


def tile_starts(n):
    # vị trí các ô dọc một cạnh, ô cuối căn sát mép nên phủ hết ảnh
    if n <= TILE:
        return [0]
    xs = list(range(0, n - TILE + 1, TILE))
    return xs if xs[-1] + TILE == n else xs + [n - TILE]


def colorize(p):
    """Bản đồ xác suất [0, 1] -> ảnh màu kiểu jet (xanh = thật, đỏ = giả)."""
    p = np.clip(p, 0, 1)
    r = np.clip(1.5 - np.abs(4 * p - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * p - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * p - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def heatmap_images(result, alpha=0.45):
    """Trả về (heatmap, ảnh chồng heatmap) đúng kích thước vùng mô hình đã xem."""
    heat = Image.fromarray(colorize(result['heatmap']))
    return heat, Image.blend(result['crop'], heat, alpha)


def to_png_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format='PNG')
    return buf.getvalue()
