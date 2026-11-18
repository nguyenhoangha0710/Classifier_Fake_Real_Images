"""Sinh notebook Kaggle: xuat ban do diem tung patch cua GSD-P2 (CLIP full FT + GSD) cho cung tap anh heatmap."""
import json, sys
from pathlib import Path
GSD = Path(sys.argv[1]); OUT = Path(sys.argv[2]); LISTS = json.loads(Path(sys.argv[3]).read_text())
src = '\n\n'.join((GSD / n).read_text(encoding='utf-8') for n in ('runtime.py', 'runtime_raw_all7.py'))
def md(s): return dict(cell_type='markdown', metadata={}, source=s.strip('\n'))
def code(s): return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n'))
cells = [
md('''
# Heatmap GSD-P2 (CLIP ViT-L/14 full FT + GSD, train B-Free samecat_origBG)

Xuất **điểm từng patch** của GSD-P2 trên đúng các ảnh đã vẽ heatmap cho CAPD / A2 / A3 / A2-CLIP / A2-pix:
- B-Free valid: **100 coco_id** × 4 ảnh (real, inpaint samecat_origBG, selfcond_origBG, selfcond) = 400 ảnh: 23 ID đã vẽ cho 5 model kia + 77 ID ngẫu nhiên (seed 2026).
- Tiny-GenImage native: **280 ảnh** (mỗi generator 20 real + 20 fake), gồm cả 134 ảnh đã vẽ cho 5 model kia.
- (Tuỳ chọn, mặc định BẬT) **Đo định vị trên toàn bộ B-Free valid**: mọi ảnh real + 3 nhánh origBG (khoảng 41.000 ảnh): AUC patch trong mask so với nền, IoU, điểm trong mask / nền, điểm ảnh. Không lưu bản đồ, chỉ lưu số. Khoảng 1,5–2 giờ trên T4; đặt `FULL_LOC = False` để bỏ.

**Cách lấy điểm patch:** GSD-P2 dùng `pooling = patch_mean_post_ln`: logit ảnh = Linear(mean token patch sau post-LN) → 2 lớp.
Do Linear là tuyến tính, đưa **từng token** qua cùng Linear cho điểm patch s_i = logit_fake − logit_real; trung bình s_i = điểm ảnh (giống A2).
GSD cần cơ sở (basis) ước lượng trên cả batch ảnh test → dùng `test_batch` của checkpoint, các ảnh được gom batch theo thứ tự danh sách (điểm ảnh có thể lệch nhẹ so với lần eval chính thức).

## Input cần Add
1. `hoangha071005/check-point-gsd-train-bfee-samecat-ori` (best.pt GSD-P2)
2. `baopv051/b-free-training-data`
3. `yangsangtai/tiny-genimage`

Settings: **GPU T4**, **Internet ON** (tải CLIP từ HuggingFace). Run All. Phần vẽ khoảng 10–15 phút; phần đo toàn bộ khoảng 1,5–2 giờ.
Output: `/kaggle/working/gsd_heatmaps/` (`maps_bfree.npz`, `maps_tiny.npz`, `scores.csv`, `loc_full_bfree.csv`). Tạo dataset Public từ output rồi gửi link.
'''),
code('''
NOTEBOOK_VERSION = '2026-11-18 14:20 (heatmap GSD-P2, 100 ID B-Free + 280 Tiny + do dinh vi toan bo)'
print('=' * 60); print('Nguyen Hoang Ha | CAPD project |', NOTEBOOK_VERSION); print('=' * 60)
import torch, subprocess
print('GPU:', torch.cuda.device_count(), 'x', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
assert torch.cuda.is_available(), 'LOI GPU: Settings -> Accelerator -> GPU T4'
'''),
md('## Runtime GSD (runtime.py + runtime_raw_all7.py, không sửa)'),
code('%%writefile /kaggle/working/gsd_rt.py\n' + src),
md('## Cấu hình'),
code(f'''
from pathlib import Path
GSD_BEST = None   # None = tự tìm best.pt trong check-point-gsd-train-bfee-samecat-ori
BFREE_ROOT = Path('/kaggle/input/datasets/baopv051/b-free-training-data')
TINY_ROOT = Path('/kaggle/input/datasets/yangsangtai/tiny-genimage')
OUT = Path('/kaggle/working/gsd_heatmaps')
BFREE_IDS_FIXED = {json.dumps(LISTS['bfree_ids'])}   # 23 ID đã vẽ cho 5 model kia
N_BFREE_EXTRA = 77      # thêm ID ngẫu nhiên (seed 2026) -> tổng 100 ID
FULL_LOC = True         # đo định vị trên toàn bộ B-Free valid (khoảng 41k ảnh, 1,5–2 h)
BFREE_BRANCHES = ['real', 'SD2.1_inpainted_samecat_origBG', 'SD2.1_selfconditioned_origBG', 'SD2.1_selfconditioned']
TINY = {json.dumps(LISTS['tiny'])}   # [sample_id, generator, label, relative_path]
if GSD_BEST is None:
    hits = sorted(Path('/kaggle/input').rglob('best.pt'))
    hits = [h for h in hits if 'gsd' in str(h).lower()]
    print('best.pt:', [str(h) for h in hits])
    GSD_BEST = str(hits[0])
'''),
md('## Chạy'),
code(r'''
import json, numpy as np, pandas as pd, torch
from PIL import Image
import torch.nn.functional as F
exec(open('/kaggle/working/gsd_rt.py').read())
ck = torch.load(GSD_BEST, map_location='cpu', weights_only=False)
cfg = {**DEFAULT_CONFIG, **ck['config']}
cfg.update(ck['config'].get('eval_compat_config', {}))
cfg.update(local_files_only=False, gradient_checkpointing=False)
print({k: cfg.get(k) for k in ('model_id', 'input_mode', 'crop_max_side', 'test_batch', 'micro_batch',
                               'anchor_micro_batch', 'k', 'precision', 'pooling', 'attention')})
device = torch.device('cuda')
model, anchor = build_models(cfg, device, gsd=True)
_r = model.load_state_dict(ck['model'], strict=False); print('missing:', _r.missing_keys[:5], 'unexpected:', _r.unexpected_keys[:5]); assert not _r.missing_keys, 'checkpoint khong khop model GSD'
model.eval()

def prep(path):
    with Image.open(path) as im:
        image = im.convert('RGB')
    g = input_geometry(*image.size, cfg)
    image = image.crop((g['crop_left'], g['crop_top'], g['crop_left'] + g['crop_width'], g['crop_top'] + g['crop_height']))
    x = torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).permute(2, 0, 1) / 255.
    h, w = x.shape[-2:]
    x = F.pad(x.unsqueeze(0), (0, (-w) % 14, 0, (-h) % 14), mode='replicate').squeeze(0)
    mean = x.new_tensor([.48145466, .4578275, .40821073])[:, None, None]
    std = x.new_tensor([.26862954, .26130258, .27577711])[:, None, None]
    return (x - mean) / std, g

@torch.no_grad()
def run_batch(xs):
    bases = estimate_bases(anchor, xs, cfg, device, model.selected)
    res = []
    for x in xs:
        with amp(cfg, device):
            h = model.vision.pre_layrnorm(model.vision.embeddings(x[None].to(device), interpolate_pos_encoding=True))
            for l, block in enumerate(model.vision.encoder.layers):
                if str(l) in model.gsd:
                    h = model.gsd[str(l)](h, bases[l])
                h = block(h, attention_mask=None, causal_attention_mask=None)[0]
            t = model.vision.post_layernorm(h)[0, 1:]
            lp = model.head(t).float()                 # (N, 2) per-patch logits
            li = model.head(t.mean(0)).float()         # image logits (= official forward)
        res.append(((lp[:, 1] - lp[:, 0]).cpu().numpy(), float(li[1] - li[0])))
    return res

def process(items, tag):
    maps, rows = {}, []
    bs = int(cfg['test_batch'])
    for s in range(0, len(items), bs):
        chunk = items[s:s + bs]
        xs, geoms = zip(*[prep(p) for _, p, _ in chunk])
        for (key, path, meta), g, (m, z) in zip(chunk, geoms, run_batch(list(xs))):
            gh, gw = g['grid_h'], g['grid_w']
            maps[key.replace(':', '__').replace('|', '__')] = m.reshape(gh, gw).astype(np.float16)
            rows.append(dict(set=tag, key=key, z=z, z_mean_patch=float(m.mean()), grid_h=gh, grid_w=gw, **meta,
                             **{k: g[k] for k in ('crop_left', 'crop_top', 'crop_width', 'crop_height')}))
        print(f'[{tag}] {min(s + bs, len(items))}/{len(items)}')
    return maps, rows

OUT.mkdir(parents=True, exist_ok=True)
import random
_valid = pd.read_csv(BFREE_ROOT / 'valid_list.csv', dtype=str).id.str.zfill(12).tolist()
_rest = sorted(set(_valid) - set(BFREE_IDS_FIXED))
BFREE_IDS = BFREE_IDS_FIXED + sorted(random.Random(2026).sample(_rest, N_BFREE_EXTRA))
bitems = []
for i in BFREE_IDS:
    for b in BFREE_BRANCHES:
        folder = 'COCO_real_512' if b == 'real' else b
        bitems.append((f'{b}|{i}', BFREE_ROOT / folder / folder / f'{i}.png', dict(coco_id=i, branch=b, label=int(b != 'real'))))
titems = [(sid, TINY_ROOT / rel, dict(generator=g, label=y)) for sid, g, y, rel in TINY]
mb, rb = process(bitems, 'bfree'); np.savez_compressed(OUT / 'maps_bfree.npz', **mb)
mt, rt = process(titems, 'tiny'); np.savez_compressed(OUT / 'maps_tiny.npz', **mt)
df = pd.DataFrame(rb + rt); df.to_csv(OUT / 'scores.csv', index=False)
print('max |z - mean(patch)| =', float((df.z - df.z_mean_patch).abs().max()))
print(df.groupby(['set', 'label']).z.describe())
'''),
md('## (Tuỳ chọn) Đo định vị trên toàn bộ B-Free valid, theo mask chính thức'),
code(r'''
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import roc_auc_score

def mask_frac(coco_id, g):
    with Image.open(BFREE_ROOT / 'mask' / 'mask' / f'{coco_id}.png') as m:
        mb = np.asarray(m.convert('L')) > 127
    mb = mb[g['crop_top']:g['crop_top'] + g['crop_height'], g['crop_left']:g['crop_left'] + g['crop_width']].astype(np.float32)
    P, gh, gw = 14, g['grid_h'], g['grid_w']
    full = np.zeros((gh * P, gw * P), np.float32); valid = np.zeros_like(full)
    full[:mb.shape[0], :mb.shape[1]] = mb; valid[:mb.shape[0], :mb.shape[1]] = 1
    n = valid.reshape(gh, P, gw, P).sum((1, 3)); frac = full.reshape(gh, P, gw, P).sum((1, 3)) / np.maximum(n, 1)
    frac[n < P * P] = -1
    return frac.reshape(-1)

if FULL_LOC:
    import time
    t0 = time.time()
    branches = ['real', 'SD2.1_inpainted_samecat_origBG', 'SD2.1_selfconditioned_origBG', 'SD2.1_inpainted_diffcat_origBG']
    items = []
    for b in branches:
        folder = 'COCO_real_512' if b == 'real' else b
        items += [(b, i, BFREE_ROOT / folder / folder / f'{i}.png') for i in _valid]
    rows, bs = [], int(cfg['test_batch'])
    pool = ThreadPoolExecutor(8)
    for s in range(0, len(items), bs):
        chunk = items[s:s + bs]
        prepped = list(pool.map(lambda it: prep(it[2]), chunk))
        res = run_batch([x for x, _ in prepped])
        for (b, i, _), (x, g), (m, z) in zip(chunk, prepped, res):
            r = dict(branch=b, coco_id=i, z=z, s_mean=float(m.mean()))
            if b != 'real':
                f = mask_frac(i, g); pos, neg = f >= 0.5, f == 0
                r.update(s_in=float(m[pos].mean()) if pos.any() else np.nan, s_bg=float(m[neg].mean()) if neg.any() else np.nan)
                if pos.any() and neg.any():
                    r['loc_auc'] = float(roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[m[pos], m[neg]]))
                    pred = m > 0
                    r['loc_iou'] = float((pred & pos).sum() / max(1, ((pred | pos) & (f >= 0)).sum()))
            rows.append(r)
        if (s // bs) % 20 == 0:
            el = time.time() - t0
            print(f'[full_loc] {min(s + bs, len(items)):,}/{len(items):,}  {el / 60:.1f} min, ETA {el / (s + len(chunk)) * (len(items) - s - len(chunk)) / 60:.1f} min')
            pd.DataFrame(rows).to_csv(OUT / 'loc_full_bfree.csv', index=False)
    loc = pd.DataFrame(rows); loc.to_csv(OUT / 'loc_full_bfree.csv', index=False)
    print(loc[loc.branch != 'real'].groupby('branch')[['loc_auc', 'loc_iou', 's_in', 's_bg']].agg(['mean', 'median']).round(3))
    print('s_mean real:', round(loc[loc.branch == 'real'].s_mean.mean(), 2))
'''),
]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python'),
                                     language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
print('wrote', OUT)
