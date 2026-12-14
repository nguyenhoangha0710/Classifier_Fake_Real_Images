"""Sinh các notebook Kaggle trong a2pix/notebooks/.

Các file trong a2pix/ được nối thành một script và ghi vào notebook bằng %%writefile,
nên mỗi notebook tự chạy được mà không cần upload code lên Kaggle.

Chạy từ thư mục gốc repo:  python a2pix/build_notebooks.py
"""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
# thứ tự nối quan trọng: file sau dùng hàm của file trước
A2PIX_FILES = ('gsd_data.py', 'config.py', 'data.py', 'model.py', 'metrics.py', 'evaluate.py', 'trainer.py',
               'train_tiny.py', 'train_bfree.py')
SCRIPT = '/kaggle/working/a2pix_all.py'
OUT = HERE / 'notebooks'

PIP = ('%pip install -q "transformers==4.46.3" "huggingface_hub>=0.23.2,<1.0" "pandas<3" '
       '"scikit-learn<1.9" "pillow<12" tqdm\n')


def md(text):
    return dict(cell_type='markdown', metadata={}, source=text.strip('\n').splitlines(keepends=True))


def code(text):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                source=text.strip('\n').splitlines(keepends=True))


def notebook(cells):
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                           language_info=dict(name='python')), nbformat=4, nbformat_minor=5)


def runtime_source():
    parts = [(HERE / name).read_text(encoding='utf-8') for name in A2PIX_FILES]
    source = '\n\n'.join(parts)
    ast.parse(source)   # báo lỗi cú pháp ngay lúc build
    return source


# Chạy mỗi run trong một tiến trình riêng, mỗi tiến trình một GPU. Cứ 5 phút in vài dòng log cuối.
LAUNCHER = r'''
import json, os, subprocess, sys, time
from pathlib import Path

def launch(runs, script='/kaggle/working/a2pix_all.py'):
    procs = []
    for run in runs:
        cfg = dict(run); gpu = cfg.pop('gpu'); job = cfg.pop('job', cfg['run_name'])
        path = Path(f"/kaggle/working/cfg_{job}.json")
        path.write_text(json.dumps(cfg, indent=2))
        logf = open(f"/kaggle/working/log_{job}.txt", 'a')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1')
        p = subprocess.Popen([sys.executable, script, str(path)],
                             env=env, stdout=logf, stderr=subprocess.STDOUT)
        procs.append((job, p))
        print(f"started {job} on GPU {gpu} (pid {p.pid}); log: /kaggle/working/log_{job}.txt")
    while any(p.poll() is None for _, p in procs):
        time.sleep(300)
        for name, p in procs:
            lines = Path(f'/kaggle/working/log_{name}.txt').read_text(errors='ignore').splitlines()
            print(f"--- {name} ({'running' if p.poll() is None else 'exit ' + str(p.returncode)}) ---")
            print('\n'.join(lines[-4:]), flush=True)
    for name, p in procs:
        lines = Path(f'/kaggle/working/log_{name}.txt').read_text(errors='ignore').splitlines()
        print(f"=== {name}: exit code {p.returncode} ===")
        print('\n'.join(lines[-25:]))
'''

# Tìm file weight DINOv3 trong /kaggle/input, bỏ qua các thư mục ảnh lớn.
FIND_DINOV3 = r'''
import os as _os
_DPREFIX = {'dinov3': 'dinov3_vitl16', 'dinov3_b': 'dinov3_vitb16', 'dinov3_s': 'dinov3_vits16'}
_DSIZE = {'dinov3': (1.0e9, 1.4e9), 'dinov3_b': (0.25e9, 0.5e9), 'dinov3_s': (0.05e9, 0.15e9)}

def find_dinov3_pth(backbone, root='/kaggle/input', max_depth=6):
    pre, hits = _DPREFIX[backbone] + '_pretrain_lvd1689m', []
    for dp, dirs, files in _os.walk(root):
        depth = len(Path(dp).relative_to(root).parts)
        dirs[:] = [d for d in dirs if depth < max_depth and not d.startswith(('SD2.1_', 'COCO_real', 'imagenet_', 'mask', 'nature', 'ai'))]
        hits += [Path(dp) / f for f in files if f.startswith(pre) and f.endswith('.pth')]
    return sorted(hits)
'''

# Kiểm tra input trước khi chạy (notebook train Tiny và notebook test).
# Ưu tiên đường dẫn cố định, chỉ quét /kaggle/input khi không thấy (quét chậm nếu có B-Free).
PREFLIGHT = r"""
import torch
from pathlib import Path
IN = Path('/kaggle/input')
D = IN / 'datasets'
ok = True
def say(flag, msg):
    global ok
    ok &= bool(flag)
    print(('OK   ' if flag else 'LOI  ') + msg, flush=True)

def locate(default, pattern, test):
    if default is not None and test(Path(default)):
        return [Path(default)]
    print(f'Khong thay {default}, quet /kaggle/input tim {pattern} (mat vai phut)', flush=True)
    return sorted({h for p in IN.rglob(pattern) for h in [test(p)] if isinstance(h, Path)})

say(torch.cuda.device_count() >= len(RUNS), f'GPU: {torch.cuda.device_count()} x {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"} (can {len(RUNS)})')

# manifest GSD: thu muc co seed42/{train,validation,test}_manifest.csv
def is_manifest(p):
    root = p if p.is_dir() and (p / 'seed42').is_dir() else p.parent.parent
    sd = root / 'seed42'
    good = all((sd / f'{k}_manifest.csv').is_file() for k in ('train', 'validation', 'test')) and not (sd / 'architecture.json').is_file()
    return root if good else None
m = locate(MANIFEST_ROOT or D / 'hadinho0710/mainfest-train-genimage', 'train_manifest.csv', is_manifest)
MANIFEST_ROOT = str(m[0]) if len(m) == 1 else None
say(MANIFEST_ROOT, f'Manifest: {MANIFEST_ROOT}  ({[str(x) for x in m]})')

tiny = locate(D / 'yangsangtai/tiny-genimage', 'imagenet_ai_0424_sdv5',
              lambda p: (p if (p / 'imagenet_ai_0424_sdv5').is_dir() else p.parent if p.name == 'imagenet_ai_0424_sdv5' and p.is_dir() else None))
say(len(tiny) == 1, f'Tiny-GenImage: {[str(t) for t in tiny]}')
""" + FIND_DINOV3 + r"""
if any(r['backbone'] in _DPREFIX for r in RUNS):
    _bb = next(r['backbone'] for r in RUNS if r['backbone'] in _DPREFIX)
    _DKNOWN = {'dinov3_b': '/kaggle/input/datasets/hoangha071005/dinov3-vitb16/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth',
               'dinov3_s': '/kaggle/input/datasets/hoangha071005/dinov3-vits16/dinov3_vits16_pretrain_lvd1689m-08c60483.pth'}
    W = 'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
    exact = (locate(D / 'hadinho0710/dinov3-weight/dinov3' / W, W, lambda p: p if p.is_file() and p.name == W else None)
             if _bb == 'dinov3' else ([p for p in [Path(_DKNOWN[_bb])] if p.is_file()] or find_dinov3_pth(_bb)))
    say(len(exact) == 1, f'DINOv3 {_bb} weight: {[str(p) for p in exact]}')
    if exact:
        lo, hi = _DSIZE[_bb]
        say(lo < exact[0].stat().st_size < hi, f'DINOv3 size: {exact[0].stat().st_size / 1e6:.0f} MB')
    repo = locate(D / 'hadinho0710/dinov3-weight/dinov3/dinov3_repo', 'backbones.py',
                  lambda p: (p if (p / 'dinov3/hub/backbones.py').is_file() else p.parent.parent.parent
                             if p.name == 'backbones.py' and p.parent.name == 'hub' and p.parent.parent.name == 'dinov3' else None))
    print(('OK   ' if repo else 'NOTE ') + f'DINOv3 repo: {[str(r) for r in repo]}' + ('' if repo else ', se git clone (can Internet ON)'))
    for r in RUNS:
        if r['backbone'] in _DPREFIX:
            r['dinov3_weights'] = str(exact[0]) if exact else None
            r['dinov3_repo'] = str(repo[0]) if repo else None

if any('eval_bfree' in r.get('modes', []) for r in RUNS):
    bf = locate(D / 'baopv051/b-free-training-data', 'valid_list.csv',
                lambda p: (p if (p / 'valid_list.csv').is_file() and (p / 'train_list.csv').is_file() else
                           p.parent if p.name == 'valid_list.csv' and (p.parent / 'train_list.csv').is_file() else None))
    say(len(bf) == 1, f'B-Free: {[str(b) for b in bf]}')
    for r in RUNS:
        if 'eval_bfree' in r.get('modes', []) and len(bf) == 1:
            r['bfree_root'] = str(bf[0])

if RESUME_FROM:
    say(Path(RESUME_FROM).exists(), f'RESUME_FROM: {RESUME_FROM}')
    for r in RUNS:
        if 'train' not in r.get('modes', []):
            b = Path(RESUME_FROM) / r['run_name'] / 'seed42' / 'best.pt'
            say(b.is_file(), f"best.pt cho {r.get('job', r['run_name'])}: {b}")
elif any('train' not in r.get('modes', []) for r in RUNS):
    say(False, 'Chua thay checkpoint: Add Input dataset checkpoint')

for r in RUNS:
    r['manifest_root'] = MANIFEST_ROOT
    r['dataset_root'] = str(tiny[0]) if len(tiny) == 1 else None
print('\nTAT CA OK, chay cell tiep theo' if ok else '\nCO LOI, sua cau hinh / Input truoc khi chay tiep')
assert ok, 'Preflight failed'
"""

BFREE_PREFLIGHT = r"""
import torch, json
from pathlib import Path
ok = True
def say(flag, msg):
    global ok
    ok &= bool(flag)
    print(('OK   ' if flag else 'LOI  ') + msg, flush=True)

say(torch.cuda.device_count() >= len(RUNS), f'GPU: {torch.cuda.device_count()} x {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"} (can {len(RUNS)})')
bf = Path(BFREE_ROOT)
say((bf / 'train_list.csv').is_file() and (bf / 'valid_list.csv').is_file() and (bf / 'COCO_real_512').is_dir(), f'B-Free: {bf}')
say(any((bf / n / n).is_dir() or (bf / n).is_dir() for n in ['SD2.1_inpainted_samecat_origBG']), 'B-Free co nhanh SD2.1_inpainted_samecat_origBG')
if any(r.get('head_mode') == 'gap_pix' for r in RUNS):
    _m = next((p for p in (bf / 'mask' / 'mask', bf / 'mask') if p.is_dir()), None)
    print('Mask B-Free:', _m, (len(list(_m.glob('*.png'))) if _m else 0), 'file' if _m else '(khong thay, se dung |fake - real| > 8)')
""" + FIND_DINOV3 + r"""
for r in RUNS:
    if r['backbone'] in _DPREFIX:
        w = Path(r['dinov3_weights']) if r.get('dinov3_weights') else None
        if w is None or not w.is_file():
            hits = find_dinov3_pth(r['backbone'])
            w = hits[0] if len(hits) == 1 else None
            say(w is not None, f"DINOv3 {r['backbone']} weight ({_DPREFIX[r['backbone']]}*.pth): {[str(h) for h in hits]}")
        lo, hi = _DSIZE[r['backbone']]
        say(w is not None and w.name.startswith(_DPREFIX[r['backbone']]) and lo < w.stat().st_size < hi,
            f"DINOv3 {r['backbone']} weight: {w} ({w.stat().st_size / 1e6:.0f} MB)" if w else 'DINOv3 weight: KHONG THAY')
        r['dinov3_weights'] = str(w) if w else None
        repo = Path(r['dinov3_repo'] or DINOV3_REPO)
        say((repo / 'dinov3/hub/backbones.py').is_file(), f'DINOv3 repo: {repo}')
g = Path(GSD_OUTPUT) if GSD_OUTPUT else None
if g and (g / 'audit_train.csv').is_file() and (g / 'split_summary.json').is_file():
    s = json.loads((g / 'split_summary.json').read_text())
    print(f"OK   GSD-P2 audit: {g}  (eligible={s['eligible']}, val={s['validation']}, VE={s['virtual_epochs']}), bo qua buoc audit ~40 phut")
else:
    print(f'NOTE Khong thay output GSD-P2 ({g}), se tu audit (~40 phut); split van giong GSD (cung ham, cung seed)')
    for r in RUNS:
        r['gsd_output_dir'] = None
if RESUME_FROM:
    for r in RUNS:
        st = Path(RESUME_FROM) / r['run_name'] / 'seed42' / 'last_state.pt'
        say(st.is_file(), f"resume {r['run_name']}: {st}")
print('\nTAT CA OK, chay cell tiep theo' if ok else '\nCO LOI, sua cau hinh / Input truoc khi chay tiep')
assert ok, 'Preflight failed'
"""

SUMMARY = r'''
import json, pandas as pd
from pathlib import Path
for run in RUNS:
    folder = Path(run['output_root'] + ('_smoke' if run.get('smoke') and run.get('task') == 'bfree_train' else '')) / run['run_name'] / 'seed42'
    print('=' * 20, run.get('job', run['run_name']), '=' * 20)
    for name in ('status.json', 'split_vs_gsd.json', 'selected_checkpoint.json', 'completion.json'):
        if (folder / name).exists():
            print(name, json.loads((folder / name).read_text()))
    if (folder / 'validation_metrics.csv').exists():
        v = pd.read_csv(folder / 'validation_metrics.csv')
        cols = [c for c in ('epoch', 've', 'view', 'monitor_loss', 'auc', 'balanced_accuracy', 'fake_recall', 'real_recall',
                            'pix_patch_auc', 'pix_iou_at0') if c in v]
        print(v[cols].round(4).to_string(index=False))
    for f in (folder / 'tiny_eval' / 'metrics.csv', folder / 'bfree_eval' / 'metrics_bfree.csv'):
        if f.exists():
            m = pd.read_csv(f)
            key = 'generator' if 'generator' in m else 'branch'
            sel = m[m[key].isin(['pooled', 'macro'])] if key == 'generator' else m
            cols = [c for c in ('case', 'branch', 'pooling', 'auc', 'balanced_accuracy', 'fake_recall', 'real_recall', 'tpr_at_fpr5') if c in m]
            print(f.name); print(sel[cols].to_string(index=False))
    # định vị trên ảnh giả origBG (chỉ A2-pix có)
    pf = folder / 'bfree_eval' / 'predictions_bfree.csv'
    if pf.exists():
        p = pd.read_csv(pf)
        if 'loc_auc' in p:
            g = p[p.loc_auc.notna()].groupby('branch')[['loc_auc', 'loc_iou', 'loc_s_in', 'loc_s_bg']].agg(['mean', 'median'])
            print('Dinh vi (anh gia origBG):'); print(g.round(3).to_string())
'''


# ---------------------------------------------------------------- khung chung

def hidden(text):
    # cell code được thu gọn khi mở notebook (Jupyter / Kaggle)
    c = code(text)
    c['metadata'] = {'jupyter': {'source_hidden': True}, '_kg_hide-input': True}
    return c


def show_results_fn():
    body = '\n'.join('    ' + line if line.strip() else '' for line in SUMMARY.strip('\n').splitlines())
    return 'def show_results():\n' + body + '\n'


def build(intro, config, setup, preflight, action):
    return notebook([
        md(intro),
        code(config),
        hidden(PIP),
        hidden(f'%%writefile {SCRIPT}\n' + runtime_source()),
        hidden(setup + '\n' + LAUNCHER + '\n' + show_results_fn() + '\n' + preflight),
        code('launch(RUNS)'),
        code('show_results()'),
    ])


HOW_TO_RUN = '''
Chạy thử với SMOKE = True trước, thấy log có [exit] complete thì đổi sang False rồi Save & Run All.
'''
RESUME_NOTE = 'Nếu hết giờ thì add output lần trước vào input, điền RESUME_FROM rồi chạy lại.\n'

BFREE_INPUTS = ('baopv051/b-free-training-data, hadinho0710/dinov3-weight, '
                'hoangha071005/check-point-gsd-train-bfee-samecat-ori')
EXTRA_WEIGHT = {'dinov3_b': ', hoangha071005/dinov3-vitb16', 'dinov3_s': ', hoangha071005/dinov3-vits16'}


# ---------------------------------------------------------------- danh sách thí nghiệm
# file -> (tên, mô tả, run_name, thư mục output, cấu hình, giờ train trên T4, dataset checkpoint đã có)
PIX = dict(head_mode='gap_pix', lambda_pix=1.0)
EXPERIMENTS = {
    'main_a2pix_dinov3_vitl': ('A2-pix',
              'DINOv3 ViT-L/16 + LoRA, thêm head patch học theo mask B-Free (L_pix).',
              'b8_dinov3_gap_pix', 'capd_tn2_gap_pix', PIX, '7', 'hoangha071005/checkpoint-capd-gap-fix'),
    'compare_a2_dinov3_lora_gap': ('A2', 'Như A2-pix nhưng bỏ head patch và L_pix.',
           'b3_dinov3_gap', 'capd_tn2_gap', dict(head_mode='gap'), '7', 'hoangha071005/checkpoint-train-capd-not-patchhead'),
    'compare_a1_dinov3_frozen_linear': ('A1', 'DINOv3 đóng băng, không LoRA, chỉ train lớp Linear.',
           'b5_dinov3_frozen', 'capd_tn2_frozen', dict(head_mode='gap_frozen'), '2', 'hadinho0710/checkpoint-train-cadp-frozen'),
    'compare_a3_dinov3_frozen_patchhead': ('A3', 'DINOv3 đóng băng, không LoRA, dùng PatchHead của CAPD.',
           'b6_dinov3_patchfrozen', 'capd_tn2_patchfrozen', dict(head_mode='patch_frozen'), '2',
           'hoangha071005/check-point-train-capd-patchfrozen'),
    'compare_capd_dinov3_lora_patchhead': ('CAPD', 'DINOv3 + LoRA + PatchHead, gộp điểm patch bằng LSE.',
             'b2_dinov3', 'capd_tn2', dict(), '7', 'hadinho0710/check-point-train-capd-bfree'),
    'compare_c3_capd_no_gap_branch': ('C3', 'CAPD bỏ nhánh GAP phụ và L_gap.',
           'b4_dinov3_nogap', 'capd_tn2_nogap', dict(head_mode='patch_nogap'), '7', 'hadinho0710/checkpoint-traincapd-no-gap'),
    'compare_a2_clip_lora_gap': ('A2-CLIP', 'Như A2 nhưng thay DINOv3 bằng CLIP ViT-L/14.',
                'b7_clip_gap', 'capd_tn2_clip_gap', dict(backbone='clip', head_mode='gap'), '9',
                'hadinho0710/check-point-capd-clip-gap'),
    'backbone_a2pix_dinov3_vitb': ('A2-pix ViT-B', 'A2-pix với DINOv3 ViT-B/16.',
                   'b9_dinov3b_gap_pix', 'capd_tn2_gap_pix_vitb', dict(PIX, backbone='dinov3_b'), '3',
                   'hoangha071005/checkpoint-absolute-capd-bree-pix-vitb16-dino'),
    'backbone_a2pix_dinov3_vits': ('A2-pix ViT-S', 'A2-pix với DINOv3 ViT-S/16.',
                   'b10_dinov3s_gap_pix', 'capd_tn2_gap_pix_vits', dict(PIX, backbone='dinov3_s'), '3',
                   'hadinho0710/checkpoint-absolute-capdbfree-pix-vits-dino'),
    'ablation_seed43': ('A2-pix seed 43', 'A2-pix chạy lại với seed 43 (split giữ seed 42).',
                  'p0_gap_pix_s43', 'capd_a2pix_abl', dict(PIX, train_seed=43), '7', None),
    'ablation_seed44': ('A2-pix seed 44', 'A2-pix chạy lại với seed 44 (split giữ seed 42).',
                  'p0_gap_pix_s44', 'capd_a2pix_abl', dict(PIX, train_seed=44), '7', None),
    'ablation_no_lora': ('A2-pix không LoRA', 'A2-pix nhưng không dùng LoRA.',
                  'p1_gap_pix_frozen', 'capd_a2pix_abl', dict(PIX, frozen_backbone=True), '3', None),
    'ablation_lambda_pix_0_25': ('A2-pix λ_pix = 0,25', 'A2-pix với λ_pix = 0,25.',
                     'p2_gap_pix_lam025', 'capd_a2pix_abl', dict(PIX, lambda_pix=0.25), '7', None),
    'ablation_lambda_pix_0_5': ('A2-pix λ_pix = 0,5', 'A2-pix với λ_pix = 0,5.',
                    'p2_gap_pix_lam05', 'capd_a2pix_abl', dict(PIX, lambda_pix=0.5), '7', None),
    'ablation_lambda_pix_2': ('A2-pix λ_pix = 2', 'A2-pix với λ_pix = 2.',
                   'p2_gap_pix_lam2', 'capd_a2pix_abl', dict(PIX, lambda_pix=2.0), '7', None),
    'ablation_mask_from_pixel_diff': ('A2-pix mask từ hiệu ảnh', 'A2-pix, nhãn patch lấy từ chỗ ảnh giả khác ảnh thật thay vì mask của B-Free.',
                    'p3_gap_pix_diffmask', 'capd_a2pix_abl', dict(PIX, pix_mask_source='diff'), '7', None),
    'ablation_patch_threshold_0_25': ('A2-pix ngưỡng patch 0,25', 'A2-pix, patch nằm trong mask từ 25% trở lên thì tính là giả.',
                  'p4_gap_pix_pos025', 'capd_a2pix_abl', dict(PIX, pix_pos_min=0.25), '7', None),
    'ablation_patch_threshold_0_75': ('A2-pix ngưỡng patch 0,75', 'A2-pix, patch nằm trong mask từ 75% trở lên thì tính là giả.',
                  'p4_gap_pix_pos075', 'capd_a2pix_abl', dict(PIX, pix_pos_min=0.75), '7', None),
    'ablation_lora_rank4': ('A2-pix LoRA rank 4', 'A2-pix với LoRA rank 4.',
                 'p5_gap_pix_r4', 'capd_a2pix_abl', dict(PIX, lora_rank=4, lora_alpha=4.0), '7',
                 'hadinho0710/check-point-test-bfree-a2pix-r4'),
    'ablation_lora_rank16': ('A2-pix LoRA rank 16', 'A2-pix với LoRA rank 16.',
                  'p5_gap_pix_r16', 'capd_a2pix_abl', dict(PIX, lora_rank=16, lora_alpha=16.0), '7',
                  'hoangha071005/checkpoint-capd-bfree-a2pix-r16'),
    'ablation_lora_last6_blocks': ('A2-pix LoRA 6 block cuối', 'A2-pix, chỉ gắn LoRA vào 6 block cuối.',
                 'p6_gap_pix_last6', 'capd_a2pix_abl', dict(PIX, lora_last_n=6), '3',
                 'hadinho0710/test-capd-a2pix-last6'),
    'ablation_lora_last12_blocks': ('A2-pix LoRA 12 block cuối', 'A2-pix, chỉ gắn LoRA vào 12 block cuối.',
                  'p6_gap_pix_last12', 'capd_a2pix_abl', dict(PIX, lora_last_n=12), '5',
                  'hoangha071005/test-capd-last12'),
}
# các key chỉ dùng lúc train, không ảnh hưởng kiến trúc khi test
TRAIN_ONLY_KEYS = ('lambda_pix', 'train_seed', 'pix_mask_source', 'pix_pos_min')


def fmt_dict(d, indent=4):
    pad = ' ' * indent
    return 'dict(\n' + ''.join(f'{pad}{k}={v!r},\n' for k, v in d.items()) + ')'


# ---------------------------------------------------------------- train B-Free

BFREE_SETUP = r'''
BFREE_ROOT = '/kaggle/input/datasets/baopv051/b-free-training-data'
GSD_OUTPUT = '/kaggle/input/datasets/hoangha071005/check-point-gsd-train-bfee-samecat-ori/gsd_bfree_samecat_origbg_v1'
DINOV3_REPO = '/kaggle/input/datasets/hadinho0710/dinov3-weight/dinov3/dinov3_repo'
DINOV3_WEIGHTS = {
    'dinov3': '/kaggle/input/datasets/hadinho0710/dinov3-weight/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth',
    'dinov3_b': '/kaggle/input/datasets/hoangha071005/dinov3-vitb16/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth',
    'dinov3_s': '/kaggle/input/datasets/hoangha071005/dinov3-vits16/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
}
run = dict(task='bfree_train', gpu=0, resume_from=RESUME_FROM, smoke=SMOKE, bfree_root=BFREE_ROOT,
           gsd_output_dir=GSD_OUTPUT, time_budget_hours=10.8)
run.update(RUN)
if run['backbone'] != 'clip':
    run.update(dinov3_weights=DINOV3_WEIGHTS[run['backbone']], dinov3_repo=DINOV3_REPO)
RUNS = [run]
'''


def train_bfree_notebook(key):
    name, desc, run_name, out_dir, change, hours, _ = EXPERIMENTS[key]
    run = dict(run_name=run_name, output_root=f'/kaggle/working/{out_dir}', backbone='dinov3')
    run.update(change)
    inputs = BFREE_INPUTS if run['backbone'] != 'clip' else BFREE_INPUTS.replace(', `hadinho0710/dinov3-weight`', '')
    inputs += EXTRA_WEIGHT.get(run['backbone'], '')
    intro = f'''
# {name} - train

{desc} Train trên B-Free (SD2.1_inpainted_samecat_origBG), khoảng {hours} tiếng trên T4.

Input: {inputs}

Settings: GPU T4, bật Internet.
''' + HOW_TO_RUN + RESUME_NOTE
    config = f'''
SMOKE = True        # True: chạy thử vài phút. False: train thật
RESUME_FROM = None  # hết giờ thì điền '/kaggle/input/<output phiên trước>/{out_dir}'

RUN = {fmt_dict(run)}
'''
    return build(intro, config, BFREE_SETUP, BFREE_PREFLIGHT, 'Train')


# ---------------------------------------------------------------- test

EVAL_SETUP = r'''
from pathlib import Path
MANIFEST_ROOT = '/kaggle/input/datasets/hadinho0710/mainfest-train-genimage'
if CHECKPOINT is None or not (Path(CHECKPOINT) / EVAL_RUN / 'seed42' / 'best.pt').is_file():
    hits = sorted({p.parent.parent.parent for p in Path('/kaggle/input').rglob('best.pt')
                   if p.parent.name == 'seed42' and p.parent.parent.name == EVAL_RUN})
    print('Tim best.pt trong /kaggle/input:', [str(h) for h in hits])
    CHECKPOINT = str(hits[0]) if len(hits) == 1 else None
RESUME_FROM = CHECKPOINT
COMMON = dict(resume_from=CHECKPOINT, manifest_root=MANIFEST_ROOT, smoke=SMOKE, run_name=EVAL_RUN,
              time_budget_hours=11.0, **MODEL)
RUNS = [   # GPU 0 test Tiny, GPU 1 test B-Free
    dict(COMMON, gpu=0, job=f'{EVAL_RUN}_tiny', modes=['eval_tiny'], output_root='/kaggle/working/capd_eval_tiny'),
    dict(COMMON, gpu=1, job=f'{EVAL_RUN}_bfree', modes=['eval_bfree'], output_root='/kaggle/working/capd_eval_bfree'),
]
'''


def eval_notebook(name, run_name, model, ckpt_dataset, out_dir, note=''):
    ck = f"'/kaggle/input/datasets/{ckpt_dataset}/{out_dir}'" if ckpt_dataset else 'None'
    inputs = ('yangsangtai/tiny-genimage, hadinho0710/mainfest-train-genimage, baopv051/b-free-training-data'
              + ('' if model['backbone'] == 'clip' else ', hadinho0710/dinov3-weight')
              + EXTRA_WEIGHT.get(model['backbone'], '')
              + (f', {ckpt_dataset}' if ckpt_dataset else ', dataset checkpoint của run này'))
    intro = f'''
# {name} - test

Test best.pt trên Tiny-GenImage (10 case) và B-Free valid (6 nhánh). GPU 0 chạy Tiny, GPU 1 chạy B-Free.{' ' + note if note else ''}

Input: {inputs}

Settings: GPU T4 x2, bật Internet.
''' + HOW_TO_RUN
    config = f'''
SMOKE = True       # True: chạy thử. False: test đầy đủ
EVAL_RUN = '{run_name}'
CHECKPOINT = {ck}   # thư mục chứa {run_name}/seed42/best.pt; None = tự tìm

MODEL = {fmt_dict(model)}
'''
    return build(intro, config, EVAL_SETUP, PREFLIGHT, 'Test')


def eval_bfree_model(key):
    name, _, run_name, out_dir, change, _, ckpt = EXPERIMENTS[key]
    model = dict(backbone='dinov3', head_mode='patch')
    model.update({k: v for k, v in change.items() if k not in TRAIN_ONLY_KEYS})
    return eval_notebook(name, run_name, model, ckpt, out_dir)


# ---------------------------------------------------------------- Tiny (TN1, TN2)

TINY_SETUP = r'''
MANIFEST_ROOT = '/kaggle/input/datasets/hadinho0710/mainfest-train-genimage'
OUTPUT_ROOT = '/kaggle/working/capd_tn1_smoke' if SMOKE else '/kaggle/working/capd_tn1'
for r in RUNS:
    r.update(output_root=OUTPUT_ROOT, resume_from=RESUME_FROM, manifest_root=MANIFEST_ROOT, smoke=SMOKE,
             modes=['train'], eval_after_train=['native'], time_budget_hours=11.0)
'''


def train_tiny_notebook():
    intro = '''
# TN1 - train trên Tiny-GenImage

Train CLIP ViT-L/14 (GPU 0) và DINOv3 ViT-L/16 (GPU 1) cùng lúc, cả hai dùng LoRA + PatchHead.
Test bằng notebook 02_test/tn1_test_dinov3.

Input: yangsangtai/tiny-genimage, hadinho0710/mainfest-train-genimage, hadinho0710/dinov3-weight

Settings: GPU T4 x2, bật Internet.
''' + HOW_TO_RUN + RESUME_NOTE
    config = '''
SMOKE = True        # True: chạy thử. False: train thật
RESUME_FROM = None  # hết giờ thì điền '/kaggle/input/<output phiên trước>/capd_tn1'

RUNS = [
    dict(gpu=0, run_name='r1_clip', backbone='clip'),
    dict(gpu=1, run_name='r2_dinov3', backbone='dinov3'),
]
'''
    return build(intro, config, TINY_SETUP, PREFLIGHT, 'Train')


# ---------------------------------------------------------------- tải DINOv3

DOWNLOAD_CODE = r'''
# dán link tải trong email của Meta; cái nào không cần thì để nguyên
URL_VITL = "DAN_LINK_VITL16_VAO_DAY"
URL_VITB = "DAN_LINK_VITB16_VAO_DAY"
URL_VITS = "DAN_LINK_VITS16_VAO_DAY"

import re, subprocess, sys, torch
from pathlib import Path
from urllib.parse import urlparse
out = Path('/kaggle/working/dinov3'); out.mkdir(parents=True, exist_ok=True)
repo = out / 'dinov3_repo'
if not (repo / 'dinov3/hub/backbones.py').is_file():
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/facebookresearch/dinov3', str(repo)], check=True)
sys.path.insert(0, str(repo))
import dinov3.hub.backbones as hub
for url, ctor, dim in [(URL_VITL, 'dinov3_vitl16', 1024), (URL_VITB, 'dinov3_vitb16', 768), (URL_VITS, 'dinov3_vits16', 384)]:
    if not url.startswith('http'):
        print('bo qua', ctor); continue
    name = Path(urlparse(url).path).name
    assert re.fullmatch(ctor + r'_pretrain_lvd1689m-[0-9a-f]{8}\.pth', name), f'link khong phai {ctor}: {name}'
    pth = out / name
    if not pth.is_file():
        subprocess.run(['wget', '-q', '-O', str(pth), url], check=True)
    print(name, f'{pth.stat().st_size / 1e6:.0f} MB')
    m = getattr(hub, ctor)(pretrained=False)
    m.load_state_dict(torch.load(pth, map_location='cpu', weights_only=True), strict=True)
    with torch.no_grad():
        t = m.forward_features(torch.zeros(1, 3, 224, 224))['x_norm_patchtokens']
    print(ctor, 'patch tokens', tuple(t.shape)); assert t.shape[-1] == dim
print(sorted(p.name for p in out.iterdir()))
'''


def download_dinov3_notebook():
    return notebook([
        md('''
# Tải weight DINOv3

Dán link tải (trong email của Meta) vào URL_VITL / URL_VITB / URL_VITS rồi Run All. Không cần GPU, chỉ cần bật Internet.
Xong thì Save Version, tạo dataset từ Output và để Private (giấy phép DINOv3 không cho chia sẻ công khai).
'''),
        code(DOWNLOAD_CODE),
    ])


def main():
    nbs = {'00_download_dinov3.ipynb': download_dinov3_notebook(),
           '01_train/tn1_train_on_tiny_genimage.ipynb': train_tiny_notebook(),
           '02_test/tn1_test_dinov3.ipynb': eval_notebook('TN1 DINOv3', 'r2_dinov3',
                                                     dict(backbone='dinov3', head_mode='patch'),
                                                     'hadinho0710/checkpoin-capd-train-tiny', 'capd_tn1',
                                                     'Kết quả trên B-Free là TN2.'),
           '02_test/tn1_test_clip.ipynb': eval_notebook('TN1 CLIP', 'r1_clip',
                                                   dict(backbone='clip', head_mode='patch'),
                                                   'hadinho0710/checkpoin-capd-train-tiny', 'capd_tn1')}
    for key in EXPERIMENTS:
        nbs[f'01_train/{key}.ipynb'] = train_bfree_notebook(key)
        nbs[f'02_test/{key}.ipynb'] = eval_bfree_model(key)
    for name, nb in nbs.items():
        path = OUT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
    print(f'wrote {len(nbs)} notebooks to {OUT}')


if __name__ == '__main__':
    main()
