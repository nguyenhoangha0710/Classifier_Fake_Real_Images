"""Build train_gsd_lora_bfree_kaggle.ipynb: GSD-P2 with LoRA (G1) and LoRA + L_pix (G2).

The notebook embeds the GSD-P2 runtime files unchanged + gsd_lora.py, and a copy of run_bfree_training()
renamed run_gsd_lora_training() with four textual insertions (pix targets, L_pix term, pix_head optimizer
group, pix logging). Every insertion is asserted, so a change in bfree_train.py breaks the build loudly.

Usage:  python baselines/clip_gsd_tiny_kaggle/build_gsd_lora_notebook.py
"""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME_FILES = ('runtime.py', 'runtime_raw_all7.py', 'manifest_reuse.py', 'runtime_aug_all7.py',
                 'bfree_data.py', 'bfree_train.py', 'gsd_lora.py')
PIP = ('%pip install -q "transformers==4.46.3" "huggingface_hub>=0.23.2,<1.0" "pandas<3" '
       '"scikit-learn<1.9" "pillow<12" matplotlib tqdm\n')
VERSION = '2026-11-25 16:00 (GSD-LoRA G1 / G2)'


def md(text):
    return dict(cell_type='markdown', metadata={}, source=text.strip('\n').splitlines(keepends=True))


def code(text):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                source=text.strip('\n').splitlines(keepends=True))


def notebook(cells):
    return dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(display_name='Python 3', language='python', name='python3'),
        language_info=dict(name='python'),
        kaggle=dict(accelerator='gpu', isInternetEnabled=True, isGpuEnabled=True)))


def lora_trainer_source():
    text = (HERE / 'bfree_train.py').read_text(encoding='utf-8')
    start = text.index('def run_bfree_training(config=None, build=None):')
    end = text.index('\ndef append_train_log(out, rows):')
    fn = text[start:end]

    def rep(old, new):
        nonlocal fn
        if fn.count(old) != 1:
            raise AssertionError(f'patch anchor found {fn.count(old)} times: {old[:70]!r}')
        fn = fn.replace(old, new)

    rep('def run_bfree_training(config=None, build=None):',
        'def run_gsd_lora_training(config=None, build=build_gsd_lora_models):')
    rep("    validate_bfree_config(cfg)\n",
        "    validate_bfree_config(cfg)\n    validate_gsd_lora_config(cfg)\n")
    rep("              dict(params=model.gsd.parameters(), lr=cfg['modulation_lr'])]\n",
        "              dict(params=model.gsd.parameters(), lr=cfg['modulation_lr'])]\n"
        "    if getattr(model, 'pix_head', None) is not None:   # G2: per-patch head, same lr as the image head\n"
        "        groups.append(dict(params=model.pix_head.parameters(), lr=cfg['head_lr']))\n")
    rep("            tick, window_loss, window_n, skipped = time.monotonic(), 0.0, 0, 0\n",
        "            tick, window_loss, window_n, skipped = time.monotonic(), 0.0, 0, 0\n"
        "            window_pix = 0.0\n")
    rep("                check_pair_batch(rows, indices.tolist())\n",
        "                check_pair_batch(rows, indices.tolist())\n"
        "                pix_t = gsd_pix_targets(rows, indices.tolist(), cfg) if cfg['lambda_pix'] > 0 else None\n"
        "                if pix_t is not None:   # class balance over the whole logical batch (as A2-pix)\n"
        "                    n_pos = max(1, sum(int((t == 1).sum()) for t in pix_t))\n"
        "                    n_neg = max(1, sum(int((t == 0).sum()) for t in pix_t))\n")
    rep("                batch_loss = 0.0\n",
        "                batch_loss = 0.0\n                batch_pix = 0.0\n")
    rep("                                               reduction='sum') / len(images)\n",
        "                                               reduction='sum') / len(images)\n"
        "                        if pix_t is not None:\n"
        "                            l_pix = gsd_pix_loss(model.last_patch, pix_t[a:a + len(x)], n_pos, n_neg, device)\n"
        "                            loss = loss + cfg['lambda_pix'] * l_pix\n"
        "                            batch_pix += float(l_pix.detach())\n")
    rep("                window_loss += batch_loss\n",
        "                window_loss += batch_loss\n                window_pix += batch_pix\n")
    rep("                                         loss=window_loss / window_n, sec_per_image=state['train_seconds_per_image'],\n",
        "                                         loss=window_loss / window_n, sec_per_image=state['train_seconds_per_image'],\n"
        "                                         l_pix=window_pix * len(images) / window_n,\n")
    rep("print(f'[VE{ve + 1}] step {done}/{len(batches)} loss={window_loss / window_n:.5f} '",
        "print(f'[VE{ve + 1}] step {done}/{len(batches)} loss={window_loss / window_n:.5f} '\n"
        "                          f'pix={window_pix * len(images) / window_n:.5f} '")
    rep("                    window_loss, window_n = 0.0, 0\n",
        "                    window_loss, window_n = 0.0, 0\n                    window_pix = 0.0\n")
    return fn


INTRO = '''
# GSD-LoRA: G1 (LoRA thay fine-tune toàn bộ) và G2 (LoRA + L_pix) — train B-Free `samecat_origBG`, giao thức GSD-P2

Notebook này dùng **nguyên code GSD-P2**: dữ liệu, audit, split 2.000 ID val, VE 12.600 ID, batch 8 = 4 cặp,
blur/JPEG chung cặp, crop560/pad14, GSD (4 block cuối, k=64, anchor = CLIP pretrained), head Linear(1024, 2) trên
mean token patch sau LN, loss CE, validation 2 view và early stopping. Chỉ đổi:

| Run | Fine-tune CLIP | Loss | Tham số train | LR |
|---|---|---|--:|---|
| GSD-P2 (đã có) | toàn bộ (~304M) | CE | ~304M | 1e-6 mọi nhóm |
| **G1 `g1_gsd_lora`** | **LoRA r=8** (q/k/v/out_proj, fc1, fc2 × 24 block; CLIP gốc đóng băng) | CE | ~3,54M | LoRA 1e-4, head 1e-3, a/b GSD 1e-6 |
| **G2 `g2_gsd_lora_pix`** | LoRA r=8 | CE + **L_pix** (λ=1) | ~3,54M + 1.025 | như G1; pix_head 1e-3 |

- **L_pix (G2)** giống A2-pix: `pix_head = Linear(1024, 1)` trên từng token patch (lưới 37×37, ô 14 px), BCE với mask
  chính thức B-Free (`mask/mask/<id>.png`, > 127): ảnh real → mọi patch 0; ảnh fake: ô có ≥ 50% pixel thật trong mask → 1,
  ô hoàn toàn ngoài mask → 0, ô ở mép → bỏ qua. Cân bằng lớp trên cả batch: ½·BCE(patch fake) + ½·BCE(patch real).
- LR: LoRA với lr 1e-6 gần như không học, nên dùng lr chuẩn của LoRA (như CAPD/A2-CLIP). a/b của GSD giữ 1e-6 như GSD-P2.
- **Checkpoint**: `best.pt` / `checkpoint_veN.pt` lưu **LoRA đã gộp vào trọng số CLIP** (W + s·B·A) → đúng bộ khóa của GSD-P2.
  **Test bằng notebook GSD cũ** `test_gsd_bfree_samecat_origbg_tiny9_and_bfree_kaggle.ipynb` (B-Free 6 nhánh + Tiny 9 case):
  chỉ cần Add output của notebook này thay cho checkpoint GSD-P2. pix_head (G2) lưu riêng ở `payload['pix_head']` để vẽ heatmap.

## Câu hỏi trả lời
- **G1 vs GSD-P2:** LoRA thay fine-tune toàn bộ, trên chính pipeline GSD (A2-CLIP trước đây khác cả head/pipeline).
- **G2 vs G1:** L_pix có giúp backbone CLIP không → L_pix có tổng quát ngoài DINOv3 không (so với A2 → A2-pix).

## Input cần Add
1. `baopv051/b-free-training-data` (có `mask/mask` cho G2)
2. `hoangha071005/check-point-gsd-train-bfee-samecat-ori` (dùng lại audit của GSD-P2 → bỏ ~40 phút audit, split trùng)

Settings: **GPU T4** (T4 x2 để chạy G1 + G2 song song: `RUN = ['G1', 'G2']`), **Internet ON** (tải CLIP).
`SMOKE=True` → Run All (~15 phút; log phải có `finetune=lora ... trainable=3,5…`, với G2 `pix=` khác 0, checkpoint
`weights_only reload + evaluator checks OK`) → `SMOKE=False` → Save & Run All.
Ước tính: 1 VE ≈ 3–4 h trên T4 (LoRA nhẹ hơn full FT) → 3 VE + validate có thể cần 2 phiên.
Hết giờ: notebook tự lưu `last.pt` và dừng sạch → Save Version → Add output phiên này làm Input → chạy lại (tự resume).
'''

CONFIG = '''
SMOKE = True                       # True: thử 64 ID, output *_smoke; False: train thật
RUN = ['G1', 'G2']                 # 'G1' | 'G2' | ['G1', 'G2'] (2 GPU, T4 x2)
GSD_OUTPUT = '/kaggle/input/datasets/hoangha071005/check-point-gsd-train-bfee-samecat-ori/gsd_bfree_samecat_origbg_v1'

RUN_SPECS = {
    'G1': dict(output_root='/kaggle/working/gsd_lora_bfree_v1', finetune='lora', lambda_pix=0.0),
    'G2': dict(output_root='/kaggle/working/gsd_lora_pix_bfree_v1', finetune='lora', lambda_pix=1.0),
}
COMMON = dict(input_root='/kaggle/input', bfree_root=None, resume_from='auto',
              train_branch='SD2.1_inpainted_samecat_origBG', time_budget_hours=11.0, smoke=SMOKE,
              lora_rank=8, lora_alpha=8.0, lr=1e-4, head_lr=1e-3, modulation_lr=1e-6, pix_pos_min=0.5)
# Điền khi auto không tìm thấy:
# COMMON['bfree_root'] = '/kaggle/input/datasets/baopv051/b-free-training-data'
_names = [RUN] if isinstance(RUN, str) else list(RUN)
assert all(n in RUN_SPECS for n in _names) and 1 <= len(_names) <= 2
JOBS = [dict(COMMON, **RUN_SPECS[n], gpu=g, job=n) for g, n in enumerate(_names)]
for j in JOBS:
    print(j['job'], 'GPU', j['gpu'], {k: j[k] for k in ('output_root', 'finetune', 'lambda_pix', 'lr', 'head_lr')})
'''

PREFLIGHT = '''
import torch
from pathlib import Path
ok = True
def say(flag, msg):
    global ok
    ok &= bool(flag)
    print(('OK   ' if flag else 'LOI  ') + msg, flush=True)
say(torch.cuda.device_count() >= len(JOBS), f'GPU: {torch.cuda.device_count()} (can {len(JOBS)})')
g = Path(GSD_OUTPUT)
say((g / 'audit_train.csv').is_file(), f'GSD-P2 audit: {g} (khong co -> tu audit ~40 phut; doi GSD_OUTPUT hoac bo qua)')
bf = [p for p in Path('/kaggle/input').glob('*/*/b-free-training-data')] + [p for p in Path('/kaggle/input').glob('b-free-training-data')]
say(bool(bf), f'B-Free: {bf[:1]}')
if any(j['lambda_pix'] > 0 for j in JOBS) and bf:
    m = next((p for p in (bf[0] / 'mask' / 'mask', bf[0] / 'mask') if p.is_dir()), None)
    say(m is not None and len(list(m.glob('*.png'))) > 1000, f'Mask B-Free cho G2: {m}')
print('TAT CA OK' if ok else 'CO LOI -> xem dong LOI (audit thieu chi lam cham, khong sai)')
'''

LAUNCH = r'''
import json, os, subprocess, sys, time
from pathlib import Path
procs = []
for j in JOBS:
    cfg = {k: v for k, v in j.items() if k not in ('gpu', 'job')}
    path = Path(f"/kaggle/working/cfg_{j['job']}.json"); path.write_text(json.dumps(cfg, indent=2))
    logf = open(f"/kaggle/working/log_{j['job']}.txt", 'a')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(j['gpu']), PYTHONUNBUFFERED='1')
    p = subprocess.Popen([sys.executable, '/kaggle/working/gsd_lora_all.py', str(path), GSD_OUTPUT],
                         env=env, stdout=logf, stderr=subprocess.STDOUT)
    procs.append((j['job'], p)); print('started', j['job'], 'on GPU', j['gpu'], 'pid', p.pid)
pos = {j: 0 for j, _ in procs}
while True:
    alive = any(p.poll() is None for _, p in procs)
    for job, _ in procs:
        f = Path(f'/kaggle/working/log_{job}.txt')
        if f.is_file():
            text = f.read_text(errors='replace'); new = text[pos[job]:]; pos[job] = len(text)
            for line in new.splitlines()[-15:]:
                print(f'[{job}] {line}')
    if not alive:
        break
    time.sleep(120)
print({job: p.returncode for job, p in procs})
'''

MAIN = r'''

import sys
if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1].endswith('.json'):
    import traceback
    _cfg = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    _gsd = sys.argv[2] if len(sys.argv) > 2 else None
    try:
        _probe = dict(BFREE_TRAIN_DEFAULTS, **_cfg)
        if not _probe.get('smoke'):
            seed_audit_from_gsd(_probe, _gsd)
        _report = run_gsd_lora_training(_cfg)
        print('[exit]', json.dumps(_report, default=str)[:2000], flush=True)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
'''

SUMMARY = '''
import json, pandas as pd
from pathlib import Path
for j in JOBS:
    out = Path(j['output_root'] + ('_smoke' if SMOKE else ''))
    print('=' * 20, j['job'], out, '=' * 20)
    if not (out / 'run_state.json').is_file():
        print('chua co run_state.json -> xem /kaggle/working/log_%s.txt' % j['job']); continue
    st = json.loads((out / 'run_state.json').read_text())
    print('STATUS:', st['status'], '| best VE:', st.get('best_ve'), '| best val_loss:', st.get('best_val_loss'))
    rows = []
    for e in json.loads((out / 'history.json').read_text()) if (out / 'history.json').is_file() else []:
        for view in ('native', 'processed'):
            v = e['val_' + view]
            rows.append(dict(VE=e['virtual_epoch'], view=view, val_loss=e['val_loss'], BA=v['balanced_accuracy'],
                             AUC=v['auc'], fake_recall=v['fake_recall'], real_recall=v['real_recall']))
    if rows:
        display(pd.DataFrame(rows).round(4))
    if (out / 'train_log.csv').is_file():
        display(pd.read_csv(out / 'train_log.csv').tail(5))
    print('Files:', sorted(p.name for p in out.iterdir()))
'''


def build():
    parts = [(HERE / name).read_text(encoding='utf-8') for name in RUNTIME_FILES]
    parts.append(lora_trainer_source())
    source = '\n\n'.join(parts) + MAIN
    ast.parse(source)
    banner = f'print("=" * 60)\nprint("Nguyen Hoang Ha")\nprint("GSD-LoRA notebook version: {VERSION}")\nprint("=" * 60)\n'
    cells = [md(INTRO), code(banner), code(PIP),
             md('## Runtime (GSD-P2 nguyên bản + gsd_lora.py) — không cần sửa'),
             code('%%writefile /kaggle/working/gsd_lora_all.py\n' + source),
             md('## Cấu hình — CHỈ SỬA Ở ĐÂY'), code(CONFIG),
             md('## Kiểm tra input'), code(PREFLIGHT),
             md('## Train (mỗi run một GPU, log in mỗi 2 phút)'), code(LAUNCH),
             md('## Tóm tắt'), code(SUMMARY)]
    return notebook(cells)


if __name__ == '__main__':
    out = HERE / 'train_gsd_lora_bfree_kaggle.ipynb'
    out.write_text(json.dumps(build(), indent=1, ensure_ascii=False), encoding='utf-8')
    print('wrote', out)
