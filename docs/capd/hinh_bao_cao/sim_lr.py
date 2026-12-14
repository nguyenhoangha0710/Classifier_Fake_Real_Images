"""Mô phỏng đúng vòng lặp train: LambdaLR (last_epoch bắt đầu 0, +1 sau mỗi scheduler.step()),
log lr = base_lr * lambda(last_epoch) sau mỗi bước. Lambda lấy NGUYÊN VĂN từ capd_bfree.py / capd_runtime.py."""
import json, math, textwrap, csv, numpy as np
src = open('/home/claude/repo/baselines/capd/capd_bfree.py', encoding='utf-8').read()
blk = textwrap.dedent(src[src.index("    if cfg['lr_schedule'] == 'cosine':"):src.index("    else:\n        sched_fn = lr_lambda(cfg)")])
rt = open('/home/claude/repo/baselines/capd/capd_runtime.py', encoding='utf-8').read()
lam_src = rt[rt.index('def lr_lambda(cfg):'):rt.index('def lambda_gap(cfg, step):')]
base = dict(lr_lora=1e-4, lr_head=1e-3, warmup_steps=500, ve_ids=12600, pairs_per_batch=4, min_lr_ratio=0.01)
N_VE, STEPS = 3, 3 * 12600 // 4

def schedule(kind):
    cfg = dict(base, lr_schedule=kind); g = dict(cfg=cfg, n_ve=N_VE, log=print, math=math)
    exec(lam_src, g)
    if kind == 'cosine': exec(blk, g); fn = g['sched_fn']
    else: fn = g['lr_lambda'](cfg)
    last_epoch, rows = 0, []
    for gs in range(1, STEPS + 1):          # optimizer.step(); scheduler.step(); log
        last_epoch += 1
        f = fn(last_epoch); rows.append((gs, (gs - 1) // 3150 + 1, cfg['lr_lora'] * f, cfg['lr_head'] * f))
    return rows

const, cos = schedule('constant'), schedule('cosine')
# đối chiếu với log train thật (bản LR cố định, mỗi 10 bước... lấy mọi dòng có trong train.json)
S = np.array(json.load(open('train.json'))['steps'], dtype=float)
sim = {r[0]: r for r in const}
err = max(max(abs(sim[int(g)][2] - l) / l, abs(sim[int(g)][3] - h) / h) for g, l, h in S[:, [1, 5, 6]])
print(f'đối chiếu {len(S)} dòng log thật (constant): sai số tương đối lớn nhất = {err:.2e}')
with open('lr_cosine_steps.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['global_step', 've', 'lr_lora', 'lr_head']); w.writerows(cos)
for gs in (1, 500, 501, 3150, 6300, 9450): r = cos[gs - 1]; print(gs, f'{r[2]:.3e} {r[3]:.3e}')
