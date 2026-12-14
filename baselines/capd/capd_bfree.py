"""CAPD — TN2: train on B-Free `SD2.1_inpainted_samecat_origBG` with the GSD-P2 data protocol.

Appended AFTER runtime.py, runtime_raw_all7.py, manifest_reuse.py, runtime_aug_all7.py,
bfree_data.py, bfree_train.py (GSD-P2) and capd_runtime.py (CAPD model / loss / eval).

Identical to GSD-P2 (same functions, called with the same values):
  audit + mask rule, eligibility, 2,000-ID area-stratified validation, train order, virtual epochs
  of 12,600 IDs, batch 8 = 4 (real, fake) pairs of the same COCO ID, blur/JPEG draw shared per pair,
  val_loss = 0.5 CE(native) + 0.5 CE(processed), early stopping patience 2 / min_delta 0.001.
Different (the method): CAPD model (frozen backbone + LoRA + PatchHead + LSE) and its loss
  L_img + 0.5 L_neg (+ L_gap warm-up), no pixel loss. Geometry: 512 crop, pad to the patch multiple
  (DINOv3: 512 = 32 x 16 -> no pad; CLIP: pad to 518 like GSD, identically for real and fake).
"""
CAPD_BFREE_PROTOCOL = 'capd_bfree_single_branch_paired_v1'

CAPD_BFREE_DEFAULTS = dict(
    task='bfree_train', training_protocol=CAPD_BFREE_PROTOCOL,
    run_name='b2_dinov3', backbone='dinov3', output_root='/kaggle/working/capd_tn2',
    input_root='/kaggle/input', bfree_root=None, gsd_output_dir=None, resume_from=None,
    # ---- data protocol: identical to GSD-P2 (bfree_train.BFREE_TRAIN_DEFAULTS) ----
    train_branch='SD2.1_inpainted_samecat_origBG', real_folder=BFREE_REAL,
    check_list_md5=True, image_side=512,
    mask_diff_threshold=8, min_mask_fraction=0.001, max_mask_fraction=0.95,
    max_unreadable_fraction=0.01, audit_valid_ids=True, audit_workers=8,
    seed=42, val_ids=2000, ve_ids=12600, max_virtual_epochs=3, pairs_per_batch=4,
    input_mode='center_crop_max_edge_pad14', crop_max_side=560,
    jpeg_probability=0.5, jpeg_train_quality=[75, 100], jpeg_subsampling=0,
    blur_probability=0.5, blur_sigma=[0.0, 2.0], validation_processing_seed=42,
    early_stopping=True, patience=2, min_delta=0.001, threshold=0.5,
    # ---- CAPD (identical to TN1) ----
    clip_model_id='openai/clip-vit-large-patch14', dinov3_weights=None, dinov3_repo=None,
    lora_rank=8, lora_alpha=8.0, head_hidden=256, lse_r=5.0,
    head_mode='patch',  # 'gap_pix' = A2-pix (A2 + per-patch Linear + L_pix from the B-Free mask); 'patch_frozen' = A3 (frozen DINOv3, no LoRA, full CAPD head+loss); 'gap_frozen' = A1 (frozen DINOv3, no LoRA, GAP+Linear BCE); 'gap' = A2 (no PatchHead, BCE on GAP+Linear); 'patch_nogap' = C3 (no GAP branch, L_img + 0.5 L_neg)
    lambda_neg=0.5, lambda_gap_max=0.5, gap_warmup_steps=315,
    # ---- A2-pix ('gap_pix'): per-patch BCE vs the official B-Free mask, class-balanced over the batch ----
    lambda_pix=1.0, pix_pos_min=0.5,
    pix_mask_source='bfree_mask',   # 'bfree_mask' = official mask/mask/<id>.png; 'diff' = |fake - real| > mask_diff_threshold (P3)
    frozen_backbone=False,          # True = no LoRA, backbone under no_grad (P1: A1-pix = gap_pix + frozen)
    lora_last_n=0,                  # 0 = LoRA on all blocks; n > 0 = LoRA only on the last n blocks (P6)
    adapter='lora',                 # 'svd' = Effort SVD residual (smallest svd_rank singular triplets of q/k/v/proj) instead of LoRA (P8)
    svd_rank=1, lambda_orth=1.0, lambda_ksv=1.0,
    train_seed=None,                # None = seed (42). Seed study (P0): model init + augmentation draws + ID order inside
                                    # each VE change; split / validation IDs / validation processing stay seed 42 (GSD-P2).
    lr_lora=1e-4, lr_head=1e-3, weight_decay=0.01, betas=[0.9, 0.999], eps=1e-8,
    warmup_steps=500,
    lr_schedule='constant',         # 'constant' = warmup rồi giữ LR (mọi run cũ); 'cosine' = warmup rồi cosine về min_lr_ratio·LR (P7)
    min_lr_ratio=0.01,              # chỉ dùng khi lr_schedule='cosine': LR bước cuối = min_lr_ratio × LR đỉnh
    grad_clip=None, precision='fp16', gradient_checkpointing=True, max_nonfinite=50,
    # ---- session ----
    num_workers=2, time_budget_hours=10.8, save_every_steps=250, log_every_steps=10, smoke=False,
)
CAPD_BFREE_VOLATILE = {'input_root', 'bfree_root', 'gsd_output_dir', 'resume_from', 'output_root', 'num_workers',
                       'time_budget_hours', 'save_every_steps', 'log_every_steps', 'audit_workers',
                       'dinov3_weights', 'dinov3_repo'}
# Keys GSD-P2 hashes into its audit/split; must match for the GSD audit to be reused.
GSD_P2_DATA_KEYS = ('train_branch', 'real_folder', 'check_list_md5', 'image_side', 'mask_diff_threshold',
                    'min_mask_fraction', 'max_mask_fraction', 'seed', 'val_ids', 've_ids', 'max_virtual_epochs',
                    'pairs_per_batch')


def capd_bfree_smoke(cfg):
    return dict(cfg, smoke=True, val_ids=8, ve_ids=8, max_virtual_epochs=2, audit_valid_ids=False,
                save_every_steps=2, log_every_steps=1, warmup_steps=4, gap_warmup_steps=4)


def validate_capd_bfree(cfg):
    unknown = set(cfg) - set(CAPD_BFREE_DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown config keys: {sorted(unknown)}')
    backbone_spec(cfg)
    if cfg['training_protocol'] != CAPD_BFREE_PROTOCOL or cfg['task'] != 'bfree_train':
        raise ValueError('training_protocol/task are fixed')
    if cfg['train_branch'] not in BFREE_ALL_BRANCHES:
        raise ValueError(f'train_branch must be one of {BFREE_ALL_BRANCHES}')
    if cfg['val_ids'] % cfg['pairs_per_batch'] or cfg['ve_ids'] % cfg['pairs_per_batch']:
        raise ValueError('val_ids and ve_ids must be multiples of pairs_per_batch')
    if cfg['precision'] not in ('fp16', 'fp32'):
        raise ValueError('T4: precision fp16 or fp32')
    if cfg['pix_mask_source'] not in ('bfree_mask', 'diff'):
        raise ValueError("pix_mask_source must be 'bfree_mask' or 'diff'")
    if not isinstance(cfg['lora_last_n'], int) or cfg['lora_last_n'] < 0:
        raise ValueError('lora_last_n must be an int >= 0 (0 = all blocks)')
    if cfg['adapter'] not in ('lora', 'svd'):
        raise ValueError("adapter must be 'lora' or 'svd'")
    if cfg['adapter'] == 'svd' and (cfg['frozen_backbone'] or int(cfg['svd_rank']) < 1):
        raise ValueError('adapter=svd needs a trainable backbone and svd_rank >= 1')
    if cfg['lr_schedule'] not in ('constant', 'cosine'):
        raise ValueError("lr_schedule must be 'constant' or 'cosine'")
    if not 0.0 <= float(cfg['min_lr_ratio']) <= 1.0:
        raise ValueError('min_lr_ratio must be in [0, 1]')
    if cfg['train_seed'] is not None and not isinstance(cfg['train_seed'], int):
        raise ValueError('train_seed must be an int or None')
    if cfg['head_mode'] != 'gap_pix' and (cfg['pix_mask_source'] != 'bfree_mask'):
        raise ValueError('pix_mask_source only applies to head_mode=gap_pix')
    gsd = dict(BFREE_TRAIN_DEFAULTS)
    for k in GSD_P2_DATA_KEYS + ('jpeg_probability', 'jpeg_train_quality', 'jpeg_subsampling', 'blur_probability',
                                 'blur_sigma', 'validation_processing_seed', 'patience', 'min_delta',
                                 'input_mode', 'crop_max_side', 'threshold'):
        if not cfg['smoke'] and cfg[k] != gsd[k]:
            raise ValueError(f'{k}={cfg[k]!r} differs from GSD-P2 ({gsd[k]!r}); TN2 must keep the GSD-P2 protocol')


# ----------------------------------------------------------------------------- data
class CapdPairImages(Dataset):
    """Rows interleave real/fake of one COCO ID (bfree_data.pair_rows). mode: train | native | processed."""

    def __init__(self, rows, cfg, seed, mode, virtual_epoch=0):
        if mode not in ('train', 'native', 'processed'):
            raise ValueError(mode)
        self.rows, self.cfg, self.seed, self.mode, self.ve = rows, cfg, seed, mode, virtual_epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        params = None if self.mode == 'native' else pair_processing_parameters(
            row['coco_id'], self.cfg, self.seed, train=self.mode == 'train', virtual_epoch=self.ve)
        image = load_processed_crop(row['path'], self.cfg, params)      # GSD-P2: decode -> blur -> JPEG -> crop560
        x, geom = image_to_tensor(image, self.cfg)                      # CAPD: pad to patch multiple + normalize
        meta = dict(coco_id=row['coco_id'], **geom, **(params or {}))
        if self.cfg.get('head_mode') == 'gap_pix':
            meta['pix_target'], meta['mask_source'] = self.pixel_targets(i, row)
        return x, int(row['label']), i, meta

    def pixel_targets(self, i, row):
        """Per-patch targets from the official B-Free mask (mask/mask/<id>.png); fallback: |fake - real| > threshold
        (the GSD-P2 audit rule). Blur/JPEG do not move pixels and B-Free 512 is not cropped, so the mask stays aligned."""
        if int(row['label']) == 0:
            with Image.open(row['path']) as im:
                w, h = im.size
            return patch_targets(patch_mask_fraction(np.zeros((h, w), bool), self.cfg), 0), 'real'
        mp = bfree_mask_path(row['path'], row['coco_id']) if self.cfg.get('pix_mask_source', 'bfree_mask') == 'bfree_mask' else None
        if mp is not None:
            with Image.open(mp) as m:
                mb = np.asarray(m.convert('L')) > 127
            src = 'bfree_mask'
        else:
            real = self.rows[i - 1]
            if real['coco_id'] != row['coco_id'] or int(real['label']) != 0:
                raise RuntimeError('pair_rows order broken: cannot find the real image of a fake row')
            with Image.open(real['path']) as a, Image.open(row['path']) as b:
                ra, fb = np.asarray(a.convert('RGB'), np.int16), np.asarray(b.convert('RGB'), np.int16)
            mb = np.abs(ra - fb).max(-1) > self.cfg['mask_diff_threshold']
            src = 'diff' if self.cfg.get('pix_mask_source') == 'diff' else 'diff_fallback'
        return patch_targets(patch_mask_fraction(mb, self.cfg), 1, self.cfg['pix_pos_min']), src


def capd_pair_loader(rows, batches, cfg, seed, mode, virtual_epoch=0):
    return DataLoader(CapdPairImages(rows, cfg, seed, mode, virtual_epoch), batch_sampler=batches,
                      num_workers=cfg['num_workers'], collate_fn=capd_collate, pin_memory=True)


def reuse_gsd_audit(cfg, folder):
    """Copy GSD-P2's audit files so prepare_bfree_data() reuses them (it re-checks list MD5, branch,
    mask rule and the ID set before reuse; otherwise it audits from scratch)."""
    src = Path(cfg['gsd_output_dir']) if cfg['gsd_output_dir'] else None
    if src is None or not (src / 'audit_train.csv').is_file():
        log('[audit] GSD-P2 output not attached -> full audit (~40 min)')
        return None
    if (folder / 'audit_train.csv').is_file():
        return str(src)
    for name in ('audit_train.csv', 'audit_meta.json', 'audit_valid.csv'):
        if (src / name).is_file():
            shutil.copyfile(src / name, folder / name)
    log(f'[audit] copied GSD-P2 audit files from {src}')
    return str(src)


def check_gsd_split_reproducible(cfg):
    """Rebuild the FULL GSD-P2 split from GSD's own audit with GSD's own make_bfree_splits and compare the
    order hashes with GSD's split_summary.json. Runs in seconds, also in smoke mode."""
    src = Path(cfg['gsd_output_dir']) if cfg['gsd_output_dir'] else None
    if src is None or not (src / 'audit_train.csv').is_file() or not (src / 'split_summary.json').is_file():
        return None
    audit = restore_audit_types(pd.read_csv(src / 'audit_train.csv', dtype={'coco_id': str, 'exclusion_reason': str},
                                            keep_default_na=False))
    full = dict(cfg, **{k: BFREE_TRAIN_DEFAULTS[k] for k in GSD_P2_DATA_KEYS})
    _, _, mine = make_bfree_splits(audit, full, full['seed'])
    gsd = json.loads((src / 'split_summary.json').read_text(encoding='utf-8'))
    same = {k: mine[k] == gsd.get(k) for k in ('validation_order_hash', 'train_order_hash', 'eligible', 'virtual_epochs')}
    log(f'[split] full GSD-P2 split reproduced from its audit: {same}')
    if not all(same.values()):
        raise ValueError(f'Cannot reproduce the GSD-P2 split: {same}')
    return same


def compare_with_gsd_split(split_summary, gsd_dir):
    if not gsd_dir or not (Path(gsd_dir) / 'split_summary.json').is_file():
        return None
    gsd = json.loads((Path(gsd_dir) / 'split_summary.json').read_text(encoding='utf-8'))
    same = {k: gsd.get(k) == split_summary.get(k) for k in ('validation_order_hash', 'train_order_hash', 'eligible',
                                                              'virtual_epochs', 'ids_per_virtual_epoch')}
    log(f'[split] identical to GSD-P2: {same}')
    if not all(same.values()):
        raise ValueError(f'Split differs from GSD-P2: {same}')
    return same


# ----------------------------------------------------------------------------- validation
@torch.no_grad()
def capd_eval_pairs(model, frame, cfg, seed, device, mode):
    model.eval()
    rows = pair_rows(frame)
    batches = pair_batches(len(frame), cfg['pairs_per_batch'])
    z = np.full(len(rows), np.nan); zi = np.full(len(rows), np.nan)
    loss_sum, nonfinite, tick = 0.0, 0, time.monotonic()
    pix = dict(auc=[], s_in=[], s_bg=[], s_real=[], iou=[], src={})
    for bi, (images, labels, indices, metas) in enumerate(capd_pair_loader(rows, batches, cfg, seed, mode)):
        check_pair_batch(rows, indices.tolist())
        for x, y, ix, meta in zip(images, labels, indices.tolist(), metas):
            with amp(cfg, device):
                s, g, hw = model(x[None].to(device))
            if not torch.isfinite(s).all():
                nonfinite += 1
                s = torch.nan_to_num(s, nan=0.0, posinf=30.0, neginf=-30.0)
            zz = image_logit(s, g, cfg)[0]
            if 'pix_target' in meta:
                t = meta['pix_target'].reshape(-1); sm = s[0].float().cpu().numpy()
                pix['src'][meta['mask_source']] = pix['src'].get(meta['mask_source'], 0) + 1
                if int(y) == 0:
                    pix['s_real'].append(float(sm[t == 0].mean()))
                elif (t == 1).any() and (t == 0).any():
                    pix['auc'].append(float(roc_auc_score(np.r_[np.ones((t == 1).sum()), np.zeros((t == 0).sum())],
                                                          np.r_[sm[t == 1], sm[t == 0]])))
                    pix['s_in'].append(float(sm[t == 1].mean())); pix['s_bg'].append(float(sm[t == 0].mean()))
                    pred = sm > 0
                    pix['iou'].append(float((pred & (t == 1)).sum() / max(1, ((pred | (t == 1)) & (t >= 0)).sum())))
            z[ix] = float(zz)
            zi[ix] = score_details(s[0], hw, cfg['lse_r'], meta['pad_right'], meta['pad_bottom'])['z_inner']
            loss_sum += float(F.binary_cross_entropy_with_logits(zz, y.float().to(device)))
        if bi % 100 == 0:
            log(f'[val:{mode}] batch {bi + 1}/{len(batches)}')
    if np.isnan(z).any():
        raise RuntimeError('Missing validation predictions')
    pix_summary = None
    if pix['src']:
        pix_summary = dict(patch_auc=float(np.mean(pix['auc'])) if pix['auc'] else float('nan'),
                           iou_at0=float(np.mean(pix['iou'])) if pix['iou'] else float('nan'),
                           s_in_mask=float(np.mean(pix['s_in'])) if pix['s_in'] else float('nan'),
                           s_background_fake=float(np.mean(pix['s_bg'])) if pix['s_bg'] else float('nan'),
                           s_real=float(np.mean(pix['s_real'])) if pix['s_real'] else float('nan'),
                           mask_source=pix['src'])
    return z, zi, loss_sum / len(rows), nonfinite, (time.monotonic() - tick) / len(rows), pix_summary


def sigmoid_np(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


# ----------------------------------------------------------------------------- train
def capd_bfree_main(config):
    cfg = dict(CAPD_BFREE_DEFAULTS, **(config or {}))
    if cfg['smoke']:
        cfg = capd_bfree_smoke(cfg)
        cfg['output_root'] = cfg['output_root'].rstrip('/') + '_smoke'
    apply_head_mode(cfg)
    validate_capd_bfree(cfg)
    if not torch.cuda.is_available():
        raise RuntimeError('Needs a Kaggle GPU')
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed = cfg['seed']
    tseed = seed if cfg['train_seed'] is None else int(cfg['train_seed'])
    root_out = Path(cfg['output_root']) / cfg['run_name']
    folder = root_out / f'seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    log(f"[{cfg['run_name']}] head_mode={cfg['head_mode']} lse_r={cfg['lse_r']} lambda_neg={cfg['lambda_neg']} "
        f"lambda_gap_max={cfg['lambda_gap_max']}"
        + (f" lambda_pix={cfg['lambda_pix']} pix_pos_min={cfg['pix_pos_min']} pix_mask_source={cfg['pix_mask_source']}"
           if cfg['head_mode'] == 'gap_pix' else '')
        + f" frozen_backbone={cfg['frozen_backbone']} lora_rank={cfg['lora_rank']} lora_last_n={cfg['lora_last_n'] or 'all'}"
          f" train_seed={tseed} (split seed {seed})")
    log(f"[{cfg['run_name']}] CAPD-{cfg['backbone']} on B-Free {cfg['train_branch']} vs {cfg['real_folder']} "
        f"| GSD-P2 data protocol | smoke={cfg['smoke']}")

    # ---- resume: copy previous session output (only this run's folder)
    if cfg['resume_from'] and not (folder / 'last_state.pt').exists():
        src = Path(cfg['resume_from'])
        cand = [src / cfg['run_name'] / f'seed{seed}', src / f'seed{seed}', src]
        src = next((c for c in cand if (c / 'last_state.pt').is_file()), None)
        if src is None:
            raise FileNotFoundError(f"resume_from has no last_state.pt for {cfg['run_name']}: {cand}")
        log(f'[resume] copying previous output from {src}')
        shutil.copytree(src, folder, dirs_exist_ok=True)

    # ---- data: GSD-P2 functions (audit reuse -> identical split)
    check_gsd_split_reproducible(cfg)
    gsd_dir = reuse_gsd_audit(cfg, folder)
    t0 = time.monotonic()
    audit, meta = prepare_bfree_data(cfg, folder)
    val, pool, split_summary = make_bfree_splits(audit, cfg, seed)
    atomic_csv(folder / 'validation_ids.csv', val[['coco_id', 'mask_fraction', 'area_group']])
    atomic_csv(folder / 'train_order.csv', pool[['coco_id', 'virtual_epoch', 'mask_fraction', 'area_group']])
    write_json(folder / 'split_summary.json', split_summary)
    log(f'[split] {json.dumps(split_summary)} ({time.monotonic() - t0:.0f}s)')
    if not cfg['smoke']:
        split_check = compare_with_gsd_split(split_summary, gsd_dir)
        write_json(folder / 'split_vs_gsd.json', dict(gsd_dir=gsd_dir, identical=split_check))
    stable = {k: v for k, v in cfg.items() if k not in CAPD_BFREE_VOLATILE and not (k == 'lora_last_n' and not v)
              and not (k in ('lr_schedule', 'min_lr_ratio') and cfg['lr_schedule'] == 'constant')
              and not (k in ('adapter', 'svd_rank', 'lambda_orth', 'lambda_ksv') and cfg['adapter'] == 'lora')}
    signature = sha(dict(config=stable, val=split_summary['validation_order_hash'],
                         train=split_summary['train_order_hash'], lists=[meta['train_list_md5'], meta['valid_list_md5']]))
    n_ve = split_summary['virtual_epochs']
    write_json(root_out / 'config.json', cfg)

    # ---- model / optimizer (identical to TN1); train_seed only changes init / aug draws / order inside a VE
    seed_all(tseed)
    model = CAPD(cfg).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    write_json(folder / 'architecture.json', dict(backbone=cfg['backbone'], patch=backbone_spec(cfg)['patch'],
               trainable_parameters=n_train, total_parameters=sum(p.numel() for p in model.parameters()),
               lora_rank=cfg['lora_rank'], lora_targets=list(model.backbone.lora_names), lora_last_n=cfg['lora_last_n'],
               lora_blocks=(list(range(model.backbone.depth - cfg['lora_last_n'], model.backbone.depth))
                            if cfg['lora_last_n'] else 'all'),
               head_hidden=cfg['head_hidden'], lse_r=cfg['lse_r'], head_mode=cfg['head_mode'], signature=signature,
               geometry='B-Free 512, crop<=560, replicate pad to patch multiple (dinov3: none; clip: 518)'))
    log(f'[model] trainable params: {n_train:,}')
    params_lora, params_head = model.lora_parameters(), model.head_parameters()
    svd_mode = cfg['adapter'] == 'svd'
    if svd_mode:   # Effort uses Adam: no weight decay on (U, S, V), it would shrink the residual towards 0
        log(f"[model] adapter=svd (Effort) rank={cfg['svd_rank']} lambda_orth={cfg['lambda_orth']} lambda_ksv={cfg['lambda_ksv']} "
            f"adapted matrices={sum(m.chunks for m in model.modules() if type(m).__name__ == 'SVDResidualLinear')}")
    optimizer = torch.optim.AdamW([dict(params=params_lora, lr=cfg['lr_lora'], **(dict(weight_decay=0.0) if svd_mode else {})),
                                   dict(params=params_head, lr=cfg['lr_head'])],
                                  betas=tuple(cfg['betas']), eps=cfg['eps'], weight_decay=cfg['weight_decay'])
    if cfg['lr_schedule'] == 'cosine':
        import math
        total_steps = n_ve * (cfg['ve_ids'] // cfg['pairs_per_batch'])
        w, r = max(1, cfg['warmup_steps']), float(cfg['min_lr_ratio'])
        def sched_fn(step, w=w, r=r, T=total_steps):
            if step < w:
                return (step + 1) / w
            t = min(1.0, (step - w) / max(1, T - w))
            return r + (1.0 - r) * 0.5 * (1.0 + math.cos(math.pi * t))
        log(f"[sched] warmup {w} + cosine -> {r} x LR at step {total_steps} (LoRA {cfg['lr_lora']:.0e} -> {cfg['lr_lora'] * r:.0e}, "
            f"head {cfg['lr_head']:.0e} -> {cfg['lr_head'] * r:.0e})")
    else:
        sched_fn = lr_lambda(cfg)
        log(f"[sched] warmup {cfg['warmup_steps']} + constant")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, sched_fn)
    scaler = torch.amp.GradScaler('cuda', enabled=cfg['precision'] == 'fp16')
    stopper = EarlyStopping(cfg['early_stopping'], cfg['patience'], cfg['min_delta'])
    st = dict(ve=0, phase='train', step=0, global_step=0, images_seen=0, best=float('inf'), best_ve=None,
              history=[], nonfinite=0, status='running', virtual_epochs=n_ve,
              run=dict(loss=0., l_img=0., l_neg=0., l_gap=0., images=0, skipped=0))
    last = folder / 'last_state.pt'
    if last.exists():
        ck = torch.load(last, map_location='cpu', weights_only=False)
        if ck['signature'] != signature:
            raise ValueError('last_state.pt belongs to a different protocol/config; use a new output_root')
        model.load_state_dict(ck['model'], strict=False)
        optimizer.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler'])
        scaler.load_state_dict(ck['scaler']); stopper.state.update(ck['stopper'])
        st = ck['st']
        log(f"[resume] VE{st['ve'] + 1} step {st['step']} phase={st['phase']} status={st['status']}")
        del ck
    if st['status'] == 'complete':
        log('[done] run already complete')
        return 'complete'

    def checkpoint_state(status=None):
        if status:
            st['status'] = status
        save_atomic(last, dict(model=state_of(model), optimizer=optimizer.state_dict(),
                               scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                               stopper=dict(stopper.state), st=st, signature=signature))
        write_json(folder / 'status.json', dict(status=st['status'], ve=st['ve'] + 1, phase=st['phase'],
                   step=st['step'], global_step=st['global_step'], images_seen=st['images_seen'],
                   hours=elapsed_hours(), best_ve=st['best_ve'], early_stopping=dict(stopper.state)))

    trainables = params_lora + params_head
    while st['ve'] < n_ve and st['status'] != 'complete':
        ve = st['ve']
        frame = pool[pool.virtual_epoch == ve].reset_index(drop=True)
        if tseed != seed:   # same IDs per VE as GSD-P2, different order (deterministic -> resume-safe)
            frame = frame.sample(frac=1.0, random_state=tseed * 1000 + ve).reset_index(drop=True)
        if st['phase'] == 'train':
            rows = pair_rows(frame)
            batches = pair_batches(len(frame), cfg['pairs_per_batch'])
            log(f"[train] VE{ve + 1}/{n_ve}: {len(frame):,} IDs = {len(rows):,} images, {len(batches):,} steps, "
                f"from step {st['step']}")
            model.train()
            step_rows, tick = [], time.monotonic()
            for images, labels, indices, metas in capd_pair_loader(rows, batches[st['step']:], cfg, tseed, 'train', ve):
                if elapsed_hours() > cfg['time_budget_hours']:
                    append_rows(folder / 'train_steps.csv', step_rows)
                    checkpoint_state('paused_time_budget')
                    log('[time budget] state saved; Save Version, attach this output, set RESUME_FROM, run again')
                    return 'paused_time_budget'
                check_pair_batch(rows, indices.tolist())
                lam_gap = lambda_gap(cfg, st['global_step'])
                n = len(images); n_real = int((labels == 0).sum())
                optimizer.zero_grad(set_to_none=True)
                parts = dict(l_img=0., l_neg=0., l_gap=0., l_pix=0.)
                pix_mode = cfg['head_mode'] == 'gap_pix'
                if pix_mode:   # class balance over the whole batch: 0.5 mean(BCE fake patches) + 0.5 mean(BCE real patches)
                    n_pos = max(1, sum(int((m['pix_target'] == 1).sum()) for m in metas))
                    n_neg = max(1, sum(int((m['pix_target'] == 0).sum()) for m in metas))
                did_backward = False
                for x, y, meta in zip(images, labels, metas):
                    yf = y.float().to(device)[None]
                    with amp(cfg, device):
                        s, g, hw = model(x[None].to(device))
                    z = image_logit(s, g, cfg)
                    l_img = F.binary_cross_entropy_with_logits(z, yf)
                    l_gap = F.binary_cross_entropy_with_logits(g, yf)
                    l_neg = F.softplus(s).mean() if int(y) == 0 else s.sum() * 0.0
                    if pix_mode:
                        t = torch.as_tensor(meta['pix_target'].reshape(-1), device=device).long()
                        sp = s[0]
                        l_pix = (F.softplus(-sp[t == 1]).sum() / (2 * n_pos)   # BCE(s, 1) on fake patches
                                 + F.softplus(sp[t == 0]).sum() / (2 * n_neg))  # BCE(s, 0) on real patches
                        loss = l_img / n + cfg['lambda_pix'] * l_pix
                    else:
                        l_pix = s.sum() * 0.0
                        loss = (l_img + lam_gap * l_gap) / n
                        if n_real:
                            loss = loss + cfg['lambda_neg'] * l_neg / n_real
                    if not torch.isfinite(loss):
                        st['nonfinite'] += 1
                        if st['nonfinite'] > cfg['max_nonfinite']:
                            checkpoint_state('failed_nonfinite')
                            raise FloatingPointError('Too many nonfinite losses: rerun with precision=fp32')
                        continue
                    scaler.scale(loss).backward()
                    did_backward = True
                    parts['l_img'] += float(l_img.detach()) / n
                    parts['l_gap'] += float(l_gap.detach()) / n
                    parts['l_neg'] += float(l_neg.detach()) / max(n_real, 1)
                    parts['l_pix'] += float(l_pix.detach())   # already normalized over the batch
                st['step'] += 1; st['global_step'] += 1; st['images_seen'] += n
                if not did_backward:
                    continue
                if svd_mode:   # Effort constraints, once per optimizer step (fp32)
                    reg_o, reg_k = model.svd_regularizers()
                    scaler.scale(cfg['lambda_orth'] * reg_o + cfg['lambda_ksv'] * reg_k).backward()
                    parts['l_orth'], parts['l_ksv'] = float(reg_o.detach()), float(reg_k.detach())
                scaler.unscale_(optimizer)
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainables, cfg['grad_clip'] or float('inf')))
                old = scaler.get_scale()
                scaler.step(optimizer); scaler.update(); scheduler.step()
                skipped = int(scaler.get_scale() < old)
                r = st['run']
                if pix_mode:
                    total = parts['l_img'] + cfg['lambda_pix'] * parts['l_pix']
                    if svd_mode:
                        total += cfg['lambda_orth'] * parts['l_orth'] + cfg['lambda_ksv'] * parts['l_ksv']
                else:
                    total = parts['l_img'] + lam_gap * parts['l_gap'] + cfg['lambda_neg'] * parts['l_neg']
                r['l_pix'] = r.get('l_pix', 0.) + parts['l_pix'] * n
                r['loss'] += total * n; r['l_img'] += parts['l_img'] * n; r['l_neg'] += parts['l_neg'] * n
                r['l_gap'] += parts['l_gap'] * n; r['images'] += n; r['skipped'] += skipped
                step_rows.append(dict(ve=ve + 1, step=st['step'], global_step=st['global_step'], loss=total,
                                      l_img=parts['l_img'], l_neg=parts['l_neg'], l_gap=parts['l_gap'], l_pix=parts['l_pix'],
                                      lambda_gap=lam_gap, lr_lora=optimizer.param_groups[0]['lr'],
                                      lr_head=optimizer.param_groups[1]['lr'], grad_norm=gnorm,
                                      amp_scale=scaler.get_scale(), amp_skipped=skipped, nonfinite_total=st['nonfinite'],
                                      sec_per_img=(time.monotonic() - tick) / max(1, r['images']),
                                      peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9,
                                      **(dict(l_orth=parts['l_orth'], l_ksv=parts['l_ksv']) if svd_mode else {})))
                if st['global_step'] % cfg['log_every_steps'] == 0:
                    eta = (len(batches) - st['step']) * n * (time.monotonic() - tick) / max(1, r['images']) / 3600
                    log(f"[{cfg['run_name']} VE{ve + 1}] step {st['step']}/{len(batches)} "
                        f"loss={r['loss'] / r['images']:.4f} img={r['l_img'] / r['images']:.4f} "
                        f"neg={r['l_neg'] / r['images']:.4f} gap={r['l_gap'] / r['images']:.4f} pix={r.get('l_pix', 0.) / r['images']:.4f} "
                        f"lam_gap={lam_gap:.3f} gnorm={gnorm:.2f} vram={torch.cuda.max_memory_allocated() / 1e9:.1f}GB "
                        f"ETA {eta:.2f}h")
                    append_rows(folder / 'train_steps.csv', step_rows); step_rows = []
                if st['global_step'] % cfg['save_every_steps'] == 0 and st['step'] < len(batches):
                    checkpoint_state()
            append_rows(folder / 'train_steps.csv', step_rows)
            st.update(phase='validate', step=0)
            checkpoint_state()

        # ---- validation (GSD-P2 monitor) on the 2,000 fixed IDs
        summaries, vf = {}, val[['coco_id', 'mask_fraction', 'area_group']].copy()
        for mode in ('native', 'processed'):
            z, zi, loss, nonf, spi, pixs = capd_eval_pairs(model, val, cfg, seed, device, mode)
            p, pi = sigmoid_np(z), sigmoid_np(zi)
            y = np.tile([0, 1], len(val))
            summaries[mode] = dict(loss=loss, nonfinite=nonf, sec_per_img=spi, **metric(y, p, cfg['threshold']),
                                   **extra_metrics(y, p), by_area=area_metrics(val, p, cfg['threshold']),
                                   inner=dict(auc=float(roc_auc_score(y, pi)),
                                              balanced_accuracy=metric(y, pi, cfg['threshold'])['balanced_accuracy'],
                                              fake_recall=float((pi[1::2] >= cfg['threshold']).mean()),
                                              real_recall=float((pi[0::2] < cfg['threshold']).mean())))
            if pixs is not None:
                summaries[mode]['pix'] = pixs
            vf[f'z_real_{mode}'], vf[f'z_fake_{mode}'] = z[0::2], z[1::2]
            vf[f'z_inner_real_{mode}'], vf[f'z_inner_fake_{mode}'] = zi[0::2], zi[1::2]
        vloss = 0.5 * summaries['native']['loss'] + 0.5 * summaries['processed']['loss']
        stop = stopper.update(vloss)
        r = st['run']
        entry = dict(virtual_epoch=ve + 1, images_seen=st['images_seen'], val_loss=float(vloss),
                     train_loss=r['loss'] / max(1, r['images']), train_l_img=r['l_img'] / max(1, r['images']),
                     train_l_neg=r['l_neg'] / max(1, r['images']), train_l_gap=r['l_gap'] / max(1, r['images']),
                     train_l_pix=r.get('l_pix', 0.) / max(1, r['images']),
                     amp_skipped=r['skipped'], val_native=summaries['native'], val_processed=summaries['processed'],
                     hours=elapsed_hours(), early_stopping=dict(stopper.state))
        st['history'].append(entry)
        dump(folder / 'history.json', st['history'])
        atomic_csv(folder / f'validation_predictions_ve{ve + 1}.csv', vf)
        pd.DataFrame([dict(ve=e['virtual_epoch'], view=v, monitor_loss=e['val_loss'],
                           **{k: x for k, x in e['val_' + v].items() if not isinstance(x, dict)},
                           **{f'area_{g}_fake_recall': e['val_' + v]['by_area'].get(g, {}).get('fake_recall')
                              for g in ('small', 'medium', 'large')},
                           **{f'inner_{k}': x for k, x in e['val_' + v]['inner'].items()},
                           **{f'pix_{k}': x for k, x in e['val_' + v].get('pix', {}).items() if not isinstance(x, dict)})
                      for e in st['history'] for v in ('native', 'processed')]).to_csv(
            folder / 'validation_metrics.csv', index=False)
        n_, p_ = summaries['native'], summaries['processed']
        log(f"[{cfg['run_name']}] VE{ve + 1}: val_loss={vloss:.5f} native AUC={n_['auc']:.4f} BA={n_['balanced_accuracy']:.4f} "
            f"fake_rec={n_['fake_recall']:.4f} (inner BA={n_['inner']['balanced_accuracy']:.4f}) | processed AUC={p_['auc']:.4f} "
            f"BA={p_['balanced_accuracy']:.4f} | area fake_rec processed "
            + ' '.join(f"{g}={p_['by_area'].get(g, {}).get('fake_recall', float('nan')):.3f}" for g in ('small', 'medium', 'large'))
            + (f" | pix native AUC={n_['pix']['patch_auc']:.3f} IoU={n_['pix']['iou_at0']:.3f} s_in={n_['pix']['s_in_mask']:.2f} "
               f"s_bg_fake={n_['pix']['s_background_fake']:.2f} s_real={n_['pix']['s_real']:.2f} src={n_['pix']['mask_source']}"
               if 'pix' in n_ else '')
            + f' stop={stop}')
        payload = dict(model=state_of(model), epoch=ve + 1, virtual_epoch=ve + 1, val_loss=float(vloss),
                       validation=summaries, signature=signature, config=cfg, images_seen=st['images_seen'],
                       protocol=CAPD_BFREE_PROTOCOL)
        save_atomic(folder / f've_{ve + 1:03d}.pt', payload)
        if vloss < st['best']:
            st['best'], st['best_ve'] = float(vloss), ve + 1
            shutil.copyfile(folder / f've_{ve + 1:03d}.pt', folder / 'best.pt')
        del payload
        st.update(ve=ve + 1, phase='train', step=0,
                  run=dict(loss=0., l_img=0., l_neg=0., l_gap=0., images=0, skipped=0))
        if stop or st['ve'] >= n_ve:
            st['status'] = 'complete'
            st['stop_reason'] = 'early_stopping' if stop else 'all_virtual_epochs_done'
        checkpoint_state()
    write_json(folder / 'selected_checkpoint.json', dict(best_ve=st['best_ve'], val_loss=st['best'],
               criterion='0.5 CE native + 0.5 CE processed (GSD-P2)', signature=signature,
               stop_reason=st.get('stop_reason')))
    write_json(folder / 'completion.json', dict(status='complete', hours=elapsed_hours(), best_ve=st['best_ve']))
    log(f"[done] best VE{st['best_ve']} val_loss={st['best']:.5f} ({st.get('stop_reason')})")
    return 'complete'


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1].endswith('.json') \
        and json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')).get('task') == 'bfree_train':
    _cfg = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    try:
        log('[exit]', capd_bfree_main(_cfg))
    except Exception:
        traceback.print_exc()
        sys.exit(1)
