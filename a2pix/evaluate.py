# Test: Tiny-GenImage 10 case và B-Free valid 6 nhánh fake.


@torch.no_grad()
def predict_images(model, frame, cfg, seed, device, mode, case='native', smap_limit=0):
    """Chạy mô hình trên cả bảng ảnh. Trả về logit, thống kê từng ảnh, loss trung bình, số lần NaN và heatmap."""
    model.eval()
    z = np.full(len(frame), np.nan)
    rows, smaps = [None] * len(frame), {}
    loss_sum, nonfinite = 0.0, 0
    for bi, (images, labels, indices, metas) in enumerate(make_tiny_loader(frame, cfg, seed, mode, case=case)):
        for x, y, ix, meta in zip(images, labels, indices.tolist(), metas):
            with amp(cfg, device):
                s, g, hw = model(x[None].to(device))
            if not torch.isfinite(s).all():
                nonfinite += 1
                s = torch.nan_to_num(s, nan=0.0, posinf=30.0, neginf=-30.0)
            logit = image_logit(s, g, cfg)[0]
            z[ix] = float(logit)
            loss_sum += float(F.binary_cross_entropy_with_logits(logit, y.float().to(device)))
            rows[ix] = dict(meta, **patch_score_stats(s[0], hw, cfg['lse_r'], meta.get('pad_right', 0), meta.get('pad_bottom', 0)))
            if len(smaps) < smap_limit:
                smaps[frame.sample_id.iloc[ix]] = s[0].reshape(hw).cpu().numpy().astype(np.float16)
        if bi % 100 == 0:
            log(f'[{mode}/{case}] batch {bi + 1}/{math.ceil(len(frame) / cfg["test_batch"])}')
    if np.isnan(z).any():
        raise RuntimeError('Missing predictions')
    return z, rows, loss_sum / len(frame), nonfinite, smaps


def load_best_checkpoint(model, folder):
    ck = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
    missing, unexpected = model.load_state_dict(ck['model'], strict=False)
    # thiếu weight backbone là bình thường (checkpoint không lưu), chỉ báo lỗi khi thiếu LoRA / head
    bad = [k for k in missing if is_trainable_param(k)]
    if bad or unexpected:
        raise RuntimeError(f'Checkpoint mismatch: missing={bad[:5]} unexpected={unexpected[:5]}')
    return ck['epoch']


def evaluate_tiny(model, tests, cfg, seed, device, folder, cases, epoch):
    """Test trên 7.000 ảnh Tiny với từng case. Case nào xong rồi thì bỏ qua, nên chạy lại được khi hết giờ."""
    out = folder / 'tiny_eval'; out.mkdir(exist_ok=True)
    for case in cases:
        target = out / f'predictions_{case}.csv'
        if target.exists():
            log(f'[eval_tiny] {case} already complete'); continue
        if elapsed_hours() > cfg['time_budget_hours']:
            log('[eval_tiny] time budget reached; re-run to continue'); return False
        z, rows, _, nonf, smaps = predict_images(model, tests, cfg, seed, device, 'test', case, cfg['save_smap_per_case'])
        frame = tests[['sample_id', 'generator', 'label']].copy().reset_index(drop=True)
        frame = pd.concat([frame, pd.DataFrame(rows)], axis=1)
        frame['z'], frame['prob_fake'] = z, 1 / (1 + np.exp(-z))
        frame['case'], frame['run'], frame['seed'], frame['checkpoint_epoch'] = case, cfg['run_name'], seed, epoch
        frame.to_csv(target.with_suffix('.tmp'), index=False); target.with_suffix('.tmp').replace(target)
        np.savez_compressed(out / f'smaps_{case}.npz', **smaps)
        log(f'[eval_tiny] {case}: AUC={metric(frame.label.to_numpy(), frame.prob_fake.to_numpy(), .5)["auc"]:.4f} nonfinite={nonf}')
    rows = []
    for case in cases:
        f = pd.read_csv(out / f'predictions_{case}.csv')
        for gen, g in [('pooled', f), *f.groupby('generator')]:
            for pool, col in (('lse_full', 'prob_fake'), ('lse_inner', 'prob_fake_inner'), ('lse_nopad', 'prob_fake_nopad')):
                if col not in g or g[col].isna().any():
                    continue
                y, p = g.label.to_numpy(), g[col].to_numpy()
                rows.append(dict(run=cfg['run_name'], case=case, generator=gen, pooling=pool,
                                 **metric(y, p, cfg['threshold']), **threshold_metrics(y, p)))
    pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)
    return True


BFREE_FAKE_BRANCHES = ('SD2.1_selfconditioned', 'SD2.1_selfconditioned_origBG', 'SD2.1_inpainted_samecat',
                       'SD2.1_inpainted_samecat_origBG', 'SD2.1_inpainted_diffcat', 'SD2.1_inpainted_diffcat_origBG')
BFREE_VALID_MD5 = '72e7b4be2d049029dbedca7e75af91b0'   # md5 của valid_list.csv gốc


def bfree_valid_table(cfg):
    """Bảng ảnh B-Free valid: mỗi ID có 1 ảnh thật COCO và 6 ảnh giả (6 nhánh)."""
    root = Path(cfg['bfree_root']) if cfg['bfree_root'] else None
    if root is None:
        hits = [p.parent for p in find_file(cfg['input_root'], 'valid_list.csv', 4)
                if (p.parent / 'train_list.csv').is_file()]
        if len(hits) != 1:
            raise FileNotFoundError(f'Add B-Free (baopv051/b-free-training-data) or set bfree_root. Found {hits}')
        root = hits[0]
    raw = (root / 'valid_list.csv').read_bytes()
    if hashlib.md5(raw).hexdigest() != BFREE_VALID_MD5:
        raise ValueError('valid_list.csv differs from the official B-Free list used for GSD')
    ids = pd.read_csv(io.BytesIO(raw), dtype=str).id.str.zfill(12).tolist()
    if cfg['bfree_max_ids']:
        ids = ids[:cfg['bfree_max_ids']]

    def folder(name):
        # dataset Kaggle có lúc bị lồng thêm một thư mục cùng tên
        for cand in (root / name / name, root / name):
            if (cand / (ids[0] + '.png')).is_file():
                return cand
        raise FileNotFoundError(f'B-Free folder {name} not found under {root}')
    rows = []
    real = folder('COCO_real_512')
    rows += [dict(sample_id=f'bfree:real:{i}', coco_id=i, branch='real', label=0, path=str(real / f'{i}.png'))
             for i in ids]
    for b in BFREE_FAKE_BRANCHES:
        d = folder(b)
        rows += [dict(sample_id=f'bfree:{b}:{i}', coco_id=i, branch=b, label=1, path=str(d / f'{i}.png'))
                 for i in ids]
    return pd.DataFrame(rows), root


@torch.no_grad()
def evaluate_bfree(model, cfg, seed, device, folder, epoch):
    """Test B-Free valid trên ảnh 512 gốc (không resize).

    Kết quả ghi thành từng part_*.csv để chạy tiếp được khi hết giờ. Với A2-pix có thêm các cột
    định vị (loc_auc, loc_iou) cho ảnh giả origBG.
    """
    out = folder / 'bfree_eval'; out.mkdir(exist_ok=True)
    frame, root = bfree_valid_table(cfg)
    k = int(round(224 / backbone_spec(cfg)['patch']))   # cửa sổ 224 px cho lse_window
    done = sorted(out.glob('part_*.csv'))
    finished = set(pd.concat([pd.read_csv(p, usecols=['sample_id']) for p in done]).sample_id) if done else set()
    todo = frame[~frame.sample_id.isin(finished)].reset_index(drop=True)
    log(f'[eval_bfree] root={root} total={len(frame)} remaining={len(todo)} window={k}x{k}')
    model.eval()
    buffer, smaps, part = [], {}, len(done)
    ds = TinyImageDataset(todo, cfg, seed, 'bfree')
    loader = DataLoader(ds, batch_size=cfg['test_batch'], shuffle=False, num_workers=cfg['num_workers'],
                        collate_fn=collate_images)

    def flush():
        nonlocal buffer, smaps, part
        if buffer:
            pd.DataFrame(buffer).to_csv(out / f'part_{part:05d}.csv', index=False)
            np.savez_compressed(out / f'smaps_{part:05d}.npz', **smaps)
            part += 1; buffer, smaps = [], {}
    for images, labels, indices, metas in loader:
        for x, y, ix, meta in zip(images, labels, indices.tolist(), metas):
            with amp(cfg, device):
                s, g, hw = model(x[None].to(device))
            s = torch.nan_to_num(s, nan=0.0, posinf=30.0, neginf=-30.0)
            row = todo.iloc[ix]
            z = float(image_logit(s, g, cfg)[0])
            loc = {}
            if cfg.get('head_mode') == 'gap_pix' and int(y) == 1 and str(row.branch).endswith('origBG'):
                loc = localization_metrics(s[0].reshape(hw).float().cpu().numpy(), row, meta, cfg)
            zw = windowed_lse(s[0].reshape(hw), cfg['lse_r'], k)
            buffer.append(dict(sample_id=row.sample_id, coco_id=row.coco_id, branch=row.branch, label=int(y),
                               z=z, prob_fake=1 / (1 + math.exp(-z)), z_window=zw,
                               prob_fake_window=1 / (1 + math.exp(-zw)), **meta,
                               **patch_score_stats(s[0], hw, cfg['lse_r'], meta.get('pad_right', 0), meta.get('pad_bottom', 0)),
                               **loc))
            smaps[row.sample_id.replace(':', '__')] = s[0].reshape(hw).cpu().numpy().astype(np.float16)
        if len(buffer) >= cfg['eval_save_every']:
            flush(); log(f'[eval_bfree] {part * cfg["eval_save_every"]:,}/{len(todo):,} new images')
        if elapsed_hours() > cfg['time_budget_hours']:
            flush(); log('[eval_bfree] time budget reached; re-run with resume_from to continue'); return False
    flush()
    all_preds = pd.concat([pd.read_csv(p) for p in sorted(out.glob('part_*.csv'))], ignore_index=True)
    all_preds['run'], all_preds['checkpoint_epoch'] = cfg['run_name'], epoch
    all_preds.to_csv(out / 'predictions_bfree.csv', index=False)
    # mỗi nhánh fake được so với cùng tập ảnh thật, sau đó lấy trung bình (macro)
    rows = []
    real = all_preds[all_preds.branch == 'real']
    for b in BFREE_FAKE_BRANCHES:
        f = pd.concat([real, all_preds[all_preds.branch == b]])
        for pool, col in (('lse_full', 'prob_fake'), ('lse_window', 'prob_fake_window'),
                          ('lse_inner', 'prob_fake_inner'), ('lse_nopad', 'prob_fake_nopad')):
            if col not in f or f[col].isna().any():
                continue
            y, p = f.label.to_numpy(), f[col].to_numpy()
            rows.append(dict(run=cfg['run_name'], branch=b, pooling=pool, **metric(y, p, cfg['threshold']),
                             **threshold_metrics(y, p)))
    m = pd.DataFrame(rows)
    macro = m.groupby('pooling')[['auc', 'ap', 'balanced_accuracy', 'fake_recall', 'real_recall']].mean().reset_index()
    macro['branch'] = 'macro'
    pd.concat([m, macro], ignore_index=True).to_csv(out / 'metrics_bfree.csv', index=False)
    log('[eval_bfree] done\n' + macro.to_string(index=False))
    return True
