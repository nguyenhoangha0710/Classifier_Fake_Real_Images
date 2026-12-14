# Các chỉ số phụ: thống kê điểm patch, định vị trên mask B-Free, ngưỡng / TPR@FPR / ECE.


def _lse_on_subgrid(grid, r, rows, cols):
    sub = grid[:rows, :cols].reshape(1, -1)
    return float(lse_pool(sub, r)[0]) if sub.numel() else float('nan')


def patch_score_stats(s_row, hw, r, pad_right=0, pad_bottom=0):
    """Thống kê bản đồ điểm patch của một ảnh.

    z_inner bỏ hàng và cột patch cuối, z_nopad chỉ bỏ hàng/cột có pad. Hai cột này dùng để kiểm tra
    mô hình có dựa vào mép ảnh (chỗ pad) để đoán hay không.
    """
    s = s_row.float()
    h, w = hw
    p = torch.softmax(r * s, 0)
    k = max(1, int(round(0.05 * s.numel())))
    am = int(torch.argmax(s))
    grid = s.reshape(h, w)
    z_inner = _lse_on_subgrid(grid, r, h - 1, w - 1) if h > 1 and w > 1 else float('nan')
    z_nopad = _lse_on_subgrid(grid, r, h - int(pad_bottom > 0), w - int(pad_right > 0))
    inner = grid[:max(h - 1, 1), :max(w - 1, 1)].reshape(-1)
    ai = int(torch.argmax(inner))
    return dict(s_max=float(s.max()), s_mean=float(s.mean()), s_top5pct_mean=float(s.topk(k).values.mean()),
                argmax_row=am // w, argmax_col=am % w,
                w_entropy=float(-(p * torch.log(p.clamp_min(1e-12))).sum()),
                frac_patch_gt05=float((s > 0).float().mean()),
                z_inner=z_inner, prob_fake_inner=1 / (1 + math.exp(-z_inner)) if z_inner == z_inner else float('nan'),
                z_nopad=z_nopad, prob_fake_nopad=1 / (1 + math.exp(-z_nopad)),
                argmax_inner_row=ai // max(w - 1, 1), argmax_inner_col=ai % max(w - 1, 1),
                lastcol_mean=float(grid[:, -1].mean()), interior_mean=float(inner.mean()))


def localization_metrics(smap, row, meta, cfg):
    """Đánh giá định vị trên ảnh giả origBG: AUC patch (trong mask vs nền thật) và IoU ở ngưỡng s > 0."""
    mask_path = bfree_mask_path(row.path, row.coco_id) if 'path' in row else None
    if mask_path is None:
        return dict(loc_mask_found=0)
    with Image.open(mask_path) as m:
        in_mask = np.asarray(m.convert('L')) > 127
    frac = patch_mask_fraction(in_mask, cfg)
    pos, neg = frac >= 0.5, frac == 0
    out = dict(loc_mask_found=1, loc_mask_frac=float(in_mask.mean()), loc_s_in=float(smap[pos].mean()) if pos.any() else float('nan'),
               loc_s_bg=float(smap[neg].mean()) if neg.any() else float('nan'))
    if pos.any() and neg.any():
        out['loc_auc'] = float(roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[smap[pos], smap[neg]]))
        pred = smap > 0
        out['loc_iou'] = float((pred & pos).sum() / max(1, (pred | pos)[pos | neg].sum()))
    return out


def threshold_metrics(y, p):
    """Ngưỡng cho BA tốt nhất, TPR tại FPR 1% / 5% và ECE (15 bin)."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    best = int(np.argmax(tpr - fpr))
    out = dict(best_ba_threshold=float(thr[best]), best_ba=float((tpr[best] + 1 - fpr[best]) / 2))
    for target in (0.01, 0.05):
        ok = fpr <= target
        out[f'tpr_at_fpr{int(target * 100)}'] = float(tpr[ok].max()) if ok.any() else 0.0
    bins = np.linspace(0, 1, 16)
    idx = np.clip(np.digitize(p, bins) - 1, 0, 14)
    ece = 0.0
    for b in range(15):
        sel = idx == b
        if sel.any():
            ece += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    out['ece'] = float(ece)
    return out
