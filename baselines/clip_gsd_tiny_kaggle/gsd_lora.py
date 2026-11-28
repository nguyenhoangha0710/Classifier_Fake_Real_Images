"""GSD-P2 with LoRA instead of full fine-tuning (G1), optionally + per-patch L_pix (G2).

Appended AFTER runtime.py, runtime_raw_all7.py, manifest_reuse.py, runtime_aug_all7.py, bfree_data.py and
bfree_train.py. Data, split, pairing, blur/JPEG, crop560/pad14, GSD basis (anchor = pretrained CLIP), image head
Linear(d, 2) on mean(post-LN patch tokens), CE loss, validation and early stopping are the GSD-P2 code.
Only differences:
  * finetune='lora': CLIP vision weights frozen; LoRA r=8 on q/k/v/out_proj, fc1, fc2 of the 24 blocks
    (same targets as A2-CLIP). The anchor used for the GSD basis stays the untouched pretrained CLIP.
  * lambda_pix > 0 (G2): pix_head = Linear(d, 1) on every post-LN patch token, BCE against the official
    B-Free mask (mask/mask/<id>.png), class-balanced over the logical batch, exactly like A2-pix:
    real image -> all patches 0; fake patch with >= pix_pos_min of its pixels in the mask -> 1;
    patch fully outside the mask -> 0; other patches ignored.
Saved checkpoints (best.pt / checkpoint_veN.pt) hold LoRA MERGED into the CLIP weights (W + s.B.A), so
payload['model'] has exactly the GSD-P2 keys and the existing GSD evaluators / heatmap notebook load it with
strict=True. pix_head is stored separately in payload['pix_head'].
"""

BFREE_TRAIN_DEFAULTS.update(
    finetune='full',            # 'full' = GSD-P2; 'lora' = G1 / G2
    lora_rank=8, lora_alpha=8.0,
    lambda_pix=0.0,             # 0 = G1 (CE only); 1.0 = G2 (CE + L_pix)
    pix_pos_min=0.5, pix_mask_source='bfree_mask',   # 'bfree_mask' (official) | 'diff' (|fake - real| > 8)
)
GSD_LORA_TARGETS = ('q_proj', 'k_proj', 'v_proj', 'out_proj', 'fc1', 'fc2')
GSD_LORA_VERSION = 'gsd_lora_v1'


class GsdLoRALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = float(alpha) / float(r)

    in_features = property(lambda self: self.base.in_features)
    out_features = property(lambda self: self.base.out_features)
    weight = property(lambda self: self.base.weight)
    bias = property(lambda self: self.base.bias)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale

    def merged_weight(self):
        return (self.base.weight.float() + self.scale * (self.lora_B.float() @ self.lora_A.float())).to(
            self.base.weight.dtype)


class GsdLoraDetector(NativeDetector):
    """NativeDetector (GSD-P2 forward, unchanged math) that also exposes per-patch logits for L_pix."""

    def forward(self, x, bases=None):
        h = self.vision.pre_layrnorm(self.vision.embeddings(x, interpolate_pos_encoding=True))
        for l, block in enumerate(self.vision.encoder.layers):
            if str(l) in self.gsd:
                h = self.gsd[str(l)](h, bases[l])

            def apply(t, layer=block):
                return layer(t, attention_mask=None, causal_attention_mask=None)[0]
            h = checkpoint(apply, h, use_reentrant=False) if self.training and self.cfg['gradient_checkpointing'] else apply(h)
        t = self.vision.post_layernorm(h)[:, 1:]
        if getattr(self, 'pix_head', None) is not None:
            self.last_patch = self.pix_head(t).squeeze(-1).float()
            self.last_grid = (x.shape[-2] // 14, x.shape[-1] // 14)
        return self.head(t.mean(1))


def build_gsd_lora_models(cfg, device, gsd):
    pretrained = CLIPVisionModel.from_pretrained(cfg['model_id'], local_files_only=cfg['local_files_only'],
                                                 attn_implementation=cfg['attention'])
    v = pretrained.vision_model
    if (v.config.hidden_size, v.config.patch_size) != (1024, 14):
        raise ValueError('GSD-LoRA requires CLIP ViT-L/14')
    anchor = copy.deepcopy(v).requires_grad_(False).eval() if gsd else None   # pretrained, never LoRA'd
    model = GsdLoraDetector(v, cfg, gsd)
    model.plain_keys = sorted(model.state_dict())        # exactly the GSD-P2 checkpoint keys
    if cfg['finetune'] == 'lora':
        model.vision.requires_grad_(False)
        targets = [(parent, name, child) for parent in model.vision.encoder.modules()
                   for name, child in parent.named_children()
                   if name in GSD_LORA_TARGETS and isinstance(child, nn.Linear)]
        for parent, name, child in targets:
            setattr(parent, name, GsdLoRALinear(child, cfg['lora_rank'], cfg['lora_alpha']))
        if len(targets) != 24 * 6:
            raise RuntimeError(f'LoRA injected into {len(targets)} layers, expected 144')
    model.pix_head = nn.Linear(v.config.hidden_size, 1) if cfg['lambda_pix'] > 0 else None
    model = model.to(device)
    if anchor is not None:
        anchor = anchor.to(device)
        if device.type == 'cuda' and cfg['precision'] != 'fp32':
            anchor.to(dtype=torch.float16 if cfg['precision'] == 'fp16' else torch.bfloat16)
    groups = dict(vision=sum(p.numel() for p in model.vision.parameters() if p.requires_grad),
                  head=sum(p.numel() for p in model.head.parameters()),
                  gsd=sum(p.numel() for p in model.gsd.parameters()),
                  pix_head=sum(p.numel() for p in model.pix_head.parameters()) if model.pix_head is not None else 0)
    print(f"[model] finetune={cfg['finetune']} lora_rank={cfg['lora_rank']} lambda_pix={cfg['lambda_pix']} "
          f"trainable={sum(groups.values()):,} {groups}", flush=True)
    return model, anchor


def merged_plain_state(model):
    """state_dict with LoRA merged into the CLIP weights and without pix_head -> GSD-P2 key set."""
    lora = {n: m for n, m in model.named_modules() if isinstance(m, GsdLoRALinear)}
    out = {}
    for k, v in model.state_dict().items():
        if k.startswith('pix_head.'):
            continue
        mod, _, leaf = k.rpartition('.')
        if mod.endswith('.base') and mod[:-5] in lora:
            name = mod[:-5]
            out[f'{name}.{leaf}'] = (lora[name].merged_weight() if leaf == 'weight' else v).detach().to('cpu')
        elif leaf in ('lora_A', 'lora_B') and mod in lora:
            continue
        else:
            out[k] = v.detach().to('cpu')
    if sorted(out) != model.plain_keys:
        extra, missing = set(out) - set(model.plain_keys), set(model.plain_keys) - set(out)
        raise RuntimeError(f'Merged state differs from GSD-P2 keys: extra={sorted(extra)[:5]} missing={sorted(missing)[:5]}')
    return out


def evaluator_payload(model, cfg, signature, ve, summaries, val_loss, images_seen):
    """GSD-P2 payload format; LoRA merged so the existing evaluators load it with strict=True."""
    config = dict(cfg)
    config['eval_compat_config'] = eval_compat_config(cfg)
    payload = dict(model=merged_plain_state(model), epoch=int(ve), virtual_epoch=int(ve) + 1, signature=signature,
                   config=config, protocol=BFREE_TRAIN_PROTOCOL, validation=summaries, val_loss=float(val_loss),
                   images_seen=int(images_seen), gsd_lora=GSD_LORA_VERSION)
    if getattr(model, 'pix_head', None) is not None:
        payload['pix_head'] = {k: v.detach().to('cpu') for k, v in model.pix_head.state_dict().items()}
    return payload


# ----------------------------------------------------------------------------- L_pix targets (G2)
def gsd_mask_path(image_path, coco_id):
    image_path = Path(image_path)
    for base in (image_path.parents[2], image_path.parents[1]):
        for sub in ('mask/mask', 'mask'):
            p = base / sub / f'{coco_id}.png'
            if p.is_file():
                return p
    return None


def gsd_patch_targets(mask, pos_min, patch=14):
    """mask: bool (H, W) of the 512 image. Grid of the replicate-padded input (518 -> 37x37 cells of 14 px).
    Fraction is over the real (non-pad) pixels of each cell. Returns int8: 1 / 0 / -1 (ignore)."""
    h, w = mask.shape
    gh, gw = -(-h // patch), -(-w // patch)
    m = np.zeros((gh * patch, gw * patch), np.float32)
    valid = np.zeros_like(m)
    m[:h, :w] = mask
    valid[:h, :w] = 1
    msum = m.reshape(gh, patch, gw, patch).sum((1, 3))
    vsum = valid.reshape(gh, patch, gw, patch).sum((1, 3))
    frac = msum / np.maximum(vsum, 1)
    t = np.full((gh, gw), -1, np.int8)
    t[(frac >= pos_min) & (vsum > 0)] = 1
    t[(msum == 0) & (vsum > 0)] = 0
    return t.reshape(-1)


def gsd_pix_targets(rows, indices, cfg):
    """Per-image patch targets for one logical batch (rows interleave real/fake of one COCO ID)."""
    out = []
    for i in indices:
        row = rows[i]
        with Image.open(row['path']) as im:
            w, h = im.size
        if (h, w) != (cfg['image_side'], cfg['image_side']):
            raise ValueError(f"L_pix expects {cfg['image_side']}px B-Free images (no crop): {row['path']} is {w}x{h}")
        if int(row['label']) == 0:
            out.append(gsd_patch_targets(np.zeros((h, w), bool), cfg['pix_pos_min']) * 0)   # pad cells too: real = 0
            continue
        mp = gsd_mask_path(row['path'], row['coco_id']) if cfg['pix_mask_source'] == 'bfree_mask' else None
        if mp is not None:
            with Image.open(mp) as m:
                mb = np.asarray(m.convert('L')) > 127
        else:
            if cfg['pix_mask_source'] == 'bfree_mask':
                raise FileNotFoundError(f"No official B-Free mask for {row['coco_id']} (mask/mask/<id>.png)")
            real = rows[i - 1]
            if real['coco_id'] != row['coco_id'] or int(real['label']) != 0:
                raise RuntimeError('pair order broken: cannot find the real image of a fake row')
            with Image.open(real['path']) as a, Image.open(row['path']) as b:
                ra, fb = np.asarray(a.convert('RGB'), np.int16), np.asarray(b.convert('RGB'), np.int16)
            mb = np.abs(ra - fb).max(-1) > cfg['mask_diff_threshold']
        if mb.shape != (h, w):
            raise ValueError(f"mask {mb.shape} != image {(h, w)} for {row['coco_id']}")
        out.append(gsd_patch_targets(mb, cfg['pix_pos_min']))
    return out


def gsd_pix_loss(patch_logits, targets, n_pos, n_neg, device):
    """Class-balanced BCE: 0.5 * mean over fake patches + 0.5 * mean over real patches of the logical batch."""
    loss = patch_logits.sum() * 0.0
    for s, t in zip(patch_logits, targets):
        t = torch.as_tensor(t, device=device).long()
        if t.numel() != s.numel():
            raise RuntimeError(f'pix target {t.numel()} != patch logits {s.numel()}')
        loss = loss + F.softplus(-s[t == 1]).sum() / (2 * n_pos) + F.softplus(s[t == 0]).sum() / (2 * n_neg)
    return loss


def seed_audit_from_gsd(cfg, gsd_output_dir):
    """Copy GSD-P2's audit so prepare_bfree_data() reuses it (it re-checks list MD5, branch, rule, IDs)."""
    if not gsd_output_dir or cfg.get('smoke'):
        return None
    src, out = Path(gsd_output_dir), Path(cfg['output_root'])
    if not (src / 'audit_train.csv').is_file():
        print(f'[audit] GSD-P2 output not found at {src} -> full audit (~40 min)', flush=True)
        return None
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'audit_train.csv').is_file():
        for name in ('audit_train.csv', 'audit_meta.json', 'audit_valid.csv'):
            if (src / name).is_file():
                shutil.copyfile(src / name, out / name)
        print(f'[audit] copied GSD-P2 audit files from {src}', flush=True)
    return str(src)


def validate_gsd_lora_config(cfg):
    if cfg['finetune'] not in ('full', 'lora'):
        raise ValueError("finetune must be 'full' or 'lora'")
    if cfg['lambda_pix'] < 0 or cfg['pix_mask_source'] not in ('bfree_mask', 'diff'):
        raise ValueError('bad lambda_pix / pix_mask_source')
    if cfg['lambda_pix'] > 0 and cfg['micro_batch'] != 1:
        raise ValueError('L_pix path expects micro_batch=1 (GSD-P2 default)')
