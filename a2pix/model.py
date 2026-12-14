# Mô hình: backbone (CLIP hoặc DINOv3) đóng băng + LoRA, phía sau là head phân loại / định vị.


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, với W giữ nguyên và chỉ train A, B."""

    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))   # B = 0 nên lúc đầu mô hình y như backbone gốc
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = float(alpha) / float(r)

    # một số chỗ trong backbone đọc thẳng các thuộc tính này của nn.Linear
    in_features = property(lambda self: self.base.in_features)
    out_features = property(lambda self: self.base.out_features)
    weight = property(lambda self: self.base.weight)
    bias = property(lambda self: self.base.bias)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale


def add_lora_layers(root, names, r, alpha):
    """Thay các nn.Linear có tên trong `names` bằng LoRALinear. Trả về số lớp đã thay."""
    targets = [(parent, name, child) for parent in root.modules()
               for name, child in parent.named_children()
               if name in names and isinstance(child, nn.Linear)]
    for parent, name, child in targets:
        setattr(parent, name, LoRALinear(child, r, alpha))
    return len(targets)


def locate_dinov3(cfg):
    """Tìm file weight DINOv3 và thư mục code (repo facebookresearch/dinov3) trong input Kaggle."""
    prefix = dinov3_weight_prefix(cfg['backbone'])
    weights = Path(cfg['dinov3_weights']) if cfg['dinov3_weights'] else None
    if weights is None:
        hits = find_file(cfg['input_root'], lambda n: n.startswith(prefix) and n.endswith('.pth'))
        if len(hits) != 1:
            raise FileNotFoundError(f'Need exactly one {prefix}*.pth under {cfg["input_root"]}; found '
                                    f'{list(map(str, hits))}. Add the private DINOv3 dataset as Input '
                                    'or set dinov3_weights.')
        weights = hits[0]
    if not weights.name.startswith(prefix):
        raise ValueError(f"backbone={cfg['backbone']} needs a {prefix}*.pth checkpoint, got {weights.name}")
    repo = Path(cfg['dinov3_repo']) if cfg['dinov3_repo'] else None
    if repo is None:
        hits = [p.parent.parent.parent for p in find_file(cfg['input_root'], 'backbones.py')
                if p.parent.name == 'hub' and p.parent.parent.name == 'dinov3']
        repo = hits[0] if hits else None
    if repo is None:
        # không có trong input thì clone (notebook phải bật Internet)
        repo = Path('/kaggle/working/dinov3_repo')
        if not (repo / 'dinov3/hub/backbones.py').is_file():
            log('[dinov3] repo not in inputs -> git clone (needs Internet)')
            import subprocess
            subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/facebookresearch/dinov3',
                            str(repo)], check=True)
    return weights, repo


class ClipBackbone(nn.Module):
    """CLIP ViT-L/14 (cùng backbone với GSD). Trả về token patch, bỏ token CLS."""
    lora_names = ('q_proj', 'k_proj', 'v_proj', 'out_proj', 'fc1', 'fc2')

    def __init__(self, cfg):
        super().__init__()
        from transformers import CLIPVisionModel
        v = CLIPVisionModel.from_pretrained(cfg['clip_model_id'], attn_implementation='sdpa').vision_model
        if (v.config.hidden_size, v.config.patch_size, v.config.num_hidden_layers) != (1024, 14, 24):
            raise ValueError('Expected CLIP ViT-L/14')
        self.v = v.requires_grad_(False)
        self.ckpt = cfg['gradient_checkpointing']
        self.lora_root = self.v.encoder.layers
        self.expected_lora = 24 * 6
        self.dim = 1024

    def forward(self, x):
        h = self.v.pre_layrnorm(self.v.embeddings(x, interpolate_pos_encoding=True))
        for layer in self.v.encoder.layers:
            def fn(t, layer=layer):
                return layer(t, attention_mask=None, causal_attention_mask=None)[0]
            h = checkpoint(fn, h, use_reentrant=False) if self.ckpt and torch.is_grad_enabled() else fn(h)
        return self.v.post_layernorm(h)[:, 1:]


class Dinov3Backbone(nn.Module):
    """DINOv3 ViT-L/16 (hoặc ViT-B/16, ViT-S/16). Trả về token patch, bỏ CLS và 4 register token."""
    lora_names = ('qkv', 'proj', 'fc1', 'fc2')

    def __init__(self, cfg):
        super().__init__()
        weights, repo = locate_dinov3(cfg)
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        import dinov3.hub.backbones as hub
        ctor, dim, depth = DINOV3_VARIANTS[cfg['backbone']]
        m = getattr(hub, ctor)(pretrained=False)
        state = torch.load(weights, map_location='cpu', weights_only=True)
        m.load_state_dict(state, strict=True)
        if (int(m.embed_dim), len(m.blocks)) != (dim, depth):
            raise ValueError(f'{ctor}: embed_dim/depth {(m.embed_dim, len(m.blocks))} != {(dim, depth)}')
        self.m = m.requires_grad_(False)
        self.dim = dim
        self.prefix = 1 + int(m.n_storage_tokens)
        self.ckpt = cfg['gradient_checkpointing']
        self.lora_root = self.m.blocks
        self.expected_lora = depth * 4
        self.depth = depth
        self.grad_from = 0   # các block trước grad_from chạy dưới no_grad (dùng khi chỉ gắn LoRA ở n block cuối)
        self.weights_path, self.repo_path = str(weights), str(repo)

    def forward(self, x):
        m = self.m
        t, (H, W) = m.prepare_tokens_with_masks(x, None)
        rope = m.rope_embed(H=H, W=W) if m.rope_embed is not None else None
        for i, blk in enumerate(m.blocks):
            def fn(a, blk=blk):
                return blk(a, rope)
            if i < self.grad_from:
                with torch.no_grad():
                    t = fn(t)
                continue
            t = checkpoint(fn, t, use_reentrant=False) if self.ckpt and torch.is_grad_enabled() else fn(t)
        return m.norm(t[:, self.prefix:])


class FakeImageDetector(nn.Module):
    """Backbone + LoRA và các kiểu head dùng trong báo cáo (chọn bằng cfg['head_mode']).

    forward trả về (s, g, (h, w)):
      s: điểm từng patch, shape [B, h*w] (dùng để vẽ heatmap / định vị)
      g: logit cả ảnh từ nhánh GAP -> Linear
    A2-pix ('gap_pix'): s = pix_head(token), g = gap_head(trung bình token). Hai head riêng,
    nhánh ảnh giữ nguyên như A2, nhánh patch được học thêm bằng L_pix.
    """

    def __init__(self, cfg):
        super().__init__()
        self.backbone = ClipBackbone(cfg) if cfg['backbone'] == 'clip' else Dinov3Backbone(cfg)
        self.head_mode = cfg.get('head_mode', 'patch')
        self.frozen = self.head_mode in ('gap_frozen', 'patch_frozen') or bool(cfg.get('frozen_backbone', False))
        last_n = int(cfg.get('lora_last_n') or 0)
        if not self.frozen:
            root, expected = self.backbone.lora_root, self.backbone.expected_lora
            if last_n:
                if not isinstance(self.backbone, Dinov3Backbone) or not 0 < last_n <= self.backbone.depth:
                    raise ValueError(f'lora_last_n={last_n} needs a DINOv3 backbone and 1..depth')
                depth = self.backbone.depth
                root = self.backbone.lora_root[depth - last_n:]
                expected = expected // depth * last_n
                self.backbone.grad_from = depth - last_n
            n = add_lora_layers(root, self.backbone.lora_names, cfg['lora_rank'], cfg['lora_alpha'])
            if n != expected:
                raise RuntimeError(f'LoRA injected into {n} layers, expected {expected}')
        self.lora_last_n = last_n
        self.patch = backbone_spec(cfg)['patch']
        d, hid = self.backbone.dim, cfg['head_hidden']
        if self.head_mode in ('patch', 'patch_nogap', 'patch_frozen'):
            # PatchHead của CAPD: LN -> DWConv 3x3 -> GELU -> conv 1x1 -> GELU -> conv 1x1
            self.norm = nn.LayerNorm(d)
            self.dw = nn.Conv2d(d, d, 3, padding=1, groups=d)
            self.pw1 = nn.Conv2d(d, hid, 1)
            self.pw2 = nn.Conv2d(hid, 1, 1)
            nn.init.zeros_(self.pw2.bias)
        if self.head_mode != 'patch_nogap':
            self.gap_head = nn.Linear(d, 1)
        if self.head_mode == 'gap_pix':
            self.pix_head = nn.Linear(d, 1)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()   # backbone luôn ở chế độ eval (không dropout)
        return self

    def lora_parameters(self):
        return [p for n, p in self.named_parameters() if p.requires_grad and 'lora_' in n]

    def head_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith('backbone.')]

    def forward(self, x):
        b, _, hh, ww = x.shape
        h, w = hh // self.patch, ww // self.patch
        if self.frozen:
            with torch.no_grad():
                tok = self.backbone(x)
            tok = tok.detach()
        else:
            tok = self.backbone(x)
        if tok.shape[1] != h * w:
            raise RuntimeError(f'patch tokens {tok.shape[1]} != grid {h}x{w}')
        if self.head_mode == 'gap_pix':
            s = self.pix_head(tok).squeeze(-1)
            g = self.gap_head(tok.mean(1)).squeeze(1)
            return s.float(), g.float(), (h, w)
        if self.head_mode in ('gap', 'gap_frozen'):
            # mean_i Linear(t_i) = Linear(GAP(t)), nên điểm patch ở đây chỉ để vẽ heatmap
            s = self.gap_head(tok).squeeze(-1)
            return s.float(), s.float().mean(1), (h, w)
        grid = self.norm(tok).transpose(1, 2).reshape(b, -1, h, w)
        s = self.pw2(F.gelu(self.pw1(F.gelu(self.dw(grid))))).flatten(1)
        if self.head_mode == 'patch_nogap':
            return s.float(), s.new_zeros(b, dtype=torch.float32), (h, w)
        g = self.gap_head(tok.mean(1)).squeeze(1)
        return s.float(), g.float(), (h, w)


def image_logit(s, g, cfg):
    """Logit cả ảnh: A2-pix dùng nhánh GAP, các biến thể còn lại gộp điểm patch bằng LSE."""
    return g if cfg.get('head_mode') == 'gap_pix' else lse_pool(s, cfg['lse_r'])


def lse_pool(s, r):
    # z = (logsumexp(r * s) - log N) / r. Khi r -> 0 thì thành trung bình nên r <= 0 lấy mean
    if r <= 0:
        return s.mean(1)
    return (torch.logsumexp(r * s, dim=1) - math.log(s.shape[1])) / r


def windowed_lse(smap, r, k):
    # LSE trên từng cửa sổ k x k (bước 2) rồi lấy max, dùng cho cột lse_window khi test B-Free
    h, w = smap.shape
    if h < k or w < k:
        return float(lse_pool(smap.reshape(1, -1), r)[0])
    win = smap[None, None].unfold(2, k, 2).unfold(3, k, 2).reshape(-1, k * k)
    return float(lse_pool(win, r).max())


def is_trainable_param(k):
    # Không dùng "'lora_' in k" vì backbone có thuộc tính lora_root trỏ vào các block,
    # khi đó cả weight backbone (1,2 GB) sẽ bị lưu vào checkpoint.
    return k.endswith(('.lora_A', '.lora_B')) or not k.startswith('backbone.')


def trainable_state(model):
    """Chỉ lưu LoRA + head, không lưu weight backbone."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if is_trainable_param(k)}
