# Đọc ảnh, các phép biến đổi lúc test và nhãn patch từ mask B-Free.


def test_case_spec(name):
    """Đổi tên case test (vd 'all_jpeg90', 'resize_square256') thành tham số biến đổi.

    Danh sách case giống evaluator của GSD để bảng kết quả so được trực tiếp.
    """
    fixed = {'native': dict(kind='native'), 'png_roundtrip': dict(kind='png'),
             'blur_sigma1': dict(kind='blur', sigma=1.), 'blur_sigma2': dict(kind='blur', sigma=2.),
             'resize256_jpeg96': dict(kind='resize_jpeg', side=256, quality=96),
             'resize_long560': dict(kind='resize_long', side=560)}
    if name in fixed:
        return fixed[name]
    for prefix, kind in [('fake_jpeg', 'fake_jpeg'), ('all_jpeg', 'all_jpeg'), ('resize_square', 'resize_square')]:
        if name.startswith(prefix) and name[len(prefix):].isdigit():
            value = int(name[len(prefix):])
            if kind in ('fake_jpeg', 'all_jpeg') and 1 <= value <= 100:
                return dict(kind=kind, quality=value)
            if kind == 'resize_square' and value in (224, 256, 336, 512, 560):
                return dict(kind=kind, side=value)
    raise ValueError(f'Unsupported case: {name}')


def apply_test_case(image, label, spec, cfg):
    kind = spec['kind']
    if kind == 'png':
        buf = io.BytesIO(); image.save(buf, format='PNG'); buf.seek(0)
        with Image.open(buf) as decoded:
            image = decoded.convert('RGB').copy()
    elif kind in ('all_jpeg', 'fake_jpeg'):
        # fake_jpeg: chỉ nén ảnh giả, dùng để đo mô hình có học lối tắt "JPEG = ảnh thật" hay không
        if kind == 'all_jpeg' or label == 1:
            image = jpeg(image, spec['quality'], cfg['jpeg_subsampling'])
    elif kind == 'blur':
        image = image.filter(ImageFilter.GaussianBlur(spec['sigma']))
    elif kind in ('resize_square', 'resize_jpeg'):
        image = image.resize((spec['side'], spec['side']), Image.Resampling.BICUBIC)
        if kind == 'resize_jpeg':
            image = jpeg(image, spec['quality'], cfg['jpeg_subsampling'])
    elif kind == 'resize_long':
        w, h = image.size
        ratio = min(1., spec['side'] / max(w, h))
        image = image.resize((max(1, round(w * ratio)), max(1, round(h * ratio))), Image.Resampling.BICUBIC)
    elif kind != 'native':
        raise ValueError(kind)
    return image


# bảng lượng tử hoá độ sáng chuẩn của libjpeg (quality 50)
_JPEG_LUMA_TABLE = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]


def estimate_jpeg_quality(im):
    # ước lượng quality từ bảng lượng tử của file JPEG, ảnh PNG trả về nan
    tables = getattr(im, 'quantization', None)
    if not tables or 0 not in tables:
        return float('nan')
    scale = 100.0 * sum(tables[0]) / sum(_JPEG_LUMA_TABLE)
    q = (200.0 - scale) / 2.0 if scale <= 100 else 5000.0 / scale
    return float(min(100.0, max(1.0, q)))


def patch_grid_geometry(width, height, cfg):
    """Center crop tối đa 560 như GSD, rồi pad phải/dưới cho chia hết kích thước patch."""
    g = input_geometry(width, height, cfg)
    p = backbone_spec(cfg)['patch']
    cw, ch = g['crop_width'], g['crop_height']
    pw, ph = -(-cw // p) * p, -(-ch // p) * p
    return dict(crop_left=g['crop_left'], crop_top=g['crop_top'], crop_w=cw, crop_h=ch,
                pad_right=pw - cw, pad_bottom=ph - ch, grid_h=ph // p, grid_w=pw // p,
                n_tokens=(pw // p) * (ph // p))


def image_to_tensor(image, cfg):
    geom = patch_grid_geometry(*image.size, cfg)
    image = image.crop((geom['crop_left'], geom['crop_top'],
                        geom['crop_left'] + geom['crop_w'], geom['crop_top'] + geom['crop_h']))
    x = torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).permute(2, 0, 1) / 255.0
    # pad kiểu replicate (lặp lại mép ảnh) thay vì pad 0 để không tạo viền đen
    x = F.pad(x[None], (0, geom['pad_right'], 0, geom['pad_bottom']), mode='replicate')[0]
    spec = backbone_spec(cfg)
    x = (x - x.new_tensor(spec['mean'])[:, None, None]) / x.new_tensor(spec['std'])[:, None, None]
    return x, geom


class TinyImageDataset(Dataset):
    """Ảnh Tiny-GenImage (hoặc B-Free valid khi mode='bfree').

    mode: 'train', 'val_native', 'val_processed', 'test' hoặc 'bfree'. Ảnh khác kích thước nhau
    nên mỗi phần tử trả về một tensor riêng, không gộp thành batch.
    """

    def __init__(self, frame, cfg, seed, mode, epoch=0, case='native'):
        self.rows = frame.to_dict('records')
        self.cfg, self.seed, self.mode, self.epoch, self.case = cfg, seed, mode, epoch, case
        self.spec = test_case_spec(case) if mode == 'test' else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row, cfg = self.rows[i], self.cfg
        with Image.open(row['path']) as im:
            qf = estimate_jpeg_quality(im) if self.mode in ('test', 'bfree') else float('nan')
            fmt = im.format
            image = im.convert('RGB')
        meta = dict(orig_w=image.width, orig_h=image.height, orig_format=fmt, orig_jpeg_qf_est=qf)
        if self.mode in ('train', 'val_processed'):
            # blur / JPEG ngẫu nhiên nhưng cố định theo (ảnh, seed, epoch), giống GSD-aug
            params = processing_parameters(row['sample_id'], cfg, self.seed,
                                           train=self.mode == 'train', epoch=self.epoch)
            image = apply_processing(image, params, cfg)
            meta.update(params)
        elif self.mode == 'test':
            image = apply_test_case(image, int(row['label']), self.spec, cfg)
        x, geom = image_to_tensor(image, cfg)
        meta.update(geom)
        meta.update(offset_mod8_x=geom['crop_left'] % 8, offset_mod8_y=geom['crop_top'] % 8,
                    offset_mod16_x=geom['crop_left'] % 16, offset_mod16_y=geom['crop_top'] % 16)
        return x, int(row['label']), i, meta


def collate_images(items):
    x, y, i, m = zip(*items)
    return list(x), torch.tensor(y, dtype=torch.long), torch.tensor(i, dtype=torch.long), list(m)


def make_tiny_loader(frame, cfg, seed, mode, epoch=0, case='native', batches=None):
    ds = TinyImageDataset(frame, cfg, seed, mode, epoch, case)
    kw = dict(num_workers=cfg['num_workers'], collate_fn=collate_images, pin_memory=True,
              persistent_workers=False)
    if batches is not None:
        return DataLoader(ds, batch_sampler=batches, **kw)
    return DataLoader(ds, batch_size=cfg['test_batch'], shuffle=False, **kw)


def epoch_batches(n, cfg, seed, epoch):
    # cùng thứ tự với DataLoader(shuffle=True) của GSD, generator seed = seed + epoch
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch)).tolist()
    b = cfg['train_batch']
    return [perm[i:i + b] for i in range(0, n, b)]


def bfree_mask_path(image_path, coco_id):
    # mask chính thức của B-Free nằm ở <root>/mask/mask/<id>.png
    image_path = Path(image_path)
    for base in (image_path.parents[2], image_path.parents[1]):
        for sub in ('mask/mask', 'mask'):
            p = base / sub / f'{coco_id}.png'
            if p.is_file():
                return p
    return None


def patch_mask_fraction(mask_bool, cfg):
    """Tỉ lệ pixel thuộc mask trong từng patch (cùng crop/pad với ảnh). Patch có pad thì gán -1."""
    H, W = mask_bool.shape
    g = patch_grid_geometry(W, H, cfg)
    a = mask_bool[g['crop_top']:g['crop_top'] + g['crop_h'], g['crop_left']:g['crop_left'] + g['crop_w']].astype(np.float32)
    P, gh, gw = backbone_spec(cfg)['patch'], g['grid_h'], g['grid_w']
    full = np.zeros((gh * P, gw * P), np.float32); valid = np.zeros_like(full)
    full[:g['crop_h'], :g['crop_w']] = a; valid[:g['crop_h'], :g['crop_w']] = 1
    inside = full.reshape(gh, P, gw, P).sum((1, 3)); n = valid.reshape(gh, P, gw, P).sum((1, 3))
    frac = inside / np.maximum(n, 1)
    frac[n < P * P] = -1.0
    return frac


def patch_targets(frac, label, pos_min=0.5):
    """Nhãn patch cho L_pix.

    Ảnh thật: mọi patch = 0. Ảnh giả: patch có >= pos_min diện tích trong mask = 1, patch nằm
    hoàn toàn ngoài mask (nền gốc) = 0, patch ở mép mask = -1 (bỏ qua khi tính loss).
    """
    t = np.full(frac.shape, -1, np.int8)
    if int(label) == 0:
        t[frac >= 0] = 0
    else:
        t[frac >= pos_min] = 1
        t[frac == 0] = 0
    return t
