# Cấu hình mặc định và vài hàm dùng chung.
# Các file trong a2pix được nối thành một script sau code GSD (xem build_notebooks.py),
# nên không import lẫn nhau. Path, torch, np, pd... lấy từ phần code GSD.
import os
import sys
import time
import shutil
import traceback

TINY_PROTOCOL_VERSION = 'capd_tn1_v1'   # giữ nguyên chuỗi cũ để resume được các run đã chạy
TINY_TEST_CASES = ['native', 'png_roundtrip', 'fake_jpeg96', 'all_jpeg96', 'all_jpeg90', 'all_jpeg80',
                   'resize_square256', 'resize_square560', 'blur_sigma1', 'resize256_jpeg96']

# tên backbone -> (hàm dựng trong dinov3.hub.backbones, số chiều token, số block)
DINOV3_VARIANTS = {'dinov3': ('dinov3_vitl16', 1024, 24),
                   'dinov3_b': ('dinov3_vitb16', 768, 12),
                   'dinov3_s': ('dinov3_vits16', 384, 12)}


def dinov3_weight_prefix(backbone):
    return f'{DINOV3_VARIANTS[backbone][0]}_pretrain_lvd1689m'


# Cấu hình cho thí nghiệm trên Tiny-GenImage. Phần dữ liệu / augmentation / validation lấy nguyên
# DEFAULT_CONFIG của GSD-aug để hai bên so sánh công bằng.
TINY_DEFAULTS = dict(DEFAULT_CONFIG)
TINY_DEFAULTS.update(
    run_name='r1_clip', backbone='clip', modes=['train'],
    output_root='/kaggle/working/capd_tn1', resume_from=None,
    data_mode='reuse_manifests', input_root='/kaggle/input', dataset_root=None,
    manifest_root='/kaggle/input/datasets/hadinho0710/mainfest-train-genimage',
    seeds=[42], train_generators=GENS7, expected_generators=GENS7, validation_fraction=0.1,
    input_mode='center_crop_max_edge_pad14', crop_max_side=560,
    jpeg_probability=0.5, jpeg_train_quality=[75, 100], jpeg_subsampling=0,
    blur_probability=0.5, blur_sigma=[0.0, 2.0], horizontal_flip_probability=0.0,
    validation_processing_seed=42, validation_monitor=VALIDATION_MONITOR,
    epochs=50, early_stopping=True, patience=3, min_delta=0.001,
    train_batch=8, test_batch=8, micro_batch=1, num_workers=2,
    precision='fp16', gradient_checkpointing=True, threshold=0.5,
    clip_model_id='openai/clip-vit-large-patch14',
    dinov3_weights=None, dinov3_repo=None,
    lora_rank=8, lora_alpha=8.0, head_hidden=256, lse_r=5.0,
    # head_mode: 'gap_pix' = A2-pix (mô hình chính), 'gap' = A2, 'gap_frozen' = A1,
    # 'patch' = CAPD, 'patch_nogap' = C3, 'patch_frozen' = A3
    head_mode='patch',
    lambda_neg=0.5, lambda_gap_max=0.5, gap_warmup_steps=315,
    frozen_backbone=False,
    lora_last_n=0,   # 0: LoRA ở mọi block, n > 0: chỉ n block cuối
    lr_lora=1e-4, lr_head=1e-3, weight_decay=0.01, betas=[0.9, 0.999], eps=1e-8,
    warmup_steps=500, grad_clip=None,
    time_budget_hours=11.0, save_every_steps=250, log_every_steps=10, max_nonfinite=50,
    eval_cases=list(TINY_TEST_CASES), eval_after_train=['native'], save_smap_per_case=200,
    eval_save_every=500, bfree_root=None, bfree_max_ids=None,
    smoke=False, smoke_train_per_class=8, smoke_eval_per_class=4,
)
# Các key này đổi giữa các phiên Kaggle cũng không sao (đường dẫn, thời gian...), nên không đưa vào chữ ký run.
TINY_RESUME_SAFE_KEYS = {'modes', 'resume_from', 'num_workers', 'time_budget_hours', 'eval_cases',
                         'eval_after_train', 'save_smap_per_case', 'eval_save_every', 'bfree_root',
                         'bfree_max_ids', 'log_every_steps', 'save_every_steps', 'dataset_root',
                         'manifest_root', 'input_root', 'dinov3_weights', 'dinov3_repo', 'output_root'}
_START_TIME = time.monotonic()


def backbone_spec(cfg):
    """Kích thước patch và mean/std chuẩn hoá của từng backbone."""
    if cfg['backbone'] == 'clip':
        return dict(patch=14, mean=(.48145466, .4578275, .40821073), std=(.26862954, .26130258, .27577711))
    if cfg['backbone'] in DINOV3_VARIANTS:
        return dict(patch=16, mean=(.485, .456, .406), std=(.229, .224, .225))
    raise ValueError(f"backbone must be 'clip' or one of {sorted(DINOV3_VARIANTS)}, got {cfg['backbone']!r}")


def apply_head_mode(cfg):
    """Chỉnh các hệ số loss theo head_mode.

    Các biến thể dùng GAP (A1, A2, A2-pix) không có PatchHead nên tắt LSE, L_neg và L_gap.
    lse_r = 0 nghĩa là lấy trung bình điểm patch (xem lse_pool).
    """
    if cfg.get('head_mode', 'patch') not in ('patch', 'gap', 'patch_nogap', 'gap_frozen', 'patch_frozen', 'gap_pix'):
        raise ValueError("head_mode must be 'patch', 'gap', 'patch_nogap', 'gap_frozen', 'patch_frozen' or 'gap_pix'")
    if cfg.get('head_mode') in ('gap', 'gap_frozen', 'gap_pix'):
        cfg.update(lse_r=0.0, lambda_neg=0.0, lambda_gap_max=0.0, gap_warmup_steps=0)
    if cfg.get('head_mode') in ('gap_frozen', 'patch_frozen') or cfg.get('frozen_backbone'):
        # backbone đóng băng thì không cần gradient checkpointing
        cfg.update(gradient_checkpointing=False)
    if cfg.get('head_mode') == 'patch_nogap':
        cfg.update(lambda_gap_max=0.0, gap_warmup_steps=0)
    return cfg


def check_tiny_config(cfg):
    backbone_spec(cfg)
    bad = set(cfg) - set(TINY_DEFAULTS)
    if bad:
        raise ValueError(f'Unknown config keys: {sorted(bad)}')
    if cfg['input_mode'] != 'center_crop_max_edge_pad14' or cfg['crop_max_side'] != 560:
        raise ValueError('TN1 keeps the GSD-aug geometry: center crop <=560, pad to patch multiple')
    if (cfg['train_batch'], cfg['micro_batch']) != (8, 1):
        raise ValueError('TN1 keeps logical batch 8 / microbatch 1 like GSD-aug')
    if cfg['precision'] not in ('fp16', 'fp32'):
        raise ValueError('T4 has no bf16: precision must be fp16 or fp32')
    for m in cfg['modes']:
        if m not in ('train', 'eval_tiny', 'eval_bfree'):
            raise ValueError(f'Unknown mode {m}')
    for c in cfg['eval_cases'] + cfg['eval_after_train']:
        test_case_spec(c)
    if cfg['validation_monitor'] != VALIDATION_MONITOR:
        raise ValueError('Early stopping must use GSD-aug validation monitor')


def tiny_run_signature(cfg, train, val, tests):
    # resume chỉ hợp lệ khi config và các split y hệt lần trước
    stable = {k: v for k, v in cfg.items() if k not in TINY_RESUME_SAFE_KEYS and not (k == 'lora_last_n' and not v)}
    return digest(dict(config=stable, version=TINY_PROTOCOL_VERSION, train=train.sample_id.tolist(),
                       val=val.sample_id.tolist(), test=tests.sample_id.tolist()))


def elapsed_hours():
    return (time.monotonic() - _START_TIME) / 3600.0


def log(*args):
    print(f'[{time.strftime("%H:%M:%S")}]', *args, flush=True)


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    tmp.replace(path)


def save_atomic(path, obj):
    # ghi ra file tạm rồi đổi tên, tránh hỏng checkpoint khi Kaggle ngắt giữa chừng
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def append_csv_rows(path, rows):
    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(path, mode='a', header=not Path(path).exists(), index=False)


_SKIP_DIRS = ('nature', 'ai', 'train', 'val', '.git', '__pycache__')


def find_file(root, name, max_depth=9):
    """Tìm file trong /kaggle/input, bỏ qua các thư mục ảnh lớn cho nhanh.

    name có thể là tên file hoặc một hàm nhận tên file và trả về True/False.
    """
    root = Path(root)
    pending = [(root, 0)]
    hits = []
    while pending:
        folder, depth = pending.pop()
        try:
            items = list(folder.iterdir())
        except OSError:
            continue
        for item in items:
            if item.is_file() and (name(item.name) if callable(name) else item.name == name):
                hits.append(item)
            elif (item.is_dir() and depth < max_depth and item.name not in _SKIP_DIRS
                  and not item.name.startswith(('SD2.1_', 'COCO_real'))):
                pending.append((item, depth + 1))
    return sorted(hits)
