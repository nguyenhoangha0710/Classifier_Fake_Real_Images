from __future__ import annotations

# Các hàm dữ liệu lấy từ code GSD (baselines/clip_gsd_tiny_kaggle): đọc manifest, chia split,
# augmentation, ghép cặp B-Free, các chỉ số đánh giá. Chỉ giữ những hàm A2-pix có dùng, để
# dữ liệu và cách đánh giá giống hệt GSD. Một số hàm được định nghĩa lại vài lần (bản sau bọc
# bản trước) vì GSD gồm nhiều runtime nối tiếp nhau; giữ nguyên thứ tự đó.
import copy
import gc
import hashlib
import io
import json
import math
import platform
import random
from pathlib import Path
import numpy as np
import pandas as pd
import PIL
from PIL import Image, ImageFilter, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix, average_precision_score
from transformers import CLIPVisionModel, CLIPVisionConfig
from tqdm.auto import tqdm
import time
from pathlib import Path, PurePosixPath
import re
import concurrent.futures
import os
from PIL import Image, ImageFilter
import shutil


DEFAULT_CONFIG = dict(
    dataset_root=None, input_root='/kaggle/input', output_root='/kaggle/working/clip_gsd_tiny',
    model_id='openai/clip-vit-large-patch14', local_files_only=False,
    seeds=[42], models=['clip_gsd'], epochs=50,
    early_stopping=True, patience=3, min_delta=0.001,
    train_batch=128, test_batch=512, micro_batch=2, anchor_micro_batch=8,
    lr=1e-6, head_lr=1e-6, modulation_lr=1e-6, weight_decay=0.01,
    betas=[0.9, 0.999], eps=1e-8, k=64, lambda_max=1., a_init=2., b_init=1.,
    validation_fraction=0.1, num_workers=2, gradient_checkpointing=True,
    precision='fp16', svd_driver='gesvdj', resume=True,
    jpeg_probability=0.5, jpeg_train_quality=[75, 100], jpeg_subsampling=0,
    blur_probability=0.5, blur_sigma=[0., 2.], horizontal_flip_probability=0.5,
    jpeg_eval_qualities=[96], size_control=256, threshold=0.5,
    pooling='patch_mean_post_ln', source_generator='sd15', strict_eight_generators=False,
    expected_generators=['sd15', 'adm', 'biggan', 'glide', 'midjourney', 'wukong', 'vqdm'],
    smoke=False, smoke_train_per_class=64, smoke_eval_per_class=4,
)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding='utf-8')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def canonical_generator(name):
    n = ''.join(c for c in name.lower() if c.isalnum())
    aliases = {'sd14': ('sd14', 'sdv14', 'sdv4', 'stablediffusionv14', 'stablediffusion14'),
               'sd15': ('sd15', 'sdv15', 'sdv5', 'stablediffusionv15', 'stablediffusion15'),
               'adm': ('adm', 'guided'), 'biggan': ('biggan',), 'glide': ('glide',),
               'midjourney': ('midjourney',), 'wukong': ('wukong',), 'vqdm': ('vqdm',)}
    matches = [key for key, values in aliases.items() if any(v in n for v in values)]
    return matches[0] if len(matches) == 1 else None


def find_root(cfg):
    if cfg['dataset_root']:
        return Path(cfg['dataset_root'])
    roots = set()
    for p in Path(cfg['input_root']).rglob('*'):
        if p.is_dir() and canonical_generator(p.name):
            if any((p / s).is_dir() for s in ('train', 'training')):
                roots.add(p.parent)
    if len(roots) != 1:
        raise ValueError(f'Set dataset_root explicitly. Candidate roots: {sorted(map(str, roots))}')
    return roots.pop()


def scan_dataset(cfg, out):
    root = find_root(cfg)
    rows, errors = [], []
    extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    for g in sorted(root.iterdir()):
        gen = canonical_generator(g.name)
        if not g.is_dir() or gen is None:
            continue
        for split, names in [('train', ['train', 'training']), ('test', ['val', 'valid', 'validation', 'test'])]:
            available = [g / s for s in names if (g / s).is_dir()]
            if len(available) != 1:
                raise ValueError(f'{g}: expected exactly one {split} split, found {available}')
            labels = {0: [], 1: []}
            mapping = {'nature': 0, 'real': 0, '0_real': 0, 'ai': 1, 'fake': 1, '1_fake': 1}
            for folder in available[0].iterdir():
                if folder.is_dir() and folder.name.lower() in mapping:
                    labels[mapping[folder.name.lower()]].append(folder)
            if any(len(v) != 1 for v in labels.values()):
                raise ValueError(f'Unexpected label folders: {available[0]} {labels}')
            for label, folders in labels.items():
                for path in sorted(folders[0].rglob('*')):
                    if path.suffix.lower() not in extensions or not path.is_file():
                        continue
                    if split == 'train' and gen not in cfg.get('train_generators', [cfg['source_generator']]):
                        continue
                    try:
                        raw = path.read_bytes()
                        with Image.open(io.BytesIO(raw)) as im:
                            fmt, w, h = im.format, *im.size
                            qtable = im.quantization if hasattr(im, 'quantization') else None
                            rgb = im.convert('RGB')
                            pixel_hash = hashlib.sha256(f'{w}x{h}:'.encode() + rgb.tobytes()).hexdigest()
                        rel = path.relative_to(root).as_posix()
                        rows.append(dict(sample_id=hashlib.sha256(rel.encode()).hexdigest(),
                                         path=str(path), relative_path=rel, generator=gen, split=split,
                                         label=label, width=w, height=h, format=fmt,
                                         pixel_hash=pixel_hash, file_hash=hashlib.sha256(raw).hexdigest(),
                                         qtable_hash=digest(qtable) if qtable else '', file_bytes=len(raw)))
                        if cfg.get('scan_log_every') and len(rows) % cfg['scan_log_every'] == 0:
                            print(f'[scan] {len(rows):,} images; {gen}/{split}; invalid={len(errors)}', flush=True)
                    except Exception as e:
                        errors.append(dict(path=str(path), error=repr(e)))
    df = pd.DataFrame(rows)
    pd.DataFrame(errors).to_csv(out / 'invalid_images.csv', index=False)
    if df.empty:
        raise ValueError('No usable images')
    if (df.groupby('pixel_hash').label.nunique() > 1).any():
        raise ValueError('Identical decoded pixels have conflicting labels; inspect dataset')
    df.to_csv(out / 'image_audit.csv', index=False)
    df.groupby(['split', 'generator', 'label', 'format']).size().rename('count').to_csv(out / 'format_counts.csv')
    found = set(df.loc[df.split == 'test', 'generator'])
    expected = set(cfg.get('expected_generators') or [])
    if not cfg['smoke'] and expected and found != expected:
        raise ValueError(f'Test generators mismatch: missing={sorted(expected-found)}, '
                         f'unexpected={sorted(found-expected)}, found={sorted(found)}. '
                         'Inspect image_audit.csv and invalid_images.csv.')
    if cfg['strict_eight_generators'] and len(found) != 8:
        raise ValueError(f'Expected eight test generators; found {sorted(found)}')
    for source_gen in cfg.get('train_generators', [cfg['source_generator']]):
        source = df[(df.split == 'train') & (df.generator == source_gen)]
        if set(source.label) != {0, 1}:
            raise ValueError(f"Source {source_gen!r} needs real and fake training images. "
                             'yangsangtai/tiny-genimage excludes SD14; use source_generator=sd15.')
    return df


def balanced(frame, seed, limit=None):
    n = int(frame.label.value_counts().reindex([0, 1], fill_value=0).min())
    n = min(n, limit) if limit else n
    if n == 0:
        raise ValueError('Every cohort must contain real and fake')
    return pd.concat([frame[frame.label == y].sample(n=n, random_state=seed + y) for y in (0, 1)])


def jpeg(image, quality, subsampling):
    buf = io.BytesIO()
    image.save(buf, format='JPEG', quality=int(quality), subsampling=subsampling,
               optimize=False, progressive=False)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert('RGB')


def process(image, case, cfg):
    if case.startswith('size'):
        image = image.resize((cfg['size_control'], cfg['size_control']), Image.Resampling.BICUBIC)
    if 'jpeg' in case:
        quality = int(case.split('jpeg')[-1])
        image = jpeg(image, quality, cfg['jpeg_subsampling'])
    return image


def amp(cfg, device):
    return torch.autocast(device.type, dtype=torch.float16 if cfg['precision'] == 'fp16' else torch.bfloat16,
                          enabled=device.type == 'cuda' and cfg['precision'] != 'fp32')


def metric(y, p, threshold):
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(n=len(y), auc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)),
                balanced_accuracy=float(balanced_accuracy_score(y, pred)), accuracy=float(np.mean(y == pred)),
                fake_recall=float(tp / (tp + fn)), real_recall=float(tn / (tn + fp)),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


class EarlyStopping:
    def __init__(self, enabled=True, patience=3, min_delta=0.001, state=None):
        if patience < 1 or min_delta < 0:
            raise ValueError('patience must be >=1; min_delta must be >=0')
        self.enabled, self.patience, self.min_delta = enabled, patience, min_delta
        self.state = dict(reference_loss=float('inf'), bad_epochs=0, stopped=False)
        if state is not None:
            self.state.update(state)

    def update(self, loss):
        if not math.isfinite(loss):
            raise FloatingPointError('Nonfinite validation loss')
        if loss < self.state['reference_loss'] - self.min_delta:
            self.state.update(reference_loss=loss, bad_epochs=0)
        else:
            self.state['bad_epochs'] += 1
        self.state['stopped'] = bool(self.enabled and self.state['bad_epochs'] >= self.patience)
        return self.state['stopped']


GENS7 = ['sd15', 'adm', 'biggan', 'glide', 'midjourney', 'wukong', 'vqdm']


DEFAULT_CONFIG = dict(DEFAULT_CONFIG, output_root='/kaggle/working/gsd_raw_all7_native_v1',
    source_generator='all7', train_generators=GENS7, expected_generators=GENS7,
    train_batch=8, test_batch=8, micro_batch=1, anchor_micro_batch=1, num_workers=0,
    jpeg_probability=0., blur_probability=0., horizontal_flip_probability=0.,
    input_mode='native_rgb_edge_pad14', basis_method='gram_eigh', attention='sdpa',
    eval_cases=['native'], scan_log_every=500)


_base_scan = scan_dataset


def scan_dataset(cfg, out):
    print('[scan] Reading all seven train/val folders; RGB decoding and hashing. No resize.', flush=True)
    start = time.monotonic()
    frame = _base_scan(cfg, out)
    frame.groupby(['split','generator','label']).size().rename('n').to_csv(out/'dataset_counts.csv')
    print(f'[scan] {len(frame):,} images audited in {time.monotonic()-start:.1f}s', flush=True)
    return frame


def make_splits(df, cfg, seed, out):
    source = df[(df.split=='train') & df.generator.isin(cfg['train_generators'])].copy()
    unique = source.drop_duplicates('pixel_hash')
    strata = unique.generator + ':' + unique.label.astype(str)
    a, b = train_test_split(unique, test_size=cfg['validation_fraction'],
                          stratify=strata, random_state=seed)
    def select(frame, limit):
        groups = [g.drop_duplicates('pixel_hash') for _,g in frame.groupby('generator',sort=True)]
        if set(frame.generator)!=set(cfg['train_generators']):
            raise ValueError('Every configured train generator must have a nonempty cohort')
        n = min(int(g.label.value_counts().reindex([0,1],fill_value=0).min()) for g in groups)
        if limit is not None:
            n = min(n, limit)
        if n < 1:
            raise ValueError('A generator lacks real/fake images after hash-group splitting')
        return pd.concat([balanced(g, seed, n) for g in groups],ignore_index=True)
    tr = select(source[source.pixel_hash.isin(a.pixel_hash)], cfg['smoke_train_per_class'] if cfg['smoke'] else None)
    va = select(source[source.pixel_hash.isin(b.pixel_hash)], cfg['smoke_eval_per_class'] if cfg['smoke'] else None)
    tests = df[df.split=='test'].copy()
    removed = tests[tests.pixel_hash.isin(source.pixel_hash)]
    removed.to_csv(out/'excluded_test_overlap.csv',index=False)
    tests = tests[~tests.pixel_hash.isin(source.pixel_hash)].drop_duplicates(['generator','pixel_hash'])
    tests = pd.concat([balanced(g,seed,cfg['smoke_eval_per_class'] if cfg['smoke'] else None)
                       for _,g in tests.groupby('generator',sort=True)],ignore_index=True)
    def ordered(f):
        return f.assign(_order=f.sample_id.map(lambda s:digest([seed,s]))).sort_values('_order').drop(columns='_order').reset_index(drop=True)
    tr,va,tests=map(ordered,(tr,va,tests))
    assert not set(tr.pixel_hash)&set(va.pixel_hash)
    assert not (set(tr.pixel_hash)|set(va.pixel_hash))&set(tests.pixel_hash)
    for name,frame in [('train',tr),('validation',va),('test',tests)]:
        frame.to_csv(out/f'{name}_manifest.csv',index=False)
        frame.groupby(['generator','label']).size().rename('n').to_csv(out/f'{name}_counts.csv')
    dump(out/'split_summary.json',dict(train=len(tr),validation=len(va),test=len(tests),
        test_overlap_removed=len(removed),selection='All7 raw; unique pixel groups split before per-generator/class balancing',
        train_hash=digest(tr.sample_id.tolist()),validation_hash=digest(va.sample_id.tolist()),test_hash=digest(tests.sample_id.tolist())))
    print(f'[split] train={len(tr):,}, validation={len(va):,}, test={len(tests):,}; all 7 seen',flush=True)
    return tr,va,tests


def input_geometry(width, height, cfg):
    cap = cfg['crop_max_side'] if cfg['input_mode']=='center_crop_max_edge_pad14' else None
    cw = min(width, cap) if cap else width
    ch = min(height, cap) if cap else height
    left, top = (width-cw)//2, (height-ch)//2
    pw, ph = ((cw+13)//14)*14, ((ch+13)//14)*14
    return dict(crop_left=left,crop_top=top,crop_width=cw,crop_height=ch,
                input_width=pw,input_height=ph,grid_w=pw//14,grid_h=ph//14,
                tokens=(pw//14)*(ph//14)+1)


class Images(Dataset):
    def __init__(self,frame,cfg,seed,train=False,epoch=0,case='native'):
        self.rows=frame.to_dict('records'); self.cfg=cfg; self.case=case; self.train=train
        if train and case!='native':
            raise ValueError('Training must use native raw images')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        row=self.rows[i]
        with Image.open(row['path']) as im:
            image=im.convert('RGB')
        if not self.train:
            if self.case.startswith('fake_jpeg'):
                if int(row['label'])==1:
                    image=jpeg(image,int(self.case[len('fake_jpeg'):]),self.cfg['jpeg_subsampling'])
            elif self.case!='native':
                image=process(image,self.case,self.cfg)
        geom=input_geometry(*image.size,self.cfg)
        image=image.crop((geom['crop_left'],geom['crop_top'],
                          geom['crop_left']+geom['crop_width'],geom['crop_top']+geom['crop_height']))
        x=torch.from_numpy(np.asarray(image,dtype=np.float32).copy()).permute(2,0,1)/255.
        h,w=x.shape[-2:]
        x=F.pad(x.unsqueeze(0),(0,(-w)%14,0,(-h)%14),mode='replicate').squeeze(0)
        mean=x.new_tensor([.48145466,.4578275,.40821073])[:,None,None]
        std=x.new_tensor([.26862954,.26130258,.27577711])[:,None,None]
        return (x-mean)/std,int(row['label']),i


def native_collate(items):
    x,y,i=zip(*items)
    return list(x),torch.tensor(y,dtype=torch.long),torch.tensor(i,dtype=torch.long)


def loader(frame,cfg,seed,train=False,epoch=0,case='native'):
    return DataLoader(Images(frame,cfg,seed,train,epoch,case),
        batch_size=cfg['train_batch'] if train else cfg['test_batch'], shuffle=train,
        generator=torch.Generator().manual_seed(seed+epoch),num_workers=cfg['num_workers'],
        collate_fn=native_collate,pin_memory=torch.cuda.is_available(),drop_last=False)


MANIFEST_PARTITIONS = ('train', 'validation', 'test')


MANIFEST_COLUMNS = {
    'sample_id', 'relative_path', 'generator', 'split', 'label', 'width', 'height',
    'file_hash', 'pixel_hash', 'file_bytes',
}


def find_manifest_root(cfg):
    def complete(root):
        return all((root / f'seed{seed}' / f'{part}_manifest.csv').is_file()
                   for seed in cfg['seeds'] for part in MANIFEST_PARTITIONS)

    if cfg['manifest_root']:
        root = Path(cfg['manifest_root']).resolve()
        if re.fullmatch(r'seed\d+', root.name):
            root = root.parent
        if not complete(root):
            raise FileNotFoundError(f'Missing saved train/validation/test manifests under {root}/seed<seed>. '
                                    'Attach the previous All7 output; no full-scan fallback is enabled.')
        return root
    search = Path(cfg['input_root'])
    roots = sorted({p.parent.parent.resolve() for p in search.rglob('train_manifest.csv')
                    if p.parent.name == f'seed{cfg["seeds"][0]}' and complete(p.parent.parent)})
    if len(roots) != 1:
        raise ValueError(f'Set manifest_root explicitly. Complete All7-manifest candidates: {[str(p) for p in roots]}. '
                         'Need seed42/train_manifest.csv, validation_manifest.csv and test_manifest.csv; '
                         'weights alone are not enough. No image scan was started.')
    return roots[0]


def validate_manifest_frame(frame, cfg, partition):
    missing = MANIFEST_COLUMNS - set(frame)
    if missing or frame.empty:
        raise ValueError(f'Invalid {partition} manifest: missing columns={sorted(missing)} or empty cohort')
    frame = frame.copy()
    if frame[list(MANIFEST_COLUMNS)].isna().any().any():
        raise ValueError(f'Null required metadata in {partition} manifest')
    if frame.sample_id.duplicated().any() or frame.relative_path.duplicated().any():
        raise ValueError(f'Duplicate IDs/paths in {partition} manifest')
    for column in ('sample_id', 'file_hash', 'pixel_hash'):
        if not frame[column].astype(str).str.fullmatch(r'[0-9a-f]{64}').all():
            raise ValueError(f'Invalid saved {column} in {partition} manifest')
    for column in ('label', 'width', 'height', 'file_bytes'):
        values = pd.to_numeric(frame[column], errors='coerce')
        if not np.isfinite(values).all() or (values != np.floor(values)).any():
            raise ValueError(f'Invalid integer {column} in {partition} manifest')
        frame[column] = values.astype('int64')
    if not frame.label.isin([0, 1]).all() or (frame[['width', 'height', 'file_bytes']] <= 0).any().any():
        raise ValueError(f'Invalid labels/dimensions/byte lengths in {partition} manifest')
    source_split = 'test' if partition == 'test' else 'train'
    if set(frame.split) != {source_split}:
        raise ValueError(f'{partition} manifest must originate only from source {source_split} folders')
    counts = frame.groupby(['generator', 'label']).size()
    expected = {(g, y) for g in cfg['train_generators'] for y in (0, 1)}
    if set(counts.index) != expected or counts.nunique() != 1:
        raise ValueError(f'{partition} manifest must contain balanced real/fake cohorts for all seven generators')
    if frame.duplicated(['generator', 'pixel_hash']).any():
        raise ValueError(f'Duplicate pixels within a generator in {partition} manifest')
    label_names = {'nature': 0, 'real': 0, '0_real': 0, 'ai': 1, 'fake': 1, '1_fake': 1}
    split_names = {'train': {'train', 'training'}, 'test': {'val', 'valid', 'validation', 'test'}}
    for row in frame.itertuples():
        rel = str(row.relative_path)
        parts = PurePosixPath(rel).parts
        if (not parts or len(parts) < 4 or PurePosixPath(rel).is_absolute() or
                '\\' in rel or ':' in rel or '..' in parts or rel != PurePosixPath(rel).as_posix()):
            raise ValueError(f'Unsafe relative image path: {rel}')
        if (canonical_generator(parts[0]) != row.generator or parts[1] not in split_names[source_split] or
                label_names.get(parts[2].lower()) != row.label):
            raise ValueError(f'Path/generator/split/label mismatch: {rel}')
        if row.sample_id != hashlib.sha256(rel.encode()).hexdigest():
            raise ValueError(f'Saved sample_id does not match relative path: {rel}')
    return frame


def read_manifest_cohorts(root, cfg, seed):
    folder = root / f'seed{seed}'
    summary_path = folder / 'split_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.is_file() else None
    frames, sources = {}, {}
    for partition in MANIFEST_PARTITIONS:
        path = folder / f'{partition}_manifest.csv'
        data = path.read_bytes()
        frame = pd.read_csv(io.BytesIO(data), dtype={k: str for k in
            ('sample_id', 'relative_path', 'generator', 'split', 'file_hash', 'pixel_hash')})
        frame = validate_manifest_frame(frame, cfg, partition)
        if summary is not None:
            if (summary.get(partition) != len(frame) or
                    summary.get(partition + '_hash') != digest(frame.sample_id.tolist())):
                raise ValueError(f'{path}: ordered cohort does not match saved split_summary.json')
        frames[partition] = frame
        sources[partition] = dict(path=str(path), csv_sha256=hashlib.sha256(data).hexdigest(),
                                  count=len(frame), ordered_ids_hash=digest(frame.sample_id.tolist()))
    for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test')):
        if set(frames[a].sample_id) & set(frames[b].sample_id):
            raise ValueError(f'Saved IDs overlap across {a}/{b}')
        if set(frames[a].pixel_hash) & set(frames[b].pixel_hash):
            raise ValueError(f'Saved pixel hashes overlap across {a}/{b}')
    joined = pd.concat(list(frames.values()), ignore_index=True)
    if (joined.groupby('pixel_hash').label.nunique() > 1).any():
        raise ValueError('Conflicting saved labels for identical pixel hashes')
    return frames, sources


def resolve_manifest_dataset(frame, cfg):
    first = frame.relative_path.iloc[0]
    if cfg['dataset_root']:
        candidates = [Path(cfg['dataset_root'])]
    else:
        search = Path(cfg['input_root'])
        candidates = [search / 'tiny-genimage', search / 'datasets/yangsangtai/tiny-genimage']
        generator_dir = PurePosixPath(first).parts[0]
        print('[manifest] Locating dataset root using directory metadata only.', flush=True)
        candidates.extend(p.parent for p in search.rglob(generator_dir) if p.is_dir())
    matches = sorted({p.resolve() for p in candidates if (p / first).is_file()})
    if len(matches) != 1:
        raise ValueError(f'Set dataset_root to the directory containing generator folders. Candidates: '
                         f'{[str(p) for p in matches]}. No RGB/hash scan was started.')
    root = matches[0]
    resolved = frame.copy()
    paths = []
    for index, row in enumerate(resolved.itertuples()):
        path = (root / row.relative_path).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            raise ValueError(f'Image path escapes dataset root: {row.relative_path}')
        if not path.is_file() or path.stat().st_size != row.file_bytes:
            raise ValueError(f'Missing or changed file (path/size check): {path}. '
                             'Use the same dataset version as the saved audit.')
        paths.append(str(path))
        if (index + 1) % 5000 == 0:
            print(f'[manifest] {index + 1:,}/{len(frame):,} file paths/sizes checked; no image decode/hash.', flush=True)
    resolved['path'] = paths
    return resolved, root


def load_manifest_index(cfg, out):
    root = find_manifest_root(cfg)
    source_config_path = root / 'config.json'
    if source_config_path.is_file():
        source = json.loads(source_config_path.read_text(encoding='utf-8'))
        if source.get('smoke') and not cfg['smoke']:
            raise ValueError('Cannot use smoke-only source manifests for a full training run')
        if set(source.get('train_generators', [])) != set(cfg['train_generators']):
            raise ValueError('Source config is not an All7 experiment')
        if source.get('validation_fraction') != cfg['validation_fraction']:
            raise ValueError('validation_fraction differs from saved split; reused manifests are never re-split')
    all_frames, cohorts, sources = [], {}, {}
    for seed in cfg['seeds']:
        frames, provenance = read_manifest_cohorts(root, cfg, seed)
        all_frames.extend(frames.values())
        cohorts[str(seed)] = {part: f.sample_id.tolist() for part, f in frames.items()}
        sources[str(seed)] = provenance
    merged = pd.concat(all_frames, ignore_index=True)
    for column in sorted(MANIFEST_COLUMNS - {'sample_id'}):
        if (merged.groupby('sample_id')[column].nunique(dropna=False) > 1).any():
            raise ValueError(f'Conflicting saved {column} across seeds/cohorts')
    merged = merged.drop_duplicates('sample_id', keep='first').reset_index(drop=True)
    merged, dataset = resolve_manifest_dataset(merged, cfg)
    provenance = dict(mode='reuse_manifests', manifest_root=str(root), dataset_root=str(dataset),
                      sources=sources, unique_selected_images=len(merged),
                      checks=['schema', 'ordered_split_summary_if_present', 'saved_pixel_hash_leakage',
                              'label_and_split_path_consistency', 'file_exists', 'file_byte_length'],
                      skipped=['image_decode', 'image_content_hash', 'pixel_hash_recomputation',
                               'discovery_of_unlisted_or_new_images'],
                      trust='Saved audit metadata and unchanged dataset version are trusted. '
                            'Same-size content changes are NOT detected.')
    target = out / 'manifest_reuse.json'
    if target.exists() and json.loads(target.read_text(encoding='utf-8')) != provenance:
        raise ValueError('Manifest/input fingerprint changed; choose a new output_root before resume')
    dump(target, provenance)
    save_csv(out / 'reused_manifest_index.csv', merged)
    merged.attrs['reused_cohorts'] = cohorts
    merged.attrs['manifest_root'] = str(root)
    print(f'[manifest] Reused {len(merged):,} selected images. No RGB decoding or image hashing; no re-split.', flush=True)
    return merged


def reuse_saved_splits(df, cfg, seed, out):
    cohorts = df.attrs.get('reused_cohorts', {}).get(str(seed))
    if cohorts is None:
        raise ValueError('Missing validated saved-cohort index; refusing to re-split or scan implicitly')
    indexed = df.set_index('sample_id', drop=False)
    frames = []
    for partition in MANIFEST_PARTITIONS:
        frame = indexed.loc[cohorts[partition]].reset_index(drop=True)
        frame.attrs = {}
        if cfg['smoke']:
            limit = cfg['smoke_train_per_class'] if partition == 'train' else cfg['smoke_eval_per_class']
            frame = frame[frame.groupby(['generator', 'label']).cumcount() < limit].reset_index(drop=True)
        save_csv(out / f'{partition}_manifest.csv', frame)
        frame.groupby(['generator', 'label']).size().rename('n').to_csv(out / f'{partition}_counts.csv')
        frames.append(frame)
    tr, va, te = frames
    dump(out / 'split_summary.json', dict(train=len(tr), validation=len(va), test=len(te),
         train_hash=digest(tr.sample_id.tolist()), validation_hash=digest(va.sample_id.tolist()),
         test_hash=digest(te.sample_id.tolist()), selection='Reused ordered audited All7 cohorts; no re-split',
         manifest_root=df.attrs['manifest_root'], smoke_subset=bool(cfg['smoke'])))
    print(f'[split/reused] train={len(tr):,}, validation={len(va):,}, test={len(te):,}; original ID order retained.', flush=True)
    return tr, va, te


_raw_images = Images


_raw_splits = make_splits


_full_scan = scan_dataset


VALIDATION_MONITOR = 'mean_native_fixed_processed_cross_entropy'


DEFAULT_CONFIG = dict(
    DEFAULT_CONFIG,
    output_root='/kaggle/working/gsd_all7_crop560_blur_jpeg_manifest_v2',
    data_mode='reuse_manifests', manifest_root=None,
    input_mode='center_crop_max_edge_pad14', crop_max_side=560,
    jpeg_probability=0.5, jpeg_train_quality=[75, 100], jpeg_subsampling=0,
    blur_probability=0.5, blur_sigma=[0.0, 2.0], horizontal_flip_probability=0.0,
    validation_processing_seed=42, validation_monitor=VALIDATION_MONITOR,
)


def scan_dataset(cfg, out):
    if cfg['data_mode'] == 'reuse_manifests':
        return load_manifest_index(cfg, out)
    return _full_scan(cfg, out)


def processing_parameters(sample_id, cfg, seed, train=False, epoch=0):
    identity = ['blur_jpeg_v1', int(seed), str(sample_id)]
    identity += ['train', int(epoch)] if train else ['validation', cfg['validation_processing_seed']]
    rng = random.Random(int(digest(identity)[:16], 16))
    blur_applied = rng.random() < cfg['blur_probability']
    jpeg_applied = rng.random() < cfg['jpeg_probability']
    sigma = rng.uniform(*cfg['blur_sigma'])
    quality = rng.randint(*cfg['jpeg_train_quality'])
    return dict(blur_applied=blur_applied, blur_sigma=sigma if blur_applied else None,
                jpeg_applied=jpeg_applied, jpeg_quality=quality if jpeg_applied else None)


def apply_processing(image, parameters, cfg):
    if parameters['blur_applied']:
        image = image.filter(ImageFilter.GaussianBlur(parameters['blur_sigma']))
    if parameters['jpeg_applied']:
        image = jpeg(image, parameters['jpeg_quality'], cfg['jpeg_subsampling'])
    return image


class Images(_raw_images):
    def __init__(self, frame, cfg, seed, train=False, epoch=0, case='native'):
        super().__init__(frame, cfg, seed, train, epoch, case)
        self.seed, self.epoch = seed, epoch

    def __getitem__(self, i):
        if not self.train and self.case != 'processed':
            return super().__getitem__(i)
        row = self.rows[i]
        with Image.open(row['path']) as im:
            image = im.convert('RGB')
        parameters = processing_parameters(row['sample_id'], self.cfg, self.seed,
                                           train=self.train, epoch=self.epoch)
        image = apply_processing(image, parameters, self.cfg)
        geom = input_geometry(*image.size, self.cfg)
        image = image.crop((geom['crop_left'], geom['crop_top'],
                            geom['crop_left'] + geom['crop_width'],
                            geom['crop_top'] + geom['crop_height']))
        x = torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).permute(2, 0, 1) / 255.0
        h, w = x.shape[-2:]
        x = F.pad(x.unsqueeze(0), (0, (-w) % 14, 0, (-h) % 14), mode='replicate').squeeze(0)
        mean = x.new_tensor([.48145466, .4578275, .40821073])[:, None, None]
        std = x.new_tensor([.26862954, .26130258, .27577711])[:, None, None]
        return (x - mean) / std, int(row['label']), i


def save_csv(path, frame):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(temp, index=False)
    temp.replace(path)


def make_splits(df, cfg, seed, out):
    if cfg['data_mode'] == 'reuse_manifests':
        train, val, tests = reuse_saved_splits(df, cfg, seed, out)
    else:
        train, val, tests = _raw_splits(df, cfg, seed, out)
    columns = [c for c in ('sample_id', 'generator', 'label', 'pixel_hash') if c in val]
    plan = pd.concat([
        val[columns].reset_index(drop=True),
        pd.DataFrame([processing_parameters(sid, cfg, seed) for sid in val.sample_id]),
    ], axis=1)
    plan['batch_id'] = np.arange(len(plan)) // cfg['test_batch']
    plan['run_seed'] = seed
    plan['validation_processing_seed'] = cfg['validation_processing_seed']
    save_csv(out / 'validation_processing_plan.csv', plan)
    dump(out / 'validation_protocol.json', dict(
        cases=['native', 'processed'], monitor=VALIDATION_MONITOR,
        weights=dict(native=0.5, processed=0.5),
        processing_order=['decode_rgb', 'blur', 'jpeg', 'center_crop', 'edge_pad14', 'normalize'],
        validation_processing_seed=cfg['validation_processing_seed'], run_seed=seed,
        plan_hash=digest(plan.to_dict('records')),
        source='validation split from train folders only; official test excluded',
        batching='same fixed ID order and membership in both validation views',
        loss='mean per-image cross entropy computed directly from logits',
    ))
    print(f'[validation] Fixed native + processed views; plan: {out / "validation_processing_plan.csv"}', flush=True)
    return train, val, tests


BFREE_REAL = 'COCO_real_512'


BFREE_ALL_BRANCHES = (
    'SD2.1_selfconditioned', 'SD2.1_selfconditioned_origBG',
    'SD2.1_inpainted_samecat', 'SD2.1_inpainted_samecat_origBG',
    'SD2.1_inpainted_diffcat', 'SD2.1_inpainted_diffcat_origBG',
)


BFREE_TRAIN_LIST_MD5 = '06581da53bf81741501396d71eb7ec5f'


BFREE_VALID_LIST_MD5 = '72e7b4be2d049029dbedca7e75af91b0'


BFREE_TRAIN_LIST_COUNT, BFREE_VALID_LIST_COUNT = 51517, 10304


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    temp.replace(path)


def atomic_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(temp, index=False)
    temp.replace(path)


def candidate_mounts(input_root, max_depth=3):
    root = Path(input_root)
    if not root.is_dir():
        raise FileNotFoundError(f'Missing input_root {root}')
    found, pending = [], [(root, 0)]
    skip = {BFREE_REAL, *BFREE_ALL_BRANCHES}
    while pending:
        folder, depth = pending.pop()
        found.append(folder)
        if depth >= max_depth:
            continue
        try:
            children = sorted(p for p in folder.iterdir() if p.is_dir() and not p.is_symlink())
        except PermissionError:
            continue
        pending.extend((p, depth + 1) for p in children if p.name not in skip)
    return found


def find_bfree_root(cfg):
    if cfg.get('bfree_root'):
        candidates = [Path(cfg['bfree_root'])]
    else:
        candidates = candidate_mounts(cfg['input_root'], max_depth=4)
    matches = [p for p in candidates if (p / 'train_list.csv').is_file() and (p / 'valid_list.csv').is_file()
               and (p / BFREE_REAL).is_dir()]
    if len(matches) != 1:
        raise ValueError('Set bfree_root to the folder containing train_list.csv, valid_list.csv and '
                         f'{BFREE_REAL}. Found: {[str(p) for p in matches]}')
    return matches[0]


def read_bfree_list(path, expected_md5, expected_count, check_md5=True):
    raw = Path(path).read_bytes()
    checksum = hashlib.md5(raw).hexdigest()
    if check_md5 and checksum != expected_md5:
        raise ValueError(f'{path}: MD5 {checksum} differs from the official B-Free list')
    frame = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    if 'id' not in frame.columns:
        raise ValueError(f'{path}: missing id column')
    if expected_count is not None and len(frame) != expected_count:
        raise ValueError(f'{path}: expected {expected_count} rows, found {len(frame)}')
    if frame.id.duplicated().any() or not frame.id.str.fullmatch(r'\d{12}').all():
        raise ValueError(f'{path}: duplicated or invalid 12-digit COCO IDs')
    return frame, checksum


def bfree_folder(root, name, example_ids):
    root = Path(root)
    choices = []
    for folder in (root / name / name, root / name):
        hits = sum((folder / f'{i}.png').is_file() for i in example_ids)
        if hits:
            choices.append((hits, folder))
    if not choices:
        raise FileNotFoundError(f'Cannot find {name}/<id>.png (single or double nested) under {root}')
    choices.sort(key=lambda t: -t[0])
    if len(choices) > 1 and choices[0][0] == choices[1][0]:
        raise ValueError(f'Ambiguous layout for {name}: {[str(c[1]) for c in choices]}')
    return choices[0][1]


def load_rgb(path, side):
    with Image.open(path) as image:
        if image.format != 'PNG':
            raise ValueError(f'not PNG ({image.format})')
        if side is not None and image.size != (side, side):
            raise ValueError(f'size {image.size} != {side}x{side}')
        return np.asarray(image.convert('RGB'), dtype=np.uint8)


def pair_statistics(real_path, fake_path, side, diff_threshold):
    try:
        real = load_rgb(real_path, side)
        fake = load_rgb(fake_path, side)
        if real.shape != fake.shape:
            raise ValueError(f'shape mismatch {real.shape} vs {fake.shape}')
        diff = np.abs(fake.astype(np.int16) - real.astype(np.int16)).max(axis=2)
        mask = diff > diff_threshold
        if mask.any():
            ys, xs = np.nonzero(mask)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        else:
            bbox = [0, 0, 0, 0]
        mask_pixels, total_pixels = int(mask.sum()), int(mask.size)
        return dict(ok=True, error='', height=int(real.shape[0]), width=int(real.shape[1]),
                    changed_any_fraction=float((diff > 0).mean()),
                    mask_pixels=mask_pixels, total_pixels=total_pixels,
                    mask_fraction=mask_pixels / total_pixels, mean_abs_diff=float(diff.mean()),
                    bbox_x0=bbox[0], bbox_y0=bbox[1], bbox_x1=bbox[2], bbox_y1=bbox[3],
                    identical=bool(not diff.any()))
    except Exception as exc:
        return dict(ok=False, error=f'{type(exc).__name__}: {exc}', height=-1, width=-1,
                    changed_any_fraction=float('nan'), mask_pixels=-1, total_pixels=-1,
                    mask_fraction=float('nan'),
                    mean_abs_diff=float('nan'), bbox_x0=-1, bbox_y0=-1, bbox_x1=-1, bbox_y1=-1,
                    identical=False)


def audit_pairs(ids, real_dir, fake_dir, cfg, cohort, log_every=5000):
    ids = list(ids)
    rows = [None] * len(ids)
    start = time.monotonic()

    def work(i):
        coco_id = ids[i]
        real_path, fake_path = Path(real_dir) / f'{coco_id}.png', Path(fake_dir) / f'{coco_id}.png'
        if not real_path.is_file() or not fake_path.is_file():
            stats = pair_statistics(real_path, fake_path, None, 0)
            stats['error'] = 'missing ' + ('real' if not real_path.is_file() else 'fake')
            stats['ok'] = False
        else:
            stats = pair_statistics(real_path, fake_path, cfg['image_side'], cfg['mask_diff_threshold'])
        return i, dict(coco_id=coco_id, cohort=cohort, real_path=str(real_path), fake_path=str(fake_path), **stats)

    workers = max(1, int(cfg.get('audit_workers', 8)))
    done = 0
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for i, row in pool.map(work, range(len(ids)), chunksize=64):
            rows[i] = row
            done += 1
            if done % log_every == 0 or done == len(ids):
                rate = done / max(time.monotonic() - start, 1e-9)
                print(f'[audit:{cohort}] {done:,}/{len(ids):,} pairs; {rate:.0f} pairs/s', flush=True)
    return pd.DataFrame(rows)


def restore_audit_types(audit):
    audit = audit.copy()
    audit['coco_id'] = audit.coco_id.astype(str).str.zfill(12)
    for column in ('ok', 'eligible', 'identical'):
        if column in audit:
            audit[column] = audit[column].astype(str).str.lower() == 'true'
    pixels = pd.to_numeric(audit.mask_pixels, errors='coerce')
    total = pd.to_numeric(audit.total_pixels, errors='coerce')
    audit['mask_pixels'], audit['total_pixels'] = pixels, total
    audit['mask_fraction'] = np.where(audit.ok & (total > 0), pixels / total.where(total > 0, 1), np.nan)
    audit['exclusion_reason'] = audit.exclusion_reason.fillna('').astype(str)
    return audit


def mark_eligibility(audit, cfg):
    audit = audit.copy()
    reason = np.full(len(audit), '', dtype=object)
    reason[~audit.ok.to_numpy(bool)] = 'unreadable_or_missing'
    ok = audit.ok.to_numpy(bool)
    frac = audit.mask_fraction.to_numpy(float)
    reason[ok & (frac < cfg['min_mask_fraction'])] = 'mask_too_small_or_identical'
    reason[ok & (frac > cfg['max_mask_fraction'])] = 'mask_too_large_not_origBG_like'
    audit['exclusion_reason'] = reason
    audit['eligible'] = audit.exclusion_reason == ''
    return audit


def area_tertile_edges(fractions):
    q = np.quantile(np.asarray(fractions, float), [1 / 3, 2 / 3])
    return [float(q[0]), float(q[1])]


def area_group(fractions, edges):
    f = np.asarray(fractions, float)
    return np.where(f <= edges[0], 'small', np.where(f <= edges[1], 'medium', 'large'))


def id_rank(seed, purpose, coco_id):
    return int(sha([str(purpose), int(seed), str(coco_id)])[:16], 16)


def make_bfree_splits(train_audit, cfg, seed):
    eligible = train_audit[train_audit.eligible].copy()
    if eligible.coco_id.duplicated().any():
        raise ValueError('Duplicate COCO IDs in the eligible train pool')
    edges = area_tertile_edges(eligible.mask_fraction)
    eligible['area_group'] = area_group(eligible.mask_fraction, edges)
    n_val = int(cfg['val_ids'])
    if n_val < 3 or n_val >= len(eligible):
        raise ValueError(f'val_ids={n_val} incompatible with {len(eligible)} eligible IDs')
    eligible['val_rank'] = [id_rank(seed, 'validation', i) for i in eligible.coco_id]
    quotas = {g: n_val // 3 + (1 if k < n_val % 3 else 0) for k, g in enumerate(('small', 'medium', 'large'))}
    val_parts = []
    for group, quota in quotas.items():
        members = eligible[eligible.area_group == group].sort_values('val_rank')
        if len(members) < quota:
            raise ValueError(f'Not enough {group} IDs for validation')
        val_parts.append(members.head(quota))
    val = pd.concat(val_parts)
    val = val.sort_values('val_rank').reset_index(drop=True)
    pool = eligible[~eligible.coco_id.isin(val.coco_id)].copy()
    pool['train_rank'] = [id_rank(seed, 'train_order', i) for i in pool.coco_id]
    pool = pool.sort_values('train_rank').reset_index(drop=True)
    ve_ids = int(cfg['ve_ids'])
    if ve_ids < 1 or ve_ids % cfg['pairs_per_batch']:
        raise ValueError('ve_ids must be a positive multiple of pairs_per_batch')
    n_ve = min(int(cfg['max_virtual_epochs']), len(pool) // ve_ids)
    if n_ve < 1:
        raise ValueError(f'Train pool {len(pool)} smaller than one virtual epoch ({ve_ids})')
    pool['virtual_epoch'] = -1
    pool.loc[:n_ve * ve_ids - 1, 'virtual_epoch'] = np.repeat(np.arange(n_ve), ve_ids)
    summary = dict(eligible=len(eligible), validation=len(val), train_pool=len(pool),
                   virtual_epochs=n_ve, ids_per_virtual_epoch=ve_ids,
                   images_per_virtual_epoch=2 * ve_ids, unused_reserve_ids=int((pool.virtual_epoch < 0).sum()),
                   area_tertile_edges=edges,
                   validation_area_groups=val.area_group.value_counts().to_dict(),
                   validation_order_hash=sha(val.coco_id.tolist()),
                   train_order_hash=sha(pool.coco_id.tolist()))
    if set(val.coco_id) & set(pool.coco_id):
        raise AssertionError('validation/train overlap')
    return val, pool, summary


def pair_rows(frame):
    rows = []
    for r in frame.itertuples(index=False):
        rows.append(dict(coco_id=r.coco_id, label=0, path=r.real_path))
        rows.append(dict(coco_id=r.coco_id, label=1, path=r.fake_path))
    return rows


def pair_batches(n_ids, pairs_per_batch):
    if n_ids % pairs_per_batch:
        raise ValueError('Number of IDs must be a multiple of pairs_per_batch (complete pairs only)')
    return [list(range(2 * s, 2 * (s + pairs_per_batch))) for s in range(0, n_ids, pairs_per_batch)]


def pair_processing_parameters(coco_id, cfg, seed, train=False, virtual_epoch=0):
    identity = ['bfree_pair_blur_jpeg_v1', int(seed), str(coco_id)]
    identity += ['train', int(virtual_epoch)] if train else ['validation', int(cfg['validation_processing_seed'])]
    rng = random.Random(int(sha(identity)[:16], 16))
    blur_applied = rng.random() < cfg['blur_probability']
    jpeg_applied = rng.random() < cfg['jpeg_probability']
    sigma = rng.uniform(*cfg['blur_sigma'])
    quality = rng.randint(*cfg['jpeg_train_quality'])
    return dict(blur_applied=blur_applied, blur_sigma=sigma if blur_applied else None,
                jpeg_applied=jpeg_applied, jpeg_quality=quality if jpeg_applied else None)


def jpeg_roundtrip(image, quality, subsampling):
    buf = io.BytesIO()
    image.save(buf, format='JPEG', quality=int(quality), subsampling=subsampling,
               optimize=False, progressive=False)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert('RGB')


def apply_pair_processing(image, parameters, cfg):
    if parameters['blur_applied']:
        image = image.filter(ImageFilter.GaussianBlur(parameters['blur_sigma']))
    if parameters['jpeg_applied']:
        image = jpeg_roundtrip(image, parameters['jpeg_quality'], cfg['jpeg_subsampling'])
    return image


def crop_geometry(width, height, crop_max_side):
    cw, ch = min(width, crop_max_side), min(height, crop_max_side)
    left, top = (width - cw) // 2, (height - ch) // 2
    pw, ph = ((cw + 13) // 14) * 14, ((ch + 13) // 14) * 14
    return dict(crop_left=left, crop_top=top, crop_width=cw, crop_height=ch,
                input_width=pw, input_height=ph, tokens=(pw // 14) * (ph // 14) + 1)


def load_processed_crop(path, cfg, parameters=None):
    with Image.open(path) as source:
        if source.format != 'PNG':
            raise ValueError(f'{path}: expected PNG')
        image = source.convert('RGB')
    if parameters is not None:
        image = apply_pair_processing(image, parameters, cfg)
    g = crop_geometry(*image.size, cfg['crop_max_side'])
    return image.crop((g['crop_left'], g['crop_top'], g['crop_left'] + g['crop_width'], g['crop_top'] + g['crop_height']))


BFREE_TRAIN_PROTOCOL = 'gsd_bfree_single_branch_paired_v1'


BFREE_TRAIN_DEFAULTS = dict(
    training_protocol=BFREE_TRAIN_PROTOCOL,
    input_root='/kaggle/input', bfree_root=None,
    output_root='/kaggle/working/gsd_bfree_samecat_origbg_v1', resume_from='auto',
    train_branch='SD2.1_inpainted_samecat_origBG', real_folder=BFREE_REAL,
    check_list_md5=True, image_side=512,
    mask_diff_threshold=8, min_mask_fraction=0.001, max_mask_fraction=0.95,
    max_unreadable_fraction=0.01, audit_valid_ids=True, audit_workers=8,
    seed=42, val_ids=2000, ve_ids=12600, max_virtual_epochs=3, pairs_per_batch=4,
    model_id='openai/clip-vit-large-patch14', local_files_only=False,
    input_mode='center_crop_max_edge_pad14', crop_max_side=560,
    train_batch=8, test_batch=8, micro_batch=1, anchor_micro_batch=1,
    lr=1e-6, head_lr=1e-6, modulation_lr=1e-6, weight_decay=0.01, betas=[0.9, 0.999], eps=1e-8,
    k=64, lambda_max=1.0, a_init=2.0, b_init=1.0, precision='fp16', gradient_checkpointing=True,
    attention='sdpa', basis_method='gram_eigh', pooling='patch_mean_post_ln', threshold=0.5,
    jpeg_probability=0.5, jpeg_train_quality=[75, 100], jpeg_subsampling=0,
    blur_probability=0.5, blur_sigma=[0.0, 2.0], horizontal_flip_probability=0.0,
    validation_processing_seed=42, validation_monitor=VALIDATION_MONITOR,
    early_stopping=True, patience=2, min_delta=0.001,
    num_workers=2, save_every_steps=250, log_every_steps=50, time_budget_hours=11.0,
    validation_time_reserve_minutes=None, save_virtual_epoch_checkpoints=True,
    keep_last_on_complete=False, smoke=False, allow_cpu=False,
)


def check_pair_batch(rows, indices):
    ids = [rows[i]['coco_id'] for i in indices]
    labels = [rows[i]['label'] for i in indices]
    if labels != [0, 1] * (len(indices) // 2) or ids[0::2] != ids[1::2]:
        raise AssertionError('Logical batch is not made of complete real/fake pairs of the same ID')


def area_metrics(frame, probs, threshold):
    real_p, fake_p = probs[0::2], probs[1::2]
    out = {}
    for group in ('small', 'medium', 'large'):
        sel = (frame.area_group == group).to_numpy()
        if sel.sum() == 0:
            continue
        y = np.r_[np.zeros(len(real_p)), np.ones(sel.sum())]
        p = np.r_[real_p, fake_p[sel]]
        out[group] = dict(n_fake=int(sel.sum()), fake_recall=float((fake_p[sel] >= threshold).mean()),
                          auc_vs_all_real=float(roc_auc_score(y, p)))
    return out


def prepare_bfree_data(cfg, out):
    root = find_bfree_root(cfg)
    train_list, train_md5 = read_bfree_list(root / 'train_list.csv', BFREE_TRAIN_LIST_MD5,
                                            BFREE_TRAIN_LIST_COUNT if cfg['check_list_md5'] else None,
                                            cfg['check_list_md5'])
    valid_list, valid_md5 = read_bfree_list(root / 'valid_list.csv', BFREE_VALID_LIST_MD5,
                                            BFREE_VALID_LIST_COUNT if cfg['check_list_md5'] else None,
                                            cfg['check_list_md5'])
    valid_ids = set(valid_list.id)
    if not valid_ids <= set(train_list.id):
        raise ValueError('valid_list must be contained in train_list (official release)')
    train_ids = [i for i in train_list.id if i not in valid_ids]
    real_dir = bfree_folder(root, cfg['real_folder'], train_ids[:20])
    fake_dir = bfree_folder(root, cfg['train_branch'], train_ids[:20])
    meta = dict(bfree_root=str(root), real_dir=str(real_dir), fake_dir=str(fake_dir),
                train_list_md5=train_md5, valid_list_md5=valid_md5,
                train_list_ids=len(train_list), valid_list_ids=len(valid_list), train_pool_ids=len(train_ids),
                branch=cfg['train_branch'], audit_rule={k: cfg[k] for k in (
                    'image_side', 'mask_diff_threshold', 'min_mask_fraction', 'max_mask_fraction')})
    if cfg['smoke']:
        train_ids = sorted(train_ids, key=lambda i: id_rank(cfg['seed'], 'smoke', i))[:64]
        meta['smoke_subset'] = len(train_ids)
    audit_path, meta_path = out / 'audit_train.csv', out / 'audit_meta.json'
    reuse = False
    if audit_path.is_file() and meta_path.is_file():
        old = json.loads(meta_path.read_text(encoding='utf-8'))
        same = {k: old.get(k) for k in ('train_list_md5', 'valid_list_md5', 'branch', 'audit_rule', 'smoke_subset')} == \
               {k: meta.get(k) for k in ('train_list_md5', 'valid_list_md5', 'branch', 'audit_rule', 'smoke_subset')}
        reuse = same
    if reuse:
        audit = restore_audit_types(pd.read_csv(audit_path, dtype={'coco_id': str, 'exclusion_reason': str},
                                                keep_default_na=False))
        audit['real_path'] = [str(real_dir / f'{i}.png') for i in audit.coco_id]
        audit['fake_path'] = [str(fake_dir / f'{i}.png') for i in audit.coco_id]
        if sorted(audit.coco_id) != sorted(train_ids):
            raise ValueError('Saved audit IDs differ from the current train pool')
        print(f'[audit] Reusing saved audit of {len(audit):,} train pairs (paths rebased).', flush=True)
    else:
        print(f'[audit] Decoding {len(train_ids):,} train pairs ({cfg["real_folder"]} vs {cfg["train_branch"]}); '
              'mask = max-channel |fake-real| > threshold.', flush=True)
        audit = mark_eligibility(audit_pairs(train_ids, real_dir, fake_dir, cfg, 'train'), cfg)
        atomic_csv(audit_path, audit)
        atomic_json(meta_path, meta)
    unreadable = float((~audit.ok).mean())
    if unreadable > cfg['max_unreadable_fraction']:
        raise ValueError(f'{unreadable:.2%} of train pairs missing/unreadable: wrong dataset version/layout? '
                         f'See {audit_path}')
    ok = audit[audit.ok]
    summary = dict(pairs=len(audit), unreadable=int((~audit.ok).sum()), eligible=int(audit.eligible.sum()),
                   exclusions=audit.exclusion_reason[audit.exclusion_reason != ''].value_counts().to_dict(),
                   identical_pairs=int(ok.identical.astype(bool).sum()) if len(ok) else 0,
                   mask_fraction_quantiles={str(q): float(ok.mask_fraction.quantile(q)) for q in
                                            (0, .01, .05, .1, .25, .5, .75, .9, .95, .99, 1)} if len(ok) else {},
                   median_changed_any_minus_mask=float((pd.to_numeric(ok.changed_any_fraction) -
                                                        ok.mask_fraction).median()) if len(ok) else None)
    atomic_json(out / 'audit_summary.json', summary)
    print('[audit] ' + json.dumps(summary, indent=1), flush=True)
    valid_path = out / 'audit_valid.csv'
    if cfg['audit_valid_ids'] and not valid_path.is_file():
        vfake = bfree_folder(root, cfg['train_branch'], valid_list.id.tolist()[:20])
        print(f'[audit] Mask areas for {len(valid_list):,} official valid pairs (analysis only, never trained on).',
              flush=True)
        atomic_csv(valid_path, audit_pairs(valid_list.id.tolist(), real_dir, vfake, cfg, 'valid'))
    return audit, meta
