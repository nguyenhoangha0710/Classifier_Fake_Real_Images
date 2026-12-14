# Train trên Tiny-GenImage (TN1) và hàm main dùng chung cho mọi notebook test.


class TinyTrainer(Trainer):
    """Train trên Tiny-GenImage theo giao thức GSD-aug.

    Mỗi bước là 8 ảnh nhưng forward từng ảnh một (ảnh khác kích thước), loss chia cho số ảnh rồi cộng
    dồn gradient. Hết mỗi epoch thì validate, early stopping theo val_loss = 0.5 CE(native) + 0.5 CE(processed).
    """

    def __init__(self, model, train, val, cfg, seed, device, folder, signature):
        super().__init__(model, cfg, device, folder, signature)
        self.train_set, self.val_set, self.seed = train, val, seed
        self.st = dict(epoch=0, step_in_epoch=0, global_step=0, best=float('inf'), best_epoch=None, history=[],
                       run=dict(loss=0., l_img=0., l_neg=0., l_gap=0., images=0, skipped=0, tick=0.),
                       nonfinite=0, status='running')

    def status_info(self):
        st = self.st
        return dict(status=st['status'], epoch=st['epoch'] + 1, step_in_epoch=st['step_in_epoch'],
                    global_step=st['global_step'], hours=elapsed_hours(), best_epoch=st['best_epoch'],
                    early_stopping=dict(self.stopper.state))

    def run(self):
        if self.load_state():
            st = self.st
            log(f'[resume] epoch {st["epoch"] + 1}, step {st["step_in_epoch"]}, status={st["status"]}')
        if self.st['status'] == 'trained':
            return self.st
        while self.st['epoch'] < self.cfg['epochs'] and not self.stopper.state['stopped']:
            if not self.train_epoch():
                return self.st   # hết giờ, đã lưu trạng thái
            self.validate_epoch()
        self.save_state('trained')
        dump(self.folder / 'selected_checkpoint.json', dict(best_epoch=self.st['best_epoch'], val_loss=self.st['best'],
             criterion=VALIDATION_MONITOR, signature=self.signature))
        return self.st

    def train_epoch(self):
        cfg, st = self.cfg, self.st
        epoch = st['epoch']
        batches = epoch_batches(len(self.train_set), cfg, self.seed, epoch)
        self.model.train()
        tick = time.monotonic()
        step_rows = []
        loader = make_tiny_loader(self.train_set, cfg, self.seed, 'train', epoch, batches=batches[st['step_in_epoch']:])
        for images, labels, _, metas in loader:
            if elapsed_hours() > cfg['time_budget_hours']:
                append_csv_rows(self.folder / 'train_steps.csv', step_rows)
                self.save_state('paused_time_budget')
                log('[time budget] state saved; re-run with this output as resume_from')
                return False
            lam_gap = gap_loss_weight(cfg, st['global_step'])
            n = len(images)
            parts, did_backward = self.train_step(images, labels, lam_gap)
            if not did_backward:
                st['global_step'] += 1; st['step_in_epoch'] += 1
                continue
            gnorm, skipped = self.optimizer_step()
            st['global_step'] += 1; st['step_in_epoch'] += 1
            r = st['run']
            total = parts['l_img'] + lam_gap * parts['l_gap'] + cfg['lambda_neg'] * parts['l_neg']
            r['loss'] += total * n; r['l_img'] += parts['l_img'] * n; r['l_neg'] += parts['l_neg'] * n
            r['l_gap'] += parts['l_gap'] * n; r['images'] += n; r['skipped'] += skipped
            step_rows.append(dict(epoch=epoch + 1, step=st['step_in_epoch'], global_step=st['global_step'],
                                  loss=total, l_img=parts['l_img'], l_neg=parts['l_neg'], l_gap=parts['l_gap'],
                                  lambda_gap=lam_gap, lr_lora=self.optimizer.param_groups[0]['lr'],
                                  lr_head=self.optimizer.param_groups[1]['lr'], grad_norm=gnorm,
                                  amp_scale=self.scaler.get_scale(), amp_skipped=skipped, nonfinite_total=st['nonfinite'],
                                  sec_per_img=(time.monotonic() - tick) / max(1, r['images']),
                                  peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9,
                                  n_tokens_mean=float(np.mean([m['n_tokens'] for m in metas]))))
            if st['global_step'] % cfg['log_every_steps'] == 0:
                log(f'[{cfg["run_name"]} e{epoch + 1}] step {st["step_in_epoch"]}/{len(batches)} '
                    f'loss={r["loss"] / r["images"]:.4f} img={r["l_img"] / r["images"]:.4f} '
                    f'neg={r["l_neg"] / r["images"]:.4f} gap={r["l_gap"] / r["images"]:.4f} '
                    f'lam_gap={lam_gap:.3f} gnorm={gnorm:.2f} vram={torch.cuda.max_memory_allocated() / 1e9:.1f}GB')
                append_csv_rows(self.folder / 'train_steps.csv', step_rows); step_rows = []
            if st['global_step'] % cfg['save_every_steps'] == 0:
                self.save_state('running')
        append_csv_rows(self.folder / 'train_steps.csv', step_rows)
        return True

    def train_step(self, images, labels, lam_gap):
        """Tính loss và backward cho một batch. Trả về các thành phần loss và có backward được không."""
        cfg, device = self.cfg, self.device
        n = len(images)
        n_real = int((labels == 0).sum())
        self.optimizer.zero_grad(set_to_none=True)
        parts = dict(l_img=0., l_neg=0., l_gap=0.)
        did_backward = False
        for x, y in zip(images, labels):
            yf = y.float().to(device)[None]
            with amp(cfg, device):
                s, g, hw = self.model(x[None].to(device))
            z = image_logit(s, g, cfg)
            l_img = F.binary_cross_entropy_with_logits(z, yf)
            l_gap = F.binary_cross_entropy_with_logits(g, yf)
            # L_neg: ép mọi patch của ảnh thật về điểm âm
            l_neg = F.softplus(s).mean() if int(y) == 0 else s.sum() * 0.0
            loss = (l_img + lam_gap * l_gap) / n
            if n_real:
                loss = loss + cfg['lambda_neg'] * l_neg / n_real
            if not torch.isfinite(loss):
                self.count_nonfinite()
                continue
            self.scaler.scale(loss).backward()
            did_backward = True
            parts['l_img'] += float(l_img) / n
            parts['l_gap'] += float(l_gap) / n
            parts['l_neg'] += float(l_neg) / max(n_real, 1)
        return parts, did_backward

    def validate_epoch(self):
        cfg, st, val, folder = self.cfg, self.st, self.val_set, self.folder
        epoch = st['epoch']
        summaries, frames = {}, {}
        for view in ('native', 'processed'):
            logit, rows, loss, nonf, _ = predict_images(self.model, val, cfg, self.seed, self.device, 'val_' + view)
            p = 1 / (1 + np.exp(-logit))
            y = val.label.to_numpy()
            summaries[view] = dict(loss=loss, nonfinite=nonf, **metric(y, p, cfg['threshold']), **threshold_metrics(y, p))
            frames[view] = (logit, p)
        vloss = 0.5 * (summaries['native']['loss'] + summaries['processed']['loss'])
        stop = self.stopper.update(vloss)
        r = st['run']
        entry = dict(epoch=epoch + 1, train_loss=r['loss'] / max(1, r['images']), train_l_img=r['l_img'] / max(1, r['images']),
                     train_l_neg=r['l_neg'] / max(1, r['images']), train_l_gap=r['l_gap'] / max(1, r['images']),
                     val_loss=vloss, val_native=summaries['native'], val_processed=summaries['processed'],
                     amp_skipped_steps=r['skipped'], train_images=r['images'], nonfinite_total=st['nonfinite'],
                     hours=elapsed_hours(), early_stopping=dict(self.stopper.state))
        st['history'].append(entry)
        log(f'[{cfg["run_name"]}] epoch {epoch + 1}: val_loss={vloss:.5f} '
            f'native AUC={summaries["native"]["auc"]:.4f} BA={summaries["native"]["balanced_accuracy"]:.4f} '
            f'processed AUC={summaries["processed"]["auc"]:.4f} stop={stop}')
        # lưu checkpoint từng epoch, epoch có val_loss thấp nhất được chép thành best.pt
        epoch_state = dict(model=trainable_state(self.model), epoch=epoch + 1, val_loss=vloss, validation=summaries,
                           signature=self.signature, config=cfg)
        save_atomic(folder / f'epoch_{epoch + 1:03d}.pt', epoch_state)
        if vloss < st['best']:
            st['best'], st['best_epoch'] = vloss, epoch + 1
            shutil.copyfile(folder / f'epoch_{epoch + 1:03d}.pt', folder / 'best.pt')
        dump(folder / 'history.json', st['history'])
        pd.DataFrame([dict(epoch=e['epoch'], view=v, monitor_loss=e['val_loss'], **e['val_' + v])
                      for e in st['history'] for v in ('native', 'processed')]).to_csv(
            folder / 'validation_metrics.csv', index=False)
        val_preds = val[['sample_id', 'generator', 'label']].copy()
        for view, (logit, p) in frames.items():
            val_preds['z_' + view], val_preds['prob_fake_' + view] = logit, p
        val_preds.to_csv(folder / f'validation_predictions_epoch{epoch + 1:03d}.csv', index=False)
        st['epoch'] += 1; st['step_in_epoch'] = 0
        st['run'] = dict(loss=0., l_img=0., l_neg=0., l_gap=0., images=0, skipped=0, tick=0.)
        self.save_state('running')
        if stop:
            log('[early stopping] best epoch', st['best_epoch'])


def prepare_tiny_config(config):
    cfg = dict(TINY_DEFAULTS, **(config or {}))
    check_tiny_config(cfg)
    if cfg['smoke']:
        cfg.update(epochs=1, save_every_steps=5, log_every_steps=1, warmup_steps=5, gap_warmup_steps=5,
                   eval_cases=['native', 'fake_jpeg96'], bfree_max_ids=cfg['bfree_max_ids'] or 8)
    return apply_head_mode(cfg)


def copy_previous_output(cfg, folder, root_out, seed):
    """Chép output của phiên trước (resume_from) sang thư mục làm việc.

    Notebook test dùng hàm này để lấy best.pt của run đã train; khi đó không cần chép các checkpoint từng epoch.
    """
    src = Path(cfg['resume_from'])
    cand = [src / cfg['run_name'] / f'seed{seed}', src / f'seed{seed}', src]
    src = next((c for c in cand if (c / 'last_state.pt').is_file() or (c / 'best.pt').is_file()), None)
    if src is None:
        raise FileNotFoundError(f'resume_from has no last_state.pt / best.pt for {cfg["run_name"]}: {cand}')
    if (folder / 'last_state.pt').exists() or (folder / 'best.pt').exists():
        return
    log(f'[resume] copying previous output from {src}')
    skip = () if 'train' in cfg['modes'] else ('epoch_*.pt', 'last_state.pt', '*.tmp')
    shutil.copytree(src, folder, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*skip))
    best = folder / 'best.pt'
    if best.is_file() and best.stat().st_size > 200e6:
        # checkpoint TN1 bản đầu còn chứa cả weight backbone, cắt lại chỉ giữ LoRA + head
        ck = torch.load(best, map_location='cpu', weights_only=False)
        ck['model'] = {k: v for k, v in ck['model'].items() if is_trainable_param(k)}
        save_atomic(best, ck)
        log(f'[resume] slimmed legacy best.pt to {best.stat().st_size / 1e6:.1f} MB ({len(ck["model"])} tensors)')
        del ck
    for sub in ('manifest_reuse.json',):
        if (src.parent / sub).is_file():
            shutil.copyfile(src.parent / sub, root_out / sub)


def build_model(cfg, device, folder, **extra_info):
    """Dựng mô hình và ghi số tham số vào architecture.json."""
    model = FakeImageDetector(cfg).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    write_json(folder / 'architecture.json', dict(
        backbone=cfg['backbone'], patch=backbone_spec(cfg)['patch'], trainable_parameters=n_train,
        total_parameters=sum(p.numel() for p in model.parameters()), lora_rank=cfg['lora_rank'],
        lora_targets=list(model.backbone.lora_names), head_hidden=cfg['head_hidden'], lse_r=cfg['lse_r'],
        head_mode=cfg['head_mode'], **extra_info))
    log(f'[model] trainable params: {n_train:,}')
    return model


def run_tiny(config):
    """Hàm main cho notebook train Tiny và mọi notebook test.

    cfg['modes'] gồm một hoặc nhiều mode: 'train', 'eval_tiny', 'eval_bfree'.
    """
    cfg = prepare_tiny_config(config)
    if not torch.cuda.is_available():
        raise RuntimeError('Needs a Kaggle GPU')
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = False
    seed = cfg['seeds'][0]
    root_out = Path(cfg['output_root']) / cfg['run_name']
    folder = root_out / f'seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    if cfg['resume_from']:
        copy_previous_output(cfg, folder, root_out, seed)
    write_json(root_out / 'config.json', cfg)
    write_json(root_out / 'environment.json', dict(torch=torch.__version__, python=platform.python_version(),
               gpu=torch.cuda.get_device_name(0), capd_version=TINY_PROTOCOL_VERSION, pillow=PIL.__version__))
    seed_all(seed)
    log(f'[{cfg["run_name"]}] backbone={cfg["backbone"]} modes={cfg["modes"]} smoke={cfg["smoke"]}')
    df = scan_dataset(cfg, root_out)
    train, val, tests = make_splits(df, cfg, seed, folder)   # dùng lại manifest và split của GSD
    signature = tiny_run_signature(cfg, train, val, tests)
    model = build_model(cfg, device, folder, signature=signature,
                        geometry='GSD center crop <=560, replicate pad to patch multiple, no resize')

    if 'train' in cfg['modes']:
        st = TinyTrainer(model, train, val, cfg, seed, device, folder, signature).run()
        if st['status'] != 'trained':
            return st['status']
        if cfg['eval_after_train']:
            epoch = load_best_checkpoint(model, folder)
            evaluate_tiny(model, tests, cfg, seed, device, folder, cfg['eval_after_train'], epoch)
    if 'eval_tiny' in cfg['modes'] or 'eval_bfree' in cfg['modes']:
        epoch = load_best_checkpoint(model, folder)
        if 'eval_tiny' in cfg['modes']:
            if not evaluate_tiny(model, tests, cfg, seed, device, folder, cfg['eval_cases'], epoch):
                return 'paused_time_budget'
        if 'eval_bfree' in cfg['modes']:
            if not evaluate_bfree(model, cfg, seed, device, folder, epoch):
                return 'paused_time_budget'
    write_json(folder / 'completion.json', dict(status='complete', modes=cfg['modes'], hours=elapsed_hours()))
    return 'complete'


# Notebook gọi: python script.py cfg.json (task mặc định là 'tn1')
if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1].endswith('.json') \
        and json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')).get('task', 'tn1') == 'tn1':
    _cfg = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    _cfg.pop('task', None)
    try:
        log('[exit]', run_tiny(_cfg))
    except Exception:
        traceback.print_exc()
        sys.exit(1)
