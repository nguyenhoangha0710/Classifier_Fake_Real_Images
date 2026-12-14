# Phần dùng chung khi train: optimizer, lưu / nạp trạng thái để chạy tiếp, một bước cập nhật trọng số.


def warmup_lr_factor(cfg):
    # warmup tuyến tính trong warmup_steps bước đầu, sau đó giữ nguyên LR
    w = max(1, cfg['warmup_steps'])
    return lambda step: min(1.0, (step + 1) / w)


def gap_loss_weight(cfg, step):
    # trọng số L_gap của CAPD giảm tuyến tính từ lambda_gap_max về 0 trong gap_warmup_steps bước
    if cfg['gap_warmup_steps'] <= 0:
        return 0.0
    return cfg['lambda_gap_max'] * max(0.0, 1.0 - step / cfg['gap_warmup_steps'])


class Trainer:
    """Khung chung cho TinyTrainer và BFreeTrainer.

    Kaggle giới hạn 12 tiếng mỗi phiên, nên trạng thái train (model, optimizer, bước hiện tại...)
    được lưu vào last_state.pt để phiên sau chạy tiếp đúng chỗ.
    """

    def __init__(self, model, cfg, device, folder, signature):
        self.model, self.cfg, self.device, self.folder, self.signature = model, cfg, device, folder, signature
        self.params_lora, self.params_head = model.lora_parameters(), model.head_parameters()
        # LoRA và head dùng learning rate khác nhau
        self.optimizer = torch.optim.AdamW([dict(params=self.params_lora, lr=cfg['lr_lora']),
                                            dict(params=self.params_head, lr=cfg['lr_head'])],
                                           betas=tuple(cfg['betas']), eps=cfg['eps'], weight_decay=cfg['weight_decay'])
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, warmup_lr_factor(cfg))
        self.scaler = torch.amp.GradScaler('cuda', enabled=cfg['precision'] == 'fp16')
        self.stopper = EarlyStopping(cfg['early_stopping'], cfg['patience'], cfg['min_delta'])
        self.trainables = self.params_lora + self.params_head
        self.last = folder / 'last_state.pt'
        self.st = None

    def load_state(self):
        """Nạp last_state.pt nếu có. Trả về True khi đã nạp được."""
        if not self.last.exists():
            return False
        ck = torch.load(self.last, map_location='cpu', weights_only=False)
        if ck['signature'] != self.signature:
            raise ValueError('last_state.pt belongs to a different protocol/config; use a new output_root')
        self.model.load_state_dict(ck['model'], strict=False)
        self.optimizer.load_state_dict(ck['optimizer']); self.scheduler.load_state_dict(ck['scheduler'])
        self.scaler.load_state_dict(ck['scaler']); self.stopper.state.update(ck['stopper'])
        self.st = ck['st']
        return True

    def status_info(self):
        raise NotImplementedError

    def save_state(self, status=None):
        if status:
            self.st['status'] = status
        save_atomic(self.last, dict(model=trainable_state(self.model), optimizer=self.optimizer.state_dict(),
                                    scheduler=self.scheduler.state_dict(), scaler=self.scaler.state_dict(),
                                    stopper=dict(self.stopper.state), st=self.st, signature=self.signature))
        write_json(self.folder / 'status.json', self.status_info())

    def optimizer_step(self):
        """Cắt gradient (nếu có grad_clip), cập nhật trọng số. Trả về (chuẩn gradient, bước có bị bỏ qua không)."""
        self.scaler.unscale_(self.optimizer)
        clip = self.cfg['grad_clip'] if self.cfg['grad_clip'] else float('inf')
        gnorm = float(torch.nn.utils.clip_grad_norm_(self.trainables, clip))
        old = self.scaler.get_scale()
        self.scaler.step(self.optimizer); self.scaler.update(); self.scheduler.step()
        skipped = int(self.scaler.get_scale() < old)   # AMP giảm scale nghĩa là bước này bị bỏ qua
        return gnorm, skipped

    def count_nonfinite(self):
        # loss bị NaN / inf thì bỏ qua ảnh đó; quá nhiều lần thì dừng hẳn
        self.st['nonfinite'] += 1
        if self.st['nonfinite'] > self.cfg['max_nonfinite']:
            self.save_state('failed_nonfinite')
            raise FloatingPointError('Too many nonfinite losses: rerun with precision=fp32')
