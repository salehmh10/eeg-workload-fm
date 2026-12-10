"""Small conditional feature-space flow; no held-out identity parameters."""
from __future__ import annotations
import copy
import math
import numpy as np
import torch
from torch import nn


class FiLMBlock(nn.Module):
    def __init__(self, width, condition_dim, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.modulation = nn.Linear(condition_dim, 2 * width)
        self.net = nn.Sequential(nn.Linear(width, width * 2), nn.SiLU(),
                                 nn.Dropout(dropout), nn.Linear(width * 2, width))

    def forward(self, x, condition):
        scale, shift = self.modulation(condition).chunk(2, dim=-1)
        return x + self.net(self.norm(x) * (1 + scale) + shift) / math.sqrt(3)


class FeatureFlow(nn.Module):
    def __init__(self, n_subjects, config):
        super().__init__()
        a = config['architecture']
        self.condition_dropout = config['training']['condition_dropout']
        self.eye_encoder = nn.Sequential(nn.Linear(a['eye_dim'], 64), nn.SiLU(), nn.Linear(64, 64))
        self.eye_null = nn.Parameter(torch.zeros(64))
        self.class_embedding = nn.Embedding(4, 16)  # 3 is null
        self.subject_embedding = nn.Embedding(n_subjects + 1, 16)  # 0 is null
        self.register_buffer('time_frequencies', torch.exp(torch.linspace(0, math.log(1000), 32)))
        self.time_encoder = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
        self.input = nn.Linear(a['eeg_dim'], a['width'])
        self.blocks = nn.ModuleList([FiLMBlock(a['width'], 160, a['dropout']) for _ in range(a['blocks'])])
        self.output = nn.Sequential(nn.LayerNorm(a['width']), nn.SiLU(), nn.Linear(a['width'], a['eeg_dim']))

    def forward(self, x, t, eye, labels, subjects, null_eye=False, null_subject=False):
        b = len(x)
        eye_code = self.eye_encoder(eye)
        eye_mask = torch.full((b,), null_eye, device=x.device, dtype=torch.bool)
        class_mask = torch.zeros(b, device=x.device, dtype=torch.bool)
        subject_mask = torch.full((b,), null_subject, device=x.device, dtype=torch.bool)
        if self.training:
            masks = torch.rand(b, 3, device=x.device) < self.condition_dropout
            eye_mask |= masks[:, 0]; class_mask |= masks[:, 1]; subject_mask |= masks[:, 2]
        eye_code = torch.where(eye_mask[:, None], self.eye_null[None], eye_code)
        label_code = self.class_embedding(torch.where(class_mask, 3, labels))
        subject_code = self.subject_embedding(torch.where(subject_mask, 0, subjects))
        phase = t[:, None] * self.time_frequencies[None] * (2 * math.pi)
        time_code = self.time_encoder(torch.cat([phase.sin(), phase.cos()], dim=1))
        condition = torch.cat([eye_code, label_code, subject_code, time_code], dim=1)
        h = self.input(x)
        for block in self.blocks:
            h = block(h, condition)
        return self.output(h)


def identity_map(subjects):
    return {s: i + 1 for i, s in enumerate(sorted(set(subjects)))}


def tensors(x, y, subjects, mapping, device):
    return (torch.tensor(x[:, :153], dtype=torch.float32, device=device),
            torch.tensor(x[:, 153:], dtype=torch.float32, device=device),
            torch.tensor(y, dtype=torch.long, device=device),
            torch.tensor([mapping.get(s, 0) for s in subjects], dtype=torch.long, device=device))


@torch.no_grad()
def fixed_flow_loss(model, values, seed, repeats=4, eye_permutation=None):
    z, eye, y, s = values
    if eye_permutation is not None:
        eye = eye[torch.as_tensor(eye_permutation, device=z.device)]
    gen = torch.Generator(device=z.device).manual_seed(seed)
    model.eval()
    losses = []
    for _ in range(repeats):
        noise = torch.randn(z.shape, device=z.device, generator=gen)
        t = torch.rand(len(z), device=z.device, generator=gen)
        pred = model((1 - t[:, None]) * noise + t[:, None] * z, t, eye, y, s)
        losses.append(((pred - (z - noise)) ** 2).mean().item())
    return float(np.mean(losses))


def train_flow(x, y, subjects, config, seed, device, epochs=None, validation=None):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    mapping = identity_map(subjects)
    model = FeatureFlow(len(mapping), config).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=config['training']['learning_rate'],
                           weight_decay=config['training']['weight_decay'])
    z, eye, labels, ids = tensors(x, y, subjects, mapping, device)
    val = tensors(*validation, mapping, device) if validation is not None else None
    cfg = config['training']; history = []; best_loss = float('inf'); best_epoch = None; best_state = None; stale = 0
    for epoch in range(1, (epochs or cfg['max_epochs']) + 1):
        model.train(); losses = []
        for idx in torch.randperm(len(z), device=device).split(cfg['batch_size']):
            noise = torch.randn_like(z[idx]); t = torch.rand(len(idx), device=device)
            xt = (1 - t[:, None]) * noise + t[:, None] * z[idx]
            loss = (model(xt, t, eye[idx], labels[idx], ids[idx]) - (z[idx] - noise)).square().mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite flow loss')
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'], error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for p, q in zip(ema.parameters(), model.parameters()):
                    p.lerp_(q, 1 - cfg['ema_decay'])
            losses.append(loss.item())
        row = {'epoch': epoch, 'training_loss': float(np.mean(losses))}
        if val is not None and (epoch % cfg['validation_every'] == 0 or epoch == cfg['max_epochs']):
            score = fixed_flow_loss(ema, val, seed + 7000, cfg['validation_noise_repeats'])
            row['validation_loss'] = score
            if score < best_loss:
                best_loss = score; best_epoch = epoch; best_state = copy.deepcopy(ema.state_dict()); stale = 0
            elif epoch >= cfg['min_epochs']:
                stale += 1
        history.append(row)
        if val is not None and epoch >= cfg['min_epochs'] and stale >= cfg['patience_checks']:
            break
    if val is not None:
        ema.load_state_dict(best_state)
    else:
        best_epoch = epochs
    return ema, mapping, {'selected_epochs': best_epoch, 'history': history,
                          'parameter_count': sum(p.numel() for p in model.parameters()),
                          'fit_subjects': sorted(mapping), 'n_fit': len(x)}


@torch.no_grad()
def generate(model, mapping, x, y, subjects, anchors, seed, bounds, steps=32, null_eye=False, null_subject=False):
    device = next(model.parameters()).device
    _, eye, labels, ids = tensors(x[anchors], y[anchors], subjects[anchors], mapping, device)
    gen = torch.Generator(device=device).manual_seed(seed)
    h = torch.randn((len(anchors), 153), device=device, generator=gen)
    model.eval()
    for i in range(steps):
        t = torch.full((len(h),), i / steps, device=device)
        h = h + model(h, t, eye, labels, ids, null_eye=null_eye, null_subject=null_subject) / steps
    raw = h.cpu().numpy().astype(float)
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite generated features')
    low, high = bounds
    clipped = float(((raw < low) | (raw > high)).mean())
    result = x[anchors].copy(); result[:, :153] = np.clip(raw, low, high)
    return result, {'clipped_fraction': clipped, 'raw_min': float(raw.min()), 'raw_max': float(raw.max())}


def shuffle_within_groups(subjects, labels, seed):
    rng = np.random.default_rng(seed); result = np.arange(len(labels))
    for s, c in sorted(set(zip(subjects, labels))):
        idx = np.flatnonzero((subjects == s) & (labels == c))
        if len(idx) > 1:
            order = rng.permutation(idx)
            result[order] = np.roll(order, 1)  # no fixed point within non-singleton groups
    return result
