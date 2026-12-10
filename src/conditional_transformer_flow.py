"""Conditional feature FM, exact ratio reconstruction, warm-up EMA and resumable fits.

Architecture is a project-specific adaptation inspired by DiT and TabDiff, not
an implementation of either paper. Memory is a per-example learned workspace.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from feature_flow import FeatureFlow, identity_map


def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


class FeatureCodec:
    """Exclude 15 deterministic targets; invert the FIT-ONLY transform to repair.

    The other 138 columns need not be statistically/algebraically independent.
    No physiology claim or guarantee about other derived columns is implied.
    """
    def __init__(self, schema, preprocessor, fit_x):
        self.columns = list(schema['features']['fused'])
        assert len(schema['features']['eeg']) == 153
        assert self.columns == list(preprocessor.feature_columns)
        self.preprocessor = preprocessor
        index = {name: i for i, name in enumerate(self.columns)}
        self.relations = []
        for roi in ['central', 'frontal', 'occipital', 'parietal', 'temporal']:
            for num, den in [('theta', 'alpha'), ('theta', 'beta'), ('alpha', 'beta')]:
                self.relations.append((index[f'eeg_ratio_{num}_{den}_{roi}'],
                                       index[f'eeg_rel_{num}_{roi}'], index[f'eeg_rel_{den}_{roi}']))
        self.ratio_indices = [r[0] for r in self.relations]
        self.base_indices = [i for i in range(153) if i not in self.ratio_indices]
        assert len(self.base_indices) == 138
        fit_x = np.asarray(fit_x, dtype=float)
        if len(fit_x) == 0 or not np.isfinite(fit_x).all():
            raise ValueError('Codec requires finite nonempty training data')
        self.lower = fit_x[:, self.base_indices].min(0)
        self.upper = fit_x[:, self.base_indices].max(0)
        raw = self.preprocessor.inverse_transform(fit_x)
        required = sorted({i for _, a, b in self.relations for i in (a, b)})
        if not (raw[:, required] > 0).all():
            raise ValueError('Training relative powers must be positive')
        self.raw_power_floor = {i: float(raw[:, i].min()) for i in required}

    def encode(self, x):
        return np.asarray(x)[:, self.base_indices]

    def decode(self, base, anchors):
        base = np.asarray(base, dtype=float)
        if not np.isfinite(base).all():
            raise ValueError('Nonfinite generated features')
        result = np.asarray(anchors, dtype=float).copy()
        if base.shape != (len(result), 138):
            raise ValueError('Generated shape does not match conditions')
        clipped = float(((base < self.lower) | (base > self.upper)).mean())
        result[:, self.base_indices] = np.clip(base, self.lower, self.upper)
        raw = self.preprocessor.inverse_transform(result)
        for i, floor in self.raw_power_floor.items():
            raw[:, i] = np.maximum(raw[:, i], floor)
        for ratio, numerator, denominator in self.relations:
            raw[:, ratio] = raw[:, numerator] / raw[:, denominator]
        # FoldPreprocessor expects named columns. Avoid refitting any transform.
        import pandas as pd
        result = self.preprocessor.transform(pd.DataFrame(raw, columns=self.columns))
        result[:, 153:] = anchors[:, 153:]  # preserve exact real eye vectors
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite decoded features')
        return result, {'base_clipped_fraction': clipped,
                        **self.ratio_audit(result)}

    def ratio_audit(self, x):
        raw = self.preprocessor.inverse_transform(x)
        errors = []
        for r, a, b in self.relations:
            if (raw[:, b] <= 0).any():
                raise ValueError('Nonpositive denominator in ratio audit')
            expected = raw[:, a] / raw[:, b]
            errors.extend((np.abs(raw[:, r] - expected) / np.maximum(abs(expected), 1e-12)).tolist())
        return {'ratio_cells': len(errors), 'ratio_max_relative_error': float(np.max(errors)),
                'ratio_fraction_over_1pct': float(np.mean(np.asarray(errors) > .01))}


class ColumnTokenizer(nn.Module):
    def __init__(self, columns, width):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(columns, width) * .02)
        self.identity = nn.Parameter(torch.randn(columns, width) * .02)

    def forward(self, x):
        return x[..., None] * self.weight + self.identity


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class ConditionalBlock(nn.Module):
    def __init__(self, width, heads, multiplier, dropout):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(width, elementwise_affine=False) for _ in range(3)])
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.eye_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, multiplier * width), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(multiplier * width, width))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 9 * width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x, condition, eyes):
        sa, ca, ff = [v.chunk(3, dim=-1) for v in self.modulation(condition).chunk(3, dim=-1)]
        q = modulate(self.norms[0](x), sa[0], sa[1])
        x = x + sa[2][:, None] * self.attention(q, q, q, need_weights=False)[0]
        q = modulate(self.norms[1](x), ca[0], ca[1]); kv = self.eye_norm(eyes)
        x = x + ca[2][:, None] * self.cross_attention(q, kv, kv, need_weights=False)[0]
        return x + ff[2][:, None] * self.mlp(modulate(self.norms[2](x), ff[0], ff[1]))


class SharedMemory(nn.Module):
    def __init__(self, width, heads, tokens):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(tokens, width) * .02)
        self.read = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mix = nn.TransformerEncoderLayer(width, heads, width * 2, dropout=.1,
                                              batch_first=True, norm_first=True)
        self.write = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.gate = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        q = self.queries[None].expand(len(x), -1, -1)
        z = self.norm(x)
        memory = self.mix(q + self.read(q, z, z, need_weights=False)[0])
        return x + self.gate.tanh() * self.write(z, memory, memory, need_weights=False)[0]


class ConditionalFeatureTransformer(nn.Module):
    def __init__(self, n_subjects, config, memory=False):
        super().__init__()
        a = config['architecture']; d = a['width']
        if d % a['heads']:
            raise ValueError('Width must divide heads')
        self.condition_dropout = config['training']['condition_dropout']
        self.eeg = ColumnTokenizer(a['eeg_dim'], d)
        self.eye = ColumnTokenizer(a['eye_dim'], d)
        self.eye_null = nn.Parameter(torch.zeros(a['eye_dim'], d))
        self.class_embedding = nn.Embedding(4, d)
        self.subject_embedding = nn.Embedding(n_subjects + 1, d)
        self.register_buffer('frequencies', torch.exp(torch.linspace(0, math.log(1000), 32)))
        self.time = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        self.condition = nn.Sequential(nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([ConditionalBlock(d, a['heads'], a['ff_multiplier'], a['dropout'])
                                     for _ in range(a['blocks'])])
        self.memory = SharedMemory(d, a['heads'], a['memory_tokens']) if memory else None
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.output = nn.Linear(d, 1)
        nn.init.zeros_(self.output.weight); nn.init.zeros_(self.output.bias)

    def forward(self, x, t, eye, labels, subjects, null_eye=False, null_subject=False):
        masks = torch.zeros(len(x), 3, dtype=torch.bool, device=x.device)
        if self.training:
            masks = torch.rand(len(x), 3, device=x.device) < self.condition_dropout
        masks[:, 0] |= null_eye; masks[:, 2] |= null_subject
        eyes = torch.where(masks[:, 0, None, None], self.eye_null[None], self.eye(eye))
        phase = t[:, None] * self.frequencies * (2 * math.pi)
        time = self.time(torch.cat([phase.sin(), phase.cos()], dim=1))
        condition = self.condition(time + self.class_embedding(torch.where(masks[:, 1], 3, labels)) +
                                   self.subject_embedding(torch.where(masks[:, 2], 0, subjects)))
        h = self.eeg(x)
        for i, block in enumerate(self.blocks):
            h = block(h, condition, eyes)
            if self.memory is not None and i == len(self.blocks) // 2 - 1:
                h = self.memory(h)
        shift, scale = self.final_modulation(condition).chunk(2, dim=-1)
        return self.output(modulate(self.final_norm(h), shift, scale)).squeeze(-1)


def build_model(kind, n_subjects, config):
    if kind == 'resmlp':
        baseline = copy.deepcopy(config)
        baseline['architecture'].update(width=128, blocks=3)
        return FeatureFlow(n_subjects, baseline)
    if kind not in ('transformer', 'transformer_memory'):
        raise ValueError(f'Unknown model {kind}')
    return ConditionalFeatureTransformer(n_subjects, config, memory=kind.endswith('_memory'))


def values(x, y, subjects, mapping, codec, device):
    return (torch.as_tensor(codec.encode(x), dtype=torch.float32, device=device),
            torch.as_tensor(x[:, 153:], dtype=torch.float32, device=device),
            torch.as_tensor(y, dtype=torch.long, device=device),
            torch.tensor([mapping.get(str(s), 0) for s in subjects], dtype=torch.long, device=device))


def warmup_decay(step, maximum):
    # Step 1 copies trained weights: zero initial-state coefficient thereafter.
    return 0.0 if step == 1 else min(maximum, (1 + step) / (10 + step))


@torch.no_grad()
def validation_loss(model, data, seed, repeats=4, batch_size=64, eye_permutation=None):
    z, eye, y, s = data
    if eye_permutation is not None:
        eye = eye[torch.as_tensor(eye_permutation, device=z.device)]
    model.eval(); gen = torch.Generator(device=z.device).manual_seed(seed)
    total = torch.zeros((), device=z.device)
    for _ in range(repeats):
        noise = torch.randn(z.shape, generator=gen, device=z.device)
        t = torch.rand(len(z), generator=gen, device=z.device)
        xt = (1 - t[:, None]) * noise + t[:, None] * z
        for start in range(0, len(z), batch_size):
            sl = slice(start, start + batch_size)
            pred = model(xt[sl], t[sl], eye[sl], y[sl], s[sl])
            total += (pred - (z[sl] - noise[sl])).square().sum()
    result = float(total.item() / (z.numel() * repeats))
    if not math.isfinite(result):
        raise ValueError('Nonfinite validation loss')
    return result


def training_signature(kind, config, x, y, subjects, validation, epochs):
    digest = hashlib.sha256(json.dumps([kind, config, list(map(str, subjects)), epochs], sort_keys=True).encode())
    for array in (x, y):
        digest.update(np.ascontiguousarray(array).tobytes())
    if validation is not None:
        digest.update(json.dumps(list(map(str, validation[2]))).encode())
        for array in validation[:2]:
            digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def train_model(kind, x, y, subjects, codec, config, seed, device, checkpoint=None,
                epochs=None, validation=None, progress=None, stop_after_epoch=None):
    """Resume at the last saved epoch, including optimizer and random states.

    stop_after_epoch is solely for testing interruption/resume. Completed fit
    files hold just inference weights and history, not the large optimizer.
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cfg = config['training']; mapping = identity_map(list(map(str, subjects)))
    signature = training_signature(kind, config, x, y, subjects, validation, epochs) + f':{seed}'
    model = build_model(kind, len(mapping), config).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    data = values(x, y, subjects, mapping, codec, device)
    val = values(*validation, mapping, codec, device) if validation is not None else None
    history = []; best_loss = math.inf; best_state = None; best_epoch = None
    step = 0; stale = 0; first_epoch = 1; previous_seconds = 0.0
    if checkpoint and Path(checkpoint).exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        if saved['signature'] != signature:
            raise ValueError(f'Checkpoint input mismatch: {checkpoint}')
        if saved['status'] == 'complete':
            ema.load_state_dict(saved['state_dict'])
            return ema, mapping, saved['info']
        model.load_state_dict(saved['model']); ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        history = saved['history']; step = saved['step']; stale = saved['stale']
        best_loss = saved['best_loss']; best_state = saved['best_state']; best_epoch = saved['best_epoch']
        first_epoch = saved['epoch'] + 1; previous_seconds = saved['seconds']
        torch.set_rng_state(saved['rng_cpu'].cpu())
        if str(device).startswith('cuda'):
            torch.cuda.set_rng_state(saved['rng_cuda'].cpu(), device)
    started = time.perf_counter(); limit = epochs if epochs is not None else cfg['max_epochs']
    if limit < 1:
        raise ValueError('epochs must be positive')
    if val is not None and len(history) >= cfg['min_epochs'] and stale >= cfg['patience_checks']:
        first_epoch = limit + 1
    z, eye, labels, ids = data
    for epoch in range(first_epoch, limit + 1):
        model.train(); total = 0.0
        for idx in torch.randperm(len(z), device=device).split(cfg['batch_size']):
            noise = torch.randn_like(z[idx]); t = torch.rand(len(idx), device=device)
            prediction = model((1 - t[:, None]) * noise + t[:, None] * z[idx], t, eye[idx], labels[idx], ids[idx])
            loss = (prediction - (z[idx] - noise)).square().mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'], error_if_nonfinite=True)
            optimizer.step(); step += 1
            decay = warmup_decay(step, cfg['ema_decay']) if cfg['ema_warmup'] else cfg['ema_decay']
            with torch.no_grad():
                for p, q in zip(ema.parameters(), model.parameters()):
                    p.lerp_(q, 1 - decay)
            total += loss.item() * len(idx)
        row = {'epoch': epoch, 'training_loss': total / len(z), 'optimizer_steps': step, 'ema_decay': decay}
        if val is not None and (epoch % cfg['validation_every'] == 0 or epoch == limit):
            score = validation_loss(ema, val, seed + 7000, cfg['validation_noise_repeats'], cfg['batch_size'])
            row['validation_loss'] = score
            if score < best_loss:
                best_loss = score; best_epoch = epoch; best_state = copy.deepcopy(ema.state_dict()); stale = 0
            elif epoch >= cfg['min_epochs']:
                stale += 1
        history.append(row)
        should_stop = val is not None and epoch >= cfg['min_epochs'] and stale >= cfg['patience_checks']
        save_now = epoch % cfg['checkpoint_every'] == 0 or epoch == limit or should_stop or epoch == stop_after_epoch
        if save_now:
            elapsed = previous_seconds + time.perf_counter() - started
            if progress:
                progress({**row, 'seconds': elapsed})
            if checkpoint:
                atomic_torch_save({'status': 'running', 'signature': signature, 'epoch': epoch,
                    'model': model.state_dict(), 'ema': ema.state_dict(), 'optimizer': optimizer.state_dict(),
                    'history': history, 'best_loss': best_loss, 'best_state': best_state,
                    'best_epoch': best_epoch, 'step': step, 'stale': stale, 'seconds': elapsed,
                    'rng_cpu': torch.get_rng_state(),
                    'rng_cuda': torch.cuda.get_rng_state(device) if str(device).startswith('cuda') else None}, checkpoint)
        if epoch == stop_after_epoch:
            raise InterruptedError('Requested test interruption after checkpoint')
        if should_stop:
            break
    if val is not None:
        # A resumed checkpoint may already meet the stopping criterion.
        ema.load_state_dict(best_state)
    else:
        best_epoch = limit
    info = {'selected_epochs': best_epoch, 'history': history, 'optimizer_steps': step,
            'seconds': previous_seconds + time.perf_counter() - started,
            'parameter_count': sum(p.numel() for p in model.parameters()),
            'fit_subjects': sorted(mapping), 'n_fit': len(x), 'kind': kind}
    if checkpoint:
        atomic_torch_save({'status': 'complete', 'signature': signature, 'state_dict': ema.state_dict(),
                           'subject_mapping': mapping, 'info': info, 'config': config, 'kind': kind}, checkpoint)
    return ema, mapping, info


@torch.no_grad()
def generate_features(model, mapping, x, y, subjects, anchors, codec, seed, steps=32,
                      batch_size=64, null_eye=False, null_subject=False):
    if steps < 1 or batch_size < 1 or not len(anchors):
        raise ValueError('Positive sampling steps, batch and anchor count required')
    device = next(model.parameters()).device
    _, eye, labels, ids = values(x[anchors], y[anchors], subjects[anchors], mapping, codec, device)
    generator = torch.Generator(device=device).manual_seed(seed)
    h = torch.randn((len(anchors), 138), device=device, generator=generator)
    model.eval()
    for start in range(0, len(h), batch_size):
        sl = slice(start, start + batch_size); state = h[sl]
        for i in range(steps):
            t = torch.full((len(state),), i / steps, device=device)
            state = state + model(state, t, eye[sl], labels[sl], ids[sl],
                                  null_eye=null_eye, null_subject=null_subject) / steps
        h[sl] = state
    return codec.decode(h.cpu().numpy(), x[anchors])
