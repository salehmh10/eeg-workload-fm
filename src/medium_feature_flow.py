"""Medium FiLM ResMLP FM. New fits only; legacy run implementations unchanged."""
from __future__ import annotations
import copy
import math
import time
from pathlib import Path
import numpy as np
import torch
from feature_flow import FeatureFlow, identity_map
from conditional_transformer_flow import (atomic_torch_save, values, validation_loss,
                                          warmup_decay, training_signature)


def train_medium(x, y, subjects, codec, config, seed, device, checkpoint,
                 epochs=None, validation=None):
    torch.manual_seed(seed)
    if str(device).startswith('cuda'):
        torch.cuda.manual_seed_all(seed)
    cfg = config['training']
    signature = training_signature('medium_resmlp', config, x, y, subjects, validation, epochs) + f':{seed}'
    mapping = identity_map(list(map(str, subjects)))
    model = FeatureFlow(len(mapping), config).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    data = values(x, y, subjects, mapping, codec, device)
    val = values(*validation, mapping, codec, device) if validation is not None else None
    checkpoint = Path(checkpoint)
    history = []; best_loss = math.inf; best_state = None; best_epoch = None
    step = 0; stale = 0; start_epoch = 1; prior_seconds = 0.
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        if saved['signature'] != signature:
            raise ValueError(f'Checkpoint input mismatch: {checkpoint}')
        if saved['status'] == 'complete':
            ema.load_state_dict(saved['state_dict'])
            return ema, mapping, saved['info']
        model.load_state_dict(saved['model']); ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        history = saved['history']; best_loss = saved['best_loss']; best_state = saved['best_state']
        best_epoch = saved['best_epoch']; stale = saved['stale']; step = saved['step']
        start_epoch = saved['epoch'] + 1; prior_seconds = saved['seconds']
        torch.set_rng_state(saved['rng_cpu'].cpu())
        if str(device).startswith('cuda'):
            torch.cuda.set_rng_state(saved['rng_cuda'].cpu(), device)
    limit = cfg['max_epochs'] if epochs is None else int(epochs)
    assert limit > 0
    if val is not None and len(history) >= cfg['min_epochs'] and stale >= cfg['patience_checks']:
        start_epoch = limit + 1
    started = time.perf_counter()
    z, eye, labels, ids = data
    for epoch in range(start_epoch, limit + 1):
        model.train(); total = 0.
        for idx in torch.randperm(len(z), device=device).split(cfg['batch_size']):
            noise = torch.randn_like(z[idx]); t = torch.rand(len(idx), device=device)
            pred = model((1-t[:,None])*noise+t[:,None]*z[idx], t, eye[idx], labels[idx], ids[idx])
            loss = (pred-(z[idx]-noise)).square().mean()
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'], error_if_nonfinite=True)
            optimizer.step(); step += 1
            decay = warmup_decay(step, cfg['ema_decay'])
            with torch.no_grad():
                for a, b in zip(ema.parameters(), model.parameters()): a.lerp_(b, 1-decay)
            total += loss.item() * len(idx)
        row = {'epoch':epoch, 'training_loss':total/len(z), 'optimizer_steps':step, 'ema_decay':decay}
        if val is not None and (epoch % cfg['validation_every'] == 0 or epoch == limit):
            score = validation_loss(ema, val, seed+7000, cfg['validation_noise_repeats'], cfg['batch_size'])
            row['validation_loss'] = score
            if score < best_loss:
                best_loss = score; best_state = copy.deepcopy(ema.state_dict()); best_epoch = epoch; stale = 0
            elif epoch >= cfg['min_epochs']: stale += 1
        history.append(row)
        stop = val is not None and epoch >= cfg['min_epochs'] and stale >= cfg['patience_checks']
        if epoch % cfg['checkpoint_every'] == 0 or epoch == limit or stop:
            elapsed = prior_seconds + time.perf_counter()-started
            atomic_torch_save({'status':'running', 'signature':signature, 'epoch':epoch,
                'model':model.state_dict(), 'ema':ema.state_dict(), 'optimizer':optimizer.state_dict(),
                'history':history, 'best_loss':best_loss, 'best_state':best_state, 'best_epoch':best_epoch,
                'stale':stale, 'step':step, 'seconds':elapsed, 'rng_cpu':torch.get_rng_state(),
                'rng_cuda':torch.cuda.get_rng_state(device) if str(device).startswith('cuda') else None}, checkpoint)
        if stop: break
    if val is not None: ema.load_state_dict(best_state)
    else: best_epoch = limit
    info = {'selected_epochs':best_epoch, 'history':history, 'optimizer_steps':step,
            'seconds':prior_seconds+time.perf_counter()-started,
            'parameter_count':sum(p.numel() for p in model.parameters()),
            'n_fit':len(x), 'fit_subjects':sorted(mapping), 'seed':seed}
    atomic_torch_save({'status':'complete', 'signature':signature, 'state_dict':ema.state_dict(),
                      'subject_mapping':mapping, 'info':info, 'config':config}, checkpoint)
    return ema, mapping, info


def nested_anchors(subjects, labels, seed):
    """3N rows; the first rounded N/2 are stratified without replacement.

    Each full N block is a permutation. Larger ratios are nested prefixes,
    and every eye condition occurs exactly three times in the largest pool.
    """
    from classic_experiments import matching_anchors
    rng = np.random.default_rng(seed)
    half = matching_anchors(subjects, labels, .5, seed)
    remainder = np.setdiff1d(np.arange(len(labels)), half)
    return np.concatenate([rng.permutation(half), rng.permutation(remainder),
                           rng.permutation(len(labels)), rng.permutation(len(labels))])
