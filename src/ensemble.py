from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def delta_ensemble(dfs: List[pd.DataFrame], field_x: float, field_y: float, delta_space: str='atanh', trim_k: int=0, eps: float=1e-06) -> pd.DataFrame:
    if len(dfs) == 0:
        raise ValueError('No fold prediction dfs provided.')
    base = dfs[0].copy()
    base = base.sort_values('game_episode').reset_index(drop=True)
    anchors = base[['anchor_x', 'anchor_y']].to_numpy(dtype=np.float32)
    deltas = []
    for i, df in enumerate(dfs):
        d = df.sort_values('game_episode').reset_index(drop=True)
        if not (d['game_episode'].values == base['game_episode'].values).all():
            raise ValueError(f'Fold df[{i}] game_episode ordering mismatch.')
        a = d[['anchor_x', 'anchor_y']].to_numpy(dtype=np.float32)
        if np.max(np.abs(a - anchors)) > 0.0001:
            raise ValueError(f'Fold df[{i}] anchor mismatch. Check preprocessing consistency.')
        deltas.append(d[['delta_x', 'delta_y']].to_numpy(dtype=np.float32))
    D = np.stack(deltas, axis=0)

    def _trimmed_mean(X: np.ndarray, k: int) -> np.ndarray:
        if k <= 0:
            return X.mean(axis=0)
        K = int(X.shape[0])
        if 2 * k >= K:
            raise ValueError(f'trim_k too large: trim_k={k} with K={K} (need 2*trim_k < K).')
        Xs = np.sort(X, axis=0)
        return Xs[k:K - k].mean(axis=0)
    space = str(delta_space).strip().lower()
    if space in ('atanh', 'logit', 'pre_tanh', 'pretanh'):
        D_clip = np.clip(D, -1.0 + eps, 1.0 - eps)
        Z = np.arctanh(D_clip)
        Zm = _trimmed_mean(Z, int(trim_k))
        Dm = np.tanh(Zm)
    elif space in ('mean', 'tanh', 'raw'):
        Dm = _trimmed_mean(D, int(trim_k))
    else:
        raise ValueError(f"Unknown delta_space={delta_space!r}. Use 'atanh' or 'mean'.")
    end_norm = anchors + Dm
    end_norm = np.clip(end_norm, 0.0, 1.0)
    out = pd.DataFrame({'game_episode': base['game_episode'].values, 'end_x': (end_norm[:, 0] * field_x).astype(np.float32), 'end_y': (end_norm[:, 1] * field_y).astype(np.float32)})
    return out
