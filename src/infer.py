from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from hydra.utils import to_absolute_path
from torch import nn
from tqdm import tqdm

try:
    from .data import build_test_sequence_from_path
except ImportError:  # pragma: no cover - supports `python src/train.py`
    from data import build_test_sequence_from_path


def predict_test_delta(model: nn.Module, submission_df: pd.DataFrame, vocabs: dict, device: str, field_x: float, field_y: float, max_tail_k: int, dt_clip_sec: float, dt_norm_ref_sec: float) -> pd.DataFrame:
    model.eval()
    rows: List[Dict[str, float]] = []
    for _, row in tqdm(submission_df.iterrows(), total=len(submission_df), desc='Inference'):
        episode_path = to_absolute_path(str(row['path']))
        num, cat, anchor = build_test_sequence_from_path(episode_path, field_x=field_x, field_y=field_y, vocabs=vocabs, max_tail_k=max_tail_k, dt_clip_sec=dt_clip_sec, dt_norm_ref_sec=dt_norm_ref_sec)
        x_num = torch.tensor(num, dtype=torch.float32).unsqueeze(0).to(device)
        x_cat = torch.tensor(cat, dtype=torch.long).unsqueeze(0).to(device)
        length = torch.tensor([num.shape[0]]).to(device)
        with torch.no_grad():
            pred = model(x_num, x_cat, length).detach().cpu().numpy()[0]
        rows.append({'game_episode': str(row['game_episode']), 'anchor_x': float(anchor[0]), 'anchor_y': float(anchor[1]), 'delta_x': float(pred[0]), 'delta_y': float(pred[1])})
    return pd.DataFrame(rows)
