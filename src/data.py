from __future__ import annotations

import gzip
import hashlib
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from tqdm import tqdm

try:
    from .features import NO_END_TYPES, unify_frame_to_ref_team
except ImportError:  # pragma: no cover - supports `python src/train.py`
    from features import NO_END_TYPES, unify_frame_to_ref_team


def build_vocabs(train_csv_path: str):
    df = pd.read_csv(train_csv_path)

    def make_map(series):
        vals = series.fillna('None').astype(str).unique().tolist()
        vals = sorted(vals)
        return {v: i + 2 for i, v in enumerate(vals)}
    vocabs = {'player_id': make_map(df['player_id']), 'team_id': make_map(df['team_id']), 'type_name': make_map(df['type_name']), 'result_name': make_map(df['result_name'])}
    sizes = {k: len(v) + 2 for k, v in vocabs.items()}
    return (vocabs, sizes)

def build_train_episodes(train_csv_path: str, field_x: float, field_y: float, vocabs: dict, max_tail_k: int=0, target_policy: str='all_pass', dt_clip_sec: float=60.0, dt_norm_ref_sec: float=60.0) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[int], List[str]]:
    df = pd.read_csv(train_csv_path)
    sort_cols = ['game_episode'] + (['action_id'] if 'action_id' in df.columns else []) + ['time_seconds']
    df = df.sort_values(sort_cols, kind='mergesort').reset_index(drop=True)
    episodes_num: List[np.ndarray] = []
    episodes_cat: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    sample_game_ids: List[int] = []
    sample_episode_keys: List[str] = []

    def map_idx(g: pd.DataFrame, col: str, vocab: dict) -> np.ndarray:
        vals = g[col].fillna('None').astype(str).values
        return np.asarray([vocab.get(v, 1) for v in vals], dtype=np.int64)
    desc = f'Build samples (train: {target_policy})'
    for game_episode, g in tqdm(df.groupby('game_episode'), desc=desc):
        if max_tail_k and max_tail_k > 0:
            g = g.tail(int(max_tail_k)).reset_index(drop=True)
        type_vals = g['type_name'].fillna('None').astype(str).values
        pass_indices = np.where(type_vals.astype(str) == 'Pass')[0]
        if len(pass_indices) == 0:
            continue
        tp = str(target_policy).strip().lower()
        if tp not in ('all_pass', 'last_pass'):
            raise ValueError(f"Invalid target_policy={target_policy!r}. Use 'all_pass' or 'last_pass'.")
        if tp == 'last_pass':
            if len(type_vals) > 0 and str(type_vals[-1]) == 'Pass':
                pass_indices = np.array([len(type_vals) - 1], dtype=int)
            else:
                pass_indices = np.array([int(pass_indices[-1])], dtype=int)
        game_id = int(str(game_episode).split('_', 1)[0])
        episode_key = str(game_episode)
        team_vals = g['team_id'].astype(int).values
        uniq_teams = list(dict.fromkeys(team_vals.tolist()))
        unified_cache: dict[int, pd.DataFrame] = {}
        for t_id in uniq_teams:
            unified_cache[int(t_id)] = unify_frame_to_ref_team(g, ref_team_id=int(t_id), field_x=field_x, field_y=field_y)
        for t_idx in pass_indices:
            ref_team = int(team_vals[t_idx])
            g_ref = unified_cache[ref_team].iloc[:t_idx + 1].reset_index(drop=True)
            g_ref = g_ref.copy()
            g_ref.loc[g_ref.index[-1], 'result_name'] = 'None'
            sx_abs = (g_ref['start_x'].values / field_x).astype(np.float32)
            sy_abs = (g_ref['start_y'].values / field_y).astype(np.float32)
            ex_raw = g_ref['end_x'].values.astype(np.float32)
            ey_raw = g_ref['end_y'].values.astype(np.float32)
            anchor_x = float(sx_abs[-1])
            anchor_y = float(sy_abs[-1])
            if np.isnan(ex_raw[-1]) or np.isnan(ey_raw[-1]):
                continue
            tgt = np.asarray([float(ex_raw[-1] / field_x) - anchor_x, float(ey_raw[-1] / field_y) - anchor_y], dtype=np.float32)
            targets.append(tgt)
            sample_game_ids.append(game_id)
            sample_episode_keys.append(episode_key)
            T = len(g_ref)
            type_names = g_ref['type_name'].values
            no_end = np.isin(type_names, list(NO_END_TYPES))
            end_ok = ~np.isnan(ex_raw) & ~np.isnan(ey_raw)
            end_mask = (end_ok & ~no_end).astype(np.float32)
            end_mask[-1] = 0.0
            ex_abs = (np.nan_to_num(ex_raw, nan=0.0) / field_x).astype(np.float32)
            ey_abs = (np.nan_to_num(ey_raw, nan=0.0) / field_y).astype(np.float32)
            ex_abs_filled = np.where(end_mask > 0, ex_abs, sx_abs).astype(np.float32)
            ey_abs_filled = np.where(end_mask > 0, ey_abs, sy_abs).astype(np.float32)
            sx_rel = (sx_abs - anchor_x).astype(np.float32)
            sy_rel = (sy_abs - anchor_y).astype(np.float32)
            ex_rel = (ex_abs_filled - anchor_x).astype(np.float32)
            ey_rel = (ey_abs_filled - anchor_y).astype(np.float32)
            ex_rel_filled = np.where(end_mask > 0, ex_rel, 0.0).astype(np.float32)
            ey_rel_filled = np.where(end_mask > 0, ey_rel, 0.0).astype(np.float32)
            dx = np.where(end_mask > 0, ex_rel - sx_rel, 0.0).astype(np.float32)
            dy = np.where(end_mask > 0, ey_rel - sy_rel, 0.0).astype(np.float32)
            dx_m = (dx * field_x).astype(np.float32)
            dy_m = (dy * field_y).astype(np.float32)
            dist_m = np.sqrt(dx_m * dx_m + dy_m * dy_m).astype(np.float32)
            diag = float(np.sqrt(field_x * field_x + field_y * field_y))
            dist = (dist_m / diag).astype(np.float32)
            ang = np.arctan2(dy_m, dx_m).astype(np.float32)
            eps_m = 0.001
            valid_dir = (end_mask > 0) & (dist_m > eps_m)
            angle_sin = np.where(valid_dir, np.sin(ang), 0.0).astype(np.float32)
            angle_cos = np.where(valid_dir, np.cos(ang), 0.0).astype(np.float32)
            t = g_ref['time_seconds'].values.astype(np.float32)
            dt = np.diff(t, prepend=t[0])
            dt = np.clip(dt, 0.0, dt_clip_sec).astype(np.float32)
            dt = (np.log1p(dt) / np.log1p(dt_norm_ref_sec)).astype(np.float32)
            t_abs = g_ref['time_seconds'].values.astype(np.float32)
            t_abs = np.clip(t_abs, 0.0, 4000.0).astype(np.float32)
            t_abs_log = (np.log1p(t_abs) / np.log1p(3600.0)).astype(np.float32)
            if 'period_id' in g_ref.columns:
                is_second_half = (g_ref['period_id'].values.astype(np.int64) == 2).astype(np.float32)
            else:
                is_second_half = np.zeros((T,), dtype=np.float32)
            if T > 1:
                idx = np.arange(T, dtype=np.float32)
                denom = float(T - 1)
                idx_norm = (idx / denom).astype(np.float32)
                steps_to_target = ((denom - idx) / denom).astype(np.float32)
            else:
                idx_norm = np.zeros((T,), dtype=np.float32)
                steps_to_target = np.zeros((T,), dtype=np.float32)
            anchor_x_feat = np.full((T,), anchor_x, dtype=np.float32)
            anchor_y_feat = np.full((T,), anchor_y, dtype=np.float32)
            num = np.stack([sx_abs, sy_abs, ex_abs_filled, ey_abs_filled, sx_rel, sy_rel, ex_rel_filled, ey_rel_filled, end_mask, dx, dy, dist, angle_sin, angle_cos, dt, t_abs_log, is_second_half, idx_norm, steps_to_target, anchor_x_feat, anchor_y_feat], axis=1).astype(np.float32)
            cat = np.stack([map_idx(g_ref, 'player_id', vocabs['player_id']), map_idx(g_ref, 'team_id', vocabs['team_id']), map_idx(g_ref, 'type_name', vocabs['type_name']), map_idx(g_ref, 'result_name', vocabs['result_name'])], axis=1).astype(np.int64)
            episodes_num.append(num)
            episodes_cat.append(cat)
    return (episodes_num, episodes_cat, targets, sample_game_ids, sample_episode_keys)

def build_test_sequence_from_path(episode_csv_path: str, field_x: float, field_y: float, vocabs: dict, max_tail_k: int=0, dt_clip_sec: float=60.0, dt_norm_ref_sec: float=60.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    g = pd.read_csv(episode_csv_path)
    sort_cols = (['action_id'] if 'action_id' in g.columns else []) + ['time_seconds']
    g = g.sort_values(sort_cols, kind='mergesort').reset_index(drop=True)
    if max_tail_k and max_tail_k > 0:
        g = g.tail(int(max_tail_k)).reset_index(drop=True)
    ref_team = int(g['team_id'].iloc[-1])
    g = unify_frame_to_ref_team(g, ref_team_id=ref_team, field_x=field_x, field_y=field_y)
    g = g.copy()
    g.loc[g.index[-1], 'result_name'] = 'None'
    T = len(g)
    sx_abs = (g['start_x'].values / field_x).astype(np.float32)
    sy_abs = (g['start_y'].values / field_y).astype(np.float32)
    type_names = g['type_name'].values
    no_end = np.isin(type_names, list(NO_END_TYPES))
    ex_raw = g['end_x'].values.astype(np.float32)
    ey_raw = g['end_y'].values.astype(np.float32)
    end_ok = ~np.isnan(ex_raw) & ~np.isnan(ey_raw)
    end_mask = (end_ok & ~no_end).astype(np.float32)
    ex_abs = (np.nan_to_num(ex_raw, nan=0.0) / field_x).astype(np.float32)
    ey_abs = (np.nan_to_num(ey_raw, nan=0.0) / field_y).astype(np.float32)
    ex_abs = np.where(end_mask > 0, ex_abs, sx_abs).astype(np.float32)
    ey_abs = np.where(end_mask > 0, ey_abs, sy_abs).astype(np.float32)
    ex_abs_filled = ex_abs
    ey_abs_filled = ey_abs
    anchor_x = float(sx_abs[-1])
    anchor_y = float(sy_abs[-1])
    sx_rel = (sx_abs - anchor_x).astype(np.float32)
    sy_rel = (sy_abs - anchor_y).astype(np.float32)
    ex_rel = (ex_abs_filled - anchor_x).astype(np.float32)
    ey_rel = (ey_abs_filled - anchor_y).astype(np.float32)
    ex_rel_filled = np.where(end_mask > 0, ex_rel, 0.0).astype(np.float32)
    ey_rel_filled = np.where(end_mask > 0, ey_rel, 0.0).astype(np.float32)
    dx = np.where(end_mask > 0, ex_rel - sx_rel, 0.0).astype(np.float32)
    dy = np.where(end_mask > 0, ey_rel - sy_rel, 0.0).astype(np.float32)
    dx_m = (dx * field_x).astype(np.float32)
    dy_m = (dy * field_y).astype(np.float32)
    dist_m = np.sqrt(dx_m * dx_m + dy_m * dy_m).astype(np.float32)
    diag = float(np.sqrt(field_x * field_x + field_y * field_y))
    dist = (dist_m / diag).astype(np.float32)
    ang = np.arctan2(dy_m, dx_m).astype(np.float32)
    eps_m = 0.001
    valid_dir = (end_mask > 0) & (dist_m > eps_m)
    angle_sin = np.where(valid_dir, np.sin(ang), 0.0).astype(np.float32)
    angle_cos = np.where(valid_dir, np.cos(ang), 0.0).astype(np.float32)
    t = g['time_seconds'].values.astype(np.float32)
    dt = np.diff(t, prepend=t[0])
    dt = np.clip(dt, 0.0, dt_clip_sec).astype(np.float32)
    dt = (np.log1p(dt) / np.log1p(dt_norm_ref_sec)).astype(np.float32)
    t_abs = g['time_seconds'].values.astype(np.float32)
    t_abs = np.clip(t_abs, 0.0, 4000.0).astype(np.float32)
    t_abs_log = (np.log1p(t_abs) / np.log1p(3600.0)).astype(np.float32)
    if 'period_id' in g.columns:
        is_second_half = (g['period_id'].values.astype(np.int64) == 2).astype(np.float32)
    else:
        is_second_half = np.zeros((T,), dtype=np.float32)
    if T > 1:
        idx = np.arange(T, dtype=np.float32)
        denom = float(T - 1)
        idx_norm = (idx / denom).astype(np.float32)
        steps_to_target = ((denom - idx) / denom).astype(np.float32)
    else:
        idx_norm = np.zeros((T,), dtype=np.float32)
        steps_to_target = np.zeros((T,), dtype=np.float32)
    anchor_x_feat = np.full((T,), anchor_x, dtype=np.float32)
    anchor_y_feat = np.full((T,), anchor_y, dtype=np.float32)
    num = np.stack([sx_abs, sy_abs, ex_abs_filled, ey_abs_filled, sx_rel, sy_rel, ex_rel_filled, ey_rel_filled, end_mask, dx, dy, dist, angle_sin, angle_cos, dt, t_abs_log, is_second_half, idx_norm, steps_to_target, anchor_x_feat, anchor_y_feat], axis=1).astype(np.float32)

    def map_idx(col: str, vocab: dict) -> np.ndarray:
        vals = g[col].fillna('None').astype(str).values
        return np.asarray([vocab.get(v, 1) for v in vals], dtype=np.int64)
    cat = np.stack([map_idx('player_id', vocabs['player_id']), map_idx('team_id', vocabs['team_id']), map_idx('type_name', vocabs['type_name']), map_idx('result_name', vocabs['result_name'])], axis=1).astype(np.int64)
    anchor = np.asarray([anchor_x, anchor_y], dtype=np.float32)
    return (num, cat, anchor)

class EpisodeDataset(Dataset):

    def __init__(self, episodes_num: List[np.ndarray], episodes_cat: List[np.ndarray], targets: List[np.ndarray]):
        self.episodes_num = episodes_num
        self.episodes_cat = episodes_cat
        self.targets = targets

    def __len__(self) -> int:
        return len(self.episodes_num)

    def __getitem__(self, idx: int):
        num = torch.tensor(self.episodes_num[idx], dtype=torch.float32)
        cat = torch.tensor(self.episodes_cat[idx], dtype=torch.long)
        tgt = torch.tensor(self.targets[idx], dtype=torch.float32)
        length = num.size(0)
        return (num, cat, length, tgt)

def collate_fn(batch):
    nums, cats, lengths, tgts = zip(*batch)
    lengths = torch.tensor(lengths, dtype=torch.long)
    padded_num = pad_sequence(nums, batch_first=True)
    padded_cat = pad_sequence(cats, batch_first=True)
    tgts = torch.stack(tgts, dim=0)
    return (padded_num, padded_cat, lengths, tgts)
EPISODE_CACHE_FORMAT_VERSION = 2

def _sha1_json(obj: Any) -> str:
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha1(s.encode('utf-8')).hexdigest()

def _vocab_sizes_from_vocabs(vocabs: dict) -> Dict[str, int]:
    return {k: int(len(v) + 2) for k, v in vocabs.items()}

def _is_episode_pack_valid(pack: 'EpisodePack', expected_meta: Dict[str, Any]) -> Tuple[bool, str]:
    if not isinstance(pack, EpisodePack):
        return (False, 'not EpisodePack')
    m = pack.meta or {}
    for k, v in expected_meta.items():
        if m.get(k) != v:
            return (False, f'meta mismatch: {k} (cached={m.get(k)!r}, expected={v!r})')
    n = len(pack.episodes_num)
    if n == 0:
        return (False, 'empty pack')
    if not len(pack.episodes_cat) == n == len(pack.targets) == len(pack.episode_game_ids) == len(pack.episode_keys):
        return (False, 'length mismatch among episodes_* / targets / ids / keys')
    exp_num_dim = int(expected_meta.get('num_feature_dim', -1))
    exp_cat_dim = int(expected_meta.get('cat_feature_dim', -1))
    exp_tgt_dim = int(expected_meta.get('target_dim', 2))
    num0 = pack.episodes_num[0]
    cat0 = pack.episodes_cat[0]
    tgt0 = pack.targets[0]
    if num0.ndim != 2 or num0.shape[1] != exp_num_dim:
        return (False, f"num feature dim mismatch: got {getattr(num0, 'shape', None)}, expected (*,{exp_num_dim})")
    if cat0.ndim != 2 or cat0.shape[1] != exp_cat_dim:
        return (False, f"cat feature dim mismatch: got {getattr(cat0, 'shape', None)}, expected (*,{exp_cat_dim})")
    if np.asarray(tgt0).shape[-1] != exp_tgt_dim:
        return (False, f'target dim mismatch: got {np.asarray(tgt0).shape}, expected (*,{exp_tgt_dim})')
    return (True, 'ok')

@dataclass
class EpisodePack:
    episodes_num: List[np.ndarray]
    episodes_cat: List[np.ndarray]
    targets: List[np.ndarray]
    episode_game_ids: List[int]
    episode_keys: List[str]
    meta: Dict[str, Any]

def _get_cfg_param(stage_cfg: Any, key: str, fallback: Any) -> Any:
    try:
        if stage_cfg is not None and key in stage_cfg and (stage_cfg[key] is not None):
            return stage_cfg[key]
    except Exception:
        pass
    return fallback

def _train_csv_fingerprint(train_csv_path: str) -> str:
    st = os.stat(train_csv_path)
    return f'{st.st_size}-{int(st.st_mtime)}'

def _episode_cache_path(cfg: DictConfig, train_csv_path: str, vocabs: dict, target_policy: str, max_tail_k: int, field_x: float, field_y: float, dt_clip_sec: float, dt_norm_ref_sec: float) -> Tuple[Path, Dict[str, Any], bool]:
    cache_enabled = bool(getattr(cfg.output, 'episode_cache_enabled', True))
    compress = bool(getattr(cfg.output, 'episode_cache_compress', True))
    cache_dir_cfg = str(getattr(cfg.output, 'episode_cache_dir', 'cache/episodes_kfold_v3'))
    cache_dir = Path(to_absolute_path(cache_dir_cfg))
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = _train_csv_fingerprint(train_csv_path)
    raw_key = f'{Path(train_csv_path).name}|{fp}|{target_policy}|tail{max_tail_k}|fx{field_x}|fy{field_y}|dt{dt_clip_sec}|norm{dt_norm_ref_sec}'
    h = hashlib.sha1(raw_key.encode('utf-8')).hexdigest()[:12]
    fname = f'episodes_{h}_{target_policy}_tail{max_tail_k}.pkl'
    if compress:
        fname += '.gz'
    vocab_sizes = _vocab_sizes_from_vocabs(vocabs)
    vocab_sig = _sha1_json(vocab_sizes)[:12]
    no_end_sig = _sha1_json(sorted(list(NO_END_TYPES)))[:12]
    meta = {'train_csv': os.path.abspath(train_csv_path), 'train_fp': fp, 'target_policy': str(target_policy), 'max_tail_k': int(max_tail_k), 'field_x': float(field_x), 'field_y': float(field_y), 'dt_clip_sec': float(dt_clip_sec), 'dt_norm_ref_sec': float(dt_norm_ref_sec), 'format_version': EPISODE_CACHE_FORMAT_VERSION, 'num_feature_dim': 21, 'cat_feature_dim': 4, 'target_dim': 2, 'vocab_sizes': vocab_sizes, 'vocab_sig': vocab_sig, 'no_end_types_sig': no_end_sig}
    return (cache_dir / fname, meta, cache_enabled and True)

def _load_pickle(path: Path) -> Any:
    if str(path).endswith('.gz'):
        with gzip.open(path, 'rb') as f:
            return pickle.load(f)
    with open(path, 'rb') as f:
        return pickle.load(f)

def _save_pickle(path: Path, obj: Any) -> None:
    tmp = Path(str(path) + '.tmp')
    if str(path).endswith('.gz'):
        with gzip.open(tmp, 'wb') as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        with open(tmp, 'wb') as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)

def get_or_build_stage_episodes(cfg: DictConfig, *, train_csv_path: str, vocabs: dict, target_policy: str, max_tail_k: int, field_x: float, field_y: float, dt_clip_sec: float, dt_norm_ref_sec: float) -> EpisodePack:
    cache_path, meta, cache_enabled = _episode_cache_path(cfg=cfg, train_csv_path=train_csv_path, vocabs=vocabs, target_policy=target_policy, max_tail_k=max_tail_k, field_x=field_x, field_y=field_y, dt_clip_sec=dt_clip_sec, dt_norm_ref_sec=dt_norm_ref_sec)
    if cache_enabled and cache_path.exists():
        try:
            pack = _load_pickle(cache_path)
            if isinstance(pack, dict):
                pack = EpisodePack(**pack)
            ok, reason = _is_episode_pack_valid(pack, meta)
            if ok:
                print(f'[cache] load stage episodes: {cache_path} (episodes={len(pack.episodes_num)})')
                return pack
            else:
                print(f'[cache] stale/mismatch -> rebuild: {cache_path} ({reason})')
        except Exception as e:
            print(f'[cache] failed to load -> rebuild: {cache_path} (err={e})')
    episodes_num, episodes_cat, targets, episode_game_ids, episode_keys = build_train_episodes(train_csv_path=train_csv_path, field_x=field_x, field_y=field_y, vocabs=vocabs, max_tail_k=max_tail_k, target_policy=target_policy, dt_clip_sec=dt_clip_sec, dt_norm_ref_sec=dt_norm_ref_sec)
    pack = EpisodePack(episodes_num=episodes_num, episodes_cat=episodes_cat, targets=targets, episode_game_ids=episode_game_ids, episode_keys=episode_keys, meta=meta)
    if cache_enabled:
        _save_pickle(cache_path, pack.__dict__)
        print(f'[cache] save stage episodes: {cache_path} (episodes={len(episodes_num)})')
    return pack

def prepare_required_stage_episodes(cfg: DictConfig, *, train_csv_path: str, vocabs: dict) -> Dict[Tuple[str, int], EpisodePack]:
    field_x = float(cfg.data.field_x)
    field_y = float(cfg.data.field_y)
    dt_clip_sec = float(getattr(cfg.data, 'dt_clip_sec', 60.0))
    dt_norm_ref_sec = float(getattr(cfg.data, 'dt_norm_ref_sec', 60.0))
    target_policy = str(getattr(cfg.data, 'target_policy', 'all_pass')).strip()
    two_stage = bool(getattr(cfg.train, 'two_stage', False))
    resume_path = str(getattr(cfg.train, 'resume_path', '') or '').strip()
    stage2_cfg = cfg.train.stage2 if 'stage2' in cfg.train else None
    stages: List[Tuple[str, str, Any]] = []
    if two_stage:
        if resume_path:
            stages = [('finetune', 'last_pass', stage2_cfg)]
        else:
            stages = [('pretrain', 'all_pass', cfg.train), ('finetune', 'last_pass', stage2_cfg)]
    else:
        stages = [('train', target_policy, cfg.train)]
    required: Dict[Tuple[str, int], EpisodePack] = {}
    for _, stage_policy, stage_cfg in stages:
        max_tail_k = int(_get_cfg_param(stage_cfg, 'max_tail_k', getattr(cfg.data, 'max_tail_k', 0)))
        key = (str(stage_policy).strip().lower(), int(max_tail_k))
        if key in required:
            continue
        required[key] = get_or_build_stage_episodes(cfg, train_csv_path=train_csv_path, vocabs=vocabs, target_policy=key[0], max_tail_k=key[1], field_x=field_x, field_y=field_y, dt_clip_sec=dt_clip_sec, dt_norm_ref_sec=dt_norm_ref_sec)
    return required
