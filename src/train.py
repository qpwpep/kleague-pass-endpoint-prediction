from __future__ import annotations

import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from .data import (
        EpisodeDataset,
        EpisodePack,
        build_vocabs,
        collate_fn,
        get_or_build_stage_episodes,
        prepare_required_stage_episodes,
    )
    from .ensemble import delta_ensemble
    from .infer import predict_test_delta
    from .model import LSTMWithEmb
    from .utils import (
        euclidean_loss_meters,
        init_wandb,
        load_checkpoint,
        log_artifact_if_possible,
        resolve_device,
        save_checkpoint,
        set_seed,
    )
except ImportError:  # pragma: no cover - supports `python src/train.py`
    from data import (
        EpisodeDataset,
        EpisodePack,
        build_vocabs,
        collate_fn,
        get_or_build_stage_episodes,
        prepare_required_stage_episodes,
    )
    from ensemble import delta_ensemble
    from infer import predict_test_delta
    from model import LSTMWithEmb
    from utils import (
        euclidean_loss_meters,
        init_wandb,
        load_checkpoint,
        log_artifact_if_possible,
        resolve_device,
        save_checkpoint,
        set_seed,
    )


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str, field_x: float, field_y: float) -> float:
    model.eval()
    total = 0.0
    n = 0
    for X_num, X_cat, lengths, y in tqdm(loader, desc='Valid', leave=False):
        X_num, X_cat, lengths, y = (X_num.to(device), X_cat.to(device), lengths.to(device), y.to(device))
        pred = model(X_num, X_cat, lengths)
        dist = euclidean_loss_meters(pred, y, field_x=field_x, field_y=field_y)
        bs = X_num.size(0)
        total += float(dist.item()) * bs
        n += bs
    return total / max(n, 1)

def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: str, field_x: float, field_y: float, grad_clip: float=0.0, amp: bool=False, log_every_steps: int=50, wandb_run=None, epoch: int=0) -> float:
    model.train()
    total = 0.0
    n = 0
    use_amp = bool(amp) and str(device).startswith('cuda')
    scaler = GradScaler('cuda', enabled=use_amp)
    for step, (X_num, X_cat, lengths, y) in enumerate(tqdm(loader, desc='Train', leave=False), start=1):
        X_num, X_cat, lengths, y = (X_num.to(device), X_cat.to(device), lengths.to(device), y.to(device))
        optimizer.zero_grad(set_to_none=True)
        with autocast('cuda', enabled=use_amp):
            pred = model(X_num, X_cat, lengths)
            loss = euclidean_loss_meters(pred, y, field_x=field_x, field_y=field_y)
        scaler.scale(loss).backward()
        if grad_clip and grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        bs = X_num.size(0)
        total += float(loss.item()) * bs
        n += bs
        if wandb_run is not None and step % max(log_every_steps, 1) == 0:
            wandb_run.log({'train/loss_m': float(loss.item()), 'epoch': epoch, 'step_in_epoch': step})
    return total / max(n, 1)

def compute_kfold_game_sets(episode_game_ids: List[int], n_folds: int, fold_idx: int, seed: int) -> Tuple[set, set]:
    if n_folds <= 1:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        idx = np.arange(len(episode_game_ids))
        idx_train, idx_valid = next(gss.split(idx, groups=episode_game_ids))
        train_games = set(np.array(episode_game_ids)[idx_train])
        valid_games = set(np.array(episode_game_ids)[idx_valid])
        return (train_games, valid_games)
    games = np.array(sorted(set(map(int, episode_game_ids))), dtype=np.int64)
    rng = np.random.RandomState(seed)
    rng.shuffle(games)
    folds = np.array_split(games, n_folds)
    valid_games = set(map(int, folds[fold_idx].tolist()))
    train_games = set(map(int, games.tolist())) - valid_games
    return (train_games, valid_games)

def run_one_fold(cfg: DictConfig, fold_idx: int, vocabs: dict, vocab_sizes: dict, base_group: Optional[str], stage_episode_packs: Optional[Dict[Tuple[str, int], EpisodePack]]=None) -> Dict[str, str]:
    base_seed = int(cfg.train.seed) if cfg.train.seed is not None else 42
    set_seed(base_seed + int(fold_idx))
    device = resolve_device(str(cfg.train.device))
    train_path = to_absolute_path(str(cfg.data.train_path))
    test_meta_path = to_absolute_path(str(cfg.data.test_meta_path))
    sample_sub_path = to_absolute_path(str(cfg.data.sample_submission_path))
    field_x = float(cfg.data.field_x)
    field_y = float(cfg.data.field_y)
    dt_clip_sec = float(getattr(cfg.data, 'dt_clip_sec', 60.0))
    dt_norm_ref_sec = float(getattr(cfg.data, 'dt_norm_ref_sec', 60.0))
    if not np.isfinite(dt_norm_ref_sec) or dt_norm_ref_sec <= 0:
        raise ValueError(f'data.dt_norm_ref_sec must be positive finite, got {dt_norm_ref_sec!r}')
    target_policy = str(getattr(cfg.data, 'target_policy', 'all_pass')).strip()
    resume_path = str(getattr(cfg.train, 'resume_path', '') or '').strip()
    two_stage = bool(getattr(cfg.train, 'two_stage', False))
    stage2_cfg = cfg.train.stage2 if 'stage2' in cfg.train else None

    def get_stage_param(stage_cfg: Any, key: str, fallback: Any) -> Any:
        try:
            if stage_cfg is not None and key in stage_cfg and (stage_cfg[key] is not None):
                return stage_cfg[key]
        except Exception:
            pass
        return fallback
    pretrain_ckpt_name = str(getattr(cfg.output, 'pretrain_ckpt_name', 'pretrain.best.ckpt.pt'))
    finetune_ckpt_name = str(getattr(cfg.output, 'ckpt_name', 'best.ckpt.pt'))
    stages: List[Tuple[str, str, Any, str]] = []
    if two_stage:
        if resume_path:
            stages = [('finetune', 'last_pass', stage2_cfg, finetune_ckpt_name)]
            print(f'[fold {fold_idx}] [2-stage] resume_path is set -> skip pretrain, finetune from: {resume_path}')
        else:
            stages = [('pretrain', 'all_pass', cfg.train, pretrain_ckpt_name), ('finetune', 'last_pass', stage2_cfg, finetune_ckpt_name)]
    else:
        stages = [('train', target_policy, cfg.train, finetune_ckpt_name)]
    base_name = None if cfg.wandb.name in (None, 'null') else str(cfg.wandb.name)
    run_name = None if base_name is None else f'{base_name}-fold{fold_idx}'
    wandb_run = init_wandb(cfg, name=run_name, group=base_group, job_type='fold', extra_config={'fold': fold_idx})
    model: Optional[nn.Module] = None
    final_best_ckpt_path: Optional[Path] = None
    train_games: Optional[set] = None
    valid_games: Optional[set] = None
    epoch_offset = 0
    n_folds = int(getattr(cfg.train, 'n_folds', 1))
    for stage_idx, (stage_name, stage_policy, stage_cfg, stage_ckpt_name) in enumerate(stages, start=1):
        print('\n' + '=' * 80)
        print(f'[fold {fold_idx}] [Stage {stage_idx}/{len(stages)}] {stage_name} | target_policy={stage_policy}')
        print('=' * 80)
        stage_epochs = int(get_stage_param(stage_cfg, 'epochs', cfg.train.epochs))
        stage_batch_size = int(get_stage_param(stage_cfg, 'batch_size', cfg.train.batch_size))
        stage_lr = float(get_stage_param(stage_cfg, 'lr', cfg.train.lr))
        stage_weight_decay = float(get_stage_param(stage_cfg, 'weight_decay', cfg.train.weight_decay))
        stage_grad_clip = float(get_stage_param(stage_cfg, 'grad_clip', cfg.train.grad_clip))
        stage_amp = bool(get_stage_param(stage_cfg, 'amp', cfg.train.amp))
        stage_num_workers = int(get_stage_param(stage_cfg, 'num_workers', cfg.train.num_workers))
        stage_pin_memory = bool(get_stage_param(stage_cfg, 'pin_memory', cfg.train.pin_memory))
        stage_log_every = int(get_stage_param(stage_cfg, 'log_every_steps', cfg.train.log_every_steps))
        stage_max_tail_k = int(get_stage_param(stage_cfg, 'max_tail_k', getattr(cfg.data, 'max_tail_k', 0)))
        stage_key = (str(stage_policy).strip().lower(), int(stage_max_tail_k))
        if stage_episode_packs is None:
            stage_episode_packs = {}
        if stage_key not in stage_episode_packs:
            stage_episode_packs[stage_key] = get_or_build_stage_episodes(cfg, train_csv_path=train_path, vocabs=vocabs, target_policy=stage_key[0], max_tail_k=stage_key[1], field_x=field_x, field_y=field_y, dt_clip_sec=dt_clip_sec, dt_norm_ref_sec=dt_norm_ref_sec)
        pack = stage_episode_packs[stage_key]
        episodes_num, episodes_cat, targets, episode_game_ids, episode_keys = (pack.episodes_num, pack.episodes_cat, pack.targets, pack.episode_game_ids, pack.episode_keys)
        assert len(episodes_num) > 0, 'No training episodes were built. Check data & target_policy.'
        assert all((np.isfinite(x).all() for x in episodes_num))
        assert np.isfinite(np.vstack(targets)).all()
        print(f'[fold {fold_idx}] OK: no NaN/inf in sequences & targets | episodes={len(episodes_num)}')
        if train_games is None or valid_games is None:
            train_games, valid_games = compute_kfold_game_sets(episode_game_ids=episode_game_ids, n_folds=n_folds, fold_idx=fold_idx, seed=base_seed)
            print(f'[fold {fold_idx}] overlap games:', len(train_games & valid_games))
            print(f'[fold {fold_idx}] train games:', len(train_games), 'valid games:', len(valid_games))
        else:
            print(f'[fold {fold_idx}] [reuse split] train games:', len(train_games), 'valid games:', len(valid_games))
        idx_train = np.array([i for i, gid in enumerate(episode_game_ids) if gid in train_games], dtype=int)
        idx_valid = np.array([i for i, gid in enumerate(episode_game_ids) if gid in valid_games], dtype=int)
        episodes_num_train = [episodes_num[i] for i in idx_train]
        episodes_cat_train = [episodes_cat[i] for i in idx_train]
        targets_train = [targets[i] for i in idx_train]
        episodes_num_valid = [episodes_num[i] for i in idx_valid]
        episodes_cat_valid = [episodes_cat[i] for i in idx_valid]
        targets_valid = [targets[i] for i in idx_valid]
        print(f'[fold {fold_idx}] train episodes:', len(episodes_num_train), 'valid episodes:', len(episodes_num_valid))
        if str(stage_policy).strip().lower() == 'last_pass':
            total_all = len(episode_keys)
            uniq_all = len(set(episode_keys))
            dup_all = total_all - uniq_all
            print(f'[fold {fold_idx}] [Check] last_pass overall: samples={total_all} unique_game_episode={uniq_all} dup={dup_all}')
            train_keys = [episode_keys[i] for i in idx_train]
            valid_keys = [episode_keys[i] for i in idx_valid]
            total_tr, uniq_tr = (len(train_keys), len(set(train_keys)))
            total_va, uniq_va = (len(valid_keys), len(set(valid_keys)))
            print(f'[fold {fold_idx}] [Check] last_pass train subset: samples={total_tr} unique_game_episode={uniq_tr} dup={total_tr - uniq_tr}')
            print(f'[fold {fold_idx}] [Check] last_pass valid subset: samples={total_va} unique_game_episode={uniq_va} dup={total_va - uniq_va}')
            if total_va != uniq_va:
                ctr = Counter(valid_keys)
                dups = [k for k, c in ctr.items() if c > 1]
                print(f'[fold {fold_idx}] [WARN] duplicated game_episode in VALID (n={len(dups)}). examples={dups[:10]}')
            if stage_name == 'finetune':
                assert total_va == uniq_va, 'Stage2(valid) not one-sample-per-episode.'
                assert total_tr == uniq_tr, 'Stage2(train) not one-sample-per-episode.'
        train_loader = DataLoader(EpisodeDataset(episodes_num_train, episodes_cat_train, targets_train), batch_size=stage_batch_size, shuffle=True, num_workers=stage_num_workers, pin_memory=stage_pin_memory, collate_fn=collate_fn)
        valid_loader = DataLoader(EpisodeDataset(episodes_num_valid, episodes_cat_valid, targets_valid), batch_size=stage_batch_size, shuffle=False, num_workers=stage_num_workers, pin_memory=stage_pin_memory, collate_fn=collate_fn)
        if model is None:
            numeric_dim = int(episodes_num_train[0].shape[1])
            if 'emb_dims' in cfg.model:
                emb_dims = dict(cfg.model.emb_dims)
            else:
                emb_dims = {'player_id': 16, 'team_id': 8, 'type_name': 8, 'result_name': 4}
            model = LSTMWithEmb(numeric_dim=numeric_dim, vocab_sizes=vocab_sizes, emb_dims=emb_dims, hidden_dim=int(cfg.model.hidden_dim), num_layers=int(cfg.model.num_layers), dropout=float(cfg.model.dropout), bidirectional=bool(cfg.model.bidirectional), emb_dropout=float(getattr(cfg.model, 'emb_dropout', 0.0))).to(device)
            if wandb_run is not None:
                n_params = sum((p.numel() for p in model.parameters()))
                wandb_run.log({'model/n_params': n_params})
        assert model is not None
        if resume_path and stage_name != 'pretrain':
            ckpt_init = load_checkpoint(resume_path, model=model, optimizer=None)
            print(f"[fold {fold_idx}] [init] Loaded weights from: {resume_path} (epoch={ckpt_init.get('epoch')})")
            resume_path = ''
        opt_name = str(get_stage_param(stage_cfg, 'optimizer', getattr(cfg.train, 'optimizer', 'adamw'))).lower()
        if opt_name in ('adamw', 'adam_w'):
            optimizer = torch.optim.AdamW(model.parameters(), lr=stage_lr, weight_decay=stage_weight_decay)
        elif opt_name == 'adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=stage_lr, weight_decay=stage_weight_decay)
        else:
            raise ValueError(f"Unsupported optimizer: {opt_name!r}. Use 'adamw' or 'adam'.")
        best_dist = float('inf')
        ckpt_dir = Path('checkpoints') / f'fold_{fold_idx}'
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_ckpt_path = ckpt_dir / str(stage_ckpt_name)
        stem, suffix = (best_ckpt_path.stem, best_ckpt_path.suffix)
        for local_epoch in range(1, stage_epochs + 1):
            global_epoch = epoch_offset + local_epoch
            train_loss = train_one_epoch(model=model, loader=train_loader, optimizer=optimizer, device=device, field_x=field_x, field_y=field_y, grad_clip=stage_grad_clip, amp=stage_amp, log_every_steps=stage_log_every, wandb_run=wandb_run, epoch=global_epoch)
            valid_mean_dist = evaluate(model=model, loader=valid_loader, device=device, field_x=field_x, field_y=field_y)
            print(f'[fold {fold_idx}] [{stage_name}] epoch {local_epoch}/{stage_epochs} (global {global_epoch}) | train_loss={train_loss:.4f} valid_mean_dist={valid_mean_dist:.4f}')
            if wandb_run is not None:
                wandb_run.log({'fold': fold_idx, 'stage/idx': stage_idx, 'stage/name': stage_name, 'stage/policy': stage_policy, 'epoch': global_epoch, f'{stage_name}/train/epoch_loss_m': float(train_loss), f'{stage_name}/valid/mean_dist_m': float(valid_mean_dist)})
            if valid_mean_dist < best_dist:
                dist = float(valid_mean_dist)
                best_dist = dist
                ckpt_epoch_path = ckpt_dir / f'{stem}_{stage_name}_epoch{global_epoch:03d}_dist{dist:.4f}{suffix}'
                save_checkpoint(path=str(ckpt_epoch_path), model=model, optimizer=optimizer, epoch=global_epoch, best_metric=dist, cfg_dict=OmegaConf.to_container(cfg, resolve=True))
                shutil.copy2(str(ckpt_epoch_path), str(best_ckpt_path))
                print(f'[fold {fold_idx}] --> [{stage_name}] Best model saved! global_epoch={global_epoch}, dist={dist:.4f}')
        ckpt_best = load_checkpoint(str(best_ckpt_path), model=model, optimizer=None)
        model.eval()
        print(f"[fold {fold_idx}] [{stage_name}] Loaded best checkpoint: epoch={ckpt_best.get('epoch')} best_metric={ckpt_best.get('best_metric')}")
        final_best_ckpt_path = best_ckpt_path
        epoch_offset += stage_epochs
    assert final_best_ckpt_path is not None, 'Training finished without a checkpoint.'
    best_ckpt_path = final_best_ckpt_path
    ckpt = load_checkpoint(str(best_ckpt_path), model=model, optimizer=None)
    model.eval()
    print(f"[fold {fold_idx}] Loaded best checkpoint: epoch={ckpt.get('epoch')} best_metric={ckpt.get('best_metric')}")
    test_meta = pd.read_csv(test_meta_path)
    submission = pd.read_csv(sample_sub_path)
    submission = submission.merge(test_meta, on='game_episode', how='left')
    fold_pred_df = predict_test_delta(model=model, submission_df=submission, vocabs=vocabs, device=device, field_x=field_x, field_y=field_y, max_tail_k=int(getattr(cfg.data, 'max_tail_k', 0) if not two_stage else int(getattr(cfg.train.stage2, 'max_tail_k', getattr(cfg.data, 'max_tail_k', 0)))), dt_clip_sec=dt_clip_sec, dt_norm_ref_sec=dt_norm_ref_sec)
    pred_dir = Path('fold_predictions')
    pred_dir.mkdir(parents=True, exist_ok=True)
    fold_pred_path = pred_dir / f'pred_delta_fold{fold_idx}.csv'
    fold_pred_df.to_csv(str(fold_pred_path), index=False)
    fold_submit_df = delta_ensemble([fold_pred_df], field_x=field_x, field_y=field_y, delta_space='mean')
    out_submit_path = Path(f'fold{fold_idx}_' + str(cfg.output.submission_name))
    fold_submit_df.to_csv(str(out_submit_path), index=False)
    print(f'[fold {fold_idx}] Saved fold delta preds:', os.path.abspath(str(fold_pred_path)))
    print(f'[fold {fold_idx}] Saved fold submission:', os.path.abspath(str(out_submit_path)))
    if wandb_run is not None:
        log_artifact_if_possible(wandb_run, path=str(best_ckpt_path), art_type='model', name=f'model-fold{fold_idx}-{wandb_run.id}', aliases=[f'fold{fold_idx}', 'best'], metadata={'fold': fold_idx, 'best_metric': float(ckpt.get('best_metric', np.nan))})
        log_artifact_if_possible(wandb_run, path=str(fold_pred_path), art_type='fold_pred', name=f'pred-delta-fold{fold_idx}-{wandb_run.id}', aliases=[f'fold{fold_idx}', 'latest'], metadata={'fold': fold_idx})
        log_artifact_if_possible(wandb_run, path=str(out_submit_path), art_type='submission', name=f'submission-fold{fold_idx}-{wandb_run.id}', aliases=[f'fold{fold_idx}', 'latest'], metadata={'fold': fold_idx})
        wandb_run.finish()
    return {'best_ckpt_path': os.path.abspath(str(best_ckpt_path)), 'fold_pred_delta_csv': os.path.abspath(str(fold_pred_path)), 'fold_submit_csv': os.path.abspath(str(out_submit_path))}

@hydra.main(version_base=None, config_path='conf', config_name='config')
def main(cfg: DictConfig) -> None:
    OmegaConf.save(cfg, 'hydra_config_resolved.yaml')
    train_path = to_absolute_path(str(cfg.data.train_path))
    vocabs, vocab_sizes = build_vocabs(train_path)
    stage_episode_packs = prepare_required_stage_episodes(cfg, train_csv_path=train_path, vocabs=vocabs)
    n_folds = int(getattr(cfg.train, 'n_folds', 1))
    fold = int(getattr(cfg.train, 'fold', -1))
    do_ensemble = bool(getattr(cfg.train, 'ensemble', False))
    delta_space = str(getattr(cfg.train, 'ensemble_delta_space', 'atanh')).strip().lower()
    trim_k = int(getattr(cfg.train, 'ensemble_trim_k', 0))
    group_cfg = getattr(cfg.wandb, 'group', None)
    if group_cfg in (None, 'null', ''):
        base_group = f'kfold-{Path(os.getcwd()).name}'
    else:
        base_group = str(group_cfg)
    if fold == -1:
        folds_to_run = list(range(n_folds))
    else:
        if fold < 0 or fold >= n_folds:
            raise ValueError(f'train.fold must be in [0, {n_folds - 1}] or -1, got {fold}')
        folds_to_run = [fold]
    results = []
    pred_paths = []
    for fidx in folds_to_run:
        res = run_one_fold(cfg=cfg, fold_idx=fidx, vocabs=vocabs, vocab_sizes=vocab_sizes, base_group=base_group, stage_episode_packs=stage_episode_packs)
        results.append(res)
        pred_paths.append(res['fold_pred_delta_csv'])
    if do_ensemble and fold == -1 and (n_folds > 1):
        field_x = float(cfg.data.field_x)
        field_y = float(cfg.data.field_y)
        dfs = [pd.read_csv(p) for p in pred_paths]
        ens_df = delta_ensemble(dfs, field_x=field_x, field_y=field_y, delta_space=delta_space, trim_k=trim_k)
        ens_name = str(getattr(cfg.output, 'ensemble_submission_name', 'ensemble_submit.csv'))
        ens_path = os.path.abspath(ens_name)
        ens_df.to_csv(ens_path, index=False)
        print('Saved ensemble submission:', ens_path)
        wandb_run = init_wandb(cfg, name=None if cfg.wandb.name in (None, 'null') else f'{str(cfg.wandb.name)}-ensemble', group=base_group, job_type='ensemble', extra_config={'delta_space': delta_space, 'trim_k': trim_k, 'n_folds': n_folds})
        if wandb_run is not None:
            import wandb
            bundle = wandb.Artifact(f'fold-preds-{wandb_run.id}', type='fold_preds', metadata={'n_folds': n_folds})
            for p in pred_paths:
                bundle.add_file(p)
            wandb_run.log_artifact(bundle, aliases=['latest']).wait()
            log_artifact_if_possible(wandb_run, path=ens_path, art_type='submission', name=f'submission-ensemble-{wandb_run.id}', aliases=['ensemble', 'latest'], metadata={'delta_space': delta_space, 'n_folds': n_folds})
            wandb_run.finish()
    print('Done.')


if __name__ == "__main__":
    main()
