from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def resolve_device(device_cfg: str) -> str:
    if device_cfg.lower() == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device_cfg

def euclidean_loss_meters(pred_norm: torch.Tensor, true_norm: torch.Tensor, field_x: float=105.0, field_y: float=68.0, eps: float=1e-09) -> torch.Tensor:
    dx = (pred_norm[:, 0] - true_norm[:, 0]) * field_x
    dy = (pred_norm[:, 1] - true_norm[:, 1]) * field_y
    dist = torch.sqrt(dx * dx + dy * dy + eps)
    return dist.mean()

def save_checkpoint(path: str, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, best_metric: float, cfg_dict: dict) -> None:
    ckpt = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch, 'best_metric': best_metric, 'cfg': cfg_dict}
    torch.save(ckpt, path)

def load_checkpoint(path: str, model: nn.Module, optimizer: Optional[torch.optim.Optimizer]=None):
    ckpt = torch.load(path, map_location='cpu')
    model.load_state_dict(ckpt['model'])
    if optimizer is not None and 'optimizer' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer'])
    return ckpt

def init_wandb(cfg: DictConfig, name: Optional[str], group: Optional[str], job_type: Optional[str], extra_config: Optional[dict]=None):
    if not bool(cfg.wandb.enabled):
        return None
    import wandb
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    if extra_config:
        cfg_dict = dict(cfg_dict)
        cfg_dict.update(extra_config)
    run = wandb.init(project=str(cfg.wandb.project), entity=None if cfg.wandb.entity in (None, 'null') else str(cfg.wandb.entity), name=name, tags=list(cfg.wandb.tags) if cfg.wandb.tags is not None else None, notes=None if cfg.wandb.notes in (None, 'null') else str(cfg.wandb.notes), mode=str(cfg.wandb.mode), group=group, job_type=job_type, config=cfg_dict)
    return run

def log_artifact_if_possible(wandb_run, path: str, art_type: str, name: str, aliases: Optional[List[str]]=None, metadata: Optional[dict]=None):
    if wandb_run is None:
        return
    import wandb
    art = wandb.Artifact(name, type=art_type, metadata=metadata or {})
    art.add_file(path)
    wandb_run.log_artifact(art, aliases=aliases or []).wait()
