from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class LSTMWithEmb(nn.Module):

    def __init__(self, numeric_dim: int, vocab_sizes: dict, emb_dims: dict, hidden_dim: int=64, num_layers: int=1, dropout: float=0.0, bidirectional: bool=False, emb_dropout: float=0.0):
        super().__init__()
        self.cat_order = ['player_id', 'team_id', 'type_name', 'result_name']
        self.bidirectional = bool(bidirectional)
        self.embs = nn.ModuleDict({name: nn.Embedding(vocab_sizes[name], emb_dims[name], padding_idx=0) for name in self.cat_order})
        self.emb_dropout = nn.Dropout(emb_dropout)
        in_dim = int(numeric_dim) + sum((int(emb_dims[name]) for name in self.cat_order))
        self.lstm = nn.LSTM(input_size=in_dim, hidden_size=int(hidden_dim), num_layers=int(num_layers), dropout=float(dropout) if int(num_layers) > 1 else 0.0, batch_first=True, bidirectional=self.bidirectional)
        out_dim = int(hidden_dim) * (2 if self.bidirectional else 1)
        self.fc_delta = nn.Linear(out_dim, 2)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb_list = []
        for i, name in enumerate(self.cat_order):
            emb = self.embs[name](x_cat[:, :, i])
            emb_list.append(emb)
        x = torch.cat([x_num] + emb_list, dim=-1)
        x = self.emb_dropout(x)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        if self.bidirectional:
            h_last = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        else:
            h_last = h_n[-1]
        delta = torch.tanh(self.fc_delta(h_last))
        return delta
