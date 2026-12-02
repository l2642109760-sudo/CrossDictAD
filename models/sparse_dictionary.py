import math
from typing import Dict, Iterable, List

import torch
from torch import nn
from torch.nn import functional as F


def _pool_tokens(tokens: torch.Tensor, kernel_size: int) -> torch.Tensor:
    if kernel_size == 1:
        return tokens
    b, l, c = tokens.shape
    h = int(math.isqrt(l))
    x = tokens.permute(0, 2, 1).view(b, c, h, h)
    pad_l = (kernel_size - 1) // 2
    pad_r = kernel_size // 2
    x = F.pad(x, pad=(pad_l, pad_r, pad_l, pad_r), mode="constant")
    x = F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=0)
    return x.flatten(2).permute(0, 2, 1)


class LayerResidualAdapter(nn.Module):
    def __init__(self, dim: int = 1536, hidden: int = 256, drop: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden, dim)
        self.gate = nn.Parameter(torch.tensor(0.05))
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.fc2(self.drop(self.act(self.fc1(self.norm(x)))))
        return x + self.gate * delta


class LayerDecoupledDictAD(nn.Module):
    def __init__(
        self,
        num_layers: int = 4,
        dim: int = 1536,
        hidden: int = 256,
        num_heads: int = 6,
        scales: Iterable[int] = (1, 3),
        topk: int = 8,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.num_layers = num_layers
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scales = tuple(int(s) for s in scales)
        self.topk = topk
        num_slots = num_layers * len(self.scales)

        self.adapters = nn.ModuleList([LayerResidualAdapter(dim, hidden) for _ in range(num_layers)])
        self.log_temp = nn.Parameter(torch.full((num_slots,), math.log(20.0)))
        self.layer_weights = nn.Parameter(torch.zeros(num_slots))

    def _encode_supports(self, support_layers: List[torch.Tensor]) -> List[torch.Tensor]:
        adp_out: List[torch.Tensor] = []
        for l_idx, s in enumerate(support_layers):
            if s.dim() == 4:
                b, k, l, c = s.shape
                adp = self.adapters[l_idx](s.reshape(b * k, l, c)).view(b, k, l, c)
            else:
                adp = self.adapters[l_idx](s)
            adp_out.append(adp)
        return adp_out

    def _slot_distance(
        self,
        q_adp: torch.Tensor,
        s_adp: torch.Tensor,
        ks: int,
        temp: torch.Tensor,
        h: int,
    ) -> torch.Tensor:
        b, l, c = q_adp.shape
        shared_support = s_adp.dim() == 3

        qa_p = _pool_tokens(q_adp, ks)
        if shared_support:
            sa_p = _pool_tokens(s_adp, ks).reshape(1, -1, c)
        else:
            bs, ks_cnt, ls, cs = s_adp.shape
            sa_p = _pool_tokens(s_adp.reshape(bs * ks_cnt, ls, cs), ks).reshape(bs, ks_cnt * ls, cs)

        qh = F.normalize(qa_p.view(b, l, self.num_heads, self.head_dim).permute(0, 2, 1, 3), dim=-1)
        bs_dim = 1 if shared_support else b
        sh = F.normalize(sa_p.view(bs_dim, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3), dim=-1)
        if shared_support:
            sim_h = torch.einsum("bhnd,hmd->bhnm", qh, sh[0])
            sh_exp = sh.expand(b, -1, -1, -1)
        else:
            sim_h = torch.einsum("bhnd,bhmd->bhnm", qh, sh)
            sh_exp = sh

        k_top = min(self.topk, sim_h.shape[-1])
        top_vals, top_idx = torch.topk(sim_h, k=k_top, dim=-1)
        attn_w = torch.softmax(top_vals * temp, dim=-1)
        bh = b * self.num_heads
        sh_bh = sh_exp.reshape(bh, -1, self.head_dim)
        idx_bh = top_idx.reshape(bh, l * k_top)
        batch_arange = torch.arange(bh, device=sh_bh.device).unsqueeze(1)
        gathered = sh_bh[batch_arange, idx_bh].view(b, self.num_heads, l, k_top, self.head_dim)
        ret_h = F.normalize((attn_w.unsqueeze(-1) * gathered).sum(dim=3), dim=-1)
        return ((1.0 - (qh * ret_h).sum(dim=-1)) * 0.5).mean(dim=1).view(b, 1, h, h)

    def forward(
        self,
        query_layers: List[torch.Tensor],
        support_layers: List[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        _, l, _ = query_layers[0].shape
        h = int(math.isqrt(l))
        s_adp_list = self._encode_supports(support_layers)

        q_adp_list: List[torch.Tensor] = []
        anchor_losses: List[torch.Tensor] = []
        for l_idx, q_raw in enumerate(query_layers):
            q_adp = self.adapters[l_idx](q_raw)
            q_adp_list.append(q_adp)
            if self.training:
                anchor_losses.append(1.0 - F.cosine_similarity(q_raw.detach(), q_adp, dim=-1).mean())

        temps = self.log_temp.exp().clamp(2.0, 50.0)
        d_dict_list: List[torch.Tensor] = []
        slot_idx = 0
        for l_idx in range(self.num_layers):
            for ks in self.scales:
                d_dict = self._slot_distance(
                    q_adp_list[l_idx],
                    s_adp_list[l_idx],
                    ks,
                    temps[slot_idx],
                    h,
                )
                d_dict_list.append(d_dict)
                slot_idx += 1

        w_base = torch.softmax(self.layer_weights, dim=0).view(1, -1, 1, 1)
        base_map = (torch.cat(d_dict_list, dim=1) * w_base).sum(dim=1, keepdim=True)
        outputs: Dict[str, torch.Tensor] = {"base_map": base_map}
        if self.training:
            outputs["anchor_reg"] = torch.stack(anchor_losses).mean()
        return outputs
