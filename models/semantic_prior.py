import math

import torch
from torch import nn
from torch.nn import functional as F


class ResidualProjection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 256),
            nn.Dropout(0.1),
            nn.GELU(),
            nn.Linear(256, 768),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.gate = nn.Parameter(torch.tensor(0.05))

    def forward(self, features):
        return self.gate * self.net(features)


class SemanticPrior(nn.Module):
    def __init__(self, text_init):
        super().__init__()
        self.register_buffer("text_init", text_init.detach().clone())
        self.delta_t_norm = nn.Parameter(torch.zeros(768))
        self.delta_t_anom = nn.Parameter(torch.zeros(768))
        self.adapters = nn.ModuleList(ResidualProjection(1024) for _ in range(4))
        self.cls_adapter = ResidualProjection(768)
        self.layer_weights = nn.Parameter(torch.zeros(4))
        self.log_temp_p = nn.Parameter(torch.tensor(math.log(15.0)))
        self.log_temp_c = nn.Parameter(torch.tensor(math.log(15.0)))

    def forward(self, layers, cls, project):
        if len(layers) != len(self.adapters):
            raise ValueError("SemanticPrior requires four CLIP layers")
        text = F.normalize(self.text_init + torch.stack([self.delta_t_norm, self.delta_t_anom]), dim=-1)
        direction = text[1] - text[0]
        maps, penalties = [], []
        for adapter, patch in zip(self.adapters, layers):
            base = project(patch)
            adapted = F.normalize(base + adapter(patch), dim=-1)
            maps.append(adapted @ direction)
            if self.training:
                penalties.append(1 - (F.normalize(base, dim=-1) * adapted).sum(-1).mean())
        logits = (torch.stack(maps) * self.layer_weights.softmax(0)[:, None, None]).sum(0)
        side = math.isqrt(logits.shape[1])
        logits = self.log_temp_p.exp() * logits.reshape(-1, 1, side, side)
        cls = F.normalize(cls + self.cls_adapter(cls), dim=-1)
        cls_logit = self.log_temp_c.exp() * (cls @ direction)
        prob = logits.sigmoid()
        img = (cls_logit.sigmoid() + prob.flatten(1).amax(1)) * 0.5
        out = dict(sem_logit_map=logits, sem_prob_map=prob, cls_logit=cls_logit, sem_img_prob=img)
        if self.training:
            out["anchor"] = torch.stack(penalties).mean() + (1 - (self.text_init * text).sum(-1).mean())
        return out
