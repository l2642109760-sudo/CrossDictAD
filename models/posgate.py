import torch
from torch.nn import functional as F


def d4_views(images):
    groups = [torch.rot90(images, k, (-2, -1)) for k in range(4)]
    return torch.cat(groups + [group.flip((-1,)) for group in groups])


def dual_view(model, queries, support, gamma, *, residual_bulk=True):
    native, all_views = support
    original = model(queries, native)["base_map"]
    expanded = model(queries, all_views)["base_map"]
    mixed = (1 - gamma) * original + gamma * expanded
    coverage_map = expanded if residual_bulk else original
    return mixed, coverage_map.flatten(1).quantile(0.75, dim=1)


def normal_stats(visual, semantic, bulk):
    q50, q85, q90 = bulk.quantile(bulk.new_tensor([0.50, 0.85, 0.90])).tolist()
    return dict(
        mu_vis_n=visual.mean().item(),
        std_vis_n=visual.std(unbiased=False).item(),
        mu_sem_n=semantic.mean().item(),
        std_sem_n=semantic.std(unbiased=False).item(),
        q85_bulk_n=q85,
        scale_bulk_n=max(q90 - q50, 1e-4),
    )


def posgate_score(visual, semantic, bulk, stats):
    z_vis = (visual - stats["mu_vis_n"]) / (stats["std_vis_n"] + 1e-6)
    z_sem = (semantic - stats["mu_sem_n"]) / (stats["std_sem_n"] + 1e-6)
    gate = 0.20 + 0.35 * ((bulk - stats["q85_bulk_n"]) / stats["scale_bulk_n"]).sigmoid()
    return z_vis + gate * F.softplus(z_sem)


def fixed_fusion_score(visual, semantic, stats, weight: float = 0.35):
    z_vis = (visual - stats["mu_vis_n"]) / (stats["std_vis_n"] + 1e-6)
    z_sem = (semantic - stats["mu_sem_n"]) / (stats["std_sem_n"] + 1e-6)
    return z_vis + weight * z_sem
