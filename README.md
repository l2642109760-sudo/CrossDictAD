# CrossDictAD

Official partial code release for **CrossDictAD: Layer-Decoupled Multi-Scale Sparse Dictionary Retrieval with Source-Calibrated Semantic Gating for Cross-Domain Few-Shot Industrial Anomaly Detection**.

**Authors**: Weijie Liu, Yunhong Li\*, Yunong Shi, Shuyang He, Nagendra P. Yadav, Xiaochang Xing  
*\*Corresponding author (`liyunhong@xpu.edu.cn`)*

**Status**: Currently under review at *Advanced Engineering Informatics*.

![CrossDictAD Framework](assets/framework.png)

## Release Roadmap

- [x] Core forward architectures (`models/`)
- [ ] Backbone wrappers, prompt bank, training losses, and evaluation scripts *(upon acceptance)*
- [ ] Pre-trained source-domain checkpoints and calibration statistics *(upon acceptance)*
- [ ] Deployment tier and efficiency benchmark scripts *(upon acceptance)*

## Highlights & Main Benchmark Results

CrossDictAD is evaluated across 36 categories from four industrial anomaly detection benchmarks (**MVTec AD**, **VisA**, **MPDD**, **BTAD**) under a strict zero-leakage cross-domain protocol (`VisA -> {MVTec AD, MPDD, BTAD}` and `MVTec AD -> VisA`) across seeds `{5, 6, 7}` at a unified `336 x 336` evaluation grid.

### Four-Dataset Macro Average (%)

| Shot | I-AUC | I-F1 | I-AP | P-AUC | AUPRO | Pixel-AP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1-shot | 93.73 | 92.46 | 94.83 | 98.02 | 90.72 | 57.71 |
| 2-shot | 95.36 | 93.79 | 96.69 | 98.25 | 91.30 | 59.15 |
| 4-shot | 96.20 | 94.59 | 97.28 | 98.44 | 91.78 | 60.40 |

### Per-Benchmark 4-Shot Results (3-Seed Mean ± SD, %)

| Benchmark | Categories | I-AUC | P-AUC | AUPRO | Pixel-AP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MVTec AD | 15 | 98.98 ± 0.22 | 98.39 ± 0.03 | 96.63 ± 0.05 | 69.43 ± 0.34 |
| VisA | 12 | 97.20 ± 0.24 | 99.18 ± 0.02 | 95.03 ± 0.15 | 53.46 ± 0.15 |
| MPDD | 6 | 92.35 ± 1.30 | 98.01 ± 0.15 | 95.33 ± 0.62 | 46.68 ± 2.48 |
| BTAD | 3 | 96.27 ± 0.12 | 98.16 ± 0.03 | 80.12 ± 0.23 | 72.03 ± 0.44 |

## Repository Structure

```text
CrossDictAD/
├── assets/
│   └── framework.png
├── models/
│   ├── __init__.py
│   ├── sparse_dictionary.py
│   ├── semantic_prior.py
│   └── posgate.py
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Minimal Usage Example

```python
import torch
from models import (
    LayerDecoupledDictAD,
    SemanticPrior,
    normal_stats,
    posgate_score,
)

visual_model = LayerDecoupledDictAD(
    num_layers=4,
    dim=1536,
    hidden=256,
    num_heads=6,
    scales=(1, 3),
    topk=8,
).eval()

query_layers = [torch.randn(2, 2304, 1536) for _ in range(4)]
support_layers = [torch.randn(4, 2304, 1536) for _ in range(4)]
with torch.no_grad():
    base_map = visual_model(query_layers, support_layers)["base_map"]
    visual_img = base_map.flatten(1).amax(dim=1)
    bulk_score = base_map.flatten(1).quantile(0.75, dim=1)

semantic_prior = SemanticPrior(torch.randn(2, 768)).eval()
clip_layers = [torch.randn(2, 576, 1024) for _ in range(4)]
clip_cls = torch.randn(2, 768)
with torch.no_grad():
    sem_out = semantic_prior(clip_layers, clip_cls, lambda x: x[..., :768])
    stats = normal_stats(visual_img, sem_out["sem_img_prob"], bulk_score)
    final_score = posgate_score(visual_img, sem_out["sem_img_prob"], bulk_score, stats)
```

## Acknowledgments

- Built upon frozen [DINOv2](https://github.com/facebookresearch/dinov2) ViT-G/14 and [OpenAI CLIP](https://github.com/openai/CLIP) ViT-L/14-336px backbones.

## Citation

```bibtex
@article{liu2026crossdictad,
  title={CrossDictAD: Layer-Decoupled Multi-Scale Sparse Dictionary Retrieval with Source-Calibrated Semantic Gating for Cross-Domain Few-Shot Industrial Anomaly Detection},
  author={Liu, Weijie and Li, Yunhong and Shi, Yunong and He, Shuyang and Yadav, Nagendra P. and Xing, Xiaochang},
  journal={Advanced Engineering Informatics},
  year={2026},
  note={Under review}
}
```
