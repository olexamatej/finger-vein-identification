# Used models

## Core backbones

| Model | Type | Paper | Checkpoint |
| --- | --- | --- | --- |
| DeiT-Tiny | ViT | [arXiv](https://arxiv.org/abs/2012.12877) | [HF](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k) |
| SHViT-S1 | Efficient ViT (single-head) | [arXiv](https://arxiv.org/abs/2401.16456) | [HF](https://huggingface.co/timm/shvit_s1.in1k) |
| ConvNeXt-Femto | CNN | [arXiv](https://arxiv.org/abs/2201.03545) | [HF](https://huggingface.co/timm/convnext_femto.d1_in1k) |

## Extra +1

| Method | Type | Paper | Notes |
| --- | --- | --- | --- |
| SubViT-inspired DeiT subdivision | ViT (subtoken) | [arXiv](https://arxiv.org/abs/2607.09086v2) | Reuse DeiT-Tiny checkpoint |

## Optional references

| Resource | Type | Link |
| --- | --- | --- |
| FV-MViT | CNN/ViT hybrid (finger vein) | [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10892637/) |
| GLA-FD | ViT (finger vein, feature decoupling) | [code](https://github.com/liangying-Ke/GLA-FD) |
| TransNeXt | ViT | [arXiv](https://arxiv.org/abs/2311.17132) |
| FingerVeinSyn-5M | dataset | [arXiv](https://arxiv.org/abs/2506.03635) |
