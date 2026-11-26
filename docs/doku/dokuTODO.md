# TODO — `docs/doku/dokumentacia.tex`

## Completed (methodology, structure, figures, references)
- [x] Keywords
- [x] 1. Introduction
- [x] 2.1. Processing a biometric sample (removed Pillow/checksum/255 details; explained grayscale→3-ch for ImageNet, horizontal orientation, Fix 1 Deskewed LeeMask vs Fix 2 SlimSAM ROI, letterboxing, and training-only augmentation)
- [x] 2.2. Model architectures (added DeiT-Tiny vs ViT justification, ConvNeXt-Matched parameter-gate justification, SHViT BatchNorm note, GFLOPs column)
- [x] 2.3. Model training (reference-paper recipe + smoke/pilot tuning, cosine LR, batch-hard triplet explanation, scratch vs ImageNet across 25/50/100%, optional ArcFace)
- [x] 3.1. Dataset (removed RGB hash detail; added Fig. `dataset-roi.pdf` showing raw vs ROI vs horizontal letterbox)
- [x] 3.2. Experimental setup (smoke/pilot hyperparameter selection, MetaCentrum 2-runs/GPU note, 78-run baseline vs 81-run/300-epoch ROI-standardized pipeline)
- [x] 3.3. Evaluation protocol, metrics & 1% FMR justification (plain-English gallery/probe & cross-session FV-USM/THU explanation, dedicated metrics subsection + Table `tab:fmr-res` justifying 1% vs 0.1% vs 0.01% FMR without ISO, plain-English 200-resample subject bootstrap, removed Matplotlib mention)
- [x] Figures: fixed `grafy.py` default report path (`runs/finalne-vysledky/report`), added `dataset-roi.pdf`, added `okluzia-ukazka.pdf`, upgraded `mapy-pozornosti.pdf` to real MMCBNU validation sample with trained DeiT/SHViT/ConvNeXt checkpoints
- [x] Use of LLMs (GPT-6.2 Sol + Google Gemini for editorial & coding assistance; own ideas)
- [x] References (`literatura.bib`: added `vit`, `lee`, `sam`, `slimsam`, `arcface`, `cosinelr`; removed `pillow`, `matplotlib`)

## Pending (update once the final ROI-standardized 81-run MetaCentrum study finishes)
- [ ] **Final numbers & status note:** Remove the "78-checkpoint baseline" status note at the top of Section 4 and replace all placeholder numbers with the final ROI-standardized 81-run held-out test results across:
  - [ ] Abstract
  - [ ] Table `tab:architectures` (fill in measured `DeiT-Tiny (patch-8)` GFLOPs)
  - [ ] Table `tab:main` (Section 4.1 — Closed-set & Open-set metrics, seed SDs / bootstrap CIs, secondary 0.1% FMR highlights)
  - [ ] Table `tab:resolution` (Section 4.2 — 224 vs 288 px, `deit_patch8` final test results, and selected embedding widths `128/256/512`)
  - [ ] Table `tab:scaling` & Fig. `predtrenovanie.pdf` (Section 4.3 — 25/50/100% scratch vs ImageNet)
  - [ ] Fig. `okluzia.pdf` & Section 4.4 occlusion numbers
  - [ ] Table `tab:deletion` & Fig. `mapy-pozornosti.pdf` (Section 4.5 — regenerate overlays using final ROI-trained checkpoints)
  - [ ] Section 5 Conclusion
- [ ] **Inference benchmark hardware & fused-BN latency (Section 3.3 + Tables `tab:main`, `tab:resolution`):**
  - [ ] Update the benchmark GPU model (currently `RTX 2080 Ti` from the archived benchmark) to whichever single GPU runs the final matched benchmark.
  - [ ] Fill in final measured **FLOPs, peak VRAM, GPU-only latency, end-to-end latency**, and **fused `Conv+BN` latency (`fused_bn`)** for `SHViT-S1` (noting isolated single-GPU measurement vs 2-trainings-per-GPU training jobs).
- [x] **Data privacy statement:** Added note in Section 3.1 confirming that all dataset archives and prepared images stayed in `.gitignore` throughout development and were never shared.
