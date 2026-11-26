# TODO

- [ ] Abstract
- [x] Keywords
- [x] 1. Introduction
- [x] 2. System design
  - [x] 2.1. Processing a biometric sample
  - [x] 2.2. Model architectures
  - [x] 2.3. Model training
- [ ] 3. Experimental methodology
  - [x] 3.1. Dataset
  - [ ] 3.2. Experimental setup
  - [ ] 3.3. Evaluation protocol and metrics
- [ ] 4. Results and discussion
  - [ ] 4.1. Architecture comparison
  - [ ] 4.2. Effect of tokenization
  - [ ] 4.3. Effect of pretraining and training set size
  - [ ] 4.4. Robustness to occlusion
  - [ ] 4.5. Interpretation of attention maps
- [ ] 5. Conclusion
- [x] Use of LLMs
- [x] References

## Remaining items to resolve after final 81-run ROI-standardized study

- **Update all result numbers** in Abstract, Tables 3 to 5, Figures `predtrenovanie.pdf`, `okluzia.pdf`, `mapy-pozornosti.pdf`, Section 4, and Conclusion once the final ROI-standardized 81-run study finishes on MetaCentrum (current numbers are from the archived 78-run baseline).
- **Benchmark hardware and compute (Section 3.3 + Tables 1, 3, 4):** Update the benchmark GPU (`RTX 2080 Ti`), model timings, peak VRAM, GFLOPs (including `deit_patch8`), and fused `Conv+BN` latency (`fused_bn`) for SHViT-S1 from the final isolated single-GPU benchmark (noting 2 trainings per GPU were used during training).
- **Section 4.1 (Architecture comparison):** Consider replacing repetitive prose with a compact chart/table; add `ConvNeXt-Femto` scratch row (or clarify that Section 4.3's 18.06 pp gap uses `ConvNeXt-Femto` scratch `78.38%`, not `ConvNeXt-Matched` `78.52%`); add seed SDs / bootstrap CIs and a brief per-database note (hard cross-session `fv_usm` vs near-saturated `mmcbnu`/`thu`).
- **Section 4.2 (Effect of tokenization):** Add final `deit_patch8` (224 px, 784 tokens) results and a compact note/table for embedding widths (`d=128/256/512`).
- **Section 4.3 (Effect of pretraining and training-set size):** Add a compact 25/50/100% summary table/note and explain the root causes of the baseline anomalies (SHViT-S1's 73 `BatchNorm2d` layers under `single_database` batching + low LR, and baseline `DeiT-Tiny` scratch `seed=69` stalling at epoch 17) plus the stabilized recipe (`mixed_databases`, `no_weight_decay_1d`, triplet warmup, horizontal + ROI).
- **Section 4.5 (Interpretation of attention maps):** Add box-blur deletion numbers for DeiT and ConvNeXt alongside zero-fill in Table 5, and note padding-attention mass / uncropped SDUMLA-HMT rail attention if relevant.
- **Section 3.2 (Experimental setup):** Update final epoch count (300), locked ROI choice (Deskewed LeeMask vs SlimSAM), `mixed_databases`, `no_weight_decay_1d`, triplet warmup, tuned LRs, and `0.1%` secondary FMR point once the final study is locked.
