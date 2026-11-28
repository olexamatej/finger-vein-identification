# Skripty na generovanie auditných grafov (Val aj Finálny Test)

Tento priečinok drží samostatný generátor všetkých **15 + 1 auditných grafov** (`01`–`15` + bonusový `16_val_vs_test_parity.png` pri `--split test`).

> **Prečo sú tieto skripty v `docs/audit-scripts/` a nie v `scripts/`?**
> `src/runtime.py:code_identity()` hashuje všetky `.py` súbory v `src/`, `scripts/`, `configs/` a `jobs/`. Umiestnením mimo týchto 4 priečinkov zostáva `source_sha256` zamrazenej štúdie `finger-vein-2026-roi` (`47d2748`) na 100 % nedotknutý.

---

## Kde sú už vygenerované grafy a ako ich pregenerovať

- **Finálne held-out TEST grafy (16 ks, `01`–`16`):** [`runs/final-roi-study-2026-11-27/audit-figures/`](../../runs/final-roi-study-2026-11-27/audit-figures/)
- **Validačné auditné grafy (15 ks, `01`–`15`):** [`runs/27-11-audit-figures/`](../../runs/27-11-audit-figures/)
- **Oficiálne reportové grafy z `reproduce_results.py` (181 ks: ROC, DET, CMC, FPIR–DIR, oklúzia, rozlíšenie, latencia):** [`runs/final-roi-study-2026-11-27/report/`](../../runs/final-roi-study-2026-11-27/report/)

### Pregenerovanie všetkých 16 grafov na held-out testovacej sade (`--split test`) z lokálneho balíka
```bash
python3 docs/audit-scripts/generate_audit_charts.py \
  --split test \
  --report-dir runs/final-roi-study-2026-11-27/report \
  --forensics runs/final-roi-study-2026-11-27/runs_forensics_v2.json \
  --out-dir runs/final-roi-study-2026-11-27/audit-figures
```

Týmto jediným príkazom sa vygeneruje celá sada v `runs/final-roi-study-2026-11-27/audit-figures/`:
- **`01_data_efficiency_core.png`** — dátová efektivita `25 / 50 / 100 %` (test)
- **`02_full_data_leaderboard.png`** — rebríček všetkých 13 full-data konfigurácií (test)
- **`03_per_database_heatmap.png`** — heatmapa `Rank-1` a `EER` naprieč 4 databázami (test)
- **`04_resolution_and_ablations.png`** — `224 vs 288 px`, `DeiT-Patch8`, Scratch kontrola (test)
- **`05_occlusion_robustness.png`** — makro oklúzna odolnosť `closed + open` (test)
- **`06_explanation_deletion.png`** — deletion test @ 20 % `blur vs zero` (test)
- **`07_embedding_width_and_latency.png`** — šírka embeddingu `128/256/512` (test) + A40 latencia
- **`08_training_dynamics_and_convergence.png`** — tréningové krivky, `best_epoch`, čas a VRAM (81 behov)
- **`09_per_database_deep_dive.png`** — detailný rozpad 13 konfigurácií na každej databáze (`Rank-1 | FNMR@1% | FNMR@0,1% | EER`)
- **`10_operating_points_1pct_vs_01pct.png`** — `1 % vs 0,1 % FMR`, Open-set `DIR/FPIR` šípky a kalibračný drift na teste
- **`11_seed_stability_and_uncertainty.png`** — všetkých 81 behov po seedoch + 95 % person-bootstrap CI (200 vzoriek na teste!)
- **`12_paired_deltas_head_to_head.png`** — párové delty na rovnakých seedoch (test)
- **`13_occlusion_per_database.png`** — oklúzia po jednotlivých databázach (test)
- **`14_explanations_per_database_and_scores.png`** — vysvetlenia per-databáza + kosínové delty (test)
- **`15_pareto_efficiency_and_compute_budget.png`** — Pareto front (A40 × Test Rank-1) + rozpad latencie + MetaCentrum rozpočet
- **`16_val_vs_test_parity.png`** *(automaticky pri `--split test`)* — priame porovnanie `Val` vs `Held-out Test` pre všetkých 27 konfigurácií (kontrola generalizácie bez overfittingu)

### Pregenerovanie publikačných grafov do LaTeX dokumentácie a posteru
- Grafy do `docs/doku/doc.tex`: [`docs/doku/generate_doc_figures.py`](../doku/generate_doc_figures.py) (spustiť s `--report runs/final-roi-study-2026-11-27/report` a aktualizovať predvolenú cestu; detaily v [dokuTODO.md](../doku/dokuTODO.md)).
- Poster: `poster/letacek.tex` + `poster/generate_letacek_figures.py`.

### Opätovné pregenerovanie na validačnej sade (`--split val`)
```bash
python3 docs/audit-scripts/generate_audit_charts.py \
  --split val \
  --report-dir runs/final-roi-study-2026-11-27/report \
  --forensics runs/final-roi-study-2026-11-27/runs_forensics_v2.json \
  --out-dir runs/27-11-audit-figures
```
