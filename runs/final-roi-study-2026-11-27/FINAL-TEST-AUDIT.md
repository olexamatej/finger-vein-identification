# Finálny audit held-out TESTU — ROI štúdia `finger-vein-2026-roi` (COMPLETE ✅)

- **Dátum dokončenia:** 27. 11. 2026, 23:31 CET
- **Stav štúdie:** **100 % DOKONČENÁ (`COMPLETE`, `Exit_status = 0`, `warnings.json == []`)**
- **Lokálny finálny balík:** [`runs/final-roi-study-2026-11-27/`](./)
  - Agregované CSV & oficiálne grafy: [`report/`](report/)
  - Všetkých **16 auditných grafov na testovacej sade** (vrátane `Val vs Test` parity): [`audit-figures/`](audit-figures/)
  - Zmrazené manifesty a protokoly: `study.json`, `embedding-selection.json`, `final-test.json`, `inputs.json`, `val-protocols.json`, `test-protocols.json`
- **Výpočet finálneho testu:** `65/81` behov (vrátane `16/18` oklúzií a `9/9` closed vysvetlení) na MetaCentre (`26044014`, `grogu1`) + zvyšných `17` nedokončených `SHViT-S1` behov paralelne na `NVIDIA A100-PCIE-40GB` (`11,14 min`, `failed = 0`) + oficiálny finálny report **`26075546.pbs-m1.metacentrum.cz`** na MetaCentre (`elmu1-6`, `03:59`, `Exit_status = 0`).

---

## 1. Forenzná integrita finálnej štúdie: **PASS (100 %)**

| Kontrola | Výsledok | Overená hodnota |
|---|---|---|
| Validačné aj testovacie varovania | **PASS** | `report/warnings.json == []` |
| Čisté vyhodnotenia (`provenance.csv`) | **PASS** | **324 / 324** (`162 val` + `162 test`) |
| Súhrny konfigurácií (`summary.csv`) | **PASS** | **540 / 540** (`270 val` + `270 test`, všetky `completed = 3`) |
| Jednotná revízia kódu & hash | **PASS** | `1` jediný `code_revision` (`47d27488af242da08750951ec59301682f7b89af`), `1` jediný `source_sha256` |
| Zviazanie finálneho testu | **PASS** | Všetkých `162/162` test riadkov má identický `final_test_manifest_sha256` (`0c0cce862417833432b3dbc040e7c5f612ba267410a51ca6392bedb0149448fa`); všetkých `162/162` val riadkov má prázdny (`0` únikov testu) |
| Oklúzne vyhodnotenia (`occlusion.csv`) | **PASS** | **2 880 / 2 880** (`1 440 val` + `1 440 test`) |
| Explanačné vyhodnotenia (`explanations.csv`) | **PASS** | **1 080 / 1 080** (`540 val` + `540 test`) |
| Latency benchmarky (`latency.csv`) | **PASS** | **39 / 39** v 1 kohorte (**NVIDIA A40**, fp32, vrátane `73` fúzovaných BN vrstiev pre `SHViT-S1`) |

---

## 2. Finálny held-out TEST rebríček (100 % dát, 3 seedy) + parita voči validácii

![16 · Val vs Test parita](audit-figures/16_val_vs_test_parity.png)

![02 · Finálny Test rebríček](audit-figures/02_full_data_leaderboard.png)

| # | Model | Init | px / dim. | **TEST Rank-1** | Δ vs Val | FNMR @ 1 % | FNMR @ 0,1 % | EER | Open DIR @ 1 % | Open FPIR @ 1 % | Open DIR @ 0,1 % | Open FPIR @ 0,1 % |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **`ConvNeXt-Femto`** | ImageNet | 224 / 256 | **97,41 ± 0,54 %** | −0,18 p.b. | **2,20 %** | 9,09 % | **1,53 %** | **97,19 %** | 38,54 % | 90,41 % | **2,98 %** |
| 2 | **`DeiT-Tiny`** | ImageNet | 224 / **512** | **97,36 ± 0,42 %** | −0,58 p.b. | 2,58 % | **7,68 %** | **1,54 %** | 96,99 % | **34,35 %** | **91,71 %** | **3,07 %** |
| 3 | `ConvNeXt-Femto` | ImageNet | **288** / 256 | 97,26 ± 0,37 % | −0,61 p.b. | 2,74 % | **7,52 %** | 1,68 % | 96,57 % | 37,60 % | 91,27 % | 4,61 % |
| 4 | `SHViT-S1` | ImageNet | **288** / 256 | 96,70 ± 0,62 % | +0,24 p.b. | 3,69 % | 12,40 % | 1,65 % | 95,44 % | **32,56 %** | 86,84 % | 4,85 % |
| 5 | `DeiT-Tiny` | ImageNet | 224 / 256 | 96,53 ± 0,50 % | −0,65 p.b. | 3,12 % | 10,13 % | 2,01 % | 95,63 % | 42,83 % | 89,04 % | 5,83 % |
| 6 | `DeiT-Tiny` | ImageNet | **288** / 256 | 96,41 ± 1,28 % | +0,12 p.b. | 2,87 % | 10,00 % | 1,78 % | 96,40 % | 45,45 % | 89,03 % | 6,22 % |
| 7 | **`SHViT-S1`** | **Scratch** | 224 / 256 | **96,39 ± 0,31 %** | **+0,73 p.b.** | **3,20 %** | **9,78 %** | **1,88 %** | **96,53 %** | 38,31 % | **89,93 %** | 5,29 % |
| 8 | `SHViT-S1` | ImageNet | 224 / 256 | 95,30 ± 1,39 % | −0,37 p.b. | 4,62 % | 13,65 % | 2,10 % | 93,96 % | 33,91 % | 85,63 % | 5,06 % |
| 9 | `DeiT-Tiny` | ImageNet | 224 / **128** | 95,28 ± 0,78 % | −0,14 p.b. | 4,01 % | 12,56 % | 2,28 % | 94,56 % | 39,98 % | 85,65 % | 4,07 % |
| 10 | `ConvNeXt-Femto` | Scratch | 224 / 256 | 93,33 ± 0,41 % | +0,38 p.b. | 4,71 % | 16,44 % | 2,42 % | 92,26 % | 39,02 % | 81,18 % | 4,51 % |
| 11 | `ConvNeXt-Matched` | Scratch | 224 / 256 | 93,00 ± 1,11 % | −0,32 p.b. | 4,52 % | 15,85 % | 2,47 % | 92,05 % | 42,20 % | 81,58 % | 7,59 % |
| 12 | `DeiT-Patch8` | ImageNet | 224 / 256 | 85,15 ± 7,53 % | −2,00 p.b. | 12,50 % | 32,76 % | 4,78 % | 83,21 % | 44,96 % | 65,95 % | 3,48 % |
| 13 | `DeiT-Tiny` | Scratch | 224 / 256 | 80,63 ± 2,21 % | −2,00 p.b. | 15,40 % | 32,87 % | 4,66 % | 78,98 % | 44,80 % | 65,55 % | 8,54 % |

### Kľúčové závery potvrdené na held-out teste

1. **Čistá generalizácia bez overfittingu:** Všetkých 11 hlavných full-data konfigurácií sa na nevidenej testovacej sade drží v rozpätí **`−0,65` až `+0,73 p. b.`** od validácie.
2. **Remíza na špici čistých dát + výhra `DeiT-Tiny d=512` v prísnom režime:** `ConvNeXt-Femto (IN, 224)` (`97,41 %`, `EER 1,53 %`, `FNMR@1% 2,20 %`) a `DeiT-Tiny (IN, 224, d=512)` (`97,36 %`, `EER 1,54 %`) sú na čistých dátach štatisticky vyrovnané, pričom **`DeiT-Tiny d=512` vyhráva v prísnom režime `0,1 % FMR`** (`FNMR@0,1% = 7,68 %` vs `9,09 %`; **`Open DIR@0,1% = 91,71 %`** pri `FPIR = 3,07 %`) aj v open-set `FPIR@1%` (`34,35 %` vs `38,54 %`, `−8,48 p. b.` oproti `d=256`).
3. **Absolútna dominancia `SHViT-S1 (Scratch)` zo scratchu:** Na held-out teste dosiahol **`96,39 ± 0,31 %`** (`+0,73 p. b.` nad validáciou!), `EER = 1,88 %`, `FNMR@1% = 3,20 %` — poráža nielen `ConvNeXt-Femto Scratch` (`93,33 %`), `ConvNeXt-Matched Scratch` (`93,00 %`) a `DeiT-Tiny Scratch` (`80,63 %`), ale aj svoju vlastnú **`SHViT-S1 (ImageNet 224)`** verziu (`95,30 %`) o **`+1,09 p. b.`**!
4. **Oklúzna odolnosť na held-out teste (`closed`, makro):**
   - **25 %:** `DeiT-Tiny (IN)` **76,8 / 75,2 %** vs `ConvNeXt-Femto (IN)` 71,5 / 68,1 %; `SHViT-S1 (Scratch)` **70,9 / 64,1 %** vs `ConvNeXt-Matched (Scratch)` 8,6 / 26,7 %.
   - **40 %:** `DeiT-Tiny (IN)` **56,2 / 53,7 %** vs `ConvNeXt-Femto (IN)` 43,5 / 37,1 % (**`+12,7 / +16,6 p. b.`**).
   - **60 %:** `DeiT-Tiny (IN)` **28,4 / 17,8 %** vs `ConvNeXt-Femto (IN)` 12,8 / 8,1 % (**2,2× viac**).
5. **Verifikácia vysvetlení na held-out teste (`closed`, makro, `blur` @ 20 %):** Všetky 3 architektúry čisto spĺňajú `Top << Random ≈ Bottom`:
   - `ConvNeXt-Femto`: `Top −2,64` vs `Random −0,36` vs `Bottom −0,36 p. b.`
   - `DeiT-Tiny`: `Top −1,23` vs `Random −0,36` vs `Bottom −0,42 p. b.`
   - `SHViT-S1`: `Top −1,68` vs `Random −0,47` vs `Bottom −0,50 p. b.`

---

## 3. Kompletná galéria všetkých 16 grafov z held-out testu

- [01_data_efficiency_core.png](audit-figures/01_data_efficiency_core.png)
- [02_full_data_leaderboard.png](audit-figures/02_full_data_leaderboard.png)
- [03_per_database_heatmap.png](audit-figures/03_per_database_heatmap.png)
- [04_resolution_and_ablations.png](audit-figures/04_resolution_and_ablations.png)
- [05_occlusion_robustness.png](audit-figures/05_occlusion_robustness.png)
- [06_explanation_deletion.png](audit-figures/06_explanation_deletion.png)
- [07_embedding_width_and_latency.png](audit-figures/07_embedding_width_and_latency.png)
- [08_training_dynamics_and_convergence.png](audit-figures/08_training_dynamics_and_convergence.png)
- [09_per_database_deep_dive.png](audit-figures/09_per_database_deep_dive.png)
- [10_operating_points_1pct_vs_01pct.png](audit-figures/10_operating_points_1pct_vs_01pct.png)
- [11_seed_stability_and_uncertainty.png](audit-figures/11_seed_stability_and_uncertainty.png)
- [12_paired_deltas_head_to_head.png](audit-figures/12_paired_deltas_head_to_head.png)
- [13_occlusion_per_database.png](audit-figures/13_occlusion_per_database.png)
- [14_explanations_per_database_and_scores.png](audit-figures/14_explanations_per_database_and_scores.png)
- [15_pareto_efficiency_and_compute_budget.png](audit-figures/15_pareto_efficiency_and_compute_budget.png)
- [16_val_vs_test_parity.png](audit-figures/16_val_vs_test_parity.png)
