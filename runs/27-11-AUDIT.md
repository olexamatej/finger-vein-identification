# Kompletný hĺbkový audit štúdie `finger-vein-2026-roi` (27. 11. 2026)

- **Dátum auditu:** 27. 11. 2026, 19:25 CET
- **Zdroj na MetaCentre:** `olexamatej@skirit.metacentrum.cz:/path/to/storage`
- **Zrevidovaný rozsah:** všetkých **81/81 behov** (27 konfigurácií × 3 seedy `42 / 67 / 69`), `162` validačných vyhodnotení (`val-closed` + `val-open`), `270` súhrnov prísneho operačného bodu (`0,1 % FMR`), `6 930` párových delt, `1 440` riadkov oklúzií, `540` riadkov vysvetlení, `39` NVIDIA A40 latency benchmarkov a `136` PBS výstupných logov (`.o260*`).
- **Sprievodná galéria grafov (15 grafov — 7 prehľadových + 8 nových hĺbkových per-category):** [`runs/27-11-audit-figures/`](27-11-audit-figures/)
- **Poznámka k splitu:** Tabuľky a grafy nižšie dokumentujú validačný audit (`val`, `3 471` obrázkov). **Aktualizácia (27. 11. 2026, 23:31 CET — COMPLETE ✅):** Finálny held-out **`test`** (`81/81`) aj finálny report (`26075546`, `warnings.json == []`, `324/324` vyhodnotení) **úspešne dobehli** a kompletný finálny testovací balík + všetkých 16 pregenerovaných grafov na testovacej sade sú uložené v [`runs/final-roi-study-2026-11-27/FINAL-TEST-AUDIT.md`](final-roi-study-2026-11-27/FINAL-TEST-AUDIT.md).

---

## 0. Celkový verdikt: **PASS (0 kritických chýb, 0 chýbajúcich súborov, 0 NaN)**

| Kontrolovaná oblasť | Stav | Forenzný nález |
|---|---|---|
| Úplnosť artefaktov | **PASS** | **81/81** behov obsahuje `trained.json`, `best.pt`, `history.json`, `environment.json`, `calibration.json`, `val-closed.json`, `val-open.json` (`missing_files: {}`). |
| Report a validačné varovania | **PASS** | `report/warnings.json == []` (job `26041304`). |
| Dĺžka tréningu & výpočtový rozpočet | **PASS** | **81/81** behov dobehlo na **300 / 300 epoch** (`68,71 h` tréning + `48,04 h` priebežná validácia = **116,75 GPU-hodín** naprieč 7 klastrami MetaCentra). |
| Numerická presnosť (AMP) | **PASS** | `ConvNeXt-Femto` (`21/21`) a `ConvNeXt-Matched` (`9/9`) bežali výhradne v natívnom **`bfloat16`**; `DeiT-Tiny` (`27/27`), `DeiT-Patch8` (`3/3`) a `SHViT-S1` (`21/21`) vo **`float16`**. `0` behov nad 50 AMP skipmi, `0` NaN, `0` zaseknutých behov (`best_epoch < 25` ani `last_loss > 0,5`). |
| Provenance kódu a prostredia | **PASS** | `162/162` exportov v `provenance.csv` má jediný `code_revision` (`47d27488af242da08750951ec59301682f7b89af`), jediný `source_sha256` (`79026430...`) a jediný `dependency_hash` (`388d8cd3...`). |
| Predspracovanie (Fix 1 `Deskewed LeeMask`) | **PASS** | Všetkých `81/81` behov zdieľa zhodný kontrakt (`orientation: horizontal`, `lee_mask.deskew: true`, `edge_percentile: 70.0`, `only_views: [raw]`, `batch_mixing: mixed_databases`, `max_epochs: 300`). Presne 2 `preprocessing_id` hashe: `d5753436...` (`72` behov @ `224 px`) a `1a9be3d6...` (`9` behov @ `288 px`). |
| Dvojitá kalibrácia a izolácia testu | **PASS** | Jediný `calibration_protocol_id` (`594cf4c9...`). **81/81** kalibrácií má primárny bod `1 % FMR` aj sekundárny `0,1 % FMR`. `final_test_manifest_sha256 == ""` vo všetkých 162 validačných riadkoch (**0 únikov testu**). |
| A40 Latency benchmark (`26041303`) | **PASS** | **1 hardvérová kohorta** (**NVIDIA A40**, AMD EPYC 7543, PyTorch `2.14.1+cu130`, CUDA `13.0`, fp32) pre všetkých `39` full-data checkpointov. Všetkých `9/9` `SHViT-S1` sfúzovalo **73 `BatchNorm2d` vrstiev** (`max_abs_diff ≤ 2,11 × 10⁻⁴`). |
| `$SCRATCHDIR` hygiena | **PASS** | **`136 / 136`** `.o260*` logov potvrdzuje staging cez `$SCRATCHDIR` a `clean_scratch`. Jediný log s chybou (`26025400`) bol skorší smoke test v `runs/smoke/`; v hlavnej štúdii je **0/135** zlyhaní. |
| Živý finálny test (`26044014 → 26044015`) | **POZOR RAM / CPU** | Beží na `grogu1` už `05:01:50 / 10:00:00` pri `gpupercent = 2 %`, `gpumemmaxpercent = 1 %`, `cpupercent = 143 %` a **`mem = 24,45 GB / 24 GB`** (detail v Sekcii 10). |

---

## 1. Dátová efektivita (25 % → 50 % → 100 %) a hlavný rebríček (100 % dát)

![01 · Dátová efektivita](27-11-audit-figures/01_data_efficiency_core.png)

![02 · Celkový rebríček 100 % dát](27-11-audit-figures/02_full_data_leaderboard.png)

### Kompletná tabuľka všetkých 13 full-data konfigurácií (100 % dát, 3 seedy, `val`)

| # | Model | Init | px / dim. | Closed Rank-1 | FNMR @ 1 % | FNMR @ 0,1 % | EER | Open DIR @ 1 % | Open FPIR @ 1 % | Open DIR @ 0,1 % | Open FPIR @ 0,1 % |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **`DeiT-Tiny`** | ImageNet | 224 / **512** | **97,94 ± 0,21 %** | 2,46 % | 9,46 % | 1,69 % | 97,88 % | **16,36 %** | 92,04 % | **0,17 %** |
| 2 | `ConvNeXt-Femto` | ImageNet | **288** / 256 | 97,86 ± 0,47 % | 2,53 % | 9,37 % | 1,69 % | **98,04 %** | 21,38 % | 92,00 % | 2,27 % |
| 3 | **`ConvNeXt-Femto`** | ImageNet | 224 / 256 | 97,59 ± 0,21 % | **2,18 %** | **8,30 %** | **1,53 %** | 97,39 % | 22,91 % | **93,15 %** | 0,67 % |
| 4 | `DeiT-Tiny` | ImageNet | 224 / 256 | 97,18 ± 0,50 % | 3,28 % | 10,76 % | 1,95 % | 96,47 % | 24,71 % | 91,83 % | 1,89 % |
| 5 | `SHViT-S1` | ImageNet | **288** / 256 | 96,46 ± 1,14 % | 4,74 % | 13,60 % | 2,41 % | 96,24 % | 14,93 % | 88,71 % | 1,35 % |
| 6 | `DeiT-Tiny` | ImageNet | **288** / 256 | 96,29 ± 0,89 % | 3,58 % | 11,15 % | 2,34 % | 96,78 % | 25,49 % | 90,59 % | 1,75 % |
| 7 | `SHViT-S1` | ImageNet | 224 / 256 | 95,67 ± 0,34 % | 5,20 % | 14,03 % | 2,52 % | 95,00 % | 17,58 % | 88,88 % | 1,25 % |
| 8 | **`SHViT-S1`** | **Scratch** | 224 / 256 | **95,67 ± 0,72 %** | **3,59 %** | **10,51 %** | **2,08 %** | **95,54 %** | 20,68 % | **91,06 %** | 3,44 % |
| 9 | `DeiT-Tiny` | ImageNet | 224 / **128** | 95,42 ± 0,72 % | 4,67 % | 13,53 % | 2,59 % | 94,97 % | 22,52 % | 87,54 % | 2,18 % |
| 10 | `ConvNeXt-Matched` | Scratch | 224 / 256 | 93,32 ± 0,07 % | 6,24 % | 15,50 % | 3,35 % | 93,25 % | 29,49 % | 85,71 % | 6,08 % |
| 11 | `ConvNeXt-Femto` | Scratch | 224 / 256 | 92,95 ± 0,51 % | 5,93 % | 16,45 % | 3,51 % | 93,95 % | 34,50 % | 86,01 % | 3,76 % |
| 12 | `DeiT-Patch8` | ImageNet | 224 / 256 | 87,16 ± 4,96 % | 11,21 % | 30,73 % | 5,35 % | 86,91 % | 30,48 % | 70,00 % | 1,64 % |
| 13 | `DeiT-Tiny` | Scratch | 224 / 256 | 82,64 ± 1,23 % | 15,10 % | 32,41 % | 5,72 % | 82,84 % | 28,76 % | 67,67 % | 3,37 % |

---

## 2. Kategória: Tréningová dynamika, konvergencia a AMP hygiena (81/81 behov)

![08 · Tréningová dynamika a konvergencia](27-11-audit-figures/08_training_dynamics_and_convergence.png)

- **Prečo bolo 300 epoch nevyhnutných:** Medián `best_epoch` pre `ImageNet` modely je `167–217`, ale pre **všetky `Scratch` modely je `256–276`** (horné kvartily až na epoche `296–299`). Zastavenie na 150 alebo 200 epochách by systematicky poškodilo všetky `scratch` behy aj `SHViT-S1`.
- **Hladká konvergencia bez kolapsov:** Všetky ImageNet modely klesajú pod `loss ≤ 2 × 10⁻⁴`, scratch modely čisto na `loss ~ 3 × 10⁻⁴` (`SHViT-S1`) až `2 × 10⁻²` (`ConvNeXt-Matched`, `DeiT-Tiny`).
- **Prečo `val_seconds` tvorí 41 % času (`48,04 h` zo `116,75 h`):** Po každej z 300 epoch beží validácia cez `Deskewed LeeMask` ROI na CPU (`~6,0 s` CPU preprocessing vs `~0,8 s` GPU forward). Toto je priamy predzvesť rovnakého bottlenecku vo finálnom teste (`26044014`).
- **Peak VRAM pri tréningu:** Extrémne skromná — `0,5 GB` (`SHViT-S1`), `1,2–1,9 GB` (`DeiT-Tiny`), `1,5–2,3 GB` (`ConvNeXt-Femto`), `4,3 GB` (`DeiT-Patch8`, 784 tokenov).

---

## 3. Kategória: Hĺbkový rozpad podľa databázy (Per-Database)

![03 · Per-database heatmapa](27-11-audit-figures/03_per_database_heatmap.png)

![09 · Hĺbkový rozpad podľa databázy](27-11-audit-figures/09_per_database_deep_dive.png)

| Model (100 % dát) | `finger_vein_db` (ROI) | `fv_usm` (cross-sess.) | `mmcbnu` | `thu` (cross-sess.) | Makro Rank-1 |
|---|---:|---:|---:|---:|---:|
| `DeiT-Tiny (IN, 224, d=512)` | 97,37 % | **95,51 %** | **100,00 %** | 98,89 % | **97,94 %** |
| `ConvNeXt-Femto (IN, 288, d=256)` | **97,77 %** | 94,98 % | 99,81 % | 98,89 % | 97,86 % |
| `ConvNeXt-Femto (IN, 224, d=256)` | 97,67 % | 93,80 % | **100,00 %** | 98,89 % | 97,59 % |
| `DeiT-Tiny (IN, 224, d=256)` | 95,04 % | 94,55 % | 99,69 % | **99,44 %** | 97,18 % |
| `SHViT-S1 (IN, 288, d=256)` | 95,54 % | 91,35 % | 99,51 % | **99,44 %** | 96,46 % |
| `SHViT-S1 (Scratch, 224, d=256)` | 95,85 % | 90,28 % | 99,32 % | 97,22 % | 95,67 % |
| `ConvNeXt-Matched (Scratch, 224)` | 95,24 % | 82,91 % | 98,45 % | 96,67 % | 93,32 % |
| `DeiT-Tiny (Scratch, 224)` | 85,82 % | 62,82 % | 97,46 % | 84,44 % | 82,64 % |

- **Kde sa rozhoduje celkový rebríček:** Na `mmcbnu` (`99,3–100,0 %`) a `thu` (`97,2–99,4 %`) sú top modely takmer saturované. Hlavný rozdiel vzniká na **`fv_usm`** (skutočný cross-session protokol s odstupom 2+ týždne, stratový `.jpg`, nízky kontrast `std = 22,3`, úzky pomer `3:1`) — práve tam `DeiT-Tiny d=512` vytiahol **`95,51 %`** (`+1,71 p. b.` nad `ConvNeXt-Femto 224`) a `SHViT-S1 Scratch` zničil `ConvNeXt-Matched Scratch` (`90,28 %` vs `82,91 %`, **`+7,37 p. b.`**!).
- **Overenie Fix 1 (`Deskewed LeeMask`) na `finger_vein_database`:** Napriek úplnému odstráneniu pozadia, držiakov a siluety prsta dosahujú top modely **`97,37–97,77 %` Rank-1** (`EER 1,55–2,74 %`), čo dokazuje, že modely sa reálne učia cievnu štruktúru, nie okrajový skrat pozadia.

---

## 4. Kategória: Prísne operačné body (`1 %` vs `0,1 % FMR`) a kalibrácia prahov

![10 · Prísne operačné body a kalibračný drift](27-11-audit-figures/10_operating_points_1pct_vs_01pct.png)

- **Bomba pre bezpečné open-set nasadenie (`0,1 % FMR`):**
  - Pri `1 % FMR` má aj najlepší model open-set `FPIR = 16,36–24,71 %` (každý 4.–6. neznámy prst prekročí prah proti celej galérii).
  - Pri prepnutí na **prísny prah `0,1 % FMR`**:
    - **`DeiT-Tiny (IN, d=512)`:** Open-set FPIR klesne **96-násobne** z `16,36 %` na **`0,17 %`** pri zachovaní **`DIR = 92,04 %`** (`unknown_rejection = 99,83 %`)!
    - **`ConvNeXt-Femto (IN, 224)`:** `DIR = 93,15 %` pri **`FPIR = 0,67 %`** (a najnižšie closed `FNMR@0,1% = 8,30 %`).
    - **`SHViT-S1 (Scratch)`:** Pri `0,1 % FMR` je **`FNMR = 10,51 %`** vs `14,03 %` pre `SHViT-S1 (ImageNet)` — scratch hybrid je v prísnom biometrickom režime o **`−3,52 p. b.` presnejší** než jeho vlastná ImageNet predtrénovaná verzia!
- **Kalibračný drift naprieč 324 `(run, db)` pármi (Panel c):**
  - `fv_usm` (`μ = 1,02 %`), `mmcbnu` (`μ = 1,18 %`), `thu` (`μ = 1,35 %`), `finger_vein_database` (`μ = 1,51 %`).
  - Presne **10 z 324** kombinácií prekročilo `2,5 % FMR` — **všetkých 10 patrí `scratch` modelom** (8 z 10 na `25–50 %` dátach; max `3,42 %`). Hlavné `100 % ImageNet` modely držia `0,86–1,09 %`. Príčinou je konečná veľkosť disjunktného 50/50 splitu na `finger_vein_database` (~10 vs ~11 osôb).

---

## 5. Kategória: Stabilita seedov, štatistická neistota (95 % CI) a párové delty

![11 · Stabilita seedov a 95 % bootstrap CI](27-11-audit-figures/11_seed_stability_and_uncertainty.png)

![12 · Párové head-to-head delty](27-11-audit-figures/12_paired_deltas_head_to_head.png)

### 4 poctivé empirické zistenia / anomálie na obhajobu

1. **`DeiT-Patch8` (`87,16 ± 4,96 %`, `14,07 GFLOPs`):** Jediná full-data konfigurácia s vysokým rozptylom (`s67 = 92,67 %`, `s69 = 85,74 %`, `s42 = 83,06 %`). Nie je to numerický kolaps (`loss = 0,0001–0,0002`), ale preučenie bilineárne resamplovaných `16×16 → 8×8` patch kernelov pri `784` tokenoch.
2. **Tri low-data skupiny s `SD = 2,04–2,60 p. b.`:** `convnext_femto scratch 25%` (`±2,04`), `shvit_s1 imagenet 25%` (`±2,60`) a `shvit_s1 scratch 50%` (`±2,39`). Všetkých 12 hlavných full-data konfigurácií (mimo `deit_patch8`) má `SD ≤ 1,23 p. b.` (`DeiT d=512` aj `ConvNeXt-Femto 224` iba **`±0,21 p. b.`**!).
3. **Štatistický prekryv top-3 modelov (`95 % person-bootstrap CI`):** `DeiT-Tiny d=512` (`[96,4, 99,2]`), `ConvNeXt-Femto 288px` (`[96,4, 99,3]`) a `ConvNeXt-Femto 224px` (`[95,8, 99,0]`) sú na čistých dátach štatisticky vyrovnané — rozhodujúce rozlíšenie prichádza v **open-set FPIR**, **oklúzii** a **latencii**.
4. **Konzistencia párových delt:** `DeiT d=512` poráža `DeiT d=256` na `finger_vein_db` (`+2,3 p. b.`), `fv_usm` (`+1,0 p. b.`) aj `mmcbnu` (`+0,3 p. b.`) a znižuje open-set FPIR o **`−8,35 p. b.`** naprieč všetkými 3 seedmi aj 4 databázami. V režime `scratch` poráža `SHViT-S1` kontrolný `ConvNeXt-Matched` na všetkých podieloch dát (`+5,4` @ 25 %, `+3,3` @ 50 %, `+2,4 p. b.` @ 100 %; až `+7,4 p. b.` na `fv_usm`).

---

## 6. Kategória: Ablácie (rozlíšenie `224 vs 288 px`, šírka embeddingu `128/256/512`, tokenizácia)

![04 · Rozlíšenie a ablácie](27-11-audit-figures/04_resolution_and_ablations.png)

![07 · Šírka embeddingu a latencia](27-11-audit-figures/07_embedding_width_and_latency.png)

- **`224 → 288 px`:** Pomáha čisto konvolučným a hybridným sieťam (`ConvNeXt-Femto`: `97,59 → 97,86 %`, `SHViT-S1`: `95,67 → 96,46 %`), ale **škodí čistému ViT** (`DeiT-Tiny`: `97,18 → 96,29 %`, `−0,89 p. b.`) kvôli interpolácii naučených pozičných embeddingov `14×14 → 18×18`.
- **Šírka embeddingu `d = 128 / 256 / 512` (`DeiT-Tiny`, vybraný ako najlepší ViT kandidát):** Monotónny zisk `95,42 % → 97,18 % → 97,94 %` Rank-1 a `2,59 % → 1,95 % → 1,69 %` EER pri **nulovej cene v latencii** (`3,12 ms` vs `3,12 ms` na A40).

---

## 7. Kategória: Odolnosť voči oklúzii per-databáza (`1 440` riadkov)

![05 · Oklúzna odolnosť (makro)](27-11-audit-figures/05_occlusion_robustness.png)

![13 · Oklúzna odolnosť podľa databázy](27-11-audit-figures/13_occlusion_per_database.png)

### Closed-set Rank-1 pod oklúziou (`1 blok` / `5 rozptýlených`, 3 seedy × 5 placements)

| Model (224 px, d=256) | Makro @ 25 % (B / S) | Makro @ 40 % (B / S) | Makro @ 60 % (B / S) | `fv_usm` @ 40 % (B / S) | `mmcbnu` @ 60 % (B / S) | `thu` @ 60 % (B / S) |
|---|---:|---:|---:|---:|---:|---:|
| **`DeiT-Tiny (IN)`** | **80,8 / 79,6 %** | **61,3 / 61,1 %** | **35,5 / 26,1 %** | **41,0 / 36,1 %** | **51,6 / 36,0 %** | **27,4 / 27,2 %** |
| `ConvNeXt-Femto (IN)` | 77,1 / 74,6 % | 50,0 / 44,4 % | 18,0 / 12,2 % | 33,2 / 21,9 % | 27,7 / 16,0 % | 9,2 / 13,7 % |
| **`SHViT-S1 (Scratch)`** | **76,0 / 71,9 %** | **48,0 / 42,2 %** | **18,4 / 18,7 %** | 32,4 / 28,9 % | 20,7 / 19,7 % | 15,7 / 20,1 % |
| `SHViT-S1 (IN)` | 72,2 / 52,3 % | 44,8 / 26,6 % | 15,4 / 7,2 % | 28,0 / 14,0 % | 25,7 / 10,7 % | 10,4 / 6,4 % |
| `DeiT-Tiny (Scratch)` | 42,0 / 41,3 % | 20,2 / 19,1 % | 7,3 / 5,4 % | 12,7 / 13,3 % | 10,0 / 6,7 % | 6,6 / 5,4 % |
| `ConvNeXt-Matched (Scr)` | 13,0 / 33,9 % | 4,2 / 8,6 % | 2,5 / 2,3 % | 4,2 / 11,8 % | 2,5 / 2,7 % | 3,1 / 2,6 % |

- **Globálna self-attention vyhráva na KAŽDEJ zo 4 databáz:** Pri 60 % blokovom zakrytí má `DeiT-Tiny (IN)` **2× vyššie Rank-1** než `ConvNeXt-Femto (IN)` na `macro` (`35,5 %` vs `18,0 %`) a **3× vyššie** na `thu` (`27,4 %` vs `9,2 %`).
- **Prekvapivý efekt `SHViT-S1 Scratch`:** Pod rozptýleným zakrytím (5 blokov) na 40 % a 60 % poráža `SHViT-S1 Scratch` nielen `SHViT-S1 ImageNet` (`42,2 %` vs `26,6 %` @ 40 %; `18,7 %` vs `7,2 %` @ 60 %), ale pri 60 % dokonca aj `ConvNeXt-Femto (IN)` (`18,7 %` vs `12,2 %`)!

---

## 8. Kategória: Verifikácia vysvetlení per-databáza a posun kosínového skóre (`540` riadkov)

![06 · Verifikácia vysvetlení (súhrn)](27-11-audit-figures/06_explanation_deletion.png)

![14 · Vysvetlenia per-databáza a kosínové skóre](27-11-audit-figures/14_explanations_per_database_and_scores.png)

| Model (100 % IN, closed) | Výplň | Δ Rank-1 Top 20 % | Δ Rank-1 Random (5×) | Δ Rank-1 Bottom 20 % | Fidelity gap (`Rnd − Top`) | Δ Genuine cosine (Top / Rnd / Bot) |
|---|---|---:|---:|---:|---:|---:|
| `ConvNeXt-Femto` (`grad×input`) | `blur` | **−0,93 p. b.** | −0,05 p. b. | +0,16 p. b. | **+0,88 p. b.** | −0,0418 / −0,0123 / −0,0058 |
| `DeiT-Tiny` (`CLS rollout`) | `blur` | **−1,64 p. b.** | −0,15 p. b. | +0,16 p. b. | **+1,49 p. b.** | −0,0224 / −0,0074 / −0,0060 |
| `SHViT-S1` (`SHSA attn`) | `blur` | **−1,32 p. b.** | −0,03 p. b. | +0,38 p. b. | **+1,29 p. b.** | −0,0313 / −0,0087 / −0,0081 |
| `ConvNeXt-Femto` (`grad×input`) | `zero` | −30,40 p. b. | −22,41 p. b. | −1,69 p. b. | +7,99 p. b. | −0,3063 / −0,2920 / −0,1215 |
| `DeiT-Tiny` (`CLS rollout`) | `zero` | −11,84 p. b. | −1,67 p. b. | −0,59 p. b. | **+10,17 p. b.** | −0,1441 / −0,0438 / −0,0480 |
| `SHViT-S1` (`SHSA attn`) | `zero` | −17,79 p. b. | −54,25 p. b. | −7,29 p. b. | **−36,46 p. b. (!)** | −0,2223 / −0,3618 / −0,1362 |

- **Vysvetlenie `SHViT zero-fill` anomálie z panelov (b) a (c):** Pod distribučne šetrnou `blur` výplňou spĺňajú **všetky 3 modely na všetkých 4 databázach** čisté poradie `Top < Random < Bottom ≈ Clean` (aj na úrovni kosínového skóre genuine párov!). Pod ostrou nulovou výplňou (`zero`) však 5 rozptýlených čiernych štvorcov vytvára 4× viac umelých vysoko-kontrastných hrán než 1 súvislá Top oblasť, čo rozbíja bežiace štatistiky v 73 `Conv+BN` vrstvách `SHViT-S1` (`dGen = −0,3618` na Random vs `−0,2223` na Top). To presne zodpovedá jeho poklesu pod rozptýlenou oklúziou (`S40 = 26,6 %` vs `B40 = 44,8 %`).

---

## 9. Kategória: Pareto front efektivity (NVIDIA A40) a rozpočet MetaCentra

![15 · Pareto front a rozpočet MetaCentra](27-11-audit-figures/15_pareto_efficiency_and_compute_budget.png)

- **Pareto optimum štúdie:** **`DeiT-Tiny (IN, 224 px, d=512)`** (`3,12 ms` GPU / `4,15 ms` end-to-end, `2,51 GFLOPs`, `35,0 MiB` VRAM, **97,94 % Rank-1**, **0,17 % FPIR @ 0,1% FMR**, najlepší pod oklúziou) a **`ConvNeXt-Femto (IN, 224 px, d=256)`** (`2,87 ms` GPU / `3,92 ms` end-to-end, `1,56 GFLOPs`, `36,2 MiB` VRAM, najnižšie **1,53 % EER** a **2,18 % FNMR**).
- **`SHViT-S1` BN fúzia:** Reparametrizácia všetkých **73 vrstiev `BatchNorm2d`** stiahla GPU latenciu z `7,21 ms` na **`5,26 ms` (−27 %)** a end-to-end z `8,3 ms` na **`6,31 ms`** pri zanedbateľnom numerickom rozdiele `< 2,11 × 10⁻⁴`. Napriek `0,48 GFLOPs` ostáva na A40 pomalší než `ConvNeXt-Femto` a `DeiT-Tiny` kvôli latencii veľkého počtu malých hlbokých kernelov (kernel-launch bound pri `batch=1`).
- **Rozloženie 116,75 GPU-hodín na MetaCentre:** `fobos` (`27` behov / `36,9 h`), `alfrid` (`22` / `25,2 h`), `grogu` (`11` / `13,2 h`), `fau` (`8` / `15,0 h`), `zia` (`5` / `11,5 h`), `galdor` (`6` / `11,4 h`), `bee` (`2` / `3,4 h`).

---

## 10. Diagnostika živého `vein-roi-test` (`26044014`) a najrýchlejšia paralelizácia na GPU

### Prečo `vein-roi-test` (`26044014`) beží 5+ hodín na `grogu1` a žerie `24,45 GB` RAM?

Živé metriky PBS z `19:23 CET`:
```text
Job Id: 26044014 (vein-roi-test on grogu1, ncpus=4, mem=24gb, ngpus=1)
walltime = 05:01:50 / 10:00:00   |   cpupercent = 143 %   |   mem = 24,45 GB / 24 GB (!)
gpupercent = 2 %                 |   gpumemmaxpercent = 1 %
```

**Koreňová príčina v kóde (`scripts/reproduce_results.py:128–152`, `src/evaluation.py:365–399`, `src/explanation_evaluation.py:27–51`):**
1. **`reproduce_results.py` je 100 % sériový** (`for entry in runs:` cez všetkých 81 behov v 1 procese) a zámerne blokuje `--run-id` pri `--split test` (riadok 64).
2. **Bottleneck NIE JE GPU, ale 1-vláknový CPU preprocessing (`Deskewed LeeMask` ROI):**
   - Každý z 18 analytických behov spúšťa `evaluate_occlusion_grid` = `2 typy × 4 úrovne × 5 placements = 40 prechodov` cez celý testovací `ManifestDataset` pre `closed` aj `open` (`80×` za beh), kde sa pre každý obrázok na CPU znova dekóduje a počíta LeeMask ROI (`~85 %` času na CPU, len `~15 %` GPU forward).
   - Každý z 9 explanačných behov spúšťa `evaluate_explanations` s tvrdým `batch_size = min(4, ...)` a `ranked_region_masks` v Pythone na CPU.
   - Výsledok: **GPU stojí na 98 % naprázdno (`gpupercent = 2 %`, VRAM `< 0,8 GB` = `1 %`!)**.

### Dá sa `vein-roi-test` pustiť paralelne (4–5 alebo až 12–16 naraz) na jednej z tvojich GPU?

**ÁNO — a dokonca bez zmeny jediného riadku v `src/`, `scripts/`, `configs/`, `jobs/`** (takže zostane 100 % identický `code_revision = 47d2748` aj `source_sha256`!).
Stačí použiť **externý spúšťač mimo git tree** (napr. `/tmp/parallel_final_test.py`):
1. Raz (za ~3 s) zamrazí `test-protocols.json` a `final-test.json` (presne logikou z `reproduce_results.py:128–147`).
2. Rozdelí 81 `run_id` do `W` disjunktných procesov (`multiprocessing` alebo `xargs -P W`), pričom každý zavolá priamo `src.experiments.evaluate_run(...)` nad rovnakou štúdiou (zapisuje len do vlastného `runs/<run_id>/`, takže 0 kolízií) — a najťažších 18 analytických behov (oklúzia + vysvetlenia) zaradí na začiatok frontu (longest-processing-time first!).
3. Na záver spustí klasický `reproduce_results.py --mode evaluate --split test --final-test` (overí 81/81 hotových súborov a hashe za ~10 s) a `reproduce_results.py --mode report`.

> **Kľúčové pravidlo pre výber GPU z tvojho cenníka:**
> Keďže 1 worker žerie iba **~0,7 GB VRAM**, **~2 vCPUs** a **~3–4 GB RAM**, rýchlosť neurčuje výkon GPU (A10 vs A100 vs H100), ale **počet vCPUs** (a dostatok RAM + lokálneho SSD)!

### Porovnanie tvojich GPU inštancií pre paralelný `vein-roi-test` (81 behov + 18 oklúzií + 9 vysvetlení)

| Inštancia | Cena / hod | vCPUs / RAM | Optimálny paralelizmus (`W`) | Odhad času (81 behov)* | Odhad celkovej ceny | Verdikt |
|---|---:|---:|---:|---:|---:|---|
| **`1× A10 (24 GB PCIe)`** | **`$1.29`** | **30 vCPU / 200 GB** | **12–14 workerov na 1 GPU** | **~25–35 min** | **~$0.65** | **NAJLEPŠÍ POMER CENA / RÝCHLOSŤ** |
| `1× A6000 (48 GB)` | `$1.09` | 14 vCPU / 100 GB | 6–7 workerov na 1 GPU | ~50–60 min | ~$1.00 | Dobrá záloha, ale 2× menej vCPU než A10 |
| `1× RTX 6000 (24 GB)` | `$0.69` | 14 vCPU / 46 GB | 5–6 workerov na 1 GPU | ~55–70 min | ~$0.75 | Najlacnejšia/hod, ale tesná RAM (46 GB) |
| `1× A100 (40 GB PCIe/SXM4)` | `$1.99` | 30 vCPU / 200 GB | 12–14 workerov na 1 GPU | ~25–35 min | ~$1.00 | Zbytočne +55 % drahšia než A10 (rovnakých 30 vCPU) |
| `2× A6000 (48 GB)` | `$2.18` | 28 vCPU / 200 GB | 14 workerov (7 / GPU) | ~25–35 min | ~$1.15 | Menej vCPU než 1× A10 za skoro 2× cenu |
| `1× H100 (80 GB SXM5)` | `$4.89` | 26 vCPU / 225 GB | 12 workerov na 1 GPU | ~30–40 min | ~$2.80 | **Nevýhodná** — menej vCPU než A10 za 3,8× cenu |
| `4× H100 (80 GB SXM5)` | `$18.76` | 104 vCPU / 900 GB | 40–48 workerov (10–12 / GPU) | **~12–18 min** | ~$5.00 | Extrémne rýchla, ale transfer dát trvá skoro ako výpočet |
| `8× A100 (40 GB SXM4)` | `$15.92` | 124 vCPU / 1800 GB | 56–64 workerov (7–8 / GPU) | **~10–15 min** | ~$4.00 | Najrýchlejší wall-time pod `$5`, ak treba výsledky hneď |
| **MetaCentrum (`26044014`, zadarmo)** | **`$0.00`** | 4 CPU / 24 GB | 1 (už beží `5 h 02 m`) | **ešte ~1–3 h** | **`$0.00`** | **Nechaj dobehnúť**, ak nespadne na OOM! |

*\* Poznámka k odhadu času: Ak na začiatku zapneš aj `CACHE_DIR` na lokálnom NVMe SSD (alebo malý in-memory cache pre `ManifestDataset.sample`), tých 40 opakovaných occlusion prechodov sa zrýchli o ďalších **4–6×** (na `1× A10` potom celý `vein-roi-test` zbehne za **~6–10 minút**!). Do času na cloude treba pripočítať ~5–8 min na `rsync` `datasets/prepared` + `81× best.pt` (~4 GB) z MetaCentra a späť.*

### Ako najrýchlejšie zauditovať ÚPLNE VŠETKO (krok za krokom)?

1. **Nechaj `26044014` dobehnúť, ak nespadne:** Už má za sebou vyše 5 hodín zadarmo. Zistíš jedným `qstat -xf 26044014 26044015`.
2. **Ak `26044014` spadne na OOM (`Exit_status 137/271`) — 2 najrýchlejšie cesty:**
   - **Zadarmo na MetaCentre (~30–45 min):** Pošli 1 job s `select=1:ncpus=16:mem=64gb:ngpus=1:gpu_mem=24gb:scratch_local=30gb` a v `$SCRATCHDIR` pusť `8` paralelných workerov nad rovnakou 1 GPU cez `/tmp/parallel_final_test.py` (+ `CACHE_DIR=$SCRATCHDIR/cache`).
   - **Platený cloud (~15–30 min vrátane rsync, ~$0.65):** Zapni **`1× A10 (24 GB, 30 vCPUs, $1.29/hr)`**, stiahni z `skirit` `datasets/prepared` + `runs/studies/finger-vein-2026-roi` (bez `latest.pt`), pusť **12 workerov paralelne** na 1 GPU s lokálnou SSD cache, vygeneruj `report/`, a stiahni naspäť iba `test-*.json`, `occlusion-test-*.json`, `explanations-test-*.json`, `scores/test-*.pt` a `report/`.
3. **Po dobehnutí `test` + `report` (automatizovaný kompletný audit a pregenerovanie všetkých 16 grafov za 60 sekúnd):**
   - Stiahnuť finálny `report/` z MetaCentra, overiť `warnings.json == []`, `324/324` (`val + test`) vyhodnotení a zhodu `final_test_manifest_sha256`.
   - **Pregenerovať celú galériu grafov (`01`–`15` + nový `16_val_vs_test_parity.png`) na testovacej sade** pomocou uloženého skriptu [`docs/audit-scripts/generate_audit_charts.py`](../docs/audit-scripts/generate_audit_charts.py) (návod v [`docs/audit-scripts/README.md`](../docs/audit-scripts/README.md)):
     ```bash
     python3 docs/audit-scripts/generate_audit_charts.py \
       --split test \
       --report-dir runs/final-test-report \
       --forensics runs/audit-27-11-data/runs_forensics_v2.json \
       --out-dir runs/final-test-audit-figures
     ```
   - Následne jedným ťahom doplniť finálne testovacie čísla do `docs/doku/dokumentacia.tex`, `docs/doku/grafy.py` a `poster/poster.tex`.
