# TODO — aktualizácia LaTeX dokumentácie (`dokumentacia.tex`) a posteru po finálnej 81-behovej ROI štúdii

Stav štúdie `finger-vein-2026-roi`: **100 % COMPLETE ✅** (27. 11. 2026, `81/81` behov, `324/324` val+test vyhodnotení, `39/39` A40 latency benchmarkov, `warnings.json == []`).
Všetky podklady sú lokálne v [`runs/final-roi-study-2026-11-27/`](../../runs/final-roi-study-2026-11-27/) a hĺbková interpretácia v [`docs/interpretacia-vysledkov.md`](../interpretacia-vysledkov.md).

> **Konvencia označenia:** V celej dokumentácii aj tabuľkách zjednotiť označenie predtrénovaných modelov na **`FT`** (*fine-tuning* z ImageNet-1k váh) namiesto `IN`, a všetky metriky v texte aj grafoch uvádzať jednotne v **`%`** s jasným prahovým bodom (`@ 1 % FMR` / `@ 0,1 % FMR`), aby nedochádzalo k zámene desatinného zápisu `0.14` (= `14 %`) s prahom `0,1 % FMR`.

## Checklist sekcií v `docs/doku/dokumentacia.tex`

- [x] **Abstract** — prepísať zo starého 78-behového baseline na finálnu 81-behovú ROI štúdiu
- [x] Keywords
- [x] 1. Introduction
- [x] **2. System design**
  - [x] **2.1. Processing a biometric sample** — prepísať vetu *"The baseline final test used each supplied image in full"* → finálna štúdia používa predvolene **Fix 1 (`Deskewed LeeMask`)** na `SDUMLA-HMT` + **`orientation: horizontal`** (`90° CCW` na `FV-USM` a `THU`).
  - [x] 2.2. Model architectures *(doplniť poznámku o `DeiT-Patch8`: `5.551 M`, `14.07 GFLOPs` do Table 1 alebo Section 4.2)*
  - [x] 2.3. Model training
- [x] **3. Experimental methodology**
  - [x] 3.1. Dataset
  - [x] **3.2. Experimental setup** — aktualizovať na 81 behov, 300 epoch, recept, **validačné piloty pre výber hyperparametrov** a `Table 3 (tab:design)`
  - [x] **3.3. Evaluation protocol and metrics** — aktualizovať `% TODO:` riadok 216 na **NVIDIA A40** + `fused_bn` + vysvetlenie `0.1 % FMR`
- [x] **4. Results and discussion**
  - [x] **4.1. Architecture comparison** + `Table 4 (tab:main)` + **rozbor prečo sa líšia výsledky po databázach**
  - [x] **4.2. Effect of tokenization** + `Table 5 (tab:resolution)` + **dôkladné porovnanie `px` / `patches` / tokenizácie / šírky embeddingu**
  - [x] **4.3. Effect of pretraining and training set size** + `Fig. predtrenovanie.pdf` + **analýza prečo `FT` porazil `Scratch` (a prečo je `SHViT-S1` výnimkou)**
  - [x] **4.4. Robustness to occlusion** + `Fig. okluzia.pdf` + **open-set oklúzia + asymetria blok vs. rozptýlené**
  - [x] **4.5. Interpretation of attention maps** + `Table 6 (tab:deletion)` + `Fig. mapy-pozornosti.pdf`
- [x] **5. Conclusion** — nové čísla, `0.1% FMR` open-set prelom a konkrétne odporúčania (požiadavka 7 zadania)
- [x] Use of LLMs
- [x] References

---

## Presné veci a finálne čísla, ktoré treba dopísať do `dokumentacia.tex`

### 1. Abstract
- Zmeniť `78 checkpoints` → **`81 checkpoints`** (with horizontal orientation + Deskewed LeeMask ROI standardization, 300 epochs).
- Hlavné čisté testové čísla (`100 %`, `224 px`, `FT`): **`ConvNeXt-Femto` `97.41 %`** (`d=256`, `EER 1.53 %`), **`DeiT-Tiny` `97.36 %`** (`d=512`, `EER 1.54 %`; `96.53 %` pri `d=256`).
- Oklúzia (`25 %` / `40 %` / `60 %` blok): `DeiT-Tiny (FT)` drží **`76.8 %` / `56.2 %` / `28.4 %`** vs. `ConvNeXt-Femto (FT)` **`71.5 %` / `43.5 %` / `12.8 %`** (pri 60 % **2,2× viac** v closed-set a **6,6× viac** v open-set `DIR`).
- Tokenizácia: `224 → 288 px` pomáha `SHViT-S1` (`+1.40 pp` na `96.70 %`), `DeiT-Tiny` stagnuje (`96.53 → 96.41 %`), a čistá ablácia `DeiT-Patch8` (`784` tokenov, `14.07 GFLOPs`) klesá na **`85.15 %`** (`−11.38 pp`).
- Predtrénovanie & scratch: `FT` je zásadný pre `DeiT-Tiny` (`+15.90` až `+25.78 pp`), kým **`SHViT-S1` zo `Scratch` (`96.39 %`)** poráža `ConvNeXt-Matched` (`93.00 %`) aj vlastnú `FT` verziu (`95.30 %`).
- Prísny open-set (`0.1 % FMR`): stiahne `FPIR` na **`2.98–3.07 %`** pri **`DIR = 90.41–91.71 %`**.

### 2. Section 3.2 (Experimental setup) & `tab:design`
- Aktualizovať z `78 runs` / `200 epochs` na finálny uzamknutý recept (**81 runs**, `300` epoch, `mixed_databases`, `no_weight_decay_1d`, `triplet_warmup_epochs: 15`, `scratch_drop_path_rate: 0.1`, `10` warmup epoch + cosine decay `min_lr_ratio: 0.01`; LRs `8e-4` scratch, `1e-4` backbone, `2.5e-4` SHViT backbone, `5e-4` head; `orientation: horizontal` + **Fix 1 `Deskewed LeeMask`**).
- **Spomenúť iteratívny vývoj a validačné piloty pre výber hyperparametrov** *(bez porovnávacej tabuľky „pred a po“ z 78-behového baseline!)* — podklady v [`docs/interpretacia-vysledkov.md#2-výber-hyperparametrov-a-validačné-piloty-iteratívny-vývoj`](../interpretacia-vysledkov.md#2-výber-hyperparametrov-a-validačné-piloty-iteratívny-vývoj):
  - 108 krátkych GPU smoke behov na MetaCentre (`runs/audit-23-11-2026-.md`),
  - BF16 pilot pre `ConvNeXt` (odhalenie FP16 pretečenia v `conv1`),
  - P0 padding audit (3 394 snímok, 6 checkpointov → uzamknutá nula po normalizácii),
  - validačné A/B piloty LR / `mixed_databases` / `local_norm` (zamietnutie `local_norm`, voľba `backbone_lr = 2.5e-4` pre SHViT, `scratch_lr = 8e-4`, mierna augmentácia `±5°/±5 %`, predĺženie na 300 epoch),
  - RTX 6000 ROI pilot na 755 validačných snímkach `SDUMLA-HMT` (`runs/rtx6000-scratch-roi/` → výber `Deskewed LeeMask` pred `SlimSAM` pre nižší jitter `1.61 vs 3.45 px`).
  - Krátko poznamenať, že štúdia bola trénovaná iteratívne vo viacerých kolách až po uzamknutie finálnej 81-behovej ROI vlny (všetky rozhodnutia výlučne na validácii; held-out test spustený až po finálnom zamknutí).
- Odstrániť zastaranú vetu o *"seven runs overfitted"* — v 81-behovej štúdii bolo **`0/81`** behov s poklesom >2 p. b. po `best_epoch` a `Val vs Test` parita je `−0.65` až `+0.73 pp`.
- Do `tab:design` doplniť riadky **Tokenization (`DeiT-Patch8`, 784 tokens)** a **Embedding width (`128 / 256 / 512`)**.

### 3. Section 3.3 (Evaluation protocol and metrics) — vyriešiť `% TODO:` na riadku 216
- Prepísať benchmark GPU z `RTX 2080 Ti` / `four CPU threads` na **NVIDIA A40** (`AMD EPYC 7543`, PyTorch `2.14.1+cu130`, CUDA `13.0`, FP32, TF32 vypnuté, **2 CPU vlákna**, `39` checkpointov, `30` warmup + `200` meraní).
- Dopísať reparametrizáciu **`fused_bn`** pre `SHViT-S1` (fúzia **73 vrstiev `BatchNorm2d`**, `max_abs_diff ≤ 2.11 × 10⁻⁴`, GPU čas `7.21 → 5.27 ms`, `−27 %`).
- Doplniť vysvetlenie open-set matematiky `FPIR ≈ 1 − (1 − FMR)^N` (prečo `1 % FMR` dáva `~35–45 % FPIR` a ako **`0.1 % FMR`** toto rieši na **`2.98–3.07 %`** pri `DIR = 90.41–91.71 %`).

### 4. Section 4.1 (Architecture comparison) & `tab:main`
Nahradiť celú `tab:main` finálnymi testovými číslami (použiť **`FT`** namiesto `IN`, pridať riadky `DeiT-Tiny (FT, d=512)` a `ConvNeXt-Femto (Scratch)`, uviesť `SD` / 95 % bootstrap CI a prísny `0.1 % FMR` open-set):

| Model | Init | d | Params [M] | GFLOPs | Rank‑1 [%] | FMR@1% | FNMR@1% | FNMR@0.1% | EER | Open DIR/FPIR @1% | Open DIR/FPIR @0.1% | A40 Latency [ms] (GPU) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Femto | FT | 256 | 4.932 | 1.56 | **97.41 ± 0.54** | 0.88 | **2.20** | 9.09 | **1.53** | 97.19 / 38.54 | 90.41 / **2.98** | **3.92 (2.87)** |
| DeiT-Tiny | FT | 256 | 5.574 | 2.51 | 96.53 ± 0.50 | 1.03 | 3.12 | 10.13 | 2.01 | 95.63 / 42.83 | 89.04 / 5.83 | 4.20 (3.12) |
| **DeiT-Tiny** | **FT** | **512** | 5.624 | 2.51 | **97.36 ± 0.42** | 0.71 | 2.58 | **7.68** | **1.54** | 96.99 / **34.35** | **91.71** / **3.07** | 4.15 (3.12) |
| SHViT-S1 | FT | 256 | 6.092 | 0.48 | 95.30 ± 1.39 | 0.72 | 4.62 | 13.65 | 2.10 | 93.96 / 33.91 | 85.63 / 5.06 | 6.33 (5.27)* |
| ConvNeXt-Femto | Scr | 256 | 4.932 | 1.56 | 93.33 ± 0.41 | 0.92 | 4.71 | 16.44 | 2.42 | 92.26 / 39.02 | 81.18 / 4.51 | 3.91 (2.86) |
| ConvNeXt-Matched | Scr | 256 | 5.767 | 1.82 | 93.00 ± 1.11 | 0.97 | 4.52 | 15.85 | 2.47 | 92.05 / 42.20 | 81.58 / 7.59 | 3.90 (2.89) |
| DeiT-Tiny | Scr | 256 | 5.574 | 2.51 | 80.63 ± 2.21 | 1.01 | 15.40 | 32.87 | 4.66 | 78.98 / 44.80 | 65.55 / 8.54 | 4.17 (3.12) |
| **SHViT-S1** | **Scr** | 256 | 6.092 | 0.48 | **96.39 ± 0.31** | 0.82 | **3.20** | **9.78** | **1.88** | **96.53** / 38.31 | **89.93** / 5.29 | 6.31 (5.27)* |

*\* SHViT-S1 latencia po `fused_bn` (bez fúzie `8.22–8.29 ms` celkom / `7.17–7.21 ms` GPU).*

- **Dopísať vysvetlenie rozdielov medzi 4 databázami** (podrobný rozbor v [`docs/interpretacia-vysledkov.md#7-prečo-to-na-jednom-datasete-dopadlo-výborne-a-na-inom-horšie-analýza-4-databáz`](../interpretacia-vysledkov.md#7-prečo-to-na-jednom-datasete-dopadlo-výborne-a-na-inom-horšie-analýza-4-databáz)):
  - `MMCBNU-6000` (`99.5–99.6 %`): čisté bezstratové `.bmp` ROI, `10` snímok/prst, single-session, dobrý kontrast (`std = 29.1`) a pomer `2.1:1`.
  - `THU-FVFDT` (`98.1–98.6 %` FT, ale `72.7 %` DeiT Scratch): kvalitné `.bmp` (`std = 30.2`), no len `2.7` snímky/prst a cross-session (`Train → Test`) + iba `14 520` impostor párov (vyššia variancia prahov).
  - `FV-USM` (`96.7–96.9 %` FT, `73.2 %` DeiT Scratch, najhoršia pod oklúziou `37.4 / 26.7 %`): dlhodobý cross-session posun (`2+` týždne), stratové `.jpg`, najnižší kontrast (`std = 22.2`) a úzky pomer `1:3` (40 % blok ľahko pretne celý prierez prsta).
  - `SDUMLA-HMT (ROI)` (`94.6–95.5 %` FT, `EER 2.5–2.6 %`): pôvodne surové zábery s držiakom — náš `Deskewed LeeMask` odstránil skratky pozadia, takže výsledok odráža skutočnú cievnu štruktúru pri vyššej variabilite kvality záberov; pri 40 % bloku pritom drží `67.6 %` (`DeiT`).
- **Dopísať paradox `FLOPs ≠ GPU latencia` + 8,4× rozdiel v tréningovej VRAM** (`SHViT 517 MiB`, `DeiT 1 214 MiB`, `ConvNeXt 1 522 MiB`, `DeiT-Patch8 4 328 MiB`), 95 % bootstrap CI (remíza top-2 na čistých dátach) a `Cross-session` (`DeiT d=512` #1 s `97.66 %`).

### 5. Section 4.2 (Effect of tokenization) & `tab:resolution` — **dôkladne porovnať `px`, patche, tokenizáciu a šírku**
*(Celá porovnávacia tabuľka všetkých osí je v [`docs/interpretacia-vysledkov.md#5-systematické-porovnanie-všetkých-kontrolovaných-osi-experimentu-px-patche-tokenizácia-šírka-parametre-fmr`](../interpretacia-vysledkov.md#5-systematické-porovnanie-všetkých-kontrolovaných-osi-experimentu-px-patche-tokenizácia-šírka-parametre-fmr) — preniesť hlavné závery do textu!)*
- Aktualizovať `tab:resolution` na finálne testové hodnoty a A40 latencie:
  - `DeiT-Tiny` (`224 → 288 px`, `196 → 324` tokenov): `96.53 → 96.41 %` (`FNMR@1%`: `3.12 → 2.87 %`, `EER`: `2.01 → 1.78 %`), `2.51 → 4.52 GFLOPs`, `4.20 → 4.39 ms` (interpolácia `14×14 → 18×18` pos-emb. oslabuje zisk).
  - `SHViT-S1` (`224 → 288 px`): `95.30 → 96.70 %` (**`+1.40 pp`**), `0.48 → 0.79 GFLOPs`, `6.33 → 6.32 ms` (fused BN) — hierarchický konvolučný stem profituje bez pos-emb. penalizácie.
  - `ConvNeXt-Femto` (`224 → 288 px`): `97.41 → 97.26 %` (`FNMR@0.1%`: `9.09 → 7.52 %`), `1.56 → 2.58 GFLOPs`, `3.92 → 4.03 ms`.
- **Dôkladne porovnať `DeiT-Patch8` (`224 px`, `8×8` patche, `784` tokenov, `14.07 GFLOPs`, `4.13 ms`, `4.3 GB` train VRAM):** **`85.15 ± 7.53 %`** (`−11.38 pp` vs. `patch-16`, seedy `93.83 / 81.31 / 80.33 %`) — priama odpoveď na požiadavku 2 zadania: žily sú stredne hrubé línie/vetvenia, nie mikropixelová textúra; zmenšenie patchu z `16×16` na `8×8` pri obmedzených dátach zhoršuje stabilitu aj presnosť.
- **Rozlíšiť v texte tri odlišné mechanizmy zmeny reprezentácie:** (1) zmena rozlíšenia obrazu (`224 vs. 288 px` — mení detail aj mriežku súčasne), (2) čistá zmena veľkosti patchu pri pevných `224 px` (`16×16 vs. 8×8` — izoluje hustotu tokenov), (3) architektonická tokenizácia (plochý `patchify` v `DeiT` vs. konvolučný stem + hierarchické stupne v `SHViT` vs. `7×7` depthwise konvolúcie v `ConvNeXt`), (4) šírka výstupného embeddingu (`d = 128 / 256 / 512`: `95.28 / 96.53 / 97.36 %`, `FNMR@0.1% 12.56 / 10.13 / 7.68 %`, `Open FPIR@1% 39.98 / 42.83 / 34.35 %`, `+0.00 ms` GPU).

### 6. Section 4.3 (Effect of pretraining and training set size) & `predtrenovanie.pdf`
- Pregenerovať `docs/doku/obrazky/predtrenovanie.pdf` z `runs/final-roi-study-2026-11-27/report/metrics.csv` (a v legende použiť `FT` / `Fine-tuned` + `From scratch`).
- Aktualizovať presné testové 25 / 50 / 100 % hodnoty a rozdiely `FT − Scratch`:
  - `DeiT-Tiny`: `FT` `85.80 / 93.42 / 96.53 %` vs. `Scratch` `60.02 / 74.64 / 80.63 %` (**`+25.78 / +18.78 / +15.90 pp`**).
  - `ConvNeXt-Femto`: `FT` `89.47 / 94.13 / 97.41 %` vs. `Scratch` `77.42 / 84.53 / 93.33 %` (**`+12.05 / +9.60 / +4.08 pp`**).
  - `ConvNeXt-Matched` (`Scratch`): `79.16 / 86.27 / 93.00 %`.
  - `SHViT-S1`: `FT` `83.94 / 91.26 / 95.30 %` vs. `Scratch` **`85.38 / 93.34 / 96.39 %`** (`Scratch` vedie o **`+1.44 / +2.08 / +1.09 pp`**).
- **Dopísať hĺbkovú analýzu, PREČO `FT` nad ImageNetom dopadol lepšie než `Scratch` (a prečo je `SHViT-S1` výnimkou)** — podklady v [`docs/interpretacia-vysledkov.md#4-hĺbková-analýza-prečo-ft-imagenet-fine-tuning-porazil-scratch--a-prečo-bol-shvit-s1-výnimkou`](../interpretacia-vysledkov.md#4-hĺbková-analýza-prečo-ft-imagenet-fine-tuning-porazil-scratch--a-prečo-bol-shvit-s1-výnimkou):
  1. prenos univerzálnych nízkoúrovňových filtrov (hrany, línie, hrebene, vetvenia) z RGB na NIR cievy,
  2. chýbajúci priestorový indukčný bias v čistom ViT pri `2.5k–10k` snímkach (vs. vstavaná lokalita v `ConvNeXt`),
  3. oveľa lepšia cross-session generalizácia a odolnosť pod oklúziou po `FT`,
  4. prečo `SHViT-S1 (Scratch)` prekonal `SHViT-S1 (FT)`: konvolučný stem dodá lokálny bias + 1-hlavová pozornosť sa nepreučí, kým `73` `Conv+BN` vrstiev v `FT` s nižším `backbone_lr` sa pomalšie adaptuje z RGB ImageNetu na NIR cievy.

### 7. Section 4.4 (Robustness to occlusion) & `okluzia.pdf`
- Pregenerovať `docs/doku/obrazky/okluzia.pdf` z `runs/final-roi-study-2026-11-27/report/occlusion.csv`.
- Aktualizovať closed-set testové hodnoty (`FT`, `224 px`, `d = 256`): `10 %` vyrovnané (`91.9 / 87.8` vs. `91.6 / 86.7 %`), `25 %` (`DeiT` `76.8 / 75.2 %` vs. `ConvNeXt` `71.5 / 68.1 %`), `40 %` (**`56.2 / 53.7 %`** vs. `43.5 / 37.1 %`, `+12.7 / +16.6 pp`), `60 %` (**`28.4 / 17.8 %`** vs. `12.8 / 8.1 %`, **2.2× viac**); plus `Scratch` (`SHViT-S1` `70.9 / 64.1 %` @ 25 % vs. `ConvNeXt-Matched` `8.6 / 26.7 %`).
- **Spomenúť open-set oklúziu (`DIR @ 1 % FMR`):** pri `40 %` oklúzii má `DeiT-Tiny (FT)` takmer **2× vyšší open-set `DIR`** (`47.1 / 42.2 %` vs. `ConvNeXt 26.8 / 22.3 %`) a pri `60 %` až **6,6× vyšší `DIR`** (`17.1 / 8.1 %` vs. `2.6 / 1.3 %`), lebo CNN pod zakrytím prudko zhadzuje kosínusové skóre pod pevný prah `τ`. V `Scratch` režime drží `SHViT-S1` `61.6 %` `DIR` @ 25 % bloku vs. `1.2 %` pre `ConvNeXt-Matched` (`0.0 %` @ 40 %).
- **Spomenúť asymetriu `Block vs. Scattered`, univerzálnosť po databázach a `Rank-5`:** `DeiT-Tiny (FT)` je takmer symetrický (`@40 %`: `+2.5 pp`), vyhráva na **každej zo 4 databáz** a pri `40 %` zakrytí drží `Rank-5 = 79.6 / 78.0 %` (vs. CNN `68.6 / 63.3 %`); `SHViT-S1 (FT)` má extrémnu asymetriu `+18.7 / +17.2 pp` (rovnaký mechanizmus `Conv+BN` hrán ako v Sec. 4.5).

### 8. Section 4.5 (Interpretation of attention maps), `tab:deletion` & `mapy-pozornosti.pdf`
- Aktualizovať `tab:deletion` na finálny test a **pridať `blur` aj `zero` fill** (closed-set `ΔRank‑1` v p. b.):
  - `DeiT-Tiny`: `blur` `−0.89` (High) / `−0.24` (Low) / `−0.37` (Rnd); `zero` **`−10.99` / `−1.76` / `−1.99`**.
  - `ConvNeXt-Femto`: `blur` `−1.83` / `−0.36` / `−0.42`; `zero` `−33.04` / `−4.85` / `−28.87`.
  - `SHViT-S1`: `blur` `−2.42` / `−0.28` / `−0.72`; `zero` `−27.08` / `−11.79` / `−54.28` (prepojiť s asymetriou rozptýlenej oklúzie zo Sec. 4.4).
- **Upozornenie na `docs/doku/grafy.py`:** riadok 334 má predvolený `--report runs/finalne-vysledky/report` a riadky 35–42 staré checkpointy `runs/metacentrum-2026-11-24/...` → prepnúť na `runs/final-roi-study-2026-11-27/report` a pre `mapy-pozornosti.pdf` buď použiť 3 nové ROI `best.pt` z MetaCentra alebo uviesť pôvod ukážky.

### 9. Section 5 (Conclusion & Recommendations)
- Nahradiť zastarané *"High FPIR limits open-set use"* výsledkom z **`0.1 % FMR`** (`FPIR = 2.98–3.07 %`, `DIR = 90.41–91.71 %`).
- Zhrnúť 3 jasné odporúčania (požiadavka 7 zadania): `ConvNeXt-Femto (FT)` (čistý obraz & min. latencia `3.92 ms`), `DeiT-Tiny (FT, d=512)` (oklúzia, cross-session & prísny open-set pri `4.15 ms`), `SHViT-S1 (Scratch)` (tréning bez ImageNet váh, `0.48 GFLOPs`, `517 MiB` train VRAM).

---

## Odporúčané nové grafy na dorobenie do dokumentácie / prezentácie (TODO)

- [x] **Graf rozdielov medzi objemami dát (`25 %` vs. `50 %` vs. `100 %`):** samostatný graf ukazujúci priamo **delty** medzi podielmi dát (`Δ(50 % − 25 %)`, `Δ(100 % − 50 %)`, `Δ(100 % − 25 %)`) a vývoj medzery **`FT − Scratch`** v p. b. naprieč `25 / 50 / 100 %` pre všetky 3 architektúry (oveľa čitateľnejšie než len surové krivky v `predtrenovanie.pdf`). [PDF](obrazky/training-data-deltas.pdf)
- [x] **Graf open-set oklúzie (`DIR` pri `10 / 25 / 40 / 60 %`):** kompaktný doplnok k closed-set `okluzia.pdf`, ktorý vizuálne ukáže 2× až 6,6× náskok `DeiT-Tiny (FT)` v open-sete. [PDF](obrazky/open-set-occlusion.pdf)
- [x] **Graf prechodu `1 % → 0,1 % FMR` v open-sete (`DIR vs. FPIR` šípky):** čistá publikačná verzia panelu (b) z `10_operating_points_1pct_vs_01pct.png` so zjednoteným označením `FT` a `%` osami. [PDF](obrazky/open-set-fmr-tradeoff.pdf)
- [x] **Per-database porovnanie (`MMCBNU / THU / FV-USM / SDUMLA-HMT ROI`):** kompaktný graf podporujúci diskusiu, prečo sa výsledky líšia medzi databázami (vrátane cross-session prepadu `Scratch` a `DeiT-Patch8`). [PDF](obrazky/per-database-rank1.pdf)

---

## Poster a odovzdanie

- [ ] Aktualizovať `poster/poster.tex` a `poster/generate_figures.py` na finálne 81-behové ROI testové čísla (použiť `FT` namiesto `IN`) a prekompilovať `poster/poster.pdf`.
- [ ] Prekompilovať `docs/doku/dokumentacia.pdf` (`cd docs/doku && latexmk -pdf dokumentacia.tex`) po aktualizácii textov a grafov (`grafy.py`).
- [ ] Pripraviť a otestovať 1 ukážkové spustenie `scripts/infer.py predict` na finálnom ROI checkpointe (pre živú obhajobu: embedding + rozhodnutie + mapa pozornosti).
- [ ] Pred odovzdaním overiť, že archív neobsahuje žiadne biometrické snímky ani súkromné protokoly (`assingment.md`).
