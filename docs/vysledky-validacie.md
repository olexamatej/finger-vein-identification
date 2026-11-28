# 1. Validácia, oklúzie a mapy pozornosti (81-behová ROI štúdia)

MetaCentrum, 27. 11. 2026. Výsledky na validačných dátach zo štyroch databáz pre finálnu ROI-štandardizovanú štúdiu `runs/studies/finger-vein-2026-roi/` (horizontálna orientácia `orientation: horizontal`, predvolený Fix 1 `Deskewed LeeMask` na surových snímkach `finger_vein_database`, `batch_mixing: mixed_databases`, 300 epoch, dvojitá kalibrácia `1 %` a `0,1 % FMR`).

- Čistá validácia **81/81 checkpointov** (27 konfigurácií × 3 seedy: 42, 67, 69). Každý má kalibráciu a oba protokoly (`162/162` validačných exportov, `810` riadkov v `metrics.csv`).
- Oklúzie **18/18 checkpointov** (36 analýz v closed + open, 8 kombinácií × 5 umiestnení, `1 440` riadkov v `occlusion.csv`).
- Testy máp **9/9 checkpointov** (18 analýz v closed + open, `540` riadkov v `explanations.csv`).
- Validačný report `26041304.pbs-m1.metacentrum.cz` skončil s **`warnings.json == []`** (0 chýb, 0 NaN).

Pri oklúziách a testoch máp sme použili čistú galériu a rovnaké kalibrované prahy. Maximálna odchýlka pokrytia oklúzie bola `0,340 p. b.` Pri testoch máp masky pokryli `20,000–20,002 %` platného obsahu.

## Čistá validácia

Makropriemery cez štyri databázy a tri seedy (`summary.csv` a `operating-points-summary.csv`). Rank‑1, FNMR pri `1 %` a `0,1 % FMR` a EER sú z uzavretého protokolu; DIR a FPIR z otvoreného protokolu pri prahoch kalibrovaných na párové FMR 1 %.

| Model | Inicializácia | Dáta | px | Dim. | Rank‑1 | FNMR @ 1 % | FNMR @ 0,1 % | EER | DIR | FPIR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Femto | ImageNet | 25 % | 224 | 256 | 90,68 % | 10,01 % | 21,30 % | 4,38 % | 90,20 % | 23,18 % |
| ConvNeXt-Femto | ImageNet | 50 % | 224 | 256 | 94,84 % | 4,86 % | 15,22 % | 2,92 % | 95,25 % | 20,41 % |
| ConvNeXt-Femto | ImageNet | 100 % | 224 | 256 | 97,59 % | **2,18 %** | **8,30 %** | **1,53 %** | 97,39 % | 22,91 % |
| ConvNeXt-Femto | ImageNet | 100 % | 288 | 256 | 97,86 % | 2,53 % | 9,37 % | 1,69 % | **98,04 %** | 21,38 % |
| ConvNeXt-Femto | Od nuly | 25 % | 224 | 256 | 81,05 % | 16,60 % | 39,37 % | 6,65 % | 80,68 % | 39,02 % |
| ConvNeXt-Femto | Od nuly | 50 % | 224 | 256 | 88,79 % | 10,28 % | 25,95 % | 4,48 % | 88,44 % | 33,60 % |
| ConvNeXt-Femto | Od nuly | 100 % | 224 | 256 | 92,95 % | 5,93 % | 16,45 % | 3,51 % | 93,95 % | 34,50 % |
| ConvNeXt Matched | Od nuly | 25 % | 224 | 256 | 81,76 % | 15,60 % | 38,55 % | 6,69 % | 82,36 % | 41,17 % |
| ConvNeXt Matched | Od nuly | 50 % | 224 | 256 | 88,91 % | 8,75 % | 26,32 % | 4,56 % | 89,59 % | 36,10 % |
| ConvNeXt Matched | Od nuly | 100 % | 224 | 256 | 93,32 % | 6,24 % | 15,50 % | 3,35 % | 93,25 % | 29,49 % |
| DeiT-Patch8 | ImageNet | 100 % | 224 | 256 | 87,16 % | 11,21 % | 30,73 % | 5,35 % | 86,91 % | 30,48 % |
| DeiT-Tiny | ImageNet | 25 % | 224 | 256 | 88,97 % | 11,04 % | 24,72 % | 5,07 % | 88,37 % | 28,86 % |
| DeiT-Tiny | ImageNet | 50 % | 224 | 256 | 93,04 % | 6,16 % | 15,59 % | 3,82 % | 92,91 % | 30,42 % |
| DeiT-Tiny | ImageNet | 100 % | 224 | 128 | 95,42 % | 4,67 % | 13,53 % | 2,59 % | 94,97 % | 22,52 % |
| DeiT-Tiny | ImageNet | 100 % | 224 | 256 | 97,18 % | 3,28 % | 10,76 % | 1,95 % | 96,47 % | 24,71 % |
| **DeiT-Tiny** | **ImageNet** | **100 %** | **224** | **512** | **97,94 %** | 2,46 % | 9,46 % | 1,69 % | 97,88 % | 16,36 % |
| DeiT-Tiny | ImageNet | 100 % | 288 | 256 | 96,29 % | 3,58 % | 11,15 % | 2,34 % | 96,78 % | 25,49 % |
| DeiT-Tiny | Od nuly | 25 % | 224 | 256 | 64,90 % | 36,29 % | 62,32 % | 10,94 % | 60,54 % | 26,61 % |
| DeiT-Tiny | Od nuly | 50 % | 224 | 256 | 77,80 % | 21,91 % | 42,30 % | 7,53 % | 76,29 % | 23,65 % |
| DeiT-Tiny | Od nuly | 100 % | 224 | 256 | 82,64 % | 15,10 % | 32,41 % | 5,72 % | 82,84 % | 28,76 % |
| SHViT-S1 | ImageNet | 25 % | 224 | 256 | 86,57 % | 12,36 % | 30,75 % | 5,30 % | 85,71 % | 24,62 % |
| SHViT-S1 | ImageNet | 50 % | 224 | 256 | 92,46 % | 7,21 % | 21,88 % | 3,77 % | 91,79 % | 22,52 % |
| SHViT-S1 | ImageNet | 100 % | 224 | 256 | 95,67 % | 5,20 % | 14,03 % | 2,52 % | 95,00 % | 17,58 % |
| SHViT-S1 | ImageNet | 100 % | 288 | 256 | 96,46 % | 4,74 % | 13,60 % | 2,41 % | 96,24 % | **14,93 %** |
| SHViT-S1 | Od nuly | 25 % | 224 | 256 | 87,21 % | 12,74 % | 27,79 % | 5,40 % | 86,61 % | 30,72 % |
| SHViT-S1 | Od nuly | 50 % | 224 | 256 | 92,20 % | 7,44 % | 17,58 % | 3,59 % | 91,66 % | 23,89 % |
| SHViT-S1 | Od nuly | 100 % | 224 | 256 | 95,67 % | 3,59 % | 10,51 % | 2,08 % | 95,54 % | 20,68 % |

Najvyšší celkový Rank‑1 dosiahol **DeiT-Tiny, ImageNet, 100 % dát, 224 px, dim. 512** (`97,94 ± 0,21 %`, FNMR `2,46 %`, DIR `97,88 %`, FPIR `16,36 %`). Najnižšie verifikačné chyby pri `d = 256` mal **ConvNeXt-Femto, ImageNet, 100 % dát, 224 px** (FNMR `2,18 %` pri 1 % FMR, `8,30 %` pri 0,1 % FMR, EER `1,53 %`) a najnižší open-set FPIR mal **SHViT-S1, ImageNet, 288 px** (`14,93 %`). Pri tréningu **od nuly** dominuje **SHViT-S1** naprieč všetkými podielmi dát (`87,21 %` / `92,20 %` / `95,67 %`) a pri 100 % dátach prekonáva v FNMR (`3,59 %` vs. `5,20 %`) aj EER (`2,08 %` vs. `2,52 %`) vlastný predtrénovaný variant. Naopak **DeiT-Patch8** (784 tokenov pri 224 px) klesol na `87,16 ± 4,96 %`.

## Oklúzie

Absolútny uzavretý Rank‑1 (v zátvorke pokles voči čistému vstupu v p. b.) pri 100 % dátach, 224 px a `d = 256` (priemer cez 3 seedy × 5 umiestnení).

| Model | Inicializácia | 10 % blok | 25 % blok | 25 % päť oblastí | 40 % blok | 40 % päť oblastí | 60 % blok | 60 % päť oblastí |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Femto | ImageNet | **93,9 %** (−3,7) | 77,1 % (−20,5) | 74,6 % (−23,0) | 50,0 % (−47,6) | 44,4 % (−53,2) | 18,0 % (−79,6) | 12,2 % (−85,4) |
| ConvNeXt Matched | Od nuly | 66,0 % (−27,3) | 13,0 % (−80,3) | 33,9 % (−59,4) | 4,2 % (−89,1) | 8,6 % (−84,7) | 2,5 % (−90,8) | 2,3 % (−91,0) |
| **DeiT-Tiny** | **ImageNet** | 93,2 % (−4,0) | **80,8 % (−16,4)** | **79,6 % (−17,6)** | **61,3 % (−35,9)** | **61,1 % (−36,0)** | **35,5 % (−61,6)** | **26,1 % (−71,1)** |
| DeiT-Tiny | Od nuly | 69,6 % (−13,1) | 42,0 % (−40,6) | 41,3 % (−41,3) | 20,2 % (−62,4) | 19,1 % (−63,5) | 7,3 % (−75,3) | 5,4 % (−77,2) |
| SHViT-S1 | ImageNet | 89,6 % (−6,1) | 72,2 % (−23,4) | 52,3 % (−43,3) | 44,8 % (−50,9) | 26,6 % (−69,0) | 15,4 % (−80,2) | 7,2 % (−88,5) |
| SHViT-S1 | Od nuly | 92,6 % (−3,1) | 76,0 % (−19,7) | 71,9 % (−23,8) | 48,0 % (−47,6) | 42,2 % (−53,4) | 18,4 % (−77,3) | 18,7 % (−77,0) |

Pri miernom zakrytí (`10 %`) sú predtrénovaný `ConvNeXt-Femto` a `DeiT-Tiny` vyrovnané, no od `25 %` vyššie má **`DeiT-Tiny (ImageNet)` jasný náskok** — pri `40 %` o `+11,3` až `+16,7 p. b.` a pri `60 %` si drží **dvojnásobný Rank‑1** oproti `ConvNeXt-Femto` (`35,5 % / 26,1 %` vs. `18,0 % / 12,2 %`). Od nuly si `SHViT-S1` pri `25 %` bloku drží `76,0 %`, zatiaľ čo `ConvNeXt Matched` padá na `13,0 %`.

## Mapy pozornosti a atribúcie

Priemerná zmena kosínusového skóre voči najbližšej čistej položke galérie (`fixed_clean_match_score_delta`) a zmena Rank‑1 (uzavretý) / DIR (otvorený) v p. b. po zakrytí `20 %` platného obsahu (9 predtrénovaných checkpointov pri 100 % dátach, 224 px, `d = 256`).

| Model | Protokol | Výplň | Horných 20 % (skóre / metrika) | Dolných 20 % (skóre / metrika) | Náhodných 20 % (skóre / metrika) |
|---|---|---|---:|---:|---:|
| ConvNeXt-Femto | Uzavretý | Rozmazanie | −0,0427 / −1,51 p. b. | −0,0064 / −0,03 p. b. | −0,0126 / −0,44 p. b. |
| ConvNeXt-Femto | Uzavretý | Nula | −0,3070 / −28,77 p. b. | −0,1220 / −2,93 p. b. | −0,2927 / −23,47 p. b. |
| ConvNeXt-Femto | Otvorený | Rozmazanie | −0,0347 / −1,84 p. b. | −0,0037 / −0,32 p. b. | −0,0089 / −0,51 p. b. |
| ConvNeXt-Femto | Otvorený | Nula | −0,2497 / −38,66 p. b. | −0,0928 / −6,12 p. b. | −0,2357 / −35,10 p. b. |
| DeiT-Tiny | Uzavretý | Rozmazanie | −0,0226 / −1,14 p. b. | −0,0063 / +0,25 p. b. | −0,0076 / −0,20 p. b. |
| DeiT-Tiny | Uzavretý | Nula | −0,1436 / −11,10 p. b. | −0,0490 / −0,68 p. b. | −0,0440 / −1,50 p. b. |
| DeiT-Tiny | Otvorený | Rozmazanie | −0,0196 / −0,77 p. b. | −0,0055 / −0,13 p. b. | −0,0066 / −0,16 p. b. |
| DeiT-Tiny | Otvorený | Nula | −0,1214 / −12,60 p. b. | −0,0391 / −0,30 p. b. | −0,0358 / −1,41 p. b. |
| SHViT-S1 | Uzavretý | Rozmazanie | −0,0325 / −1,86 p. b. | −0,0083 / −0,01 p. b. | −0,0091 / −0,32 p. b. |
| SHViT-S1 | Uzavretý | Nula | −0,2242 / −20,33 p. b. | −0,1359 / −7,57 p. b. | −0,3619 / −49,30 p. b. |
| SHViT-S1 | Otvorený | Rozmazanie | −0,0256 / −2,11 p. b. | −0,0077 / −0,51 p. b. | −0,0074 / −0,54 p. b. |
| SHViT-S1 | Otvorený | Nula | −0,1906 / −32,40 p. b. | −0,1131 / −11,68 p. b. | −0,3029 / −65,18 p. b. |

Pri rozmazaní (`blur`) spĺňajú všetky tri architektúry očakávané poradie `Horné < Náhodné < Dolné ≈ Čisté` v oboch protokoloch. Pri nulovej výplni (`zero`) má najčistejšiu separáciu **`DeiT-Tiny`** (`Náhodné − Horné = +9,60 p. b.` v uzavretom a `+11,19 p. b.` v otvorenom protokole), zatiaľ čo pri `SHViT-S1` rozptýlené nulové oblasti narúšajú konvolučný stem viac než súvislé horné oblasti.

## Spustenie a výstupy

Celá 81-behová ROI štúdia bežala na MetaCentre v lokálnom `$SCRATCHDIR` (`jobs/experiments-pair.pbs` a `jobs/experiments.pbs`):
- 75 počiatočných behov (tréning + validácia) + výber šírky `26041262` (`DeiT-Tiny ImageNet`, `d = 128, 512`) + 6 behov šírky `26041297–26041302`.
- Validačný report `26041304` potvrdil **81/81 behov**, `810` riadkov v `metrics.csv` aj `operating-points.csv`, `6 930` riadkov v `paired-deltas.csv`, `1 440` riadkov v `occlusion.csv`, `540` riadkov v `explanations.csv`, `39` meraní v `latency.csv` a **`warnings.json == []`**.
- Agregované tabuľky a grafy sú v [`runs/final-roi-study-2026-11-27/report/`](../runs/final-roi-study-2026-11-27/report/), hĺbkový validačný audit s 15 grafmi v [`runs/27-11-AUDIT.md`](../runs/27-11-AUDIT.md) a [`runs/27-11-audit-figures/`](../runs/27-11-audit-figures/) a dokončené výsledky held-out testu v [Výsledky finálneho testu](vysledky-testu.md). Archívna 78-behová štúdia bez ROI ostáva zachovaná v `runs/finalne-vysledky/`. [Metodika](metodika.md) · [Benchmark latencie](benchmark-latencie.md) · [Porovnania](porovnania-validacia.md) · [Výsledky testu](vysledky-testu.md)
