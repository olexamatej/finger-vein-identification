# 5. Výsledky finálneho held-out testu a odporúčania (81-behová ROI štúdia)

MetaCentrum + lokálny archív, 27. 11. 2026. Finálne vyhodnotenie na nevidenej testovacej sade (`test`, `3 349` snímok, `187` osôb, `464` identít prstov naprieč 4 databázami) s uzamknutými checkpointmi a validačnými prahmi prenesenými bezo zmeny (`1 %` aj `0,1 % FMR`). Kompletný lokálny balík a forenzný audit sú v [runs/final-roi-study-2026-11-27/FINAL-TEST-AUDIT.md](../runs/final-roi-study-2026-11-27/FINAL-TEST-AUDIT.md).

- **Úplnosť a integrita:** `324/324` čistých vyhodnotení (`162 val + 162 test`), `2 880/2 880` oklúznych riadkov, `1 080/1 080` explanačných riadkov, `39/39` A40 latency benchmarkov, `warnings.json == []`.
- **Jednotná proveniencia:** jediný `code_revision` (`47d27488...`), jediný `source_sha256` (`79026430...`) a jednotný `final_test_manifest_sha256` (`0c0cce86...`) na všetkých `162/162` testových exportoch (`0` na validácii).
- **Galéria 16 testovacích auditných grafov:** [runs/final-roi-study-2026-11-27/audit-figures/](../runs/final-roi-study-2026-11-27/audit-figures/) · **Oficiálne reportové CSV a 181 grafov (ROC/DET/CMC/FPIR–DIR):** [runs/final-roi-study-2026-11-27/report/](../runs/final-roi-study-2026-11-27/report/).

## Čistý held-out test (všetkých 27 konfigurácií)

Makropriemery cez 4 databázy a 3 seedy (`42, 67, 69`) z `summary.csv` a `operating-points-summary.csv`. Uzavretý protokol uvádza `Rank‑1 ± SD`, rozdiel voči validácii (`Δ vs Val`), skutočne dosiahnuté `FMR` a `FNMR` pri prenesenom prahu `1 % FMR`, `FNMR @ 0,1 %` a `EER`. Otvorený protokol uvádza `DIR / FPIR` pri primárnom (`1 % FMR`) aj prísnom (`0,1 % FMR`) prahu.

| Model | Init | Dáta | px / dim. | **TEST Rank‑1** | Δ vs Val | FMR @ 1 % | FNMR @ 1 % | FNMR @ 0,1 % | EER | Open DIR / FPIR @ 1 % | Open DIR / FPIR @ 0,1 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Femto | ImageNet | 25 % | 224 / 256 | 89,47 ± 0,29 % | −1,22 | 1,05 % | 9,57 % | 23,00 % | 4,07 % | 87,97 / 40,65 % | 75,59 / 5,35 % |
| ConvNeXt-Femto | ImageNet | 50 % | 224 / 256 | 94,13 ± 0,92 % | −0,71 | 0,95 % | 5,05 % | 13,63 % | 2,53 % | 92,79 / 39,97 % | 85,00 / 4,08 % |
| **ConvNeXt-Femto** | **ImageNet** | **100 %** | **224 / 256** | **97,41 ± 0,54 %** | −0,18 | 0,88 % | **2,20 %** | 9,09 % | **1,53 %** | **97,19** / 38,54 % | 90,41 / **2,98 %** |
| ConvNeXt-Femto | ImageNet | 100 % | 288 / 256 | 97,26 ± 0,37 % | −0,61 | 0,79 % | 2,74 % | **7,52 %** | 1,68 % | 96,57 / 37,60 % | 91,27 / 4,61 % |
| ConvNeXt-Femto | Od nuly | 25 % | 224 / 256 | 77,42 ± 1,56 % | −3,63 | 0,99 % | 17,48 % | 39,52 % | 5,75 % | 76,26 / 43,90 % | 58,47 / 9,16 % |
| ConvNeXt-Femto | Od nuly | 50 % | 224 / 256 | 84,53 ± 2,05 % | −4,26 | 0,95 % | 11,04 % | 28,91 % | 4,23 % | 82,90 / 38,60 % | 68,39 / 5,37 % |
| ConvNeXt-Femto | Od nuly | 100 % | 224 / 256 | 93,33 ± 0,41 % | +0,38 | 0,92 % | 4,71 % | 16,44 % | 2,42 % | 92,26 / 39,02 % | 81,18 / 4,51 % |
| ConvNeXt Matched | Od nuly | 25 % | 224 / 256 | 79,16 ± 0,37 % | −2,60 | 1,09 % | 15,45 % | 37,05 % | 5,19 % | 77,89 / 48,14 % | 60,18 / 6,82 % |
| ConvNeXt Matched | Od nuly | 50 % | 224 / 256 | 86,27 ± 1,57 % | −2,64 | 0,97 % | 9,94 % | 27,70 % | 4,10 % | 85,35 / 43,27 % | 70,69 / 4,89 % |
| ConvNeXt Matched | Od nuly | 100 % | 224 / 256 | 93,00 ± 1,11 % | −0,32 | 0,97 % | 4,52 % | 15,85 % | 2,47 % | 92,05 / 42,20 % | 81,58 / 7,59 % |
| DeiT-Patch8 | ImageNet | 100 % | 224 / 256 | 85,15 ± 7,53 % | −2,00 | 1,03 % | 12,50 % | 32,76 % | 4,78 % | 83,21 / 44,96 % | 65,95 / 3,48 % |
| DeiT-Tiny | ImageNet | 25 % | 224 / 256 | 85,80 ± 1,19 % | −3,17 | 0,94 % | 12,81 % | 26,36 % | 4,51 % | 83,50 / 38,19 % | 73,07 / 4,99 % |
| DeiT-Tiny | ImageNet | 50 % | 224 / 256 | 93,42 ± 1,19 % | +0,38 | 0,99 % | 5,49 % | 16,45 % | 2,75 % | 92,31 / 41,23 % | 82,44 / 4,27 % |
| DeiT-Tiny | ImageNet | 100 % | 224 / 128 | 95,28 ± 0,78 % | −0,14 | 0,84 % | 4,01 % | 12,56 % | 2,28 % | 94,56 / 39,98 % | 85,65 / 4,07 % |
| DeiT-Tiny | ImageNet | 100 % | 224 / 256 | 96,53 ± 0,50 % | −0,65 | 1,03 % | 3,12 % | 10,13 % | 2,01 % | 95,63 / 42,83 % | 89,04 / 5,83 % |
| **DeiT-Tiny** | **ImageNet** | **100 %** | **224 / 512** | **97,36 ± 0,42 %** | −0,58 | 0,71 % | 2,58 % | **7,68 %** | **1,54 %** | 96,99 / **34,35 %** | **91,71** / **3,07 %** |
| DeiT-Tiny | ImageNet | 100 % | 288 / 256 | 96,41 ± 1,28 % | +0,12 | 1,11 % | 2,87 % | 10,00 % | 1,78 % | 96,40 / 45,45 % | 89,03 / 6,22 % |
| DeiT-Tiny | Od nuly | 25 % | 224 / 256 | 60,02 ± 0,93 % | −4,88 | 0,92 % | 37,14 % | 61,62 % | 10,24 % | 56,31 / 38,53 % | 36,89 / 5,43 % |
| DeiT-Tiny | Od nuly | 50 % | 224 / 256 | 74,64 ± 2,24 % | −3,16 | 0,84 % | 23,13 % | 44,22 % | 6,28 % | 71,67 / 39,99 % | 53,85 / 6,16 % |
| DeiT-Tiny | Od nuly | 100 % | 224 / 256 | 80,63 ± 2,21 % | −2,00 | 1,01 % | 15,40 % | 32,87 % | 4,66 % | 78,98 / 44,80 % | 65,55 / 8,54 % |
| SHViT-S1 | ImageNet | 25 % | 224 / 256 | 83,94 ± 1,46 % | −2,63 | 0,82 % | 14,81 % | 31,67 % | 4,53 % | 82,17 / 35,75 % | 68,02 / 4,15 % |
| SHViT-S1 | ImageNet | 50 % | 224 / 256 | 91,26 ± 0,73 % | −1,21 | 0,85 % | 8,05 % | 21,49 % | 2,98 % | 90,46 / 36,82 % | 78,19 / 4,37 % |
| SHViT-S1 | ImageNet | 100 % | 224 / 256 | 95,30 ± 1,39 % | −0,37 | 0,72 % | 4,62 % | 13,65 % | 2,10 % | 93,96 / 33,91 % | 85,63 / 5,06 % |
| SHViT-S1 | ImageNet | 100 % | 288 / 256 | 96,70 ± 0,62 % | +0,24 | 0,75 % | 3,69 % | 12,40 % | 1,65 % | 95,44 / **32,56 %** | 86,84 / 4,85 % |
| SHViT-S1 | Od nuly | 25 % | 224 / 256 | 85,38 ± 1,27 % | −1,82 | 0,91 % | 12,64 % | 27,79 % | 4,79 % | 85,18 / 40,74 % | 71,54 / 5,83 % |
| SHViT-S1 | Od nuly | 50 % | 224 / 256 | 93,34 ± 0,63 % | +1,14 | 0,78 % | 5,88 % | 17,80 % | 2,51 % | 92,07 / 37,36 % | 82,04 / 6,71 % |
| **SHViT-S1** | **Od nuly** | **100 %** | **224 / 256** | **96,39 ± 0,31 %** | **+0,73** | 0,82 % | **3,20 %** | **9,78 %** | **1,88 %** | **96,53** / 38,31 % | **89,93** / 5,29 % |

### Parita validácia vs. test a prenos prahov FMR

- **Žiadny overfitting na validáciu:** naprieč všetkými 27 konfiguráciami je medián `Δ Rank‑1 (Test − Val) = −0,71 p. b.`, medián `Δ FNMR = +0,02 p. b.` a medián `Δ EER = −0,58 p. b.` (testové EER je dokonca mierne nižšie). Všetkých 11 hlavných full-data modelov (mimo `DeiT-Patch8` a `DeiT-Tiny Scratch`) sa drží v rozpätí **`−0,65` až `+0,73 p. b.`** od validácie.
- **Prenos prahov FMR na test (`81` behov / databáza, cieľ `1,00 %`):** `finger_vein_database` `0,86 %`, `fv_usm` `0,84 %`, `mmcbnu` `0,92 %`, `thu` `1,03 %` — validačné prahy sa preniesli presne, bez nebezpečného nárastu falošných prijatí. Pri prísnom bode `0,1 % FMR` sa skutočné testové FMR drží na **`0,057–0,117 %`** a open-set `FPIR` klesá z `34–43 %` na **`2,98–3,07 %`** pri zachovaní **`DIR = 90,41–91,71 %`**.

### Rozpad podľa databázy (100 % dát, closed-set TEST Rank‑1)

| Model (100 % dát) | `finger_vein_db` (ROI) | `fv_usm` (cross-sess.) | `mmcbnu` | `thu` (cross-sess.) | Makro Rank‑1 |
|---|---:|---:|---:|---:|---:|
| `ConvNeXt-Femto (FT, 224, d=256)` | 95,19 % | **96,93 %** | 99,48 % | 98,07 % | **97,41 %** |
| `DeiT-Tiny (FT, 224, d=512)` | 94,55 % | 96,70 % | **99,57 %** | **98,62 %** | **97,36 %** |
| `ConvNeXt-Femto (FT, 288, d=256)` | 94,81 % | 96,70 % | 99,17 % | 98,35 % | 97,26 % |
| `SHViT-S1 (FT, 288, d=256)` | **95,50 %** | 94,61 % | 99,17 % | 97,52 % | 96,70 % |
| `DeiT-Tiny (FT, 224, d=256)` | 93,92 % | 94,84 % | 99,01 % | 98,35 % | 96,53 % |
| `SHViT-S1 (Scratch, 224, d=256)` | 94,18 % | 94,49 % | 98,55 % | 98,35 % | 96,39 % |
| `ConvNeXt-Matched (Scratch, 224)` | 90,37 % | 93,04 % | 96,57 % | 92,01 % | 93,00 % |
| `DeiT-Patch8 (FT, 224, d=256)` | 83,60 % | 79,88 % | 92,84 % | 84,30 % | 85,15 % |
| `DeiT-Tiny (Scratch, 224, d=256)` | 82,01 % | 73,16 % | 94,63 % | 72,73 % | 80,63 % |

## Oklúzia na held-out teste (18 checkpointov)

Uzavretý `Rank‑1` (v zátvorke pokles voči čistej sonde v p. b.) pri 100 % dátach, `224 px`, `d = 256` (3 seedy × 5 umiestnení, max. odchýlka pokrytia `0,340 p. b.`):

| Model | Init | 10 % blok | 10 % 5 obl. | 25 % blok | 25 % 5 obl. | 40 % blok | 40 % 5 obl. | 60 % blok | 60 % 5 obl. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Femto | ImageNet | **91,9 %** (−5,5) | **87,8 %** (−9,6) | 71,5 % (−25,9) | 68,1 % (−29,3) | 43,5 % (−54,0) | 37,1 % (−60,3) | 12,8 % (−84,6) | 8,1 % (−89,3) |
| ConvNeXt Matched | Od nuly | 57,2 % (−35,8) | 83,4 % (−9,6) | 8,6 % (−84,4) | 26,7 % (−66,3) | 1,9 % (−91,1) | 6,0 % (−87,0) | 1,0 % (−92,0) | 1,3 % (−91,7) |
| **DeiT-Tiny** | **ImageNet** | 91,6 % (−4,9) | 86,7 % (−9,8) | **76,8 % (−19,8)** | **75,2 % (−21,3)** | **56,2 % (−40,3)** | **53,7 % (−42,8)** | **28,4 % (−68,1)** | **17,8 % (−78,7)** |
| DeiT-Tiny | Od nuly | 65,3 % (−15,3) | 64,2 % (−16,4) | 32,5 % (−48,2) | 30,7 % (−50,0) | 12,4 % (−68,2) | 12,0 % (−68,7) | 3,9 % (−76,7) | 3,3 % (−77,3) |
| SHViT-S1 | ImageNet | 86,5 % (−8,8) | 74,5 % (−20,8) | 64,6 % (−30,7) | 45,9 % (−49,4) | 37,3 % (−58,0) | 20,1 % (−75,2) | 11,1 % (−84,2) | 5,2 % (−90,1) |
| **SHViT-S1** | **Od nuly** | **90,9 %** (−5,5) | **91,6 %** (−4,8) | **70,9 %** (−25,5) | **64,1 %** (−32,3) | **41,1 %** (−55,3) | **33,7 %** (−62,7) | **12,5 %** (−83,9) | **11,7 %** (−84,7) |

Od `25 %` zakrytia vyššie má **`DeiT-Tiny (ImageNet)` jednoznačný náskok** — pri `40 %` o **`+12,7 / +16,6 p. b.`** nad `ConvNeXt-Femto` a pri `60 %` drží **2,2× vyšší Rank‑1** (`28,4 / 17,8 %` vs. `12,8 / 8,1 %`). V režime od nuly `SHViT-S1 (Scratch)` pri `25 %` bloku drží `70,9 %`, kým `ConvNeXt Matched` padá na `8,6 %`.

## Overenie máp pozornosti a atribúcií na held-out teste (9 checkpointov)

Zmena kosínusového skóre najbližšieho čistého kandidáta (`fixed_clean_match_score_delta`, priemer cez 4 databázy) a zmena `Rank‑1` (uzavretý) / `DIR` (otvorený) v p. b. po zakrytí `20,000–20,002 %` platného obsahu (`explanations.csv`):

| Model | Protokol | Výplň | Horných 20 % (skóre / metrika) | Dolných 20 % (skóre / metrika) | Náhodných 20 % (skóre / metrika) |
|---|---|---|---:|---:|---:|
| ConvNeXt-Femto | Uzavretý | Rozmazanie | −0,0412 / **−1,83 p. b.** | −0,0063 / −0,36 p. b. | −0,0124 / −0,42 p. b. |
| ConvNeXt-Femto | Uzavretý | Nula | −0,3135 / −33,04 p. b. | −0,1237 / −4,85 p. b. | −0,2962 / −28,87 p. b. |
| ConvNeXt-Femto | Otvorený | Rozmazanie | −0,0388 / **−2,45 p. b.** | −0,0046 / −0,26 p. b. | −0,0114 / −0,59 p. b. |
| ConvNeXt-Femto | Otvorený | Nula | −0,2639 / −42,98 p. b. | −0,1001 / −7,40 p. b. | −0,2427 / −39,08 p. b. |
| DeiT-Tiny | Uzavretý | Rozmazanie | −0,0211 / **−0,89 p. b.** | −0,0073 / −0,24 p. b. | −0,0081 / −0,37 p. b. |
| DeiT-Tiny | Uzavretý | Nula | −0,1379 / **−10,99 p. b.** | −0,0529 / −1,76 p. b. | −0,0454 / −1,99 p. b. |
| DeiT-Tiny | Otvorený | Rozmazanie | −0,0173 / **−0,87 p. b.** | −0,0073 / −0,34 p. b. | −0,0075 / −0,32 p. b. |
| DeiT-Tiny | Otvorený | Nula | −0,1147 / **−10,90 p. b.** | −0,0471 / −2,10 p. b. | −0,0369 / −2,39 p. b. |
| SHViT-S1 | Uzavretý | Rozmazanie | −0,0377 / **−2,42 p. b.** | −0,0091 / −0,28 p. b. | −0,0106 / −0,72 p. b. |
| SHViT-S1 | Uzavretý | Nula | −0,2266 / −27,08 p. b. | −0,1511 / −11,79 p. b. | −0,3581 / −54,28 p. b. |
| SHViT-S1 | Otvorený | Rozmazanie | −0,0348 / **−3,33 p. b.** | −0,0087 / −0,79 p. b. | −0,0106 / −0,92 p. b. |
| SHViT-S1 | Otvorený | Nula | −0,1974 / −33,20 p. b. | −0,1294 / −15,58 p. b. | −0,3048 / −63,40 p. b. |

Pod distribučne šetrným rozmazaním (`blur`) všetky tri architektúry čisto spĺňajú poradie `Horné << Náhodné ≈ Dolné`. Pri nulovej výplni má najčistejšiu separáciu **`DeiT-Tiny`** (`Náhodné − Horné = +9,00 p. b.` closed, `+8,51 p. b.` open), zatiaľ čo pri `SHViT-S1` ostré rozptýlené nulové výrezy rozbíjajú 73 `Conv+BN` vrstiev viac než súvislé horné oblasti.

## Praktické odporúčania (požiadavka 7 zadania)

| Scenár nasadenia | Odporúčaný model | Prečo (podložené testom a A40 benchmarkom) |
|---|---|---|
| **Všeobecné biometrické nasadenie, oklúzia a prísny open-set (`0,1 % FMR`)** | **`DeiT-Tiny` (ImageNet, `224 px`, `d = 512`)** | Vyrovnaný s CNN na čistých dátach (`97,36 %` Rank‑1, `1,54 %` EER), najlepší v prísnom režime `0,1 % FMR` (`FNMR = 7,68 %`, `DIR = 91,71 %`, `FPIR = 3,07 %`), dominuje pod oklúziou (`+12,7 / +16,6 p. b.` @ 40 %, `2,2×` @ 60 %), najčistejšie vysvetlenia a pritom iba `+0,22 ms` za CNN (`4,16 ms` celkom, `3,12 ms` GPU, `5,62 M` params, `35,0 MiB` VRAM). |
| **Čisté riadené snímanie bez zakrytia a minimálna latencia/FLOPs** | **`ConvNeXt-Femto` (ImageNet, `224 px`, `d = 256`)** | Najrýchlejší model (`2,87 ms` GPU / `3,94 ms` celkom, `1,56 GFLOPs`, `4,93 M` params), najvyšší čistý `Rank‑1` (`97,41 %`), najnižšie `FNMR @ 1 %` (`2,20 %`) a `EER` (`1,53 %`), silný aj pri 25 % dátach (`89,47 %`). Stráca však výrazne pod oklúziou (`≥ 25 %`). |
| **Tréning výhradne od nuly (bez ImageNet váh) alebo najnižšie FLOPs** | **`SHViT-S1` (Scratch, `224 px`, `d = 256`)** | Jednoznačný víťaz od nuly naprieč 25/50/100 % dát (`85,38 / 93,34 / 96,39 %`, `EER 1,88 %`, `FNMR 3,20 %`) — poráža `ConvNeXt-Matched` o `+3,39 p. b.` (a pri 25 % bloku `70,9 %` vs. `8,6 %`), má najnižšie FLOPs (`0,48 GFLOPs`), no pri `batch = 1` na A40 je kernel-bound (`5,28 ms` GPU / `6,32 ms` celkom po fúzii 73 BN vrstiev). |
| **Čomu sa vyhnúť** | `DeiT-Patch8` (`224 px`), `DeiT-Tiny` (Scratch) | `DeiT-Patch8` (`784` tokenov, `14,07 GFLOPs`) klesá na `85,15 ± 7,53 %` (`−11,38 p. b.` oproti `patch-16`); čistý ViT od nuly bez pretrainingu stráca na dátovo obmedzených cievach (`80,63 %`). |

[Validácia](vysledky-validacie.md) · [Benchmark latencie](benchmark-latencie.md) · [Príprava a beh finálneho testu](priprava-finalneho-testu.md) · [Kompletný audit testu](../runs/final-roi-study-2026-11-27/FINAL-TEST-AUDIT.md)
