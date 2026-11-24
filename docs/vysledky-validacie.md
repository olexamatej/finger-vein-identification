# 1. Validácia, oklúzie a mapy pozornosti

MetaCentrum, 24. 11. 2026. Výsledky na validačných dátach zo štyroch databáz.

- Čistá validácia **78/78 checkpointov**. Každý má kalibráciu a dva protokoly.
- Oklúzie **18/18 checkpointov**. Osem kombinácií, päť umiestnení na kombináciu.
- Testy máp **9/9 checkpointov**. V súkromnom úložisku je 108 ukážok máp a prekrytí.

Pri oklúziách a testoch máp sme použili čistú galériu a rovnaké kalibrované prahy.
Maximálna odchýlka pokrytia oklúzie bola 0,24 p. b. Pri testoch máp masky pokryli 19,999–20,002 % platného obsahu.

## Čistá validácia

Makropriemery cez databázy a tri seedy. Rank‑1 a FNMR sú z uzavretého protokolu. DIR a FPIR sú z otvoreného protokolu pri prahoch kalibrovaných na overovací FMR 1 %.

| Model | Inicializácia | Dáta | px | Dim. | Rank‑1 | FNMR | DIR | FPIR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Femto | ImageNet | 25 % | 224 | 256 | 91,61 % | 8,30 % | 90,87 % | 26,02 % |
| ConvNeXt-Femto | ImageNet | 50 % | 224 | 256 | 93,69 % | 5,95 % | 93,29 % | 27,16 % |
| ConvNeXt-Femto | ImageNet | 100 % | 224 | 256 | 96,87 % | 3,07 % | 96,09 % | 21,07 % |
| ConvNeXt-Femto | ImageNet | 100 % | 288 | 256 | 97,44 % | 2,73 % | 96,74 % | 20,37 % |
| ConvNeXt-Femto | Od nuly | 25 % | 224 | 256 | 62,90 % | 36,64 % | 56,80 % | 31,27 % |
| ConvNeXt-Femto | Od nuly | 50 % | 224 | 256 | 72,82 % | 24,58 % | 71,65 % | 31,78 % |
| ConvNeXt-Femto | Od nuly | 100 % | 224 | 256 | 82,32 % | 15,69 % | 83,47 % | 29,54 % |
| ConvNeXt Matched | Od nuly | 25 % | 224 | 256 | 64,77 % | 35,26 % | 59,89 % | 31,56 % |
| ConvNeXt Matched | Od nuly | 50 % | 224 | 256 | 74,03 % | 26,75 % | 69,99 % | 29,89 % |
| ConvNeXt Matched | Od nuly | 100 % | 224 | 256 | 80,49 % | 17,59 % | 79,63 % | 27,18 % |
| DeiT-Tiny | ImageNet | 25 % | 224 | 256 | 90,31 % | 8,10 % | 89,95 % | 26,29 % |
| DeiT-Tiny | ImageNet | 50 % | 224 | 256 | 93,63 % | 5,20 % | 94,42 % | 24,90 % |
| DeiT-Tiny | ImageNet | 100 % | 224 | 128 | 95,70 % | 3,58 % | 95,84 % | 25,06 % |
| DeiT-Tiny | ImageNet | 100 % | 224 | 256 | 96,97 % | 2,92 % | 96,81 % | 21,50 % |
| DeiT-Tiny | ImageNet | 100 % | 224 | 512 | 97,27 % | 2,88 % | 96,80 % | 18,25 % |
| DeiT-Tiny | ImageNet | 100 % | 288 | 256 | 96,90 % | 3,51 % | 96,70 % | 18,20 % |
| DeiT-Tiny | Od nuly | 25 % | 224 | 256 | 48,73 % | 49,49 % | 43,35 % | 27,39 % |
| DeiT-Tiny | Od nuly | 50 % | 224 | 256 | 52,16 % | 47,01 % | 46,02 % | 25,88 % |
| DeiT-Tiny | Od nuly | 100 % | 224 | 256 | 52,87 % | 47,76 % | 46,11 % | 24,03 % |
| SHViT-S1 | ImageNet | 25 % | 224 | 256 | 65,01 % | 39,87 % | 55,27 % | 26,50 % |
| SHViT-S1 | ImageNet | 50 % | 224 | 256 | 69,41 % | 33,67 % | 62,07 % | 28,38 % |
| SHViT-S1 | ImageNet | 100 % | 224 | 256 | 77,52 % | 25,97 % | 71,02 % | 24,32 % |
| SHViT-S1 | ImageNet | 100 % | 288 | 256 | 73,87 % | 28,22 % | 68,29 % | 26,34 % |
| SHViT-S1 | Od nuly | 25 % | 224 | 256 | 74,76 % | 26,51 % | 70,71 % | 31,38 % |
| SHViT-S1 | Od nuly | 50 % | 224 | 256 | 79,88 % | 20,89 % | 76,61 % | 26,28 % |
| SHViT-S1 | Od nuly | 100 % | 224 | 256 | 84,81 % | 16,72 % | 80,68 % | 19,26 % |

Najvyšší rank‑1 dosiahol **ConvNeXt-Femto, ImageNet, 100 % dát, 288 px, dim. 256** (97,44 %). Najvyšší DIR dosiahol **DeiT-Tiny, ImageNet, 100 % dát, 224 px, dim. 256** (96,81 %, FPIR 21,50 %). FPIR vyjadruje podiel prijatých neznámych sond. FMR z kalibrácie sa počíta z párov skóre. Pri DeiT‑Tiny s 512 rozmermi klesol FPIR oproti 256 rozmerom o 3,25 p. b. a DIR sa zmenil o menej než 0,01 p. b.

## Oklúzie

Pokles uzavretého rank‑1 v percentuálnych bodoch. Úplné výsledky obsahujú aj 10 a 40 % zakrytia a metriky otvoreného protokolu pre každú databázu.

| Model | Inicializácia | 25 % blok | 25 % päť oblastí | 60 % blok | 60 % päť oblastí |
|---|---|---:|---:|---:|---:|
| ConvNeXt-Femto | ImageNet | 37,16 | 32,21 | 88,61 | 88,28 |
| ConvNeXt Matched | Od nuly | 69,18 | 62,62 | 78,37 | 78,53 |
| DeiT-Tiny | ImageNet | 31,85 | 27,28 | 80,91 | 84,05 |
| DeiT-Tiny | Od nuly | 38,07 | 36,66 | 49,35 | 49,63 |
| SHViT-S1 | ImageNet | 46,19 | 57,61 | 72,22 | 74,05 |
| SHViT-S1 | Od nuly | 33,86 | 32,65 | 76,53 | 77,84 |

## Mapy pozornosti a atribúcie

Priemerná zmena kosínusového skóre voči najbližšej položke z čistej galérie. Záporné hodnoty znamenajú pokles.

| Model | Protokol | Výplň | Horných 20 % | Dolných 20 % | Náhodných 20 % |
|---|---|---|---:|---:|---:|
| ConvNeXt-Femto | Uzavretý | Rozmazanie | -0,0570 | -0,0117 | -0,0219 |
| ConvNeXt-Femto | Uzavretý | Nula | -0,3213 | -0,1310 | -0,2902 |
| ConvNeXt-Femto | Otvorený | Rozmazanie | -0,0446 | -0,0072 | -0,0164 |
| ConvNeXt-Femto | Otvorený | Nula | -0,2545 | -0,1012 | -0,2322 |
| DeiT-Tiny | Uzavretý | Rozmazanie | -0,0465 | -0,0073 | -0,0126 |
| DeiT-Tiny | Uzavretý | Nula | -0,2271 | -0,0519 | -0,0843 |
| DeiT-Tiny | Otvorený | Rozmazanie | -0,0348 | -0,0060 | -0,0084 |
| DeiT-Tiny | Otvorený | Nula | -0,1867 | -0,0425 | -0,0665 |
| SHViT-S1 | Uzavretý | Rozmazanie | -0,0255 | -0,0033 | -0,0103 |
| SHViT-S1 | Uzavretý | Nula | -0,1816 | -0,0461 | -0,3110 |
| SHViT-S1 | Otvorený | Rozmazanie | -0,0221 | -0,0033 | -0,0115 |
| SHViT-S1 | Otvorený | Nula | -0,1703 | -0,0420 | -0,2916 |

ConvNeXt používa gradientovú atribúciu ku kosínusovému skóre. DeiT používa CLS rollout a SHViT priemer prichádzajúcej pozornosti. Pri ConvNeXt a DeiT zakrytie horných oblastí znížilo skóre viac než náhodný výber pri oboch výplniach. Pri SHViT malo vplyv zvolené nahradenie pixelov. Rozmazanie horných oblastí znížilo skóre viac, pri nulovej výplni bol pokles väčší pri náhodných oblastiach.

| Model | Podiel plochy paddingu v ukážkach | Podiel hodnoty mapy na paddingu pred orezaním |
|---|---:|---:|
| ConvNeXt-Femto | 25,0 %–66,5 % | 0,0 %–0,0 % |
| DeiT-Tiny | 25,0 %–66,5 % | 11,8 %–33,5 % |
| SHViT-S1 | 25,0 %–66,5 % | 17,0 %–61,1 % |

## Spustenie a výstupy

MetaCentrum prijalo 21 GPU jobov 24. 11. 2026 o 17:52 CET a všetky skončili s kódom 0. Čisté validácie mali walltime 50 minút a skupiny analýz 2 hodiny 30 minút. Joby čítali pripravené dáta z lokálneho scratchu. Dvanásť existujúcich validácií z výberu šírky znovu použilo uloženú kalibráciu a skóre.

Finálny report overil 156 čistých vyhodnotení, 1 440 agregačných riadkov oklúzií a 540 riadkov testov máp s nulovým počtom upozornení. Oprava generátora zjednotila načítanie názvov analytických súborov s ich exportom. Opravený súhrn zostavil CPU job `25931001.pbs-m1.metacentrum.cz` z hotových výsledkov.

Agregované tabuľky, grafy a súhrn sú na MetaCentre pod `runs/studies/finger-vein/queue/validation-20261124/`. Ukážky natívnych máp a prekrytí pozostávajú z jednej známej sondy na databázu v uzavretom protokole a jednej známej a jednej neznámej sondy v otvorenom protokole pre každý z deviatich checkpointov. Sú uložené v súkromnom priečinku `private-maps/`. [Metodika](metodika.md) · [Rozsah štúdie](../plan.md#17-remaining-metacentrum-jobs)
