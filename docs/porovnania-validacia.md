# 3. Vyhodnotenie validácie a uzamknutie porovnaní (81-behová ROI štúdia)

MetaCentrum, 27. 11. 2026. Rozhodnutia vychádzajú z 81/81 validačných metrík zo štyroch databáz (`runs/studies/finger-vein-2026-roi/report/`) a z izolovaného benchmarku 39 checkpointov na jednej NVIDIA A40 (`26041303`). [Formálna validácia](vysledky-validacie.md) · [Benchmark](benchmark-latencie.md)

## Výsledky validačnej kontroly

CPU job `26041304.pbs-m1.metacentrum.cz` overil všetkých **81 tréningových checkpointov**, kalibrácie (primárny `1 % FMR` + sekundárny `0,1 % FMR`), validačné protokoly a **162 exportov skóre** (`closed` + `open`). Report obsahuje **39 meraní latencie** (`latency.csv`), **1 440 riadkov oklúzie** (`occlusion.csv`), **540 riadkov testov máp** (`explanations.csv`), **810 riadkov prevádzkových bodov** (`operating-points.csv`) a **6 930 riadkov párových rozdielov** (`paired-deltas.csv`). Generátor skončil s **`warnings.json == []`** (0 upozornení).

## Uzamknuté referencie a kandidáti

| Úloha v porovnaní | Model | Inicializácia | px / dim. | Rank‑1 | FNMR @ 1 % | EER | DIR | FPIR | A40 latencia (celkom) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Spoločná CNN referencia | ConvNeXt-Femto | ImageNet | 224 / 256 | 97,59 % | **2,18 %** | **1,53 %** | 97,39 % | 22,91 % | **3,942 ms** |
| Spoločná transformerová referencia | DeiT-Tiny | ImageNet | 224 / 256 | 97,18 % | 3,28 % | 1,95 % | 96,47 % | 24,71 % | 4,208 ms |
| CNN pri vyššom rozlíšení | ConvNeXt-Femto | ImageNet | 288 / 256 | 97,86 % | 2,53 % | 1,69 % | **98,04 %** | 21,38 % | 4,025 ms |
| **Celkový víťaz (preferovaná šírka)** | **DeiT-Tiny** | **ImageNet** | **224 / 512** | **97,94 %** | 2,46 % | 1,69 % | 97,88 % | 16,36 % | **4,158 ms** |
| Najlepší model od nuly (hybrid ViT) | SHViT-S1 | Od nuly | 224 / 256 | 95,67 % | 3,59 % | 2,08 % | 95,54 % | 20,68 % | 6,317 ms *(fused BN)* |
| Parametricky zhodná CNN kontrola | ConvNeXt Matched | Od nuly | 224 / 256 | 93,32 % | 6,24 % | 3,35 % | 93,25 % | 29,49 % | 3,901 ms |

V tabuľke sú plné tréningové dáta (100 %) a priemer cez tri seedy (42, 67, 69). Pri porovnaní architektúr držíme `224 px` a `d = 256`. Pri tréningu od nuly je parametricky zhodnou CNN kontrolou `ConvNeXt Matched` (`5,77 M` parametrov vs. `5,57 M` pri `DeiT-Tiny` a `6,09 M` pri `SHViT-S1`). [Počty parametrov a GFLOPs](benchmark-latencie.md#parametre-flops-a-rozpad-réžie)

### Voľba šírky embeddingu

Výberový job `26041262.pbs-m1.metacentrum.cz` zvolil podľa najnižšieho validačného FNMR medzi transformermi **`DeiT-Tiny` (ImageNet)** (`3,28 %` FNMR, `97,18 %` Rank‑1) a pridal 6 behov pre šírky `d = 128` a `d = 512` (joby `26041297–26041302`).

Jednoznačným víťazom je šírka **`d = 512`**, ktorá monotónne zlepšuje výsledky naprieč `d = 128` (`95,42 %` / `4,67 %` FNMR) → `d = 256` (`97,18 %` / `3,28 %`) → **`d = 512`** (`97,94 %` / `2,46 %`) pri nulovom náraste latencie (`3,12 ms` GPU):

| Rozdiel `d = 512` oproti `d = 256` (p. b.) | Rank‑1 | FNMR @ 1 % | EER | DIR | FPIR |
|---|---:|---:|---:|---:|---:|
| Finger Vein Database (SDUMLA-HMT, ROI) | +2,33 | −1,62 | −0,26 | +3,02 | −2,56 |
| FV-USM (cross-session) | +0,96 | −1,39 | −0,30 | +1,39 | −12,50 |
| MMCBNU | +0,31 | −0,25 | −0,23 | +0,41 | −5,00 |
| THU (cross-session) | −0,56 | 0,00 | −0,25 | +0,83 | −13,33 |
| **Makropriemer** | **+0,76** | **−0,81** | **−0,26** | **+1,41** | **−8,35** |

Zlepšenie je konzistentné vo všetkých troch seedoch (42 / 67 / 69): Rank‑1 narástol o `+0,65 / +1,10 / +0,54 p. b.`, DIR o `+2,24 / +1,91 / +0,08 p. b.` a FPIR klesol v každom seede aj v každej zo 4 databáz (`−3,78 / −13,83 / −7,44 p. b.`).

### Architektúra, rozlíšenie a tokenizácia

- **ConvNeXt-Femto vs. DeiT-Tiny pri 224 px / `d = 256` (ImageNet):** `ConvNeXt-Femto` vedie o `+0,41 p. b.` v Rank‑1 (`97,59 %` vs. `97,18 %`), o `−1,10 p. b.` v FNMR (`2,18 %` vs. `3,28 %`) a je o `0,27 ms` rýchlejší. Rozšírenie embeddingu DeiT na `d = 512` túto medzeru otáča v prospech `DeiT-Tiny` v Rank‑1 (`97,94 %`), DIR (`97,88 %`) aj FPIR (`16,36 %` vs. `22,91 %`).
- **Zvýšenie rozlíšenia `224 → 288 px`:** `ConvNeXt-Femto` si mierne polepšil v Rank‑1 (`+0,27 p. b.` na `97,86 %`) a DIR (`+0,65 p. b.` na `98,04 %`), `SHViT-S1` získal `+0,79 p. b.` v Rank‑1 (`96,46 %`) a dosiahol najnižší FPIR štúdie (`14,93 %`), kým `DeiT-Tiny` (196 → 324 tokenov) mierne klesol v Rank‑1 (`97,18 % → 96,29 %`).
- **Čistá ablácia tokenizácie (`DeiT-Patch8`, 224 px, 784 tokenov):** Zmenšenie patchu zo `16×16` na `8×8` s bilineárnym preškálovaním jadra zhoršilo výsledok o **`−10,02 p. b.` Rank‑1** (`87,16 ± 4,96 %` vs. `97,18 %`) pri **5,6× vyšších GFLOPs** (`14,07` vs. `2,51`). Jemné textúry žíl pri obmedzenom množstve biometrických dát teda neprofitujú z príliš drobných patchov.

### Predtrénovanie, objem dát a odolnosť voči oklúzii

- **Vplyv ImageNet pretrainingu:** Pre čistý ViT (`DeiT-Tiny`) zostáva ImageNet pretraining kľúčový naprieč všetkými objemami dát (`+24,07 p. b.` na 25 %, `+15,24 p. b.` na 50 %, `+14,54 p. b.` na 100 % dát). Pre `ConvNeXt-Femto` sa rozdiel zmenšuje z `+9,63 p. b.` (25 %) na `+4,64 p. b.` (100 %).
- **Dominancia `SHViT-S1` od nuly:** Hybridný `SHViT-S1` dosahuje už od nuly `87,21 % / 92,20 % / 95,67 %` Rank‑1 (25 / 50 / 100 %), poráža `ConvNeXt Matched` o `+2,35 p. b.` v Rank‑1, `−2,65 p. b.` v FNMR a `−8,81 p. b.` v FPIR a pri 100 % dátach prekonáva vlastný ImageNet variant v FNMR (`3,59 %` vs. `5,20 %`) aj EER (`2,08 %` vs. `2,52 %`).
- **Oklúzia a vysvetlenia:** Od `25 %` zakrytia vyššie vedie `DeiT-Tiny (ImageNet)` nad `ConvNeXt-Femto` (`80,8 %` vs. `77,1 %` pri 25 % bloku; `61,3 %` vs. `50,0 %` pri 40 %; `35,5 %` vs. `18,0 %` pri 60 %). V delečnom teste máp pri rozmazaní všetky tri architektúry potvrdili poradie `Horné < Náhodné < Dolné`, pričom `DeiT-Tiny` má najčistejšiu separáciu aj pri nulovej výplni. [Úplná validačná analýza](vysledky-validacie.md)

## Rozsah finálneho testu (81 checkpointov)

- **81 checkpointov, 27 nastavení × 3 seedy (42, 67, 69):** 54 jadrových + 9 `ConvNeXt Matched` + 9 rozlíšenie `288 px` + 3 `DeiT-Patch8` + 6 šírky `d = 128/512`.
- **Dva testovacie protokoly (`test-closed`, `test-open`), štyri databázy:** Validačné prahy pre `1 %` aj `0,1 % FMR` sa prenesú na test bez akejkoľvek úpravy.
- **Oklúzie (18 checkpointov) a testy máp (9 checkpointov):** Plná mriežka 4 intenzít × 2 typov × 5 umiestnení a deletion test na `20 %` obsahu (`zero` + `blur`).
- **Neistota:** 200 bootstrapových opakovaní po osobách s 95 % intervalmi spoľahlivosti. [Príprava a stav finálneho testu](priprava-finalneho-testu.md) · [Výsledky finálneho held-out testu](vysledky-testu.md)

*Aktualizácia (27. 11. 2026, 23:31 CET):* Uzamknutý 81-behový finálny test aj report (`26075546`, `warnings.json == []`) úspešne dobehli a potvrdili všetky validačné porovnania bez overfittingu — pozri [Výsledky finálneho held-out testu](vysledky-testu.md).
