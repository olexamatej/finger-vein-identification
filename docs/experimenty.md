# Experimenty a výsledky

## Formálna matica

| Skupina | Menené podmienky | Počet nových tréningov |
| --- | --- | ---: |
| Základ | DeiT-Tiny, SHViT-S1 a ConvNeXt-Femto. Inicializácia od nuly alebo ImageNet. Podmnožiny 25 %, 50 % a 100 %. Seedy 42, 67 a 69. Vstup 224 px, embedding 256. | 54 |
| Kontrola počtu parametrov | Širší ConvNeXt od nuly pri troch podieloch dát a troch seedoch. Vstup 224 px, embedding 256. | 9 |
| Rozlíšenie | Tri základné modely s ImageNet váhami, 100 % dát, vstup 288 px, embedding 256 a tri seedy. Pre porovnanie sa použijú existujúce 224 px behy. | 9 |
| Tokenizácia (patch-8) | `deit_patch8` s adaptovanými ImageNet váhami pri pevnom vstupe 224 px (784 vs. 196 tokenov), 100 % dát, embedding 256 a tri seedy. | 3 |
| Šírka embeddingu | Víťazná dvojica architektúra a inicializácia. Šírky 128 a 512, plná sada, 224 px a tri seedy. Hodnota 256 sa preberá zo základnej matice. | 6 |
| **Spolu** | **75 behov z prvého plánu a 6 podmienených behov.** | **81** |

Šírku skúšame na jednom vybranom nastavení. Porovnávame štyri dvojice vzniknuté z DeiT a SHViT a z oboch inicializácií. Každá má tri uzatvorené validačné výsledky pri 100 % dát, 224 px a šírke 256. Vyhráva nižšie priemerné makro FNMR, pri zhode vyšší priemerný rank-1. Výber sa zapisuje spolu s identifikátorom zamknutého plánu. [Matica v YAML](../configs/studies/finger_vein.yaml) · [Výber šírky v kóde](../src/experiments.py)

### Analýzy nad hotovými checkpointmi

| Nastavenie | Oklúzia | Overenie máp zakrývaním |
| --- | --- | --- |
| ImageNet, 100 % dát, 224 px, embedding 256 | DeiT, SHViT a bežný ConvNeXt-Femto, každý pri troch seedoch | Tie isté tri modely a tri seedy |
| Od nuly, 100 % dát, 224 px, embedding 256 | DeiT, SHViT a širší ConvNeXt, každý pri troch seedoch | — |

Ide o 18 konfigurácií pre oklúziu a 9 pre overenie máp. Každá vybraná konfigurácia sa hodnotí v closed-set aj open-set. Čisté hodnotenie je spoločné pre všetkých **81 plánovaných variantov** v aktuálnej matici (archívna formálna štúdia z 25. 11. 2026 mala 78 variantov bez `deit_patch8`). [Výber analýz](../configs/studies/finger_vein.yaml) · [Detaily mriežok](metodika.md#oklúzia)

Priebeh a výsledky formálnej validačnej fázy sú evidované v samostatnom dokumente. [Validácia, oklúzie a mapy pozornosti](vysledky-validacie.md)

Na jednej **NVIDIA A40** sme zmerali latenciu a pamäť všetkých **39 checkpointov** s plnými tréningovými dátami (vrátane `DeiT-Patch8` a fúzovaných `73` BN vrstiev pre `SHViT-S1`). Tabuľky spájajú výpočtové náklady s kvalitou pri jednotlivých architektúrach, rozlíšeniach a šírkach embeddingu. [Benchmark latencie a pamäte](benchmark-latencie.md)

Pred finálnym testom sme uzamkli všetkých **81 checkpointov**, kalibrácie (`1 %` aj `0,1 % FMR`) a párové porovnania. Referencie pre architektúry používajú 224 px a 256 rozmerov; preferovaná validačná šírka predtrénovaného DeiT je 512. [Validačné rozhodnutia a manifesty](porovnania-validacia.md)

Finálny held-out test aj generovanie tabuliek a grafov (`26075546`, `warnings.json == []`) sú **100 % dokončené** pre všetkých **81/81 checkpointov** (`324/324` val+test exportov, lokálny balík `runs/final-roi-study-2026-11-27/`). [Priebeh finálneho testu](priprava-finalneho-testu.md#priebeh-a-dokončenie-ostrého-finálneho-testu-100--complete-) · [Výsledky finálneho testu a odporúčania](vysledky-testu.md)

### Voliteľné experimenty

- Subdivízia DeiT má náhodný a pozornosťou riadený variant, každý s troma seedmi. Oba prešli krátkym GPU pilotom. Voliteľný plán rozširuje základné DeiT porovnanie o šesť tréningov (81 pripravených behov pred výberom šírky). [Voliteľný plán](../configs/studies/finger_vein_subdivision.yaml)
- DeiT patch-8 (224 px, 784 tokenov) je zaradený priamo v hlavnom pláne (`tokenization` v `configs/studies/finger_vein.yaml`) pre čisté porovnanie veľkosti patchu pri pevnom rozlíšení. [Ablácia patch-8](../configs/ablations/deit_patch8.yaml)
- Pripravené sú aj samostatné nastavenia pre automatický vpísaný Lee ROI orez (`configs/preprocessing/lee_mask.yaml`), vyrovnaný Fix 1 `Deskewed LeeMask` (`configs/preprocessing/lee_mask_deskewed.yaml`), offline Fix 2 ROI tabuľku s `SlimSAM`/`morph` backendom (`configs/preprocessing/roi_table.yaml`, `scripts/build_roi_table.py`), lokálnu normalizáciu (`configs/preprocessing/local_norm.yaml`), dynamický LR (`configs/training/plateau.yaml`), stratovú funkciu ArcFace (`configs/training/arcface.yaml`), validačný tuner LR (`scripts/tune_lr.py`), vypnutie augmentácie, prácu len s FV-USM a krátke overenie preučenia. [Konfigurácie](../configs/) · [Inventár voliteľných behov](../experiments.md#7-optional-and-auxiliary-experiments)

## Čo sme už overili

| Overenie | Skutočný rozsah a pozorovanie |
| --- | --- |
| Lokálne testy | Posledný úplný overený beh prešiel **117 zo 117 testov**. Pokrývajú delenie, protokoly, vzorkovanie, konštrukciu a gradienty modelov pri oboch rozlíšeniach, kalibráciu, closed/open rozhodovanie, maskovanie, Fix 1/Fix 2 ROI, obnovu tréningu, reporty a PBS limity. [Testy](../tests/) |
| Krátke GPU tréningy | 108 z 108 na reálnych dátach na NVIDIA A40 a L40S. Každý mal najviac 24 dávok, validáciu a overené čítanie checkpointu. Skúšalo sa všetkých 72 z prvého plánu, 24 možných kombinácií šírky pred výberom víťaza a 12 voliteľných DeiT variantov. |
| Stabilita presnosti | ConvNeXt-Femto od nuly pôvodne v FP16 preskočil všetkých 23 krokov prvej epochy. Diagnostika našla pretečenie gradientu v prvej konvolúcii. Po prechode na BF16 u oboch ConvNeXt variantov prešlo všetkých 30 BF16 pilotných behov bez preskočeného kroku. V celej matici 108 pilotov nastalo 160 preskočení v FP16 a každý pilot sa dokončil. [Výber presnosti](../src/training.py) |
| Audit výplne | Geometria 3 394 validačných snímok pri 224 aj 288 px. Priemerný podiel výplne sa podľa databázy pohyboval medzi 25 % a 66,7 %. Pri zmene výplne iba na sondách klesol makro rank-1 na šiestich checkpointoch o 1,1 až 41,3 percentuálneho bodu podľa variantu. Konzistentná sivá výplň s vlastnou kalibráciou znížila rank-1 v piatich zo šiestich porovnaní. Preto používame nulu po normalizácii vo všetkých fázach. |
| Masky oklúzie a mazania | Kontroly zahŕňali 7 040 umiestnení obdĺžnikov a 1 232 oblastí mazania. Zásahy zostali v obsahu. Najväčšia odchýlka plánovanej plochy pri obdĺžnikoch bola približne 0,24 percentuálneho bodu. Audit ukázal, že časť pozornosti alebo atribúcie môže ležať aj vo výplni. [Implementácia auditu](../src/padding_audit.py) |
| Prevádzka na MetaCentre | Overili sme checkpointový reštart, CUDA, použitie rovnakých dát zo scratch úložiska a zámky medzi uzlami. Krátky test DeiT a ConvNeXt na jednej A40 pri 25 % dát dosiahol približne 1,88× vyššiu priepustnosť dvojice. Ide o tréningové meranie dvoch konkrétnych konfigurácií. [Postup na MetaCentre](../jobs/README.md) |

Surové auditné a pilotné artefakty sú v súkromných adresároch `runs/variant-smoke-108` a `runs/study-preflight-SJzjaE`. Krátke behy dokladajú spustiteľnosť a numerickú stabilitu v testovanom rozsahu.

### Stav formálneho tréningu a novších vĺn

1. **Archívna formálna štúdia (25. 11. 2026, `runs/finalne-vysledky/`):** pôvodných **78/78** behov (200 epoch, bez `orientation: horizontal` a bez ROI) — zachovaný historický baseline. [Archívny beh](priprava-finalneho-testu.md#archívny-referenčný-beh-78-behová-pred-roi-štúdia-25-11-2026)
2. **Pre-ROI 81-behová vlna po opravách receptu (`runs/studies/finger-vein-2026-final`, evidencia v `runs/final-2026-control/`):** medzikrok s `54/75` tréningami a `17/75` validáciami pred prechodom na povinný `$SCRATCHDIR` a ROI štandardizáciu (`0` testových behov).
3. **RTX 6000 ROI + scratch pilot (`runs/rtx6000-scratch-roi/`):** validačné porovnanie `Deskewed LeeMask` (Fix 1) vs. `SlimSAM` (Fix 2) na 755 snímkach `finger_vein_database` — zvolený **Fix 1 (`Deskewed LeeMask`)** ako predvolený ROI orez v `configs/base.yaml`.
4. **Finálna 81-behová ROI-štandardizovaná štúdia (27. 11. 2026 — COMPLETE ✅):** všetkých **81/81** tréningov (300 epoch, `$SCRATCHDIR`), **324/324** vyhodnotení (`162 val + 162 test`, `1 %` a `0,1 % FMR`), **2 880** oklúznych + **1 080** explanačných riadkov, **39** A40 latency benchmarkov (vrátane `fused_bn`) a finálny report `26075546` (`warnings.json == []`). Kompletné tabuľky, 181 reportových grafov a 16 auditných testových grafov sú verzované v [`runs/final-roi-study-2026-11-27/`](../runs/final-roi-study-2026-11-27/). [Výsledky finálneho testu](vysledky-testu.md) · [Audit testu](../runs/final-roi-study-2026-11-27/FINAL-TEST-AUDIT.md)

## Stav výstupov pre finálnu LaTeX dokumentáciu

Všetky tabuľkové dáta aj grafy sú už vygenerované v [`runs/final-roi-study-2026-11-27/`](../runs/final-roi-study-2026-11-27/) a zosumarizované v [docs/vysledky-testu.md](vysledky-testu.md). Zostáva ich preniesť do LaTeX článku (`docs/doku/doc.tex`), pregenerovať publikačné grafy (`docs/doku/generate_doc_figures.py`) a aktualizovať poster (`poster/letacek.tex`) podľa presného checklistu v [docs/doku/dokuTODO.md](doku/dokuTODO.md).

| Výstup | Zdroj dát v lokálnom archíve | Stav v `docs/` vs. `docs/doku/` |
| --- | --- | --- |
| Porovnanie architektúr (vrátane `ConvNeXt-Matched` a `d = 512`) | `report/summary.csv`, `operating-points-summary.csv`, `audit-figures/02, 03, 09` | Hotové v [vysledky-testu.md](vysledky-testu.md) · Prepísať `tab:main` a Sec. 4.1 |
| Predtrénovanie a veľkosť dát (`25 / 50 / 100 %`) | `report/summary.csv`, `metrics.csv`, `audit-figures/01, 11, 12` | Hotové v [vysledky-testu.md](vysledky-testu.md) · Pregenerovať `predtrenovanie.pdf` a Sec. 4.3 |
| Rozlíšenie (`224/288`), `DeiT-Patch8` a šírka (`128/256/512`) | `report/summary.csv`, `paired-deltas.csv`, `audit-figures/04, 07` | Hotové v [vysledky-testu.md](vysledky-testu.md) · Prepísať `tab:resolution` a Sec. 4.2 |
| Oklúzia (`10/25/40/60 %`, blok + 5 oblastí) | `report/occlusion.csv`, `audit-figures/05, 13` | Hotové v [vysledky-testu.md](vysledky-testu.md) · Pregenerovať `okluzia.pdf` a Sec. 4.4 |
| Interpretácia (`blur` + `zero` @ 20 %) | `report/explanations.csv`, `audit-figures/06, 14` | Hotové v [vysledky-testu.md](vysledky-testu.md) · Doplniť `blur` do `tab:deletion`, overiť `mapy-pozornosti.pdf` |
| Kalibrácia (`1 %` & `0,1 % FMR`) a parita `Val vs. Test` | `report/operating-points-summary.csv`, `audit-figures/10, 16` | Hotové v [vysledky-testu.md](vysledky-testu.md) · Doplniť do Sec. 3.3, 4.1 a 5 |
| Meranie nákladov (NVIDIA A40 + `fused_bn`) | `report/latency-summary.csv`, `audit-figures/07, 15` | Hotové v [benchmark-latencie.md](benchmark-latencie.md) · Vyriešiť `% TODO` v Sec. 3.3 |
| Odporúčania a záver | [vysledky-testu.md](vysledky-testu.md#praktické-odporúčania-požiadavka-7-zadania) | Hotové v Markdown · Prepísať Abstract a Sec. 5 |

[Generátor reportov](../src/reporting.py) · [Kroky reprodukcie](reprodukovatelnost.md) · [LaTeX TODO](doku/dokuTODO.md)
