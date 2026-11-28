# Interpretácia výsledkov: čo nám ukázala 81-behová ROI štúdia

Tento dokument zhrňuje **význam a príčiny** všetkých výsledkov z finálnej 81-behovej ROI-štandardizovanej štúdie (`runs/final-roi-study-2026-11-27/`, held-out `test`, 4 databázy, 3 seedy `42/67/69`, `NVIDIA A40` benchmark, `warnings.json == []`). Používame jednotné označenie **`FT`** (*fine-tuning* z ImageNet-1k váh) a **`Scratch`** (tréning od nuly). Dokument je pripravený ako priamy podklad pre diskusiu v článku (`docs/doku/dokumentacia.tex`) a na obhajobu.

---

## 0. Stručná odpoveď na hlavnú otázku zadania (TL;DR)

> *„Za akých podmienok sa oplatí transformer a kedy je lepšia konvolučná sieť (CNN)?“*

1. **Na čistých, nezakrytých snímkach s `FT` (ImageNet fine-tuning) je to tesná remíza, no `ConvNeXt-Femto` je najrýchlejší:** dosahuje najvyšší čistý `Rank‑1` (`97,41 %`), najnižšie `EER` (`1,53 %`) aj `FNMR @ 1 % FMR` (`2,20 %`) pri najnižšej latencii (`2,87 ms` GPU / `3,92 ms` celkom) a len `1,56 GFLOPs`.
2. **Pri čiastočnom zakrytí (oklúzia ≥ 25 %) alebo v prísnom open-sete (`0,1 % FMR`) jasne vyhráva čistý transformer `DeiT-Tiny` (najmä `d = 512`):** na čistých dátach dorovná CNN (`97,36 %`, `EER 1,54 %`), v prísnom režime `0,1 % FMR` vyhráva (`FNMR = 7,68 %` vs. `9,09 %`, `Open DIR = 91,71 %` pri `FPIR = 3,07 %`), pod `40 %` oklúziou má o **`+12,7 / +16,6 p. b.`** vyšší closed `Rank‑1` a takmer **2× vyšší open-set `DIR`** (`47,1 %` vs. `26,8 %`), pri `60 %` drží **2,2× viac** v closed-set (`28,4 %` vs. `12,8 %`) a **6,6× viac** v open-set (`17,1 %` vs. `2,6 %`) — a to za iba **`+0,22 ms`** navyše oproti CNN (`4,15 ms` celkom).
3. **Pri tréningu výhradne od nuly (`Scratch`) vyhráva hybridný transformer `SHViT-S1` (`96,39 %`):** vďaka kombinácii konvolučného kmeňa a globálnej pozornosti poráža nielen parametricky zhodnú CNN (`ConvNeXt-Matched` `93,00 %`) a čistý ViT (`DeiT-Tiny` `80,63 %`), ale naprieč všetkými objemami dát (`25 / 50 / 100 %`) dokonca aj svoju vlastnú `FT` verziu (`95,30 %`).
4. **Drobnejšie tokeny a vyššie FLOPs automaticky nepomáhajú:** zmenšenie patchu z `16×16` na `8×8` (`DeiT-Patch8`, `784` tokenov, `14,07 GFLOPs`) spôsobilo prepad na **`85,15 ± 7,53 %`** (`−11,38 p. b.`). Naopak zväčšenie šírky embeddingu na **`d = 512`** prinieslo čistý zisk bez nárastu GPU latencie (`+0,83 p. b.` Rank‑1, `−2,45 p. b.` `FNMR @ 0,1 % FMR`, `−8,48 p. b.` `Open FPIR @ 1 % FMR`).
5. **FLOPs ≠ reálna GPU latencia pri `batch = 1`:** `SHViT-S1` má najnižšie FLOPs (`0,48 GFLOPs`), no pre 73 malých `Conv+BN` vrstiev je na `NVIDIA A40` najpomalší (`7,21 ms` → po fúzii `fused_bn` `5,27 ms` GPU).

---

## 1. Closed-set vs. Open-set a čítanie označení (`@ 0,1 % FMR` vs. desatinné grafy)

### Intuitívny rozdiel protokolov

| Vlastnosť | **Closed-set** (uzavretá množina) | **Open-set** (otvorená množina) |
|---|---|---|
| **Predpoklad o sonde** | Skenovaný prst **určite patrí** niekomu zapísanému v galérii. | Prst môže byť zapísaný (**známy**), alebo úplne cudzí mimo databázy (**neznámy / impostor**). |
| **Otázka systému** | *„Ktorý zo zapísaných prstov to je?“* (zoradenie 1:N) | *„Je prst vôbec v galérii? A ak áno, ktorý?“* (detekcia + identifikácia) |
| **Rozhodnutie** | Najbližší kandidát (`argmax_i s_i`). | Ak `max_i s_i ≥ τ` → najbližšia identita; ak `max_i s_i < τ` → **`unknown`**. |
| **Rozdelenie testu** | Všetky testovacie prsty sú v galérii; sondy sú iné akvizície (na `FV-USM`/`THU` z inej relácie). | Približne **2/3 osôb** v galérii, zvyšná **~1/3 osôb** tvorí neznáme sondy. |

### Metriky a prečo je `FPIR @ 1 % FMR` taký vysoký (~35–45 %)

- **Closed-set & 1:1 verifikácia:** `Rank‑1` (↑, bez prahu), `Rank‑5` (↑), `FMR` (↓, cudzí pár nad prahom `τ`), `FNMR` (↓, pravý pár pod prahom `τ`), `EER` (↓, bod `FMR = FNMR`, nezávislý od `τ`).
- **Open-set (1:N s prahom `τ`):** `DIR` (↑, známa sonda je 1. **a zároveň** `≥ τ`; `FNIR = 1 − DIR`) a `FPIR` (↓, neznáma sonda prekročí `τ` proti aspoň jednému prstu v galérii; `Unknown Rejection = 1 − FPIR`).
- **Matematický dôvod vysokého `FPIR @ 1 % FMR`:** V open-sete porovnávame cudzí prst proti celej galérii veľkosti `N ≈ 60–80` prstov:
  $$\mathrm{FPIR} \approx 1 - (1 - \mathrm{FMR})^{N}$$
  Pri párovom `FMR = 1 %` a `N = 60` dáva vzorec `1 − 0,99^60 ≈ 45 %` — presne tam ležia naše testové výsledky (`34–45 %`). Keď prepneme na prísnejší prah **`0,1 % FMR`**, teória dáva `~5,8 %` a náš test zrazí **`FPIR`** top modelov až na **`2,98–3,07 %`** pri zachovaní **`DIR = 90,41–91,71 %`**.

### Poznámka k čítaniu grafov (desatinné čísla vs. percentá a význam `@ 0,1 % FMR`)

- **Čo znamená zápis `FPIR @ 0,1 % FMR = 3,1 %` alebo `FNMR @ 0,1 % FMR = 14,0 %`?**
  Číslo za `@` (`0,1 % FMR`) **nie je** hodnota `FPIR` ani `FNMR` — je to **kalibračný bod párového 1:1 FMR**, pri ktorom sme na validácii určili prah `τ`. Pri tomto prahu potom meriame výsledné open-set `FPIR` (`~3–8 %`) alebo closed-set `FNMR` (`~7,5–14 %`, v grafe `09_per_database_deep_dive.png` skrátené ako `F0.1: 14.0%`).
- **Prečo oficiálne grafy v `report/` (`core-test-open-fpir.png`, `fpir-dir-*.png`) ukazujú napr. `0.14` alebo `0.40`?**
  Skript `src/reporting.py` vykresľuje miery chýb v **desatinnom pomere `[0, 1]`** (nie v `%`), takže `0.14 = 14 %`, `0.05 = 5 %`, `0.01 = 1 %` a `0.40 = 40 %`. Do LaTeX dokumentácie preto všetky osi a tabuľky zjednocujeme v **`%`** a vždy explicitne píšeme `@ 1 % FMR` / `@ 0,1 % FMR`.

---

## 2. Výber hyperparametrov a validačné piloty (iteratívny vývoj)

Finálnej 81-behovej štúdii predchádzali cielené **validačné piloty a audity** (výlučne nad `train`/`val`, bez kontaktu s held-out `test`), ktorými sa overila stabilita a uzamkli hyperparametre:

| Pilot / validačné overenie | Zdrojový dôkaz v repozitári | Čo overil a aké rozhodnutie sa uzamklo |
|---|---|---|
| **108 krátkych GPU smoke behov** | [runs/audit-23-11-2026-.md](../runs/audit-23-11-2026-.md#piloty) | Overenie celej matice (vrátane `deit_patch8` a subdivízie), checkpoint recovery a súbehu 2 behov na 1 GPU (`1,88×` priepustnosť na A40). |
| **BF16 pilot pre ConvNeXt** | `convnext-bf16-verify` ([audit-23-11](../runs/audit-23-11-2026-.md#piloty)) | Zachytil FP16 pretečenie gradientu v prvej konvolúcii `ConvNeXt` od nuly → uzamknuté natívne **`bfloat16`** pre oba ConvNeXt varianty (`0` preskočených krokov). |
| **P0 Padding audit (3 394 snímok, 6 checkpointov)** | `preprocessing-decision.json` ([experimenty.md](experimenty.md#čo-sme-už-overili)) | Konzistentná sivá výplň zhoršila Rank‑1 v `5/6` porovnaní → uzamknutá **nula po normalizácii** a binárna maska obsahu. |
| **Validačné A/B piloty LR, dávkovania a normalizácie** | [metodika.md](metodika.md#validačný-ab-výber-predspracovania-leemask-a-local_norm) · [TODO.md](../TODO.md) | Overili `batch_mixing: mixed_databases` + `backbone_lr = 2,5e-4` pre `SHViT-S1` (`93,78 %` za 80 epoch), zamietli `local_norm` (zosilňoval NIR šum), uzamkli `scratch_lr = 8e-4`, miernu augmentáciu (`±5° / ±5 %`), `no_weight_decay_1d`, `triplet_warmup_epochs = 15` a `300` epoch. |
| **RTX 6000 ROI validačný pilot (755 snímok `SDUMLA-HMT`)** | `runs/rtx6000-scratch-roi/` ([metodika.md](metodika.md#validačný-ab-výber-predspracovania-leemask-a-local_norm)) | Porovnal **Fix 1 (`Deskewed LeeMask`)** vs. **Fix 2 (`SlimSAM`)** vs. bez ROI: `Deskewed LeeMask` mal `100 %` úspešnosť bez fallbacku a nižší vnútro-prstový jitter (SD výšky `1,61` vs. `3,45 px`, SD stredu Y `2,70` vs. `3,51 px`) → uzamknutý ako predvolený ROI orez. |

---

## 3. Veľké porovnanie modelov: Architektúra × Výsledky × FLOPs × Latencia

Všetkých **13 full-data konfigurácií** (`100 %` dát, held-out `test`, priemer cez 3 seedy a 4 databázy; latencia a VRAM z jednej **NVIDIA A40**, FP32, `batch = 1`):

| Architektúra & varianta | Typ architektúry | Init | px / dim. | Params | GFLOPs | A40 GPU / Celkom [ms] | Infer. / Train VRAM | **TEST Rank‑1** | EER | FNMR @ 1% / 0,1% | Open DIR / FPIR @ 0,1% |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ConvNeXt-Femto`** | Čistá CNN (`7×7` dw-conv) | **FT** | 224 / 256 | 4,93 M | 1,56 | **2,87 / 3,92** | 36 MiB / 1,5 GB | **97,41 %** | **1,53 %** | **2,20** / 9,09 % | 90,41 / **2,98 %** |
| **`DeiT-Tiny (d=512)`** | Čistý ViT (`16×16`, 196 tok.) | **FT** | 224 / **512** | 5,62 M | 2,51 | 3,12 / **4,15** | 35 MiB / 1,2 GB | **97,36 %** | **1,54 %** | 2,58 / **7,68 %** | **91,71** / **3,07 %** |
| `ConvNeXt-Femto 288` | Čistá CNN | **FT** | **288** / 256 | 4,93 M | 2,58 | 2,88 / 4,03 | 40 MiB / 2,3 GB | 97,26 % | 1,68 % | 2,74 / **7,52 %** | 91,27 / 4,61 % |
| `SHViT-S1 288` | Hybrid (Conv stem + SHSA) | **FT** | **288** / 256 | 6,09 M | 0,79 | 5,21 / 6,32* | 37 MiB / 0,8 GB | 96,70 % | 1,65 % | 3,69 / 12,40 % | 86,84 / 4,85 % |
| `DeiT-Tiny` | Čistý ViT (`16×16`, 196 tok.) | **FT** | 224 / 256 | 5,57 M | 2,51 | 3,12 / 4,20 | 34 MiB / 1,2 GB | 96,53 % | 2,01 % | 3,12 / 10,13 % | 89,04 / 5,83 % |
| `DeiT-Tiny 288` | Čistý ViT (`16×16`, 324 tok.) | **FT** | **288** / 256 | 5,57 M | 4,52 | 3,21 / 4,39 | 35 MiB / 1,9 GB | 96,41 % | 1,78 % | 2,87 / 10,00 % | 89,03 / 6,22 % |
| **`SHViT-S1 (Scratch)`** | Hybrid (Conv stem + SHSA) | **Scr** | 224 / 256 | 6,09 M | **0,48** | 5,27 / 6,31* | 36 MiB / **0,5 GB** | **96,39 %** | **1,88 %** | **3,20 / 9,78 %** | **89,93** / 5,29 % |
| `SHViT-S1` | Hybrid (Conv stem + SHSA) | **FT** | 224 / 256 | 6,09 M | **0,48** | 5,27 / 6,33* | 36 MiB / **0,5 GB** | 95,30 % | 2,10 % | 4,62 / 13,65 % | 85,63 / 5,06 % |
| `DeiT-Tiny (d=128)` | Čistý ViT (`16×16`, 196 tok.) | **FT** | 224 / **128** | 5,55 M | 2,51 | 3,09 / 4,16 | 33 MiB / 1,2 GB | 95,28 % | 2,28 % | 4,01 / 12,56 % | 85,65 / 4,07 % |
| `ConvNeXt-Femto` | Čistá CNN | **Scr** | 224 / 256 | 4,93 M | 1,56 | 2,86 / 3,91 | 36 MiB / 1,5 GB | 93,33 % | 2,42 % | 4,71 / 16,44 % | 81,18 / 4,51 % |
| `ConvNeXt-Matched` | Širšia CNN (param. kontrola) | **Scr** | 224 / 256 | 5,77 M | 1,82 | 2,89 / 3,90 | 40 MiB / 1,6 GB | 93,00 % | 2,47 % | 4,52 / 15,85 % | 81,58 / 7,59 % |
| `DeiT-Patch8` | Čistý ViT (`8×8`, **784 tok.**) | **FT** | 224 / 256 | 5,55 M | **14,07** | 3,14 / 4,13 | 39 MiB / **4,3 GB** | 85,15 % | 4,78 % | 12,50 / 32,76 % | 65,95 / 3,48 % |
| `DeiT-Tiny` | Čistý ViT (`16×16`, 196 tok.) | **Scr** | 224 / 256 | 5,57 M | 2,51 | 3,12 / 4,17 | 34 MiB / 1,2 GB | 80,63 % | 4,66 % | 15,40 / 32,87 % | 65,55 / 8,54 % |

*\* Pre `SHViT-S1` sú uvedené nasadzovacie časy po `fused_bn` (fúzia 73 vrstiev `BatchNorm2d`, `−27 %` GPU času); bez fúzie `7,17–7,21 ms` GPU / `8,22–8,29 ms` celkom.*

### Kľúčový paradox výpočtovej efektivity: FLOPs vs. GPU latencia vs. Tréningová VRAM
- **`SHViT-S1`** má najnižšie FLOPs (`0,48 GFLOPs` — 5,2× menej než `DeiT-Tiny`) a suverénne najnižšiu **tréningovú VRAM (`517 MiB`** pri `batch = 64`), ale na silnej A40 pri `batch = 1` je najpomalší (`5,27 ms` GPU po fúzii BN), lebo je limitovaný réžiou spúšťania desiatok malých kernelov (*kernel-launch bound*). Jeho nízke FLOPs by sa prejavili skôr na **CPU / edge hardvéri** alebo pri veľkých dávkach.
- **`DeiT-Patch8`** je presný opak: `14,07 GFLOPs` (5,6× viac než `DeiT-Tiny`) a **8,4× viac tréningovej VRAM než SHViT (`4 328 MiB`)** kvôli kvadratickej pozornosti `784 × 784`, no pri `batch = 1` na A40 sa schová za paralelizmus GPU (`3,14 ms`), pričom presnosť padne o `−11,38 p. b.`.

---

## 4. Hĺbková analýza: PREČO `FT` (ImageNet fine-tuning) porazil `Scratch` — a prečo bol `SHViT-S1` výnimkou?

| Model (`224 px`, `d = 256`) | 25 % (FT vs. Scr) | 50 % (FT vs. Scr) | 100 % (FT vs. Scr) | Rozdiel `FT − Scratch` (`25 / 50 / 100 %`) |
|---|---:|---:|---:|---:|
| **`DeiT-Tiny`** | 85,80 vs. 60,02 % | 93,42 vs. 74,64 % | 96,53 vs. 80,63 % | **`+25,78 / +18,78 / +15,90 p. b.`** |
| **`ConvNeXt-Femto`** | 89,47 vs. 77,42 % | 94,13 vs. 84,53 % | 97,41 vs. 93,33 % | **`+12,05 / +9,60 / +4,08 p. b.`** |
| **`SHViT-S1`** | 83,94 vs. **85,38 %** | 91,26 vs. **93,34 %** | 95,30 vs. **96,39 %** | **`−1,44 / −2,08 / −1,09 p. b.`** *(Scratch lepší!)* |

### Prečo `FT` z farebných prírodných fotiek (ImageNet-1k) tak dramaticky pomáha na NIR cievach?

1. **Prenos nízkoúrovňových filtrov (hrany, línie, vetvenia, orientácie):** Hoci ImageNet obsahuje farebné fotografie a my pracujeme so šedotónovými NIR žilami, prvé vrstvy predtrénovaných sietí sú univerzálne Gaborove detektory orientovaných hrán, hrebeňov (*ridges*), zakrivení a kontrastných prechodov. Žilová kresba prsta je fyzikálne práve sieť tmavých línií a vetvení na svetlejšom pozadí — model teda nemusí tieto základné vizuálne primitíva objavovať z nuly.
2. **Rozdiel v indukčnom biase (prečo `DeiT-Tiny` získal `+15,9` až `+25,8 p. b.`, kým `ConvNeXt` len `+4,1` až `+12,1 p. b.`):**
   - **Čistý ViT (`DeiT-Tiny`) nemá zabudovanú lokalitu ani translačnú ekvivarianciu.** Pri tréningu od nuly sa musí z dát sám naučiť, že susedné patche patria k sebe a tvoria súvislú líniu žily. Naša plná tréningová sada má `10 181` snímok (`2 570` pri 25 %) — pre čistý ViT bez indukčného biasu je to stále malý objem dát. S ImageNet `FT` už pozornosť a pozičné embeddingy vedia reprezentovať lokálne aj globálne geometrické vzťahy, takže fine-tuning len presmeruje pozornosť na cievne línie.
   - **`ConvNeXt-Femto` má lokalitu a zdieľanie váh „vytesané“ priamo v `7×7` konvolúciách.** Preto aj zo `Scratch` pri 100 % dát dobieha na `93,33 %` (medzera voči `FT` klesá z `+12,05` na `+4,08 p. b.`).
3. **Odolnosť voči medzi-relačnému posunu (cross-session) a regularizácia:** Na nevidenej testovacej sade `DeiT-Tiny (Scratch)` zlyháva najmä na cross-session databázach (`FV-USM` `73,16 %`, `THU` `72,73 %` vs. `MMCBNU` `94,63 %`, prepad `−15,38 p. b.`!), zatiaľ čo `DeiT-Tiny (FT)` drží na `FV-USM` `94,84–96,70 %` a na `THU` `98,35–98,62 %`. Predtrénovaná reprezentácia je oveľa menej náchylná zapamätať si lokálny jas/šum jednej relácie.
4. **Oklúzna stabilita z `FT`:** `ConvNeXt-Matched (Scratch)` pod `25 %` blokovým zakrytím padá na `8,6 %` Rank‑1 (`1,2 %` open DIR), kým `ConvNeXt-Femto (FT)` drží `71,5 %` (`62,6 %` open DIR). Bohatšie, redundantnejšie príznaky z ImageNetu sa oveľa lepšie vyrovnávajú s chýbajúcou časťou vstupu.
5. **Prečo je hybridný `SHViT-S1` jedinou výnimkou (`Scratch > FT` na 25 %, 50 % aj 100 % dát)?**
   - `SHViT-S1` kombinuje **silný konvolučný kmeň** (ktorý mu dáva lokálny indukčný bias potrebný na učenie od nuly už od `2 570` snímok) s **jednou hlavou globálnej pozornosti** v hlbokých stupňoch (ktorá sa na malých dátach nepreučí tak ako 12 vrstiev multi-head pozornosti v DeiT).
   - Zároveň jeho **73 vrstiev `Conv+BN`** v `FT` režime nesie silne doménovo viazané ImageNet váhy a štatistiky, pričom `FT` používa nižší `backbone_lr` (`2,5e-4` vs. `8e-4` pri `Scratch`). V úzkej šedotónovej NIR doméne si `SHViT-S1 (Scratch)` počas 300 epoch s `mixed_databases` vybuduje čisto cievne filtre od základov — a vďaka tomu prekoná `SHViT-S1 (FT)` v čistom `Rank‑1` (`96,39 %` vs. `95,30 %`), v `FNMR @ 0,1 % FMR` (`9,78 %` vs. `13,65 %`) aj v rozptýlenej oklúzii (`64,1 %` vs. `45,9 %` @ 25 %).

---

## 5. Systematické porovnanie všetkých kontrolovaných osi experimentu (px, patche, tokenizácia, šírka, parametre, FMR)

Prehľad všetkých architektonických a metodických zásahov testovaných v štúdii (held-out `test`, 100 % dát):

| Testovaná os / ablácia | Porovnávané varianty | Dopad na **TEST Rank‑1** | Dopad na **FNMR @ 0,1 % / Open FPIR** | Dopad na **GFLOPs / A40 ms / Train VRAM** | Záver (prečo) |
|---|---|---|---|---|---|
| **Veľkosť patchu pri pevných `224 px`** | `DeiT-Tiny` (`16×16`, 196 tok.) vs. **`DeiT-Patch8`** (`8×8`, **784 tok.**) | `96,53 % → 85,15 ± 7,53 %` (**`−11,38 p. b.`**) | `FNMR@0,1%`: `10,13 → 32,76 %` | `2,51 → 14,07 GF` (**5,6×**) · `4,20 → 4,13 ms` · `1,2 → 4,3 GB` VRAM | **Jemnejšie 8×8 patche škodia:** žily sú stredne hrubé línie; bilineárna adaptácia `16→8` + 4× viac tokenov spôsobuje vysokú varianciu seedov (`80–94 %`) a preučenie na NIR šum. |
| **Vstupné rozlíšenie `224 → 288 px`** | `DeiT-Tiny` (`196 → 324` tok.) | `96,53 → 96,41 %` (`−0,12 p. b.`) | `FNMR@0,1%`: `10,13 → 10,00 %` (`EER −0,23 p. b.`) | `2,51 → 4,52 GF` (`+80 %`) · `4,20 → 4,39 ms` | Interpolácia pozičných embeddingov `14×14 → 18×18` neguje zisk z jemnejšieho obrazu; lepší ROI má `d = 512` pri `224 px`. |
| **Vstupné rozlíšenie `224 → 288 px`** | `SHViT-S1` (FT, hierarchické mriežky) | `95,30 → 96,70 %` (**`+1,40 p. b.`**) | `EER`: `2,10 → 1,65 %` · najnižší `FPIR@1%` (`32,56 %`) | `0,48 → 0,79 GF` · `6,33 → 6,32 ms` (fused) | Konvolučný kmeň bez pevných 2D pos-emb. profituje z jemnejších vstupných máp takmer zadarmo v latencii. |
| **Vstupné rozlíšenie `224 → 288 px`** | `ConvNeXt-Femto` (FT, kontrola CNN) | `97,41 → 97,26 %` (`−0,15 p. b.`) | **`FNMR@0,1%`: `9,09 → 7,52 %`** (`−1,57 p. b.`) | `1,56 → 2,58 GF` · `3,92 → 4,03 ms` | Rank‑1 je už blízko stropu, ale vyššie rozlíšenie spresní chvost rozdelenia (najnižšie `FNMR@0,1%` celej štúdie). |
| **Šírka embeddingu `d`** | `DeiT-Tiny` (FT, `224 px`): `128 → 256 → 512` | `95,28 → 96,53 → 97,36 %` (**`+2,08 p. b.`**) | `FNMR@0,1%`: `12,56 → 10,13 → 7,68 %` · `FPIR@1%`: `42,8 → 34,4 %` | `2,51 GF` (zhodné) · **`3,09 → 3,12 ms` GPU** · `+2,3 MiB` VRAM | **Najefektívnejšie zlepšenie štúdie:** väčšia dimenzia lepšie oddeľuje 1 406 tried prstov na jednotkovej hypersfére bez akejkoľvek latencie navyše. |
| **Parametrická kontrola CNN (`Scratch`)** | `ConvNeXt-Femto` (`4,93 M`) vs. `ConvNeXt-Matched` (`5,77 M`) vs. `SHViT-S1` (`6,09 M`) | `93,33 %` vs. `93,00 %` vs. **`96,39 %`** | `FNMR@0,1%`: `16,44 %` vs. `15,85 %` vs. **`9,78 %`** | `1,56` vs. `1,82` vs. **`0,48 GF`** | Výhra `SHViT-S1 (Scratch)` o `+3,39 p. b.` nie je daná väčším počtom parametrov (širšia CNN nezískala nič), ale hybridnou architektúrou. |
| **Reparametrizácia `fused_bn`** | `SHViT-S1`: surový vs. fúzovaných 73 BN vrstiev | Identický (`max_abs_diff ≤ 2,11 × 10⁻⁴`) | Identický | GPU **`7,21 → 5,27 ms` (`−27 %`)** · Celkom `8,22 → 6,33 ms` | Nutná optimalizácia pred nasadením pre akýkoľvek `Conv+BN` hybridný transformer. |
| **Operačný bod FMR** | `1 % FMR` vs. `0,1 % FMR` (`DeiT d=512` / `ConvNeXt`) | Rank‑1 nemení (`97,36 / 97,41 %`) | `Open FPIR`: **`34,4 / 38,5 % → 3,07 / 2,98 %`** (`DIR 91,7 / 90,4 %`) | Nulové výpočtové náklady | Priamo rieši problém vysokého 1:N `FPIR` v open-sete za cenu mierneho poklesu `DIR` (`−5,3` až `−6,8 p. b.`). |

---

## 6. Oklúzia (Closed-set aj Open-set) a vysvetliteľnosť

### Prečo globálna pozornosť dominuje pod oklúziou — a v open-sete ešte viac

| Model (`100 %`, `224 px`, `d = 256`) | Closed @ 25 % (B / S) | Closed @ 40 % (B / S) | Closed @ 60 % (B / S) | Closed **Rank‑5** @ 40 % | **Open DIR @ 40 % (B / S)** | **Open DIR @ 60 % (B / S)** |
|---|---:|---:|---:|---:|---:|---:|
| **`DeiT-Tiny` (FT)** | **76,8 / 75,2 %** | **56,2 / 53,7 %** | **28,4 / 17,8 %** | **79,6 / 78,0 %** | **47,1 / 42,2 %** | **17,1 / 8,1 %** |
| `ConvNeXt-Femto` (FT) | 71,5 / 68,1 % | 43,5 / 37,1 % | 12,8 / 8,1 % | 68,6 / 63,3 % | 26,8 / 22,3 % | 2,6 / 1,3 % |
| **`SHViT-S1` (Scratch)** | **70,9 / 64,1 %** | **41,1 / 33,7 %** | **12,5 / 11,7 %** | **68,3 / 61,5 %** | **27,6 / 21,2 %** | **4,7 / 5,4 %** |
| `SHViT-S1` (FT) | 64,6 / 45,9 % | 37,3 / 20,1 % | 11,1 / 5,2 % | 65,0 / 44,9 % | 20,2 / 9,0 % | 2,5 / 0,8 % |
| `ConvNeXt-Matched` (Scr) | 8,6 / 26,7 % | 1,9 / 6,0 % | 1,0 / 1,3 % | 9,3 / 20,0 % | 0,0 / 0,6 % | 0,0 / 0,0 % |

- **Open-set zosilňuje náskok `DeiT-Tiny`:** Pri `40 %` oklúzii má `DeiT-Tiny (FT)` takmer **2× vyšší open-set `DIR`** (`47,1 %` vs. `26,8 %`) a pri `60 %` až **6,6× vyšší `DIR`** (`17,1 %` vs. `2,6 %`). Dôvod: nulové zakrytie v CNN nielen premieša poradie kandidátov, ale výrazne zhodí absolútne kosínusové skóre pod pevný prah `τ`, takže systém odmietne aj správneho používateľa ako `unknown`.
- **Asymetria `Block vs. Scattered` ako fyzikálny odtlačok architektúry:**
  - `DeiT-Tiny (FT)` je takmer symetrický (`@40 %`: `Block − Scattered = +2,5 p. b.`) — globálnej pozornosti je takmer jedno, či chýba 1 veľká plocha alebo 5 roztrúsených štvorcov.
  - `SHViT-S1 (FT)` má extrémnu asymetriu **`+18,7 p. b.` @ 25 % / `+17,2 p. b.` @ 40 %** — 5 rozptýlených nulových obdĺžnikov vytvára 4× viac umelých kontrastných hrán, ktoré narušia jeho 73 `Conv+BN` vrstiev (úplne rovnaký mechanizmus ako jeho anomália pri `Random zero-fill` vo vysvetleniach!).
  - `ConvNeXt-Matched (Scratch)` má presne opačnú asymetriu (`−18,0 p. b.` @ 25 %): 1 veľký blok ho zničí na `8,6 %` (`1,2 %` open DIR), kým 5 menších štvorcov mu nechá `26,7 %`.
- **Vysvetliteľnosť (`blur` vs. `zero` @ 20 %):** Pod distribučne šetrným rozmazaním (`blur`) všetky 3 architektúry čisto potvrdzujú **`Top << Random ≈ Bottom`** (v closed aj open protokole aj v kosínovom skóre). Pod `zero` výplňou má najčistejšiu separáciu **`DeiT-Tiny`** (`Top −10,99` vs. `Random −1,99` vs. `Bottom −1,76 p. b.`).

---

## 7. Prečo to na jednom datasete dopadlo výborne a na inom horšie? (Analýza 4 databáz)

Nie všetky 4 databázy sú rovnako náročné. Pozrime sa na ich reálne namerané fyzikálne vlastnosti (`manifest.csv` + validačná vzorka) vedľa testových výsledkov:

| Databáza | Rozlíšenie & pomer (pred rotáciou) | Formát & kontrast (`std`) | Snímok / prst | Protokol | `ConvNeXt (FT)` / `DeiT d=512 (FT)` | `DeiT (Scr)` / `Patch8` | Oklúzia @ 40 % blok (`DeiT / CNX`) |
|---|---|---|---:|---|---:|---:|---:|
| **`MMCBNU-6000`** (`ROIs`) | `128 × 60` (`2,13:1`, už horiz. ROI) | `.bmp` (bezstrat.), `std = 29,1` | **10,0** | Single-session | **99,48 / 99,57 %** (`EER 0,57–0,61 %`) | 94,63 / 92,84 % | **72,6 / 57,5 %** |
| **`THU-FVFDT`** (`FV2`) | `100 × 200` (`1:2`, portrét → 90° CCW) | `.bmp` (bezstrat.), `std = 30,2` | **2,7** | **Cross-session** (`Train → Test`) | **98,07 / 98,62 %** (`EER 1,11–1,16 %`) | **72,73** / 84,30 % | 47,1 / 36,7 % |
| **`FV-USM`** (`extractedvein`) | `100 × 300` (`1:3` úzky → 90° CCW) | **`.jpg` (stratové)**, **`std = 22,2`** | **12,0** | **Cross-session** (`2+ týždne`) | **96,93 / 96,70 %** (`EER 1,76–2,04 %`) | **73,16 / 79,88 %** | **37,4 / 26,7 %** *(najťažšia!)* |
| **`SDUMLA-HMT`** (`raw → Deskewed LeeMask`) | `320 × 240` (surový záber + držiak → náš ROI orez) | `.bmp`, `std = 41,6` (pred ROI) | **6,0** | Single-session (veľký posun/rotácia) | **95,19 / 94,55 %** (`EER 2,46–2,60 %`) | 82,01 / 83,60 % | **67,6 / 53,0 %** |

### Konkrétne dôvody rozdielov medzi databázami

1. **Prečo je `MMCBNU-6000` takmer saturovaná (`99,5–99,6 %`, `EER 0,6 %`)?**
   - Poskytuje hotové, veľmi čisto a konzistentne vyrezané bezstratové `.bmp` ROI s dobrým kontrastom (`std = 29,1`), až **10 snímok na prst** z tej istej relácie (malý posun, stabilné osvetlenie aj poloha prsta) a optimálny pomer strán `2,1:1` (pri `224 px` zaberá väčšinu plátna s menším paddingom). Aj slabý `DeiT-Tiny (Scratch)` na nej dá `94,63 %`.
2. **Prečo je `THU-FVFDT` výborná pre `FT` (`98,1–98,6 %`), ale zrádza `Scratch` (`72,7 %`) a má vyššiu varianciu prahov?**
   - Obrazy sú bezstratové `.bmp` s vysokým kontrastom (`std = 30,2`), takže predtrénované modely (`FT`) a `SHViT-S1 (Scratch)` (`98,35 %`) ju zvládajú výborne.
   - Má však iba **2,7 snímky na prst** (1–2 v tréningu, 1 v galérii, 1 sonda v inej relácii `Train → Test`), čo je pre čistý `DeiT-Tiny (Scratch)` primálo variácií toho istého prsta (`72,73 %`). Zároveň má najmenej impostor párov (`14 520`), takže kalibračný prah má vyššiu štatistickú neistotu (`±0,95–1,91 %` SD medzi seedmi).
3. **Prečo je `FV-USM` najťažšia databáza pre rozlišovanie architektúr aj pre oklúziu (`37,4 / 26,7 %` @ 40 %)?**
   - **Skutočný dlhodobý cross-session posun (`1st_session → 2nd_session`, odstup 2+ týždne):** mení sa prítlak, prekrvenie, teplota prsta aj mierna rotácia.
   - **Najnižší kontrast (`std = 22,2`) a stratová `.jpg` kompresia**, ktorá potláča jemné kapilárne detaily a vnáša blokové artefakty (práve preto `DeiT-Patch8` tu padá až na `79,88 ± 10,38 %`).
   - **Extrémne úzky pomer strán `1:3` (`300 × 100` po otočení):** po letterboxe do `224 × 224` tvorí obsah prsta len ~1/3 plochy plátna (66,7 % je padding). Keď pri oklúzii zakryjeme 40 % tohto úzkeho pásu jedným blokom, blok ľahko **úplne pretne celý prst naprieč** — preto tu všetky modely klesajú pod oklúziou najstrmšie.
4. **Prečo má `SDUMLA-HMT (finger_vein_database)` najnižšie čisté `Rank‑1` top modelov (`94,6–95,5 %`), no výbornú oklúznu odolnosť (`67,6 %` @ 40 %)?**
   - Ako jediná databáza vstupovala ako **surový neorezaný záber s tmavým pozadím, držiakom senzora a výrazným sklonom/posunom prsta**. Náš **Fix 1 (`Deskewed LeeMask`)** odstránil skratky pozadia a siluety prsta (takže sa model musí spoliehať na skutočné cievy — to znižuje „falošne ľahkú“ presnosť, ale zvyšuje poctivosť merania!).
   - Zároveň `SDUMLA-HMT` má vysokú prirodzenú variabilitu kvality záberov (preexponované/rozostrené snímky, veľký posun prsta pri len 6 snímkach/prst), takže aj bez zakrytia má najvyššie `EER` (`2,46–2,60 %`). Naopak jej širší pomer strán orezu dáva veľa priestoru okolo jedného oklúzneho bloku, takže pri `40 %` bloku drží `DeiT-Tiny` až **`67,6 %`** (druhá najlepšia databáza po `MMCBNU`).
5. **Cross-session (`FV-USM` + `THU`) vs. Single-session (`SDUMLA-HMT` + `MMCBNU`):**
   - **`DeiT-Tiny (FT, d=512)` je #1 v cross-session identifikácii (`97,66 %`**, vs. `ConvNeXt-Femto 97,50 %`), kým slabšie varianty zlyhávajú predovšetkým na medzi-relačnom posune (`DeiT-Tiny Scratch −15,38 p. b.`, `DeiT-Patch8 −6,13 p. b.`).

---

## 8. Štatistická poctivosť (95 % bootstrap CI) a rozhodovacia tabuľka na obhajobu

- **95 % person-level bootstrap CI na teste:** `ConvNeXt-Femto (FT, 224)` (`97,41 %`, `95 % CI [95,83, 98,67 %]`) a `DeiT-Tiny (FT, 224, d=512)` (`97,36 %`, `[95,91, 98,64 %]`) sa na čistých dátach plne prekrývajú → **štatistická remíza na čistom vstupe**. Rozhodujúce a štatisticky jasné rozdiely sú v **oklúzii**, **`0,1 % FMR` open-sete** a v **`Scratch` režime** (`SHViT-S1 [94,67, 97,93 %]` vs. `ConvNeXt-Matched [90,68, 95,00 %]`).
- **Generalizácia `Val → Test`:** všetkých 11 hlavných 100 % modelov leží v rozpätí `−0,65` až `+0,73 p. b.` od validácie (medián `Δ EER = −0,58 p. b.`), `0/81` behov overfittlo ku koncu tréningu.

| Situácia / priorita nasadenia | Víťazný model | Kľúčové čísla (held-out TEST + A40) |
|---|---|---|
| **Univerzálny víťaz (oklúzia, prísny open-set `0,1 % FMR`, cross-session)** | **`DeiT-Tiny` (FT, `224 px`, `d = 512`)** | `97,36 %` Rank‑1 · `1,54 %` EER · `7,68 %` FNMR@0,1% · `91,71 %` DIR / `3,07 %` FPIR @ 0,1% · **2,2×** closed / **6,6×** open pri 60 % oklúzii · `4,15 ms` celkom · `2,51 GFLOPs` |
| **Čisté kontrolované snímanie bez zakrytia a minimálna latencia** | **`ConvNeXt-Femto` (FT, `224 px`, `d = 256`)** | **`97,41 %`** Rank‑1 · **`1,53 %`** EER · **`2,20 %`** FNMR@1% · **`3,92 ms`** celkom (`2,87 ms` GPU) · `1,56 GFLOPs` · `4,93 M` params |
| **Tréning len od nuly (bez ImageNet váh) alebo minimum FLOPs / train VRAM** | **`SHViT-S1` (Scratch, `224 px`, `d = 256`)** | **`96,39 %`** Rank‑1 (`+3,39 p. b.` nad `ConvNeXt-Matched`) · `1,88 %` EER · **`0,48 GFLOPs`** · **`517 MiB` train VRAM** · `6,31 ms` celkom (fused BN) |
| **Nevhodné konfigurácie (neodporúčame)** | `DeiT-Patch8`, `DeiT-Tiny (Scratch)` | `DeiT-Patch8`: `85,15 ± 7,53 %` za `14,07 GFLOPs` / `4,3 GB` train VRAM · `DeiT-Tiny (Scratch)`: `80,63 %` |

---

[Všetky testové tabuľky](vysledky-testu.md) · [Benchmark NVIDIA A40](benchmark-latencie.md) · [Voľba prahu FMR](fmr.md) · [Kompletný audit testu](../runs/final-roi-study-2026-11-27/FINAL-TEST-AUDIT.md) · [LaTeX TODO](doku/dokuTODO.md)
