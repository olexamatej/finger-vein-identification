# Ťahák k prezentácii (5 minút, 8 slidov)

Sprievodca k [`prezentace.tex`](prezentace.tex). Každý slide má **krátke odrážky na čítanie nahlas** a pod tým **stručné vysvetlenie pre teba**.

---

## Slide 1 — Titulný (`1 / 8`, 15 s)
**Povedz:**
- Dobrý deň, som Matej Olexa, projekt sme robili s Dominikom Sajkom.
- Riešime **biometrickú identifikáciu žíl prsta pomocou transformerov**.
- Hlavná otázka: **kedy je lepší transformer a kedy konvolučná sieť (CNN)**?

---

## Slide 2 — *Datasets & setup* (`2 / 8`, 45 s)
**Povedz:**
- **4 databázy, 939 osôb (16 924 skenov)** — `FV-USM` a `THU` sú ťažšie **cross-session** (iná relácia pre galériu a sondy).
- Na surové `SDUMLA` používame náš **Deskewed LeeMask** (odstráni držiak; polovičný jitter oproti `SlimSAM`).
- **3 architektúry** (farby sedia v celej prezentácii):
  - **DeiT-Tiny** (`5,6 M`) — čistý Vision Transformer.
  - **SHViT-S1** (`6,1 M`) — novší hybridný transformer (CVPR 2024, konvolučný kmeň + 1 hlava pozornosti).
  - **ConvNeXt-Femto** (`4,9 M`) — CNN referencia (plus rozšírený **ConvNeXt-Matched `5,8 M`** od nuly).
- **Tréning:** `81` behov, 3 seedy, **CE + triplet loss** (aby fungoval aj na nových prstoch), výstupom je L2 embedding.
- **Rozdelenie prísne podľa osôb** (`564 / 188 / 187`), test odomknutý až raz na konci.
- Program je zabalený ako **offline Docker CLI** (vracia embedding, identitu/`unknown` aj mapu pozornosti) so **117 testami**.

---

## Slide 3 — *Pretraining & data size* (`3 / 8`, 45 s)
**Povedz:**
- Otázka: **pomáha ImageNet fine-tuning a koľko % dát treba?** (`25 / 50 / 100 %` osôb).
- **DeiT-Tiny (stred):** ImageNet mu dáva obrovský skok — **`+25,8 p. b.` pri 25 % dát** (čistý ViT nemá lokalitu, bez pretrainingu mu 10k snímok nestačí).
- **ConvNeXt (vľavo):** tiež profituje, ale menej (`+12` až `+4 p. b.`), lebo konvolúcie lokalitu už majú.
- **SHViT-S1 (vpravo — prekvapenie!):** **od nuly poráža vlastný ImageNet na všetkých veľkostiach** a na 100 % dáva **`96,4 %`** (poráža aj širšiu CNN `93,0 %`).

**Pre teba:**
- *Prečo ImageNet z fotiek pomáha na NIR žily?* Prvé vrstvy už poznajú hrany, línie a vetvenia.
- *Prečo SHViT vyhráva od nuly?* Konvolučný kmeň mu dá lokalitu + 1 hlava pozornosti sa nepreučí.

---

## Slide 4 — *Tokenization & embedding width* (`4 / 8`, 45 s)
**Povedz:**
- **Vľavo — tokenizácia (`224 vs. 288 px` a `8×8` patche):**
  - Väčšie rozlíšenie `288 px` pomohlo len **SHViT (`+1,4 p. b.`)**, ostatní ostali rovnakí.
  - Zmenšenie patchov na **`8×8`** pri `DeiT` (`784` tokenov) **zrazilo presnosť o `−11,4 p. b.` na `85,2 %`** (5,6× viac FLOPs).
  - Záver zadania: **menšie tokeny žilám nepomáhajú**, skôr sa preučujú na šum.
- **Vpravo — šírka embeddingu `d` (`128 / 256 / 512`):**
  - Rozšírenie na **`d = 512`** pridalo **`+2,1 p. b.` na `97,36 %`** a znížilo `FNMR` z `12,6 %` na `7,7 %` — **pri rovnakej GPU rýchlosti (`3,1 ms`)**.

**Pre teba:**
- *Je `224 px` vždy lepšie?* **Nie** — pre `SHViT` je lepšie `288 px`. Škodí hlavne rozsekanie na malé `8×8` patche.
- *Čo je `d = 512`?* Dĺžka výstupného vektora prsta. Viac dimenzií = ľahšie oddeliť 1 406 podobných prstov; mení sa len posledná lineárna vrstva, preto to nespomalí GPU.

---

## Slide 5 — *Clean scans & open-set threshold* (`5 / 8`, 45 s)
**Na čo ukázať prstom (3 kroky, 10 sekúnd):**
1. **Nadpis:** Berieme **2 najlepšie closed-set modely** (`ConvNeXt` a `DeiT d=512`, oba `97,4 %`) a testujeme ich v reálnom **open-sete**, kde chodia aj cudzí ľudia. Prah nastavíme na validácii a bez zmeny prenesieme na test.
2. **Hore — riadky 3–4 (veľká červená):** Pri voľnom prahu (`1 %` FMR) spoznáme `97 %` našich, ale **prejde každý tretí cudzí (`38,5 %` / `34,4 %`)** → bezpečnostne nepoužiteľné.
3. **Dole — riadky 7–8 (malá červená) a riadok 5 vs. 6:** Keď prah sprísnime 10× (`0,1 %` FMR), cudzí padnú na **`3 %`** (`97 %` zablokovaných). Našich stále spoznáme vyše `90 %` a tu **vyhráva `DeiT` (`91,7 %` vs. `90,4 %`)** *(testové `FMR ~0,06 %`, `FNMR 7,7 %` vs. `9,1 %`)*.

**Riadok po riadku (pre teba, keby si sa stratil v grafe):**
- *Hore (`1 %` FMR — voľný prah):*
  - **Riadok 1–2 (`Registered`):** naši ľudia pustení dnu — ConvNeXt `97,2 %`, DeiT `97,0 %` *(remíza)*.
  - **Riadok 3–4 (`Strangers`):** **veľká červená** = cudzí pustení omylom dnu (`38,5 %` a `34,4 %`).
- *Dole (`0,1 %` FMR — prísny prah):*
  - **Riadok 5–6 (`Registered`):** naši ľudia pustení dnu — ConvNeXt `90,4 %`, **DeiT `91,7 %`** *(DeiT vedie)*.
  - **Riadok 7–8 (`Strangers`):** **maličká červená** = cudzí pustení dnu už len `3,0 %` a `3,1 %` *(97 % zablokovaných)*.

**Prečo `1 % FMR` pustí až `~36 %` cudzích?** Cudzí prst skúšaš proti ~60 prstom v galérii — stačí jediná falošná zhoda ($1 - 0{,}99^{60} \approx 45\,\%$). *(Všetky 3 modely vrátane `SHViT Scratch` sú na **Backup 3/6**.)*

---

## Slide 6 — *Occlusion robustness* (`6 / 8`, 45 s)
**Povedz:**
- Zakrývame **`10–60 %` prsta** ako **1 veľký blok** (vľavo) alebo **5 rozptýlených štvorcov** (vpravo). Galéria aj prah ostávajú pevné.
- Pri `10 %` sú modely blízko, ale **od `25 %` vyššie jasne vedie oranžový `DeiT-Tiny`** v oboch grafoch.
- Pri **`60 %` bloku** má `DeiT` oproti `ConvNeXt` **2,2× vyšší Rank-1** (`28,4` vs. `12,8 %`) a **6,6× vyšší open-set DIR** (`17,1` vs. `2,6 %`).
- **Prečo?** Globálna pozornosť spojí nezakryté miesta a udrží skóre nad prahom; CNN skóre spadne pod prah a odmietne aj správneho človeka.
- Fialový `SHViT` vpravo padá strmšie (ostré hrany 5 štvorcov mu rušia `BatchNorm`). *Od nuly je rozdiel ešte väčší — pri 25 % bloku drží `SHViT 71 %`, kým CNN padá na `9 %`.*

---

## Slide 7 — *Attention maps & verification* (`7 / 8`, 35 s)
**Povedz (25 s):**
1. **Hore (3 fotky prsta):** Vľavo je reálny sken prsta (`MMCBNU`), vedľa neho oranžové mapy pozornosti oboch transformerov. Oranžová sedí **vo vnútri prsta na žilových líniách**, nie na okrajoch či šume.
2. **Dole (dôkaz, že mapy neklamú):** Rozmazali sme **20 % najdôležitejších oblastí** podľa mapy (**tmavomodrá**) oproti **náhodným 20 %** (**bledomodrá**) a merali sme pokles presnosti (`Rank-1 loss`).
3. **Pointa:** Pri **všetkých 3 modeloch** je tmavomodrý stĺpec **2,4× až 4,4× vyšší** než bledomodrý (`ConvNeXt 1,83 vs. 0,42`, `DeiT 0,89 vs. 0,37`, `SHViT 2,42 vs. 0,72`) → mapy naozaj ukazujú miesta, podľa ktorých sa model rozhoduje.

**Pre teba:**
- *Prečo hore nie je `ConvNeXt`?* CNN nemá attention mapy; dole v grafe má gradientnú mapu (`Grad × Input`).
- *Prečo má `DeiT` najnižší pokles (`0,89`)?* Lebo rovnako ako na Slide 6 najlepšie znáša zakrytie/rozmazanie časti prsta.
- *Prečo `blur` a nie čierne štvorce?* Ostré čierne hrany rozbijú `BatchNorm` v `SHViT` (**Backup 6/6**).

---

## Slide 8 — *Recommendations* (`8 / 8`, 25 s)
**Povedz:**
- Ktorý model zvoliť (test + benchmark na **NVIDIA A40**, `batch = 1`):
  1. **Čisté skeny a rýchlosť → `ConvNeXt-Femto` (FT):** `97,4 %`, najmenší (`4,9 M`) a najrýchlejší (`2,87 ms` GPU).
  2. **Oklúzia a prísny open-set → `DeiT-Tiny` (FT, `d=512`):** `97,4 %`, len `+0,25 ms` naviac (`3,12 ms`), ale **`6,6×` vyšší open-set DIR** pri 60 % zakrytí.
  3. **Tréning od nuly / minimum FLOPs → `SHViT-S1` (Scratch):** `96,4 %`, len `0,48 GFLOPs`, na A40 `5,27 ms` po fúzii 73 `BatchNorm` vrstiev (`−27 %`).
- Neodporúčame `DeiT-Patch8` ani `DeiT` od nuly. Všetky modely zovšeobecnili bez overfittingu (do `±0,7 p. b.` od validácie).
- **Ďakujem za pozornosť, pýtajte sa.**

---

## Ťahák na záložné slidy (otázky komisie)

- **Backup `1/6` — FLOPs vs. GPU čas:**
  - *Vľavo:* `SHViT` má najmenej FLOPs (`0,48 GF`, `0,5 GB` VRAM), `Patch8` najviac (`14,1 GF`, `4,3 GB`).
  - *Vpravo:* na A40 pri `batch=1` sa poradie **otočí** — `SHViT` je najpomalší (`5,27 ms`, brzdený množstvom malých kernelov), fúzia 73 BN mu ušetrila `27 %` (zo `7,21 ms`).
- **Backup `2/6` — Kompletná tabuľka:** všetky 9 FT konfigurácií (`224/288 px`, `d=128/256/512`, `Patch8`).
- **Backup `3/6` — Prísny prah `0,1 %`:**
  - *Vľavo:* testové `FMR` (`0,057–0,065 %`) ostalo u všetkých 3 modelov **pod červenou čiarou `0,10 %`**.
  - *Vpravo:* nižší stĺpec = lepšie; `DeiT` má najnižšie `FNMR` (`7,7 %`), `FPIR` len `3,1 %` a najvyššie `DIR` (`91,7 %`).
- **Backup `4/6` — Oklúzia od nuly & 1 blok vs. 5 kúskov:**
  - *Vľavo (od nuly, 25 % blok):* `SHViT` drží **`70,9 %`** (`61,6 %` DIR), `DeiT` `32,5 %`, **`ConvNeXt-Matched` kolabuje na `8,6 %`** (`1,2 %` DIR).
  - *Vpravo (FT, 40 %):* 1 blok (plný) vs. 5 kúskov (šrafovaný) — `DeiT` klesne len **`−2,5 p. b.`**, `ConvNeXt` `−6,4`, **`SHViT` až `−17,2 p. b.`** (ostré hrany rušia BN).
- **Backup `5/6` — Parita Val vs. Test & databázy:** žiadny overfitting (`−0,65` až `+0,73 p. b.`). `MMCBNU` najľahší (`99,5 %`), `FV-USM` najťažší (2+ týždne, JPEG, úzky 1:3). Cross-session líder: `DeiT d=512` (`97,66 %`).
- **Backup `6/6` — Kontroly & nasadenie:** `blur vs. zero` pri SHViT, `Deskewed LeeMask` vs. `SlimSAM` (`1,6` vs. `3,5 px` jitter), padding + `BF16` audit, offline Docker + **117 testov**.
