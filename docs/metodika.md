# Metodika

## Dáta a rozdelenie

Pracujeme so snímkami žíl prstov zo štyroch databáz. Používame pohľady Finger Vein Database `raw`, MMCBNU `ROIs`, FV-USM `extractedvein` a THU `FV2`. Voľba jedného pohľadu na databázu obmedzuje opakované použitie tej istej akvizície. NUPT je z tejto štúdie vylúčená, pretože konfigurácia vyžaduje spoľahlivé priradenie vzoriek k osobám. Pri protokole FV-USM ide galéria z `1st_session` a sondy z `2nd_session`; pri protokole THU ide galéria z relácie `Train` a sondy z relácie `Test`. [Konfigurácia dát](../configs/base.yaml) · [Kontroly manifestu](../src/data.py)

| Množina | Snímky v pripravenom manifeste | Osoby v pripravenom manifeste | Identity prstov v pripravenom manifeste | Snímky po filtrovaní zdroja a pohľadu |
| --- | ---: | ---: | ---: | ---: |
| Tréningová | 10 459 | 564 | 1 406 | 10 181 |
| Validačná | 3 471 | 188 | 468 | 3 394 |
| Testovacia | 3 432 | 187 | 464 | 3 349 |

Tabuľka odlišuje stav pripraveného manifestu od údajov po filtrovaní. Konkrétne počty v galérii, sondách a pároch určuje ešte protokol. Trieda modelu zodpovedá **identite prsta**. Osoba môže mať viac identít prstov. Skupinu osoby používame na delenie dát, zaraďovanie do galérie v open-set a výpočet intervalov. [Inventár dát](../experiments.md#41-data-and-protocols) · [Protokoly](../src/protocols.py)

- **Únik informácie medzi množinami.** Používame pripravené delenie podľa osoby. Kontroly zachytia prekrývajúce sa osoby, identity prstov aj rovnaké pixely medzi množinami. Manifest viaže vzorky na stabilné identity, akvizície a hashe.
- **Porovnateľné množstvo dát.** Podmnožiny 25 %, 50 % a 100 % tvoríme z tréningových osôb a stratifikujeme ich podľa databázy. Menšia podmnožina je obsiahnutá vo väčšej. Validačné protokoly sú spoločné pre všetky seedy a podiely tréningových dát.
- **Výber modelu a kalibrácia.** Validačnú časť delíme podľa osôb približne na polovicu v každej databáze. Jedna časť slúži na výber modelu, druhá na kalibráciu prahov.
- **Záverečný test.** Held-out test slúži na záverečné hodnotenie uzamknutých modelov, protokolov a prahov.

[Príprava dát](../scripts/prepare_dataset.py) · [Tvorba protokolov](../src/protocols.py) · [Predvolená štúdia](../configs/studies/finger_vein.yaml)

## Predspracovanie a výplň

Obraz prevedieme na odtiene sivej a zopakujeme ich v troch kanáloch. Pre štandardizáciu surových snímok (`only_views: [raw]`, t. j. `finger_vein_database`, zatiaľ čo už orezané ROI pohľady `MMCBNU`, `FV-USM`, `THU` zostávajú nedotknuté) je v [configs/base.yaml](../configs/base.yaml) **predvolene zapnutý Fix 1 — vyrovnaný (deskewed) vpísaný Lee ROI** (`mode: auto`, `deskew: true`, `edge_percentile: 70`, `vertical_inset: 0.01`, `horizontal_trim: 0.08`, `max_deskew_degrees: 25.0`), ktorý najprv zarovná sklon osi prsta do vodorovnej polohy a až potom oreže vnútornú žilovú oblasť bez pozadia a držiaka. Kód ďalej zachováva aj starší neotočený Lee orez (`configs/preprocessing/lee_mask.yaml`) a **Fix 2 — SHA-256 overenú offline ROI tabuľku** (`configs/preprocessing/roi_table.yaml`, `src/roi_table.py`, generovanú cez `scripts/build_roi_table.py` s backendom `sam` / SlimSAM alebo `morph` a fallbackom `deskewed_lee`). Pred zmenou rozlíšenia predvolené nastavenie (`orientation: horizontal`) otočí portrétne ROI (`FV-USM`, `THU`) o 90° proti smeru hodinových ručičiek, aby mali všetky štyri databázy zhodnú horizontálnu orientáciu prsta; pri exporte máp vysvetlenia `save_overlay()` automaticky aplikuje inverznú rotáciu (`-deskew_degrees` aj inverziu 90° horizontálneho otočenia) a premietne heatmapu späť na pôvodné súradnice snímky. Obrázok následne zmeníme na 224 × 224 alebo 288 × 288 px so zachovaním pomeru strán a vystredením. Obsah normalizujeme parametrami danej architektúry. Okolitý voľný priestor doplní **nula po normalizácii**. Binárna maska označuje plochu zmenšeného obrazu. Štandardné architektúry dostanú celé plátno a maska určuje platnú plochu pre analýzy zakrytia. [Predspracovanie](../src/preprocessing.py) · [Lee ROI](../src/lee_mask.py) · [Offline ROI tabuľka](../src/roi_table.py) · [Generátor ROI tabuľky](../scripts/build_roi_table.py) · [Audit výplne](../scripts/audit_padding.py)

Podiel výplne sa líši podľa pohľadu a zdroja. Na šiestich validačných checkpointoch sme menili iba výplň sond, pri rovnakej galérii a rovnakých prahoch. Porovnali sme aj situáciu, v ktorej sa sivá použila konzistentne pre galériu a sondy a prah sa znova kalibroval na oddelenej validačnej časti. Výsledky viedli k ponechaniu pôvodnej politiky vo všetkých fázach štúdie. [Výsledky auditu](experimenty.md#čo-sme-už-overili)

### Validačný A/B výber predspracovania (`LeeMask` a `local_norm`)

Pred spustením finálnej matice sme na disjunktných validačných protokoloch (`DeiT-Tiny ImageNet`, 60 epoch, seed 42, horizontálna orientácia) overili automatický vpísaný Lee ROI orez na surových snímkach (`finger_vein_database`) a lokálnu normalizáciu kontrastu (`local_norm`):

| Variant predspracovania (validácia, 60 epoch) | Makro Rank-1 | Makro FNMR (@1% FMR) | Makro EER | `finger_vein_database` Rank-1 | `fv_usm` Rank-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Čistý horizontálny vstup (`roi: null`, `intensity: none`)** | **97,43 %** | **3,11 %** | **2,11 %** | **98,18 %** | **93,59 %** |
| `+ local_norm` (`window=21, eps=0.03`) | 95,99 % | 4,11 % | 2,49 % | 97,26 % | 89,10 % |
| `+ LeeMask` (`only_views: [raw]`) | 95,60 % | 5,04 % | 2,68 % | 92,10 % | 91,03 % |
| `+ LeeMask + local_norm` | 92,92 % | 6,75 % | 3,31 % | 91,79 % | 88,78 % |

Prvý pilot ukázal, že pôvodný nevyrovnaný `LeeMask` mal prísny orez a vyššiu medzi-záberovú variabilitu (jitter), zatiaľ čo `local_norm` zosilňoval vysokofrekvenčný šum NIR senzora (preto ostalo `intensity: none`). Zároveň sme na validácii overili, že `SHViT-S1 ImageNet` s `batch_mixing: mixed_databases` a `backbone_lr: 0.00025` dosahuje 93,78 % Rank-1 (5,06 % FNMR, `loss = 0,0065` za 80 epoch) a `DeiT-Tiny Scratch` pri `scratch_lr: 0.0008` plynulo konverguje bez počiatočného kolapsu.

Následný ROI audit na všetkých 755 validačných snímkach `finger_vein_database` a validačné porovnanie od nuly na RTX 6000 (`runs/rtx6000-scratch-roi/`, seed 42) ukázali, že **Fix 1 (`Deskewed LeeMask`)** dosiahol 100 % úspešnosť bez fallbacku, nižší vnútro-prstový jitter než `SlimSAM` (SD výšky 1,61 vs. 3,45 px, SD stredu Y 2,70 vs. 3,51 px) a v 300-epochovom tréningu od nuly priniesol výrazné zlepšenie aj oproti pre-ROI základni: `SHViT-S1` dosiahol **95,83 % makro Rank-1**, **2,46 % makro FNMR (@1% FMR)** a **1,97 % makro EER** (`finger_vein_database` 95,71 %, `thu` 0,00 % FNMR) a `DeiT-Tiny` **81,00 % makro Rank-1** a **13,86 % makro FNMR** (`finger_vein_database` 85,53 %). *(V RTX 6000 behu mal `ConvNeXt` chybný ručný override `amp_dtype: float16` namiesto predvoleného `bfloat16`/FP32, takže porovnanie od nuly na RTX 6000 opierame o zdravé behy `DeiT-Tiny` a `SHViT-S1`; hlavná štúdia používa predvolené `bfloat16` pre oba ConvNeXt modely.)* Na základe týchto výsledkov sme **Fix 1 (`Deskewed LeeMask`) zapli ako predvolený ROI režim v [configs/base.yaml](../configs/base.yaml)**; pre porovnanie bez ROI možno kedykoľvek použiť `preprocessing.roi: null` a existujúce checkpointy si zachovávajú vlastnú zmrazenú konfiguráciu predspracovania.

## Tréning a výber checkpointu

| Prvok | Nastavenie a dôvod |
| --- | --- |
| Inicializácia | Náhodná inicializácia od nuly (so stochastickou hĺbkou `scratch_drop_path_rate: 0.1` pri podporovaných architektúrach DeiT a ConvNeXt) a doladenie verejných ImageNet-1k váh. Revízie checkpointov sú pripnuté v YAML. Porovnanie ukáže, či prenos z inej domény pomáha najmä pri menšej tréningovej sade. |
| Dávka P × K | Cieľ je 16 identít prstov po 4 akvizície. Predvolený sampler (`batch_mixing: mixed_databases`) premiešava všetky štyri databázy v každej dávke (stratifikovane), čím stabilizuje priebežné štatistiky vrstiev `BatchNorm` pri modeli `SHViT-S1` a zachováva tvrdé negatívne páry pre triplet loss. |
| Stratová funkcia | Predvolene Cross-entropy + Batch-hard triplet loss (`margin: 0.2`, `triplet_weight: 1.0`) s lineárnym nábehom tripletovej váhy počas prvých 15 epoch (`triplet_warmup_epochs: 15`), aby sa predišlo počiatočnému kolapsu ViT od nuly. Voliteľne podporujeme aj aditívnu uhlovú maržu ArcFace (`configs/training/arcface.yaml`). |
| Optimalizácia | AdamW, weight decay 0,05 s vylúčením 1D parametrov, biasov, normalizačných vrstiev a tokenov (`no_weight_decay_1d: true`) a clipping normy gradientu na 1,0. Predvolené LR sú `0,0008` od nuly, `0,0001` pre doladený backbone (`0,00025` pre `SHViT-S1`, ktorého 73 Conv+BN vrstiev sa adaptuje pomalšie) a `0,0005` pre hlavu. Po 10 epochách warmupu nasleduje kosínusový pokles s dnom `min_lr_ratio: 0.01`; k dispozícii je aj dynamický `ReduceLROnPlateau` (`configs/training/plateau.yaml`) a validačný tuner LR (`scripts/tune_lr.py`, Optuna alebo mriežka). |
| Augmentácia | Len na tréningu používame miernu rotáciu (±5°), posun (±5 %) a zmenu jasu (±5 %), ktoré sa v pilotných testoch ukázali stabilné aj pre tréning ViT od nuly. Validácia a inferencia sú deterministické. |
| Dĺžka a presnosť | Predvolený plán má 300 epoch a validáciu po každej epoche (zaznamenávame `FNMR`, dosiahnuté `FMR`, `EER` aj `Rank-1`). Pri podporovanom CUDA hardvéri používame FP16 pre DeiT a SHViT a BF16 pre oba ConvNeXt varianty. Staršie GPU bez natívnej podpory BF16 prejdú pri ConvNeXt na FP32. |
| Výber checkpointu | Vyberáme najnižšie makro FNMR na validačnej časti určenej na výber. Pri zhode rozhoduje vyšší closed-set rank-1. Prah pre tento výber odhadujeme zo samostatného kalibračného súboru. |
| Obnovenie | `latest.pt` drží váhy, optimizér, plán LR, generátory a stav samplera. Pokračovanie overí zhodu kódu, prostredia, dát a nastavení. `best.pt` sa používa na vyhodnotenie a inferenciu. |

[Tréningová konfigurácia](../configs/base.yaml) · [Loss](../src/losses.py) · [Tréningová slučka](../src/training.py) · [Tuner LR](../scripts/tune_lr.py) · [Checkpointy](../src/checkpoints.py)

## Protokoly, kalibrácia a metriky

1. Z dostupných akvizícií vytvoríme v každej databáze galériu s jednou vhodnou akvizíciou pre každú zaradenú identitu prsta. Galéria a sondy používajú odlišné akvizície.
2. **Closed-set** podáva sondy zapísaných identít. **Open-set** zapisuje približne dve tretiny oprávnených osôb a časť sond pochádza od nezapísaných osôb.
3. Sonda sa porovná s galériou kosínusovou podobnosťou. Pri zhode skóre je poradie deterministické. Rozhodnutie používa pravidlo `skóre ≥ prah`.
4. Na disjunktnej kalibračnej časti zvolíme hlavný prah pre každý checkpoint a databázu pri cieľovej párovej FMR 1 % a doplnkový prísnejší pracovný bod pri FMR 0,1 % (`extra_target_fmrs: [0.001]`). Konečný počet párov a zhodné skóre ovplyvňujú dosiahnuteľnú FMR (podrobné štatistické zdôvodnenie vrátane *Rule of 30* na databáze `thu` je v [Voľbe prahu FMR](fmr.md)). Preto uvádzame skutočné hodnoty a počty pokusov.
5. Rovnaké kalibrované prahy aplikujeme na clean, oklúziu alebo finálny test v príslušnej databáze. Kontroly zväzujú kalibráciu s checkpointom a protokolom.

| Metrika | Čo meria |
| --- | --- |
| FMR / FNMR | Podiel chybne prijatých párov rôznych identít a podiel chybne odmietnutých párov tej istej identity. Obe hodnoty uvádzame pri zafixovanom prahu (hlavný bod FMR 1 % aj doplnkový bod FMR 0,1 % v `operating-points.csv`). |
| Rank-1 / rank-5 / CMC | Či je správna identita prvá, medzi prvými piatimi alebo v prvých k kandidátoch. Poradie vychádza zo skóre. |
| DIR / FPIR a krivka FPIR–DIR | Podiel správne identifikovaných a prijatých známych sond a podiel neznámych sond nesprávne prijatých do galérie; pre open-set navyše ukladáme úplnú krivku DIR vs. FPIR a hodnoty `dir_at_fpir_05` / `dir_at_fpir_01`. |
| EER / ROC / DET | Doplnkové párové metriky opisujúce správanie pri rôznych prahoch. |

Výsledky uvádzame po databázach a ako makropriemer s rovnakou váhou pre každú databázu. Intervaly neistoty počítame bootstrapom po osobách, 100 opakovaní na validácii a 200 na finálnom teste. Porovnania kombinácií uvádzame po seedoch a ako priemer so smerodajnou odchýlkou. Tri seedy a konečný počet nezávislých osôb obmedzujú silu záverov. [Protokoly](../src/protocols.py) · [Hodnotenie](../src/evaluation.py) · [Štatistika](../src/statistics.py)

## Oklúzia

Zakryjeme 10 %, 25 %, 40 % a 60 % obsahu sondy. Použijeme jeden súvislý blok alebo päť rozptýlených obdĺžnikov a päť reprodukovateľných umiestnení pre každú kombináciu. Každý vybraný beh a protokol má osem kombinácií typu a intenzity a spolu 40 hodnotení zakrytia. Zakryté pixely nahradíme nulou po normalizácii. Počítame iba pixely masky obsahu, pre každý variant ukladáme skutočnú dosiahnutú plochu a rozdiel metrík oproti čistej sonde. Maska prípadného samostatného experimentu výlučne na popredí prsta by mala vlastný menovateľ. [Maskovanie](../src/occlusion.py) · [Vyhodnotenie oklúzie](../src/evaluation.py)

## Interpretácia a overenie máp

- **DeiT** používa attention rollout z CLS, ktorý kombinuje pozornosť cez bloky. **SHViT** používa priemernú prichádzajúcu pozornosť dostupných vrstiev. **ConvNeXt** používa pozitívny gradient × vstup voči kosínusovému skóre najbližšej čistej položky galérie. Význam metód interpretujeme samostatne.
- Pre zakrytie zoberieme rovnaký počet pixelov, zodpovedajúci 20 % obsahu. Porovnávame najvyššie a najnižšie hodnotené oblasti a päť náhodných výberov. Poradie rátame na spoločnej mriežke 14 × 14. Každý výber skúšame s nulovou výplňou aj rozmazaním obmedzeným na obsah snímky.
- Znovu spočítame embedding a zmeriame zmenu skóre pôvodného kandidáta aj zmenu rozpoznávania. Väčší pokles pri zakrytí najvyššie hodnotených oblastí podporí ich význam. Vizuálne posúdime, či zvýraznenie sleduje žilové línie a vetvenia, alebo sa sústreďuje pri okrajoch a v pásikoch výplne. Kompletné kvantitatívne výsledky z validácie aj finálneho testu sú v [vysledky-validacie.md](vysledky-validacie.md#mapy-pozornosti-a-atribúcie) a [vysledky-testu.md](vysledky-testu.md#overenie-máp-pozornosti-a-atribúcií-na-held-out-teste-9-checkpointov). [Mapy vysvetlenia](../src/explain.py) · [Test mazania](../src/explanation_evaluation.py) · [Miura a kol., extrakcia vzorov žíl prsta](https://doi.org/10.1007/s00138-004-0149-2)
