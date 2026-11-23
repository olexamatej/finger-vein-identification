# Metodika

## Dáta a rozdelenie

Pracujeme so snímkami žíl prstov zo štyroch databáz. Používame pohľady Finger Vein Database `raw`, MMCBNU `ROIs`, FV-USM `extractedvein` a THU `FV2`. Voľba jedného pohľadu na databázu obmedzuje opakované použitie tej istej akvizície. NUPT je z tejto štúdie vylúčená, pretože konfigurácia vyžaduje spoľahlivé priradenie vzoriek k osobám. Pri protokole FV-USM ide galéria z prvej a sondy z druhej snímacej relácie. [Konfigurácia dát](../configs/base.yaml) · [Kontroly manifestu](../src/data.py)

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

Obraz prevedieme na odtiene sivej a zopakujeme ich v troch kanáloch. Obrázok zmeníme na 224 × 224 alebo 288 × 288 px so zachovaním pomeru strán a vystredením. Obsah normalizujeme parametrami danej architektúry. Okolitý voľný priestor doplní **nula po normalizácii**. Binárna maska označuje plochu zmenšeného obrazu. Štandardné architektúry dostanú celé plátno a maska určuje platnú plochu pre analýzy zakrytia. [Predspracovanie](../src/preprocessing.py) · [Audit výplne](../scripts/audit_padding.py)

Podiel výplne sa líši podľa pohľadu a zdroja. Na šiestich validačných checkpointoch sme menili iba výplň sond, pri rovnakej galérii a rovnakých prahoch. Porovnali sme aj situáciu, v ktorej sa sivá použila konzistentne pre galériu a sondy a prah sa znova kalibroval na oddelenej validačnej časti. Výsledky viedli k ponechaniu pôvodnej politiky vo všetkých fázach štúdie. [Výsledky auditu](experimenty.md#čo-sme-už-overili)

## Tréning a výber checkpointu

| Prvok | Nastavenie a dôvod |
| --- | --- |
| Inicializácia | Náhodná inicializácia od nuly a doladenie verejných ImageNet-1k váh. Revízie checkpointov sú pripnuté v YAML. Porovnanie ukáže, či prenos z inej domény pomáha najmä pri menšej tréningovej sade. |
| Dávka P × K | Cieľ je 16 identít prstov po 4 akvizície. Sampler skladá dávku z jednej databázy, strieda databázy a zohľadňuje dostupnosť identít a akvizícií. Vďaka viacerým vzorkám jednej triedy vzniknú pozitívne aj negatívne páry pre triplet loss. |
| Stratová funkcia | Cross-entropy učí klasifikátor rozlišovať tréningové identity. Batch-hard triplet loss na normalizovanom embeddingu vyberie najvzdialenejší pozitívny a najbližší negatívny príklad v dávke. Margin je 0,2 a váha tripletovej časti 1,0. |
| Optimalizácia | AdamW, weight decay 0,05 a clipping normy gradientu na 1,0. LR je 0,0003 pre tréning od nuly a pre nové hlavy. Doladený backbone používa 0,00003. Po 5 epochách warmupu nasleduje kosínusový pokles. |
| Augmentácia | Len na tréningu používame miernu rotáciu, posun a zmenu jasu. Validácia a inferencia sú deterministické. |
| Dĺžka a presnosť | Plná štúdia má 200 epoch a validáciu po každej epoche. Pri podporovanom CUDA hardvéri používame FP16 pre DeiT a SHViT a BF16 pre oba ConvNeXt varianty. Staršie GPU bez natívnej podpory BF16 prejdú pri ConvNeXt na FP32. |
| Výber checkpointu | Vyberáme najnižšie makro FNMR na validačnej časti určenej na výber. Pri zhode rozhoduje vyšší closed-set rank-1. Prah pre tento výber odhadujeme zo samostatného kalibračného súboru. |
| Obnovenie | `latest.pt` drží váhy, optimizér, plán LR, generátory a stav samplera. Pokračovanie overí zhodu kódu, prostredia, dát a nastavení. `best.pt` sa používa na vyhodnotenie a inferenciu. |

[Tréningová konfigurácia](../configs/base.yaml) · [Loss](../src/losses.py) · [Tréningová slučka](../src/training.py) · [Checkpointy](../src/checkpoints.py)

## Protokoly, kalibrácia a metriky

1. Z dostupných akvizícií vytvoríme v každej databáze galériu s jednou vhodnou akvizíciou pre každú zaradenú identitu prsta. Galéria a sondy používajú odlišné akvizície.
2. **Closed-set** podáva sondy zapísaných identít. **Open-set** zapisuje približne dve tretiny oprávnených osôb a časť sond pochádza od nezapísaných osôb.
3. Sonda sa porovná s galériou kosínusovou podobnosťou. Pri zhode skóre je poradie deterministické. Rozhodnutie používa pravidlo `skóre ≥ prah`.
4. Na disjunktnej kalibračnej časti zvolíme prah pre každý checkpoint a databázu pri cieľovej párovej FMR 1 %. Konečný počet párov a zhodné skóre ovplyvňujú dosiahnuteľnú FMR. Preto uvádzame skutočné hodnoty a počty pokusov.
5. Rovnaký kalibrovaný prah aplikujeme na clean, oklúziu alebo finálny test v príslušnej databáze. Kontroly zväzujú kalibráciu s checkpointom a protokolom.

| Metrika | Čo meria |
| --- | --- |
| FMR / FNMR | Podiel chybne prijatých párov rôznych identít a podiel chybne odmietnutých párov tej istej identity. Obe hodnoty uvádzame pri zafixovanom prahu. |
| Rank-1 / rank-5 / CMC | Či je správna identita prvá, medzi prvými piatimi alebo v prvých k kandidátoch. Poradie vychádza zo skóre. |
| DIR / FPIR | Podiel správne identifikovaných a prijatých známych sond a podiel neznámych sond nesprávne prijatých do galérie. |
| EER / ROC / DET | Doplnkové párové metriky opisujúce správanie pri rôznych prahoch. |

Výsledky uvádzame po databázach a ako makropriemer s rovnakou váhou pre každú databázu. Intervaly neistoty počítame bootstrapom po osobách, 100 opakovaní na validácii a 200 na finálnom teste. Porovnania kombinácií uvádzame po seedoch a ako priemer so smerodajnou odchýlkou. Tri seedy a konečný počet nezávislých osôb obmedzujú silu záverov. [Protokoly](../src/protocols.py) · [Hodnotenie](../src/evaluation.py) · [Štatistika](../src/statistics.py)

## Oklúzia

Zakryjeme 10 %, 25 %, 40 % a 60 % obsahu sondy. Použijeme jeden súvislý blok alebo päť rozptýlených obdĺžnikov a päť reprodukovateľných umiestnení pre každú kombináciu. Každý vybraný beh a protokol má osem kombinácií typu a intenzity a spolu 40 hodnotení zakrytia. Zakryté pixely nahradíme nulou po normalizácii. Počítame iba pixely masky obsahu, pre každý variant ukladáme skutočnú dosiahnutú plochu a rozdiel metrík oproti čistej sonde. Maska prípadného samostatného experimentu výlučne na popredí prsta by mala vlastný menovateľ. [Maskovanie](../src/occlusion.py) · [Vyhodnotenie oklúzie](../src/evaluation.py)

## Interpretácia a overenie máp

- **DeiT** používa attention rollout z CLS, ktorý kombinuje pozornosť cez bloky. **SHViT** používa priemernú prichádzajúcu pozornosť dostupných vrstiev. **ConvNeXt** používa pozitívny gradient × vstup voči kosínusovému skóre najbližšej čistej položky galérie. Význam metód interpretujeme samostatne.
- Pre zakrytie zoberieme rovnaký počet pixelov, zodpovedajúci 20 % obsahu. Porovnávame najvyššie a najnižšie hodnotené oblasti a päť náhodných výberov. Poradie rátame na spoločnej mriežke 14 × 14. Každý výber skúšame s nulovou výplňou aj rozmazaním obmedzeným na obsah snímky.
- Znovu spočítame embedding a zmeriame zmenu skóre pôvodného kandidáta aj zmenu rozpoznávania. Väčší pokles pri zakrytí najvyššie hodnotených oblastí podporí ich význam. Vizuálne posúdime, či zvýraznenie sleduje žilové línie a vetvenia, alebo sa sústreďuje pri okrajoch a v pásikoch výplne. Ide o interpretáciu máp, ktorú doplníme po vyhodnotení. [Mapy vysvetlenia](../src/explain.py) · [Test mazania](../src/explanation_evaluation.py) · [Miura a kol., extrakcia vzorov žíl prsta](https://doi.org/10.1007/s00138-004-0149-2)
