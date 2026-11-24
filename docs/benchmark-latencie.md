# 2. Benchmark latencie a pamäte

MetaCentrum, 24. 11. 2026. PBS job `25931615.pbs-m1.metacentrum.cz` zmeral **36 checkpointov** v **12 nastaveniach**. Krátka skúška prešla pri všetkých štyroch architektúrach pred spustením ostrého merania. Celý PBS job vrátane pilotu a zápisu skončil s kódom 0 za 4 minúty a 37 sekúnd.

## Podmienky merania

- Jeden akcelerátor **NVIDIA GeForce RTX 2080 Ti** (11,0 GiB), ovládač 610.57.04, CPU Intel(R) Xeon(R) Silver 4216 CPU @ 2.10GHz. PyTorch 2.14.1+cu130, CUDA 13.0.
- FP32 s vypnutým TF32, štyri CPU vlákna, batch 1 a jedna súkromná validačná sonda z FV‑USM. Sonda bola vybraná podľa najmenšieho stabilného kľúča v uzavretom validačnom protokole a načítaná zo scratchu.
- 30 zahrievacích a 200 meraných opakovaní pre každý meraný úsek. GPU sa synchronizovalo pred a po každom meraní. Každý checkpoint sa načítal v samostatnom procese.
- Kohorta zahŕňa všetky konfigurácie s plnými tréningovými dátami a všetky tri seedy. Porovnanie architektúr pri 224 px a 256 rozmeroch použilo zhodné vstupné nastavenia. Rozlíšenie a šírka embeddingu majú vlastné riadky.

## Latencia, pamäť a validačná kvalita

Latencie sú v ms. Polia s dvoma hodnotami uvádzajú medián a p95 v tomto poradí. Každá hodnota je mediánom z troch samostatných meraní po seedoch. p95 sa v každom behu počíta metódou najbližšieho poradia. Výsledky rozpoznávania sú makropriemery zo štyroch databáz a priemer cez tri seedy.

| Model | Inicializácia | px / dim. | Samotný embedding | Od obrázka po embedding | Špička VRAM (MiB) | Rank‑1 | DIR | FPIR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Femto | ImageNet | 224 / 256 | 3,572 / 3,654 | 4,734 / 4,954 | 35,6 | 96,87 % | 96,09 % | 21,07 % |
| ConvNeXt-Femto | ImageNet | 288 / 256 | 3,638 / 3,683 | 4,961 / 5,214 | 40,1 | 97,44 % | 96,74 % | 20,37 % |
| ConvNeXt-Femto | Od nuly | 224 / 256 | 3,592 / 3,641 | 4,714 / 4,782 | 35,6 | 82,32 % | 83,47 % | 29,54 % |
| ConvNeXt Matched | Od nuly | 224 / 256 | 3,529 / 3,595 | 4,646 / 4,691 | 38,9 | 80,49 % | 79,63 % | 27,18 % |
| DeiT-Tiny | ImageNet | 224 / 128 | 4,074 / 4,131 | 5,221 / 5,376 | 32,3 | 95,70 % | 95,84 % | 25,06 % |
| DeiT-Tiny | ImageNet | 224 / 256 | 4,099 / 4,143 | 5,237 / 5,408 | 33,1 | 96,97 % | 96,81 % | 21,50 % |
| DeiT-Tiny | ImageNet | 224 / 512 | 4,048 / 4,113 | 5,220 / 5,359 | 34,7 | 97,27 % | 96,80 % | 18,25 % |
| DeiT-Tiny | ImageNet | 288 / 256 | 4,121 / 4,167 | 5,455 / 5,515 | 34,6 | 96,90 % | 96,70 % | 18,20 % |
| DeiT-Tiny | Od nuly | 224 / 256 | 4,053 / 4,104 | 5,215 / 5,417 | 33,1 | 52,87 % | 46,11 % | 24,03 % |
| SHViT-S1 | ImageNet | 224 / 256 | 9,329 / 9,545 | 10,605 / 10,778 | 35,1 | 77,52 % | 71,02 % | 24,32 % |
| SHViT-S1 | ImageNet | 288 / 256 | 9,418 / 9,592 | 10,848 / 10,918 | 36,5 | 73,87 % | 68,29 % | 26,34 % |
| SHViT-S1 | Od nuly | 224 / 256 | 9,394 / 9,524 | 10,651 / 11,185 | 35,1 | 84,81 % | 80,68 % | 19,26 % |

Samotný embedding sa meral so vstupným tensorom už na GPU. Celková latencia zahŕňa otvorenie obrázka, predspracovanie, prenos a výpočet embeddingu na GPU.
Špička VRAM je maximum z troch meraní alokovanej pamäte PyTorch pri výpočte embeddingu. Zahŕňa alokácie načítaného checkpointu vrátane klasifikačnej hlavy a zahrievacích behov pred profilovaním FLOPs.

## Parametre, výpočet a náklady tréningu

Parametre extraktora zahŕňajú backbone a projekciu embeddingu. FLOPs sú operácie zachytené profilovačom PyTorch počas jedného normalizovaného výpočtu embeddingu. Tréningový čas je medián súčtu časov tréningových slučiek 200 epoch zo záznamov checkpointov. Tréningové behy využívali rôzne GPU a režimy presnosti.

| Model | Inicializácia | px / dim. | Parametre extraktora (mil.) | GFLOPs | Príprava (ms) | Prenos (ms) | Rezervovaná VRAM (MiB) | RSS procesu (MiB) | Tréning (h) | Tréningové VRAM (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Femto | ImageNet | 224 / 256 | 4,932 | 1,559 | 0,841 | 0,211 | 54,0 | 1061,2 | 1,27 | 1,44 |
| ConvNeXt-Femto | ImageNet | 288 / 256 | 4,932 | 2,576 | 0,910 | 0,342 | 56,0 | 1046,6 | 2,48 | 2,34 |
| ConvNeXt-Femto | Od nuly | 224 / 256 | 4,932 | 1,559 | 0,841 | 0,211 | 54,0 | 1061,2 | 1,37 | 1,44 |
| ConvNeXt Matched | Od nuly | 224 / 256 | 5,767 | 1,822 | 0,835 | 0,211 | 56,0 | 1071,0 | 1,22 | 1,56 |
| DeiT-Tiny | ImageNet | 224 / 128 | 5,550 | 2,507 | 0,798 | 0,211 | 46,0 | 947,3 | 2,02 | 1,17 |
| DeiT-Tiny | ImageNet | 224 / 256 | 5,574 | 2,507 | 0,804 | 0,211 | 46,0 | 949,4 | 1,81 | 1,19 |
| DeiT-Tiny | ImageNet | 224 / 512 | 5,624 | 2,507 | 0,799 | 0,211 | 46,0 | 951,8 | 1,46 | 1,20 |
| DeiT-Tiny | ImageNet | 288 / 256 | 5,574 | 4,520 | 0,859 | 0,340 | 46,0 | 956,0 | 1,88 | 1,89 |
| DeiT-Tiny | Od nuly | 224 / 256 | 5,574 | 2,507 | 0,800 | 0,210 | 46,0 | 949,7 | 1,23 | 1,19 |
| SHViT-S1 | ImageNet | 224 / 256 | 6,092 | 0,482 | 0,798 | 0,211 | 46,0 | 1043,5 | 1,58 | 0,50 |
| SHViT-S1 | ImageNet | 288 / 256 | 6,092 | 0,788 | 0,877 | 0,340 | 46,0 | 1150,0 | 2,43 | 0,80 |
| SHViT-S1 | Od nuly | 224 / 256 | 6,092 | 0,482 | 0,822 | 0,211 | 46,0 | 1043,5 | 1,63 | 0,55 |

Rezervovaná VRAM uvádza maximum alokátora PyTorch z troch behov. RSS je medián maxima hostiteľskej pamäte procesu od štartu po meranie embeddingu. Tréningová VRAM je medián maxím z jednotlivých behov.

## Porovnanie pri rovnakom rozlíšení

Pri 224 px, 256 rozmeroch a inicializácii z ImageNetu mal najnižšiu celkovú latenciu **ConvNeXt-Femto** (4,734 ms) s rank‑1 96,87 %. Najvyšší rank‑1 v tejto skupine mal **DeiT-Tiny** (96,97 %).

Predtrénovaný ConvNeXt pri 288 px získal oproti 224 px približne **0,57 p. b. rank‑1** pri zvýšení celkovej latencie o **0,23 ms**. Pri DeiT rozšírenie embeddingu z 256 na 512 znížilo FPIR z 21,50 % na 18,25 % pri podobnej celkovej latencii a zvýšilo alokovanú VRAM o 1,6 MiB.

SHViT mal pri 224 px najnižší nameraný počet FLOPs (0,482 GFLOPs) a najvyššiu latenciu z predtrénovaných variantov (10,605 ms). Latencia a počet operácií tu dávajú odlišné poradie.

## Artefakty

Jednotlivé merania sú uložené v adresároch checkpointov ako `latency-*.json`. Výber kohorty, PBS výstup, štyri skúšobné merania a agregovaný JSON sú na MetaCentre pod `runs/studies/finger-vein/queue/benchmark-20261124/`. [Výsledky validácie](vysledky-validacie.md) · [Plán](../plan.md#17-remaining-metacentrum-jobs)

Pôvodná skúška na L40S ukázala približne minútovú réžiu pri každom novom spustení Pythonu. Po úspešnej skúške rýchlejšieho spúšťača sme pôvodný job ukončili. Finálna séria na RTX 2080 Ti načítala knižnice v rodičovskom procese a každý checkpoint zmerala v samostatnom procese.
