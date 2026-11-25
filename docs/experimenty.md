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

Ide o 18 konfigurácií pre oklúziu a 9 pre overenie máp. Každá vybraná konfigurácia sa hodnotí v closed-set aj open-set. Čisté hodnotenie je spoločné pre všetkých 78 formálnych variantov. [Výber analýz](../configs/studies/finger_vein.yaml) · [Detaily mriežok](metodika.md#oklúzia)

Priebeh a výsledky formálnej validačnej fázy sú evidované v samostatnom dokumente. [Validácia, oklúzie a mapy pozornosti](vysledky-validacie.md)

Na jednom GPU sme zmerali latenciu a pamäť všetkých 36 checkpointov s plnými tréningovými dátami. Tabuľky spájajú výpočtové náklady s validačnou kvalitou pri jednotlivých architektúrach, rozlíšeniach a šírkach embeddingu. [Benchmark latencie a pamäte](benchmark-latencie.md)

Pred finálnym testom sme uzamkli 78 checkpointov a 46 párových porovnaní. Referencie pre architektúry používajú 224 px a 256 rozmerov. Preferovaná validačná šírka predtrénovaného DeiT je 512. [Validačné rozhodnutia a manifesty](porovnania-validacia.md)

Finálny test aj generovanie tabuliek a grafov na MetaCentre prešli. Výsledky pokrývajú obe testovacie schémy pre všetkých 78 checkpointov. [Overenie a umiestnenie reportu](priprava-finalneho-testu.md#overenie-po-dokončení)

### Voliteľné experimenty

- Subdivízia DeiT má náhodný a pozornosťou riadený variant, každý s troma seedmi. Oba prešli krátkym GPU pilotom. Voliteľný plán rozširuje základné DeiT porovnanie o šesť tréningov (81 pripravených behov pred výberom šírky). [Voliteľný plán](../configs/studies/finger_vein_subdivision.yaml)
- DeiT patch-8 (224 px, 784 tokenov) je zaradený priamo v hlavnom pláne (`tokenization` v `configs/studies/finger_vein.yaml`) pre čisté porovnanie veľkosti patchu pri pevnom rozlíšení. [Ablácia patch-8](../configs/ablations/deit_patch8.yaml)
- Pripravené sú aj samostatné nastavenia pre automatický vpísaný Lee ROI orez na surových snímkach (`configs/preprocessing/lee_mask.yaml`), dynamický LR (`configs/training/plateau.yaml`), stratovú funkciu ArcFace (`configs/training/arcface.yaml`), validačný tuner LR (`scripts/tune_lr.py`), vypnutie augmentácie, prácu len s FV-USM a krátke overenie preučenia. [Konfigurácie](../configs/) · [Inventár voliteľných behov](../experiments.md#7-optional-and-auxiliary-experiments)

## Čo sme už overili

| Overenie | Skutočný rozsah a pozorovanie |
| --- | --- |
| Lokálne testy | Posledný úplný overený beh prešiel 110 z 110 testov. Pokrývajú delenie, protokoly, vzorkovanie, konštrukciu a gradienty modelov pri oboch rozlíšeniach, kalibráciu, closed/open rozhodovanie, maskovanie, obnovu tréningu, reporty a PBS limity. [Testy](../tests/) |
| Krátke GPU tréningy | 108 z 108 na reálnych dátach na NVIDIA A40 a L40S. Každý mal najviac 24 dávok, validáciu a overené čítanie checkpointu. Skúšalo sa všetkých 72 z prvého plánu, 24 možných kombinácií šírky pred výberom víťaza a 12 voliteľných DeiT variantov. |
| Stabilita presnosti | ConvNeXt-Femto od nuly pôvodne v FP16 preskočil všetkých 23 krokov prvej epochy. Diagnostika našla pretečenie gradientu v prvej konvolúcii. Po prechode na BF16 u oboch ConvNeXt variantov prešlo všetkých 30 BF16 pilotných behov bez preskočeného kroku. V celej matici 108 pilotov nastalo 160 preskočení v FP16 a každý pilot sa dokončil. [Výber presnosti](../src/training.py) |
| Audit výplne | Geometria 3 394 validačných snímok pri 224 aj 288 px. Priemerný podiel výplne sa podľa databázy pohyboval medzi 25 % a 66,7 %. Pri zmene výplne iba na sondách klesol makro rank-1 na šiestich checkpointoch o 1,1 až 41,3 percentuálneho bodu podľa variantu. Konzistentná sivá výplň s vlastnou kalibráciou znížila rank-1 v piatich zo šiestich porovnaní. Preto používame nulu po normalizácii vo všetkých fázach. |
| Masky oklúzie a mazania | Kontroly zahŕňali 7 040 umiestnení obdĺžnikov a 1 232 oblastí mazania. Zásahy zostali v obsahu. Najväčšia odchýlka plánovanej plochy pri obdĺžnikoch bola približne 0,24 percentuálneho bodu. Audit ukázal, že časť pozornosti alebo atribúcie môže ležať aj vo výplni. [Implementácia auditu](../src/padding_audit.py) |
| Prevádzka na MetaCentre | Overili sme checkpointový reštart, CUDA, použitie rovnakých dát zo scratch úložiska a zámky medzi uzlami. Krátky test DeiT a ConvNeXt na jednej A40 pri 25 % dát dosiahol približne 1,88× vyššiu priepustnosť dvojice. Ide o tréningové meranie dvoch konkrétnych konfigurácií. [Postup na MetaCentre](../jobs/README.md) |

Surové auditné a pilotné artefakty sú v súkromných adresároch `runs/variant-smoke-108` a `runs/study-preflight-SJzjaE`. Krátke behy dokladajú spustiteľnosť a numerickú stabilitu v testovanom rozsahu. Porovnanie architektúr sa bude opierať o dokončené formálne behy s 200 epochami.

### Stav formálneho tréningu

Snímka z **23. 11. 2026 o 19:29 CET**. MetaCentrum prijalo 63 GPU jobov pre prvých 72 behov. Dva GPU joby bežali a tri tréningy už mali uloženú históriu aj W&B záznam. Hotových 200-epochových checkpointov a finálnych testovacích výsledkov bolo v tejto snímke 0. Jeden CPU job vykoná výber na základe 12 potrebných validácií. Ďalších 6 GPU jobov čaká na jeho výsledok. Najdlhší pridelený limit jobu je 14 hodín. Pre aktuálny stav použiť PBS a artefakty štúdie.

## Čím doplniť finálnu dokumentáciu

| Výstup | Obsah |
| --- | --- |
| Porovnanie architektúr | Pri rovnakej inicializácii, podiele dát, rozlíšení a seede uviesť počty parametrov a closed/open výsledky. Osobitne uviesť porovnanie od nuly so širšou CNN. |
| Predtrénovanie a veľkosť dát | Grafy metrík pre 25 %, 50 % a 100 %. Zobraziť seedy aj súhrn. Odpovedať, či sa prínos ImageNet váh mení s množstvom dát. |
| Rozlíšenie a šírka | Tabuľka 224/288 px pri zhodnej ImageNet inicializácii, plnej sade a rovnakých seedoch. Tabuľka 128/256/512 pre víťaznú dvojicu. Pri rozlíšení uviesť súbeh jemnejšej vstupnej reprezentácie a zmeny počtu tokenov. |
| Oklúzia | Pre typ a intenzitu uviesť priemerný pokles oproti čistej sonde, variabilitu umiestnení a dosiahnuté percentá. |
| Interpretácia | Pridať povolené príklady máp a výsledky mazania top/bottom/random. Vyhodnotiť priebeh žilovej kresby, okraje a výplň. |
| Kalibrácia a finálny test | Pre každú databázu uviesť prah, počet pravých a nepravých párov, skutočné FMR a FNMR a open-set DIR/FPIR. Priložiť makropriemery a intervaly. |
| Meranie nákladov | Hotové meranie mediánu a p95 latencie, špičky pamäte, parametrov a FLOPs pri zhodnom hardvéri aj postupe. [Namerané hodnoty](benchmark-latencie.md) |
| Odporúčanie | Zdôvodniť, kedy zisk v rozpoznávaní alebo odolnosti vyváži latenciu a pamäť transformera. Uviesť podmienky, pri ktorých CNN dosiahla podobnú kvalitu s menšími nákladmi, ak to výsledky potvrdia. |

Na záver k číslam doplníme skupinu, z ktorej pochádzajú, dátovú množinu, seed, checkpoint a hardvérovú konfiguráciu. Tým zostane jasné, čo sa dá priamo porovnávať. [Generátor reportov](../src/reporting.py) · [Kroky reprodukcie](reprodukovatelnost.md)
