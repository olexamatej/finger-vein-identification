# Vybrané modely

Základ porovnania tvoria dva transformery s odlišnou organizáciou pozornosti a jedna čisto konvolučná rodina. Všetky spracujú rovnakú modalitu a vracajú embedding rovnakej šírky. [Implementácia modelov](../src/models.py)

| Model | Ako spracúva obraz | Čo ním overujeme | Parametre extraktora pri d = 256 |
| --- | --- | --- | ---: |
| **DeiT-Tiny** | Rozdelí obraz na neprekrývajúce sa patche 16 × 16 px. Pridá pozičné embeddingy a token CLS. Používa 12 blokov s troma hlavami pozornosti. Projekčná hlava dostane reprezentáciu CLS so šírkou 192. | Referenčný ViT s jednotnou mriežkou tokenov a globálnym spracovaním. Pozornosť môže prepájať vzdialené časti žilovej kresby. | 5 574 208 |
| **SHViT-S1** | Začína konvolučným spracovaním s väčším krokom. Priestorové reprezentácie prechádzajú troma stupňami. V neskorších stupňoch jedna hlava pozornosti spracúva časť kanálov a bloky využívajú aj lokálne konvolúcie. Konečná šírka reprezentácie je 320. | Novší, pamäťovo úsporne navrhnutý transformer s hierarchickou reprezentáciou. Jeho reálny prínos v biometrickej úlohe zmeriame. | 6 091 984 |
| **ConvNeXt-Femto** | Používa konvolučný vstup s krokom 4 a štyri stupne so šírkami 48, 96, 192, 384. Lokálne informácie kombinuje vrstvami s konvolúciami vrátane hĺbkovej konvolúcie 7 × 7. | Konvolučná referencia s dostupnými ImageNet váhami aj konfiguráciou od nuly. | 4 932 112 |
| **ConvNeXt s upravenou šírkou** | Zachováva počet blokov a typ operácií ConvNeXt. Šírky stupňov sú 52, 104, 208, 416. | Parameterovo porovnateľná referenčná sieť pre tréning od nuly. | 5 767 420 |

DeiT pochádza z ICML 2021, SHViT bol publikovaný na CVPR 2024 a spĺňa podmienku aspoň jednej architektúry publikovanej v posledných troch rokoch v čase riešenia. ConvNeXt vychádza z práce z CVPR 2022. Počty v tabuľke zodpovedajú nasadeným variantom v tomto projekte, vrátane projekcie a bez klasifikačnej hlavy používanej počas tréningu. [DeiT](https://proceedings.mlr.press/v139/touvron21a.html) · [SHViT](https://arxiv.org/abs/2401.16456) · [ConvNeXt](https://arxiv.org/abs/2201.03545) · [Počty v inventári experimentov](../experiments.md#2-models-and-fixed-controls)

## Spoločný výstup a férové porovnanie

Použijeme reprezentáciu tesne pred pôvodným klasifikátorom, potom `LayerNorm` a lineárnu projekciu na 256 rozmerov. L2 normalizáciou dostaneme jednotkový embedding vhodný na kosínusové porovnanie. Počas tréningu pridáme samostatnú klasifikačnú hlavu nad projekciou. Pri nasadení tvorí identifikačný výstup až porovnanie embeddingu s galériou. [Spoločná hlava](../src/models.py) · [Inferencia](../src/inference.py)

Kontrola parametrov používa relatívny rozdiel voči príslušnej CNN, cieľ 10 % a strop 20 %. SHViT má oproti bežnému ConvNeXt-Femto približne o 23,5 % viac parametrov. Voči rozšírenému ConvNeXt sa DeiT a SHViT líšia asi o 3,4 % a 5,6 %. Rozšírený variant porovnávame od nuly pri rovnakých seedoch a podmnožinách. Porovnanie predtrénovaných modelov používa pôvodný ConvNeXt-Femto s jeho verejným checkpointom a výsledky uvádza s jeho skutočným počtom parametrov. [Kontrola parametrov](../src/benchmark.py) · [Konfigurácia širšej CNN](../configs/controls/convnext_matched.yaml)

## Tokenizácia a rozlíšenie

- **DeiT pri 224 px** má mriežku 14 × 14, teda 196 obrazových tokenov a jeden CLS. **Pri 288 px** má mriežku 18 × 18, teda 324 obrazových tokenov a jeden CLS. Pozície sa interpolujú na novú mriežku. Vyššie rozlíšenie mení spolu počet tokenov aj množstvo priestorových detailov vo vstupe. [Konfigurácia DeiT](../configs/experiments/deit_tiny.yaml)
- **SHViT** zmenou 224 na 288 px mení priestorové mriežky svojich stupňov. Počty DeiT patchov sa vzťahujú iba na DeiT. Pri ConvNeXt je vyššie rozlíšenie kontrolou, ako reaguje konvolučné spracovanie na ten istý vstupný detail. [Konfigurácia SHViT](../configs/experiments/shvit_s1.yaml) · [Konfigurácia ConvNeXt](../configs/experiments/convnext_femto.yaml)
- **DeiT patch-8 (čistá ablácia tokenizácie)** vytvorí pri rovnakých 224 px mriežku 28 × 28, teda 784 obrazových tokenov, a je priamo zaradený v hlavnej štúdii (`tokenization` v `configs/studies/finger_vein.yaml`). Pri ImageNet verzii sa po načítaní zdroja patch-16 adaptuje projekčné jadro a pozičné embeddingy. Variant od nuly používa samostatnú inicializáciu. [Konfigurácia patch-8](../configs/ablations/deit_patch8.yaml) · [Adaptácia modelu](../src/models.py)
- **Voliteľná subdivízia DeiT** rozdelí vybraných 10 % vhodných základných patchov na štyri subtokény. Porovnáva náhodný výber s výberom podľa pozornosti a so základným DeiT. Pri riadenom výbere do nákladov započítame aj pomocný priechod pozornosti. [Konfigurácia subdivízie](../configs/studies/finger_vein_subdivision.yaml)
- **Regularizácia od nuly a fúzia BatchNorm pri inferencii:** Pri tréningu od nuly sa pri podporovaných architektúrach (DeiT-Tiny, ConvNeXt-Femto, ConvNeXt-Matched) automaticky aplikuje `scratch_drop_path_rate: 0.1`. Pri meraní latencie modelu `SHViT-S1` benchmark popri surovom priechode automaticky zmeria aj nasadzovaciu fúziu 73 vrstiev `Conv2d + BatchNorm2d` (`timm.utils.reparameterize_model`) po overení numerickej zhody výstupov. [Benchmark](../src/benchmark.py)
