# 3. Vyhodnotenie validácie a uzamknutie porovnaní

MetaCentrum, 24. 11. 2026. Rozhodnutia vychádzajú z validačných metrík zo štyroch databáz a z benchmarku na jednej RTX 2080 Ti. [Formálna validácia](vysledky-validacie.md) · [Benchmark](benchmark-latencie.md)

## Výsledky kontroly

CPU job `25932037.pbs-m1.metacentrum.cz` overil hashe 78 tréningových checkpointov, kalibrácie, validačné protokoly a 156 exportov skóre. Z uložených párových skóre prepočítal rank‑1, FMR, FNMR, DIR a FPIR podľa pôvodného prahu a potvrdil metriky v každej databáze aj makropriemery. Spoločný report obsahuje aj 36 meraní latencie, 1 440 riadkov analýz oklúzie a 540 riadkov testov máp. Generátor skončil s nulovým počtom upozornení. Kontrola metadát pokryla 624 kombinácií checkpointu, protokolu a databázy.

## Uzamknuté referencie a kandidáti

| Úloha v porovnaní | Model | Inicializácia | px / dim. | Rank‑1 | FNMR | DIR | FPIR | Celková latencia |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Spoločná CNN referencia | ConvNeXt-Femto | ImageNet | 224 / 256 | 96,87 % | 3,07 % | 96,09 % | 21,07 % | 4,734 ms |
| Spoločná transformerová referencia | DeiT-Tiny | ImageNet | 224 / 256 | 96,97 % | 2,92 % | 96,81 % | 21,50 % | 5,237 ms |
| CNN s najvyšším validačným rank‑1 | ConvNeXt-Femto | ImageNet | 288 / 256 | 97,44 % | 2,73 % | 96,74 % | 20,37 % | 4,961 ms |
| Transformer s preferovanou šírkou | DeiT-Tiny | ImageNet | 224 / 512 | 97,27 % | 2,88 % | 96,80 % | 18,25 % | 5,220 ms |
| CNN kontrola s podobným počtom parametrov | ConvNeXt Matched | Od nuly | 224 / 256 | 80,49 % | 17,59 % | 79,63 % | 27,18 % | 4,646 ms |

V tabuľke sú plné tréningové dáta a tri seedy. Rank‑1 a FNMR sú z uzavretého protokolu, DIR a FPIR z otvoreného. Pri porovnaní architektúr držíme 224 px a 256 rozmerov. V podmienkach tréningu od nuly je spoločnou referenciou ConvNeXt Matched s približne 5,77 milióna parametrov extraktora. DeiT-Tiny má 5,57 milióna a SHViT-S1 6,09 milióna. Výsledky základného ConvNeXt-Femto uvádzame aj pri tejto skupine ako ďalšie porovnanie. [Počty parametrov](benchmark-latencie.md#parametre-výpočet-a-náklady-tréningu)

### Voľba šírky embeddingu

Pre predtrénovaný DeiT pri 224 px je preferovaná šírka **512**. Oproti 256 rozmerom sa makro DIR zmenil o −0,006 percentuálneho bodu, FPIR klesol o **3,248 p. b.** a celková latencia zostala okolo 5,2 ms. Šírka 128 mala rank‑1 95,70 % a FPIR 25,06 %. V ablácii ostávajú všetky tri šírky.

| Rozdiel 512 oproti 256, v p. b. | Rank‑1 | FNMR | DIR | FPIR |
|---|---:|---:|---:|---:|
| Finger Vein Database | +0,912 | −0,507 | +0,952 | −3,963 |
| FV-USM | −0,107 | −0,641 | −1,389 | −3,889 |
| MMCBNU | +0,371 | −0,124 | +0,413 | −1,806 |
| THU | 0,000 | +1,111 | 0,000 | −3,333 |
| Makropriemer | +0,294 | −0,040 | −0,006 | −3,248 |

FPIR klesol v priemere každej databázy. Zmena makro FPIR po seedoch 42, 67 a 69 bola +1,112, −4,315 a −6,540 p. b. Vo FV-USM treba pri 512 sledovať aj pokles DIR a v THU nárast FNMR. THU má vo validácii približne 30 % FPIR aj pri tejto šírke.

### Architektúra a rozlíšenie

- **DeiT-Tiny a ConvNeXt-Femto pri 224 px.** Pri ImageNet inicializácii a 256 rozmeroch bol rozdiel makro rank‑1 len +0,108 p. b. v prospech DeiT. Znamienko rozdielu sa menilo podľa seedu aj databázy. ConvNeXt bol v zhodnom benchmarku približne o 0,50 ms rýchlejší.
- **ConvNeXt-Femto pri 288 px.** Pri plných dátach a ImageNet inicializácii pribudlo oproti 224 px +0,572 p. b. rank‑1. Zlepšenie rank‑1 nastalo vo všetkých troch seedoch. Makro FPIR klesol o 0,700 p. b., pričom Finger Vein Database mala nárast FPIR o 10,256 p. b. a THU pokles o 10,833 p. b.
- **SHViT a parametricky podobná CNN od nuly.** SHViT mal oproti ConvNeXt Matched +4,318 p. b. rank‑1 a −7,919 p. b. FPIR. Vo FV-USM mal zároveň o 7,639 p. b. nižší DIR. Obe otvorené metriky preto uvádzame spolu.
- **Tokenizácia.** Pri DeiT s patchom 16 px zmena vstupu z 224 na 288 px mení mriežku zo 196 na 324 obrazových tokenov. Porovnanie zodpovedá spoločnej zmene rozlíšenia a tokenovej mriežky. [Nastavenie experimentov](../experiments.md#2-models-and-fixed-controls)

### Predtrénovanie a odolnosť

Pri 224 px a 256 rozmeroch má DeiT s ImageNet inicializáciou približne o 41–44 p. b. vyšší rank‑1 než tréning od nuly naprieč troma veľkosťami dát. Pri ConvNeXt klesá táto medzera z 28,7 p. b. na štvrtine dát na 14,5 p. b. pri plných dátach. SHViT má v našich tréningových nastaveniach vyšší rank‑1 od nuly pri všetkých troch veľkostiach.

Pri 25 % súvislom zakrytí klesol rank‑1 predtrénovaného DeiT o 31,85 p. b. a ConvNeXt o 37,16 p. b. Pri testoch máp mali DeiT a ConvNeXt väčší pokles skóre po zakrytí horných oblastí ako po náhodnom zakrytí pri oboch výplniach. Výsledok SHViT závisel od voľby výplne. [Úplná validačná analýza](vysledky-validacie.md)

## Rozsah finálneho testu

- **78 checkpointov, 26 nastavení a seedy 42, 67 a 69.** Zoznam obsahuje 46 párových porovnaní, z ktorých 11 je hlavných. Zahŕňa zhodné porovnania architektúr, inicializácie od nuly a ImageNetu, tri veľkosti tréningových dát, rozlíšenia a šírky embeddingu. Rozdiely sa počítajú ako kandidát mínus referencia pri rovnakom seede.
- **Dva testovacie protokoly, štyri databázy.** Každý checkpoint má vlastné validačné prahy s cieľovým párovým FMR 1 % na oddelenej kalibračnej množine. Prahy sa prenesú bez úpravy. Na teste uvádzame skutočne dosiahnutý FMR, FNMR a rank‑1 pre každý protokol a DIR s FPIR pre otvorený protokol.
- **Oklúzie pre 18 a testy máp pre 9 checkpointov.** Ukazujeme absolútne hodnoty a zmeny voči čistému vstupu. Zostávajú štyri intenzity oklúzie, dva typy masiek a päť umiestnení. Pri mapách zostáva 20 % obsahu, horné, dolné a päť náhodných masiek, nula a rozmazanie.
- **Agregácia a neistota.** Každá databáza má rovnakú váhu v makropriemere. Cez seedy uvádzame priemer, výberovú smerodajnú odchýlku a párové rozdiely. Na teste použijeme existujúcich 200 bootstrapových opakovaní podľa osôb s 95 % intervalmi. Z troch seedov vyvodzujeme opisné porovnania.
- **Predspracovanie a benchmark.** Platí uzamknutý letterbox s nulovou výplňou a bez dodatočného výrezu. Porovnanie nákladov ostáva viazané na nameranú kohortu 36 checkpointov. [Podmienky benchmarku](benchmark-latencie.md#podmienky-merania)

## Artefakty

Spoločný report je v súkromnom priečinku `runs/studies/finger-vein/queue/validation-review-20261124/report/` na MetaCentre. Presný zoznam párov, seedov, pravidiel a kandidátov obsahuje `final-comparisons.json`. `final-test.json` viaže 78 checkpointov a ich kalibrácií na validačné a testovacie protokoly. Uzamknutie vytvorilo protokoly z existujúceho manifestu a overilo oddelenie osôb. V čase uzamknutia bolo zaznamenaných 0 testových exportov skóre. [Plán](../plan.md#17-remaining-metacentrum-jobs)

Uzamknutie vykonal CPU job `25932038.pbs-m1.metacentrum.cz`. Audit aj uzamknutie skončili s návratovým kódom 0.

| Uzamknutý súbor | SHA‑256 |
|---|---|
| `final-comparisons.json` | `62c33beea021163b3b2e8e53363e7471c8514fcec868b12ae1889b65ecde2a00` |
| `final-test.json` | `55f0b5a5ef1c72c8ac6545b1646d22c4a37315410bb72b3d7077892bb58f04f7` |
