# Voľba prahu FMR (1 % vs. 0,1 % vs. 0,01 %)

## Prečo je 1 % FMR v produkčnej biometrii vysoký prah

Z pohľadu nasadeného biometrického systému je cieľová miera falošného prijatia **`1 % FMR` (`10⁻²`)** skutočne voľná — znamená, že v priemere **1 zo 100 cudzích pokusov** (impostor) by bol prijatý ako oprávnená identita. V reálnych prístupových a bezpečnostných aplikáciách sa bežne požaduje **`0,1 % FMR` (`10⁻³`)**, **`0,01 % FMR` (`10⁻⁴`)** alebo prísnejšie hranice.

Ešte výraznejšie sa tento rozdiel prejavuje v **open-set identifikácii (1:N)**: pri galérii veľkosti `N ≈ 100` prstov rastie pravdepodobnosť falošného prijatia neznámej osoby (`FPIR`) s počtom porovnávaných záznamov v galérii (`1 − (1 − FMR)^N`), takže na udržanie nízkeho `FPIR` je v prevádzke potrebný prísnejší prah než párové `1 % FMR`.

## Štatistické rozlíšenie našich validačných a testovacích protokolov

Voľbu primárneho prevádzkového bodu v tejto štúdii obmedzuje počet dostupných impostor párov v disjunktných splitoch. Presné počty vo validačnom protokole `val-closed` sú:

| Databáza | Galéria × Sondy | Genuine páry | Impostor páry | Povolené FA @ **1 % FMR** | Povolené FA @ **0,1 % FMR** | Povolené FA @ **0,01 % FMR** | Minimálne rozlíšenie (`1 / N_imp`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mmcbnu` | 120 × 1 077 | 1 077 | 128 163 | 1 281 | 128 | 12 | 0,0008 % |
| `finger_vein_database` | 126 × 629 | 629 | 78 625 | 786 | 78 | 7 | 0,0013 % |
| `fv_usm` | 100 × 600 | 600 | 59 400 | 594 | 59 | 5 | 0,0017 % |
| `thu` | 121 × 121 | 121 | **14 520** | **145** | **14** | **1** | 0,0069 % |

Z počtov vyplývajú tri kľúčové dôsledky:

1. **`0,01 % FMR` (`10⁻⁴`) nie je spoľahlivo kalibrovateľné na všetkých databázach.** Na `thu` pripadá pri `0,01 %` iba **1 jediný impostor pár** (na `fv_usm` len 5, na `finger_vein_database` 7). Podľa biometrického pravidla *Rule of 30* (ISO/IEC 19795-1) vyžaduje spoľahlivý odhad prahu približne aspoň **30 falošných prijatí** (pre `10⁻⁴` by teda každá databáza potrebovala aspoň ~300 000 impostor párov). Prah nastavený podľa jediného extrémneho páru na validácii má vysoký rozptyl pri prenose na testovaciu množinu.
2. **`0,1 % FMR` (`10⁻³`) je použiteľné ako prísny prevádzkový bod.** Na troch väčších databázach poskytuje `59–128` falošných prijatí (štatisticky stabilné) a na `thu` `14` prijatí (mierne vyššia variancia, ale stále zmysluplný prísny bod).
3. **`1 % FMR` (`10⁻²`) je stabilný primárny porovnávací bod naprieč celou štúdiou.** Zabezpečuje `145–1 281` falošných prijatí na každej databáze vrátane `thu` a umožňuje férovo rozlíšiť architektúry aj v náročných režimoch (trénovanie od nuly na 25 % dát, 40 % oklúzia), kde pri `0,01 % FMR` mnohé varianty narážajú na strop `FNMR ≈ 100 %`.

## Implementácia v štúdii

Aby sme spojili štatistickú stabilitu primárneho výberu s vyhodnotením prísnejšieho bezpečnostného režimu, v [configs/base.yaml](../configs/base.yaml) kalibrujeme a reportujeme obe hladiny súčasne:

```yaml
protocol:
  target_fmr: 0.01
  extra_target_fmrs: [0.001]
```

Kalibrácia prahu prebieha výhradne na validačnom splite ([src/evaluation.py](../src/evaluation.py)) a na testovacom splite sa prahy aplikujú bezo zmeny. Report ([src/reporting.py](../src/reporting.py)) automaticky ukladá:

- **`FNMR` a skutočne dosiahnuté `FMR` pri `1 % FMR`** (primárny bod pre výber checkpointu a porovnanie naprieč všetkými 4 databázami vrátane oklúzie),
- **`FNMR` a skutočne dosiahnuté `FMR` pri `0,1 % FMR`** (prísnejší prevádzkový bod v `operating-points.csv` a `operating-points-summary.csv`),
- **`EER`** (prah nezávislý od voľby konkrétneho FMR),
- **kompletné ROC a DET krivky** vrátane priblíženia v nízkej oblasti `0–10 % FMR`,
- **open-set `DIR @ FPIR`** (`5 %` a `1 %` FPIR) pre priame vyhodnotenie 1:N otvorenej množiny.

V prípade požiadavky prepnúť aj samotný výber najlepšieho checkpointu na prísnejšiu hladinu stačí upraviť `protocol.target_fmr: 0.001` v [configs/base.yaml](../configs/base.yaml).
