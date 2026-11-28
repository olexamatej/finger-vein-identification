# Diagram projektu

Tu je celý tok projektu v štyroch diagramoch. Začni prvým a pri konkrétnej snímke pokračuj druhým. Tretí ukazuje, ako modely skúšame, a štvrtý vysvetľuje, čo môže pôsobiť ako „druhá neurónová sieť“.

## 1. Od datasetu po natrénovaný model

```mermaid
flowchart TD
    A["Archívy snímok žíl prsta<br/>Finger Vein Database · MMCBNU · FV-USM · THU"]
    B["Príprava datasetu<br/>Výber pohľadov, identita osoby a prsta,<br/>kontrola snímok a odstránenie duplikátov"]
    C["manifest.csv<br/>Delenie podľa osôb v každej databáze"]
    D["TRÉNING · približne 60 % osôb<br/>Vnorené podmnožiny 25 %, 50 % a 100 %"]
    E["VALIDÁCIA · približne 20 % osôb<br/>Samostatná časť na kalibráciu a na výber"]
    F["TEST · približne 20 % osôb<br/>Odložené osoby pre záverečné hodnotenie"]
    G["Učenie modelov · 300 epoch (200 v archíve)<br/>Od nuly alebo z ImageNetu · mixed_databases"]
    H["Kalibrácia<br/>Prahy podľa databázy a checkpointu<br/>Primárny bod 1 % FMR (+ doplnkový 0,1 % FMR)"]
    I["Výber best.pt<br/>Najnižšie validačné FNMR,<br/>pri zhode vyšší rank‑1"]
    J["Uzamknuté checkpointy,<br/>prahy, protokoly a porovnania"]
    K["Finálny test · 81 ROI behov (dokončené)<br/>Closed-set aj open-set · 1 % & 0,1 % FMR"]
    A --> B --> C
    C --> D --> G
    C --> E --> H
    C --> F --> K
    G --> H --> I
    E --> I --> J --> K
```

**Jednotkou delenia je osoba.** Všetky prsty a snímky jednej osoby idú do jednej sady. Model sa počas tréningu učí rozlišovať **konkrétne prsty**. Dávka typicky obsahuje 16 identít prstov po štyri snímky, aby sieť mala čo porovnať. Experimenty menia architektúru, množstvo dát, inicializáciu, rozlíšenie a pri vybranom DeiT aj šírku embeddingu. Na MetaCentre sa rozpracovaný tréning ukladá do `latest.pt`, odkiaľ sa dá obnoviť. [Metodika](metodika.md) · [Matica experimentov](experimenty.md)

## 2. Čo sa stane s jednou snímkou

```mermaid
flowchart TD
    A["Nová snímka prsta alebo referenčná snímka"]
    B["EXIF + sivá + voliteľné ROI (Fix 1/2) + horizontálne otočenie<br/>Portrétne ROI (FV-USM, THU) sa otočia o 90° CCW;<br/>sivá sa zopakuje v troch kanáloch"]
    C["Letterbox · 224 × 224 alebo 288 × 288<br/>Zachovať pomer strán, vystrediť obraz,<br/>normalizovať a zvyšok vyplniť nulou"]
    M["Maska obsahu<br/>Označí, kde končí snímka a začína padding"]
    D["Jeden z modelov<br/>DeiT-Tiny · SHViT-S1 · ConvNeXt"]
    E["Projekcia a L2 normalizácia<br/>Embedding = číselný opis snímky"]
    H["Galéria<br/>Uložené embeddingy známych prstov"]
    F["Kosínusová podobnosť<br/>Zoradí uložené prsty podľa zhody"]
    T["Prah z validácie"]
    G{"Dosiahlo najvyššie skóre prah?"}
    Y["Identita prsta + skóre"]
    N["Neznámy + skóre najbližšieho kandidáta"]
    A --> B --> C --> D --> E
    C -.-> M
    E -->|zápis referenčnej snímky| H
    E -->|predikcia novej snímky| F
    H --> F --> G
    T --> G
    G -->|áno| Y
    G -->|nie| N
```

- **Padding** doplní pásy okolo snímky, aby sa obraz prsta pri zmene veľkosti nedeformoval. Model dostáva celé plátno. Maska obsahu pomáha pri analýzach počítať plochu zakrytia iba zo snímky. Predvolené predspracovanie zjednocuje orientáciu všetkých databáz na horizontálnu (`orientation: horizontal`), na surových snímkach `finger_vein_database` (`only_views: [raw]`) automaticky aplikuje vyrovnaný Fix 1 `Deskewed LeeMask` ROI orez a pri tréningu pridáva miernu rotáciu (±5°), posun (±5 %) a zmenu jasu (±5 %). Kód podporuje aj voliteľný starší vpísaný Lee ROI orez (`lee_mask.yaml`), SHA-256 overenú offline Fix 2 ROI tabuľku (`roi_table.yaml`) alebo vypnutie ROI (`roi: null`). [Voľba prahu FMR](fmr.md)
- **DeiT-Tiny** vidí obraz ako mriežku malých štvorcov a pozornosťou prepája ich informácie. **SHViT-S1** najprv obraz spracuje konvolúciami a potom v menších priestorových mriežkach kombinuje lokálne spracovanie s pozornosťou. **ConvNeXt** používa konvolúcie. Jeho širšia verzia slúži ako kontrola s podobným počtom parametrov.
- **Tréningová klasifikačná hlava** sa učí predpovedať známu triedu prsta. Súbežne *triplet loss* učí embeddingy tej istej identity približovať a rôzne identity oddeľovať. Pri predikcii identitu určuje porovnanie s galériou. Program ukladá `embeddings.pt`, `predictions.json` a voliteľne mapu. [Modely](modely.md) · [Predspracovanie](../src/preprocessing.py) · [Predikcia](reprodukovatelnost.md#ukážka-programu)

## 3. Ako skúšame odolnosť a kontrolujeme mapy

```mermaid
flowchart TD
    A["Validačné alebo testovacie sondy"]
    B["Čistá snímka<br/>Referenčný výsledok"]
    C["Oklúzia<br/>Zakryť 10, 25, 40 alebo 60 % obsahu<br/>Jeden blok alebo päť obdĺžnikov"]
    D["Mapa vysvetlenia<br/>DeiT · pozornosť z CLS cez vrstvy<br/>SHViT · priemerná prichádzajúca pozornosť<br/>ConvNeXt · vplyv pixelov na skóre"]
    E["Overenie mapy<br/>Zakryť 20 % obsahu podľa mapy<br/>Najvyššie, najnižšie alebo náhodné hodnoty<br/>Nulová výplň aj rozmazanie"]
    X["Mapa prekrytá cez pôvodnú snímku"]
    F["Znova vytvoriť embedding a porovnať<br/>Rovnaká galéria a rovnaký prah"]
    G["Metriky a zmeny oproti čistej snímke<br/>Rank‑1, FNMR, DIR, FPIR a ďalšie"]
    H["Benchmark<br/>Latencia, pamäť, parametre a FLOPs"]
    I["Finálny report<br/>Tabuľky, grafy a audit"]
    A --> B --> F
    A --> C --> F
    A --> D --> E --> F
    D --> X
    F --> G --> I
    H --> I
```

**Oklúzia** skúša, koľko zakrytia model znesie. **Overenie mapy** skúša, či po zakrytí miest, ktoré mapa označila za dôležité, klesne skóre viac než pri náhodnom zakrytí rovnakej plochy. Pri *closed-set* má každý skúšaný prst svoj vzor v galérii. *Open-set* pridáva aj nezapísané prsty, pri ktorých sledujeme, či ich systém správne odmietne. Samostatný audit paddingu meral podiel výplne a skúšal, ako zmena jej hodnoty ovplyvní výsledky. [Oklúzie a mapy](metodika.md#oklúzia) · [Výsledky finálneho testu](vysledky-testu.md)

## 4. Čo môže vyzerať ako „druhá sieť“

Ak myslíš **SHViT**, je to druhý transformer, ktorý skúšame samostatne. Ak myslíš **druhý priechod**, ten máme vo voliteľnej verzii DeiT. **Tá istá sieť** sa na snímku pozrie dvakrát.

```mermaid
flowchart TD
    A["Snímka pre voliteľný DeiT"]
    B["Prvý priechod<br/>Pozornosť ukáže, ktoré štvorce vybrať"]
    C["Vybrať 10 % vhodných štvorcov<br/>Každý rozdeliť na štyri jemnejšie časti"]
    D["Druhý priechod tým istým DeiT<br/>Pôvodné aj jemnejšie časti spolu"]
    E["Výsledný embedding"]
    R["Náhodný variant<br/>Štvorce vyberá reprodukovateľný náhodný výber"]
    A --> B --> C --> D --> E
    A -.-> R -.-> C
```

Tento variant bol implementovaný a skúšaný v krátkych pilotoch. Finálna formálna matica 81 ROI behov (aj archívna 78-behová štúdia) používa štandardné architektúry. [Voliteľné delenie patchov](../experiments.md#71-subvit-inspired-deit-subdivision-6-additional-runs)
