# Poznámky k prezentácii (5-minútová verzia, 8 slidov)

Sprievodca k [`prezentace.pdf`](prezentace.pdf) (8 hlavných slidov + 6 záložných slidov).  
Každý slide má dve časti:
- **Čo povedať nahlas** — stručný, plynulý text na cca 35–45 sekúnd, aby si sa pohodlne zmestil do **5 minút** a zároveň splnil všetky body zadania.
- **Pre teba (ako čítať graf / prečo to tak je)** — jednoduché vysvetlenie významu výsledkov, aby si presne vedel, na čo ukazuješ a prečo sa to deje.

---

## Slide 1 — Titulný slide (`1 / 8`, ~15 s)

### Čo povedať nahlas
- Dobrý deň, volám sa Matej Olexa, pracoval som spolu s Dominikom Sajkom na téme **biometrickej identifikácie žíl prsta pomocou transformerov**.
- Hlavná otázka nášho projektu bola jednoduchá: **kedy sa pri žilách prsta oplatí použiť transformer namiesto konvolučnej siete** — z pohľadu presnosti, tokenizácie, predtrénovania, odolnosti voči zakrytiu a rýchlosti.

---

## Slide 2 — *Datasets & setup* (`2 / 8`, ~45 s)

### Čo povedať nahlas
- Pracovali sme so **4 databázami** žíl prsta (**939 osôb, 16 924 snímok**). Ako vidíte hore, líšia sa formátom: `SDUMLA-HMT` sú surové zábery s držiakom a pozadím, ostatné tri sú už vyrezané ROI, pričom `FV-USM` a `THU` testujú ťažšie **cross-session** rozpoznávanie (galéria z prvej relácie, sondy z druhej).
- Aby sa modely neučili skratky z držiaka na `SDUMLA`, navrhli sme orez **Deskewed LeeMask** (vyrovná prst a vyreže vnútornú žilovú oblasť), portrétne pohľady otočíme o 90° a všetko doplníme paddingom na štvorec.
- Porovnávame **2 transformery** — čistý ViT **DeiT-Tiny** a novší hybridný **SHViT-S1** (publikovaný na CVPR 2024, teda v posledných 3 rokoch) — proti modernej CNN referencii **ConvNeXt-Femto** (a pre tréning od nuly aj rozšírenej verzii **ConvNeXt-Matched** s rovnakým počtom parametrov do 6 %).
- Všetky modely majú spoločnú L2-normalizovanú hlavu a trénovali sme ich **Cross-Entropy + batch-hard triplet lossom** (81 behov, 3 seedy), aby sa naučili vzdialenosti aj pre neviditeľné prsty.
- Dáta sú rozdelené **prísne podľa osôb** (`564 train / 188 val / 187 test`) bez úniku; test sme odomkli až raz na samý záver. Výsledný program (zabalený aj v Dockeri) vráti embedding, rozhodnutie (`identita + skóre` alebo `unknown`) a mapu pozornosti.

### Pre teba
- **Prečo triplet loss?** Klasická cross-entropy vie len triediť tréningových 1 406 prstov. Triplet loss tlačí snímky toho istého prsta k sebe a cudzie od seba, takže kosínusová podobnosť funguje aj na úplne nových ľuďoch vo validácii a teste.
- **Prečo Deskewed LeeMask?** Na validácii mal polovičný rozptyl výšky orezu oproti zero-shot SlimSAM (`1,6 px` vs. `3,5 px`) a odstránil pozadie/držiak na SDUMLA-HMT.

---

## Slide 3 — *Pretraining & data size* (`3 / 8`, ~45 s)

### Čo povedať nahlas
- Prvá kľúčová otázka bola: **pomáha predtrénovanie z ImageNetu a koľko % tréningových dát vlastne potrebujeme?**
- Každý model sme trénovali na **25 %, 50 % a 100 % tréningových osôb** buď **od nuly** (čiarkovaná čiara), alebo **doladením z ImageNet-1k** (plná čiara).
- Pri **DeiT-Tiny** (v strede) je rozdiel obrovský: pri 25 % dát pridá ImageNet až **`+25,8 p. b.`** a aj na plných dátach stále `+15,9 p. b.`. Čistý transformer nemá zabudovanú lokalitu ako CNN, takže bez predtrénovania mu 10-tisíc snímok nestačí.
- Pri **ConvNeXt-Femto** (vľavo) ImageNet tiež pomáha, ale menej (`+12` až `+4 p. b.`), lebo konvolúcie už lokalitu majú. Vidíte aj bodkovanú krivku `ConvNeXt-Matched` — pridanie parametrov samotnej CNN od nuly nepomohlo.
- Najväčšie prekvapenie je **SHViT-S1** (vpravo): **trénovaný od nuly porazil vlastnú ImageNet verziu na všetkých troch veľkostiach dát** a na 100 % dal **`96,4 %`** — čím jasne porazil aj parametrovo zhodnú CNN (`93,0 %`).

### Pre teba (ako čítať graf)
- **Os X:** podiel tréningových ľudí (`25 % = 142`, `50 % = 282`, `100 % = 564` osôb).
- **Os Y:** `Closed-set Rank-1` na teste (priemer cez 3 seedy a 4 databázy).
- **Prečo ImageNet z farebných fotiek funguje na šedotónové NIR žily?** Prvé vrstvy sú univerzálne detektory hrán, línií a vetvení — presne z toho sa skladá kresba žíl.
- **Prečo SHViT vyhral od nuly?** Má konvolučný kmeň (dá mu lokálny bias aj na malých dátach) + len jednu hlavu pozornosti (nepreučí sa ako 12-vrstvový DeiT) a vyšší scratch learning rate lepšie preučil jeho 73 `Conv+BN` vrstiev na šedotónové NIR dáta.

---

## Slide 4 — *Tokenization & embedding width* (`4 / 8`, ~45 s)

### Čo povedať nahlas
- Ďalej sme skúmali **vplyv tokenizácie** (vľavo) a **šírky výstupného embeddingu** (vpravo).
- V ľavom grafe sme najprv zvýšili rozlíšenie z **`224` na `288 px`**: hybridnému **SHViT-S1** to pomohlo o **`+1,4 p. b.`** (na `96,7 %`), zatiaľ čo **ConvNeXt** aj **DeiT** ostali prakticky rovnaké.
- Zásadný výsledok je ale úplne spodný pásik: keď sme na `DeiT` pri rovnakých `224 px` **zmenšili patche z `16×16` na `8×8`** (4× viac tokenov: `784` namiesto `196`), presnosť **padla o `−11,4 p. b.` na `85,2 %`** a náklady vyskočili na `14,1 GFLOPs`.
- Odpoveď na otázku zadania teda znie: **jemné žilové textúry pri tomto objeme dát nevyžadujú menšie `8×8` tokeny** — tie sa skôr preučujú na šum.
- Naopak v pravom grafe vidíte, čo naozaj pomohlo: **rozšírenie výstupného vektora (`embedding width`)** na `DeiT` zo `128` cez `256` na **`512` dimenzií** zdvihlo Rank-1 o **`+2,1 p. b.` na `97,36 %`** a znížilo prísne `FNMR` z `12,6 %` na `7,7 %` — a to **úplne zadarmo z pohľadu GPU rýchlosti** (`3,1 ms`).

### Pre teba (aby si tomu presne rozumel)
- **Znamená ten graf, že `224 px` je vždy lepšie?**
  - **Nie!** Hovorí dve odlišné veci:
    1. **Rozlíšenie `224 vs. 288 px`:** pre **SHViT** je `288 px` lepšie (`+1,4 p. b.` pri nezmenenej latencii, lebo jeho konvolučný kmeň bez pevných 2D pozičných embeddingov vie využiť viac detailu). Pre **DeiT** `288 px` neprinieslo Rank-1 zisk, lebo musí interpolovať predtrénované pozičné embeddingy z `14×14` na `18×18` a stojí o `+80 %` FLOPs viac. Pre **ConvNeXt** je `Rank-1` rovnaký, ale zlepší sa prísne `FNMR @ 0,1 %` (`9,1 → 7,5 %`).
    2. **Veľkosť patchu `16×16 vs. 8×8` (`DeiT-Patch8` pri `224 px`):** tu ide o čistú zmenu veľkosti tokenu pri rovnakom obraze. Zmenšenie patchu na `8×8` (784 tokenov) **výrazne uškodilo** (`−11,4 p. b.`, obrovský rozptyl medzi seedmi `±7,5 %`, 5,6× viac FLOPs, `4,3 GB` tréningovej VRAM) — žily sú stredne hrubé línie a príliš jemná mriežka rozbije prenos váh z ImageNetu a preučí sa na senzorový šum.
- **Čo presne je `Embedding width (d)` (iba pre teba)?**
  - Každý sken prsta sieť premení na jeden zoznam `d` čísel (vektor dĺžky `d`, normalizovaný na dĺžku 1 — predstav si bod na povrchu `d`-rozmernej gule).
  - Pri `d = 128` sa musí `1 406` tréningových prstov (a nové neviditeľné prsty v teste) „potlačiť“ v menšom priestore, takže si cudzie prsty občas lezú bližšie k sebe.
  - Keď `d` zväčšíme na **`512`**, dáme sieti viac priestoru na oddelenie jemných rozdielov medzi prstami.
  - **Prečo to nič nespomalí?** Celý backbone (12 transformer blokov) robí úplne rovnakú prácu — zväčší sa len **jediná posledná lineárna projekcia** (`192 → 512` namiesto `192 → 256`), čo pridá len `+0,05 M` parametrov a na A40 GPU trvá rovnako `3,12 ms`.

---

## Slide 5 — *Clean scans & open-set threshold* (`5 / 8`, ~45 s)

### Čo povedať nahlas
- Na čistých testovacích skenoch sme vyhodnotili oba protokoly: **closed-set** (ktorý zo zapísaných prstov to je) aj **open-set** (kde zhruba tretinu sond tvoria neznámi ľudia a systém ich musí odmietnuť ako `unknown`).
- V tabuľke dole vidíte, že v closed-set **Rank-1** sú najlepší **ConvNeXt-Femto (`97,41 %`)** a **DeiT-Tiny s `d = 512` (`97,36 %`)** prakticky v remíze.
- Prah rozhodovania sme vždy nastavili **len na validácii** a bez zmeny preniesli na test — v stĺpci `Test FMR` vidno, že prenos fungoval čisto (`0,71–0,88 %` pri cieli `1 %`, resp. `0,057–0,065 %` pri cieli `0,1 %`).
- Graf hore ukazuje najdôležitejší praktický jav open-setu: pri voľnom párovom prahu **`1 % FMR`** (krúžky vpravo) spoznáme takmer všetkých známych (`~97 % DIR`), ale omylom prijmeme až **`34–39 %` neznámych (`FPIR`)** — pretože cudzí prst porovnávame proti celej galérii (~60 prstov).
- Keď prah sprísnime na **`0,1 % FMR`** (šípky doľava na diamanty), **prijatie neznámych spadne 10× — na približne `3 %`**, zatiaľ čo správna identifikácia známych ostáva vysoko nad **`90–91,7 %`**, kde mierne vedie **`DeiT (d = 512)`** (aj s nižším testovým `FNMR 7,68 %` vs. `9,09 %`).

### Pre teba (ako ten graf čítať na prvý pohľad)
- **Kam sa máš pozerať?**
  - **Os X (`FPIR`) = koľko % cudzích ľudí sme omylom pustili dnu** → čím viac **VĽAVO**, tým bezpečnejší systém.
  - **Os Y (`DIR`) = koľko % známych ľudí sme správne rozpoznali a pustili dnu** → čím viac **HORE**, tým pohodlnejší/presnejší systém.
  - **Najlepší roh grafu je VĽAVO HORE.**
- **Čo znázorňujú šípky?**
  - Každá šípka je **jeden a ten istý model**, len sme mu **sprísnili prah** z `1 % FMR` (krúžok) na `0,1 % FMR` (diamant).
  - Šípka letí **ďaleko doľava** (obrovský zisk bezpečnosti: `FPIR` z `~36 %` na `~3 %`) a klesne **len kúsok dole** (`DIR` z `~97 %` na `~91 %`) → skvelý trade-off.
  - Oranžová šípka (`DeiT d=512`) je nad tyrkysovou (`ConvNeXt`) → v prísnom open-sete vyhráva `DeiT`.
- **Prečo `1 % FMR` spôsobí až `~36 % FPIR`?**
  - `FMR` je chyba na **1 páre** (`1 %`). V open-sete ale cudzí prst porovnávaš s každým zo $N \approx 60$ prstov v galérii a stačí jediný omyl: $\mathrm{FPIR} \approx 1 - (1 - 0{,}01)^{60} \approx 45\,\%$.
- **Keby sa spýtali, prečo nie `0,01 % FMR`:** prepni na **Backup 3/6** — databáza `THU-FVFDT` má len `14 520` impostor párov = len 1 povolený omyl, hlboko pod biometrickým pravidlom *ISO Rule of 30*.

---

## Slide 6 — *Occlusion robustness* (`6 / 8`, ~45 s)

### Čo povedať nahlas
- Keď snímku čiastočne zakryjeme, karty sa otočia. Testovali sme **4 úrovne zakrytia (`10, 25, 40, 60 %` obsahu prsta)** a **2 typy masiek** — hore vidíte príklad pri 40 %: vľavo **1 súvislý blok** (napr. náplasť alebo nečistota na senzore) a vpravo **5 rozptýlených obdĺžnikov**. Galéria aj prah z čistých dát ostávajú pevné.
- V krivkách pod obrázkami vidíte jasný trend: pri `10 %` sú `DeiT` a `ConvNeXt` ešte vyrovnané, ale **od `25 %` vyššie sa oranžová krivka `DeiT-Tiny` jednoznačne odtrhne nahor** v oboch typoch zakrytia.
- Pri **40 %** vedie `DeiT` nad `ConvNeXt` o **`+13` až `+17 p. b.`**, a pri extrémnych **60 %** jedného bloku má **2,2× vyšší closed-set Rank-1** (`28,4` vs. `12,8 %`).
- V **open-sete** je rozdiel ešte dramatickejší — **`DeiT` má 6,6× vyšší `DIR`** (`17,1` vs. `2,6 %`). Globálna pozornosť totiž prepojí nezakryté časti prsta a udrží kosínusové skóre nad pevným prahom, zatiaľ čo pri CNN skóre spadne pod prah a odmietne aj správneho používateľa.
- Za zmienku stojí aj fialová krivka `SHViT-S1` vpravo — rozptýlené masky mu škodia oveľa viac než jeden blok, lebo ostré hrany 5 štvorcov narúšajú jeho konvolučné `BatchNorm` vrstvy.

### Pre teba (ako čítať graf)
- **Ľavý stĺpec** = jeden veľký blok; **pravý stĺpec** = 5 rozptýlených štvorcov. Obrázok hore patrí priamo ku grafu pod ním.
- **Os X:** koľko % plochy prsta (bez paddingu) je zakrytých nulou. **Os Y:** `Closed-set Rank-1` (čím vyššie, tým lepšie).
- **Hlavný vizuálny bod:** ukáž prstom na **oranžovú čiaru (`DeiT-Tiny`)** — od 25 % je najvyššie vľavo aj vpravo.
- **Keby sa spýtali na oklúziu od nuly:** prepni na **Backup 4/6** — pri 25 % bloku drží `SHViT-S1 (Scratch)` `70,9 %` Rank-1, zatiaľ čo `ConvNeXt-Matched` padá na `8,6 %`.

---

## Slide 7 — *Attention maps & verification* (`7 / 8`, ~35 s)

### Čo povedať nahlas
- Nakoniec sme skúmali, **kam sa modely pri rozhodovaní pozerajú** a či sú tie oblasti naozaj dôležité.
- Hore vidíte jednu reálnu snímku z validačnej sady **MMCBNU-6000** a vedľa nej mapy pozornosti oboch transformerov — **CLS attention rollout** pre `DeiT-Tiny` a **priemernú prichádzajúcu pozornosť** pre `SHViT-S1` (oranžová znamená vyššiu pozornosť). Oba modely zvýrazňujú vnútorné oblasti pokrývajúce viditeľné žilové línie a vetvenia, nie okraje. *(Presné percento prekryvu s anatómiou by ale vyžadovalo ručné anotácie žíl.)*
- Pre objektívne **nezávislé overenie** sme na teste urobili delečný experiment (graf dole): pre každý model sme rozmazali **20 % najdôležitejších oblastí** podľa jeho mapy (**tmavomodrý stĺpec**) — pri `ConvNeXt` sme ako ekvivalent použili pozitívny `Grad × Input` — a porovnali pokles Rank-1 s rozmazaním **náhodných 20 %** (**bledomodrý stĺpec**).
- Pri **všetkých troch modeloch** spôsobilo rozmazanie top oblastí **2,4× až 4,4× väčší pokles presnosti** než náhodné rozmazanie — čo potvrdzuje, že mapy skutočne identifikujú oblasti nesúce rozhodnutie.

### Pre teba (presné odpovede na tvoje otázky)
- **Prečo hore na obrázkoch NIE JE `ConvNeXt`?**
  - Lebo `ConvNeXt` je čisto konvolučná sieť (CNN) — **nemá mechanizmus pozornosti (attention)**, takže z neho nevieš vytiahnuť mapu pozornosti ako z transformerov.
  - Do stĺpcového grafu dole sme ho ale chceli porovnať tiež, tak sme preň použili štandardnú gradientnú atribúciu **pozitívny `Grad × Input`** (ktoré pixely najviac prispeli ku kosínusovému skóre najbližšieho záznamu v galérii).
- **Čo je `MMCBNU validation probe`?**
  - Je to jedna konkrétna reálna vzorka prsta z databázy **MMCBNU-6000** z **validačného splitu** (zámerne nie z testu, lebo test slúži len na finálne čísla). Vybrali sme `MMCBNU`, pretože má čistý bezstratový ROI a tmavé žily sú na ňom dobre vidieť voľným okom.
- **Ako presne čítať ten stĺpcový graf dole?**
  - **Os Y (`Rank-1 loss [pp]`):** o koľko percentuálnych bodov **spadla** presnosť po rozmazaní 20 % obrázka.
  - **Tmavomodrý stĺpec (`Highest-ranked regions`):** rozmazali sme tých 20 % oblastí, o ktorých mapa tvrdila, že sú najdôležitejšie.
  - **Bledomodrý stĺpec (`Random regions`):** rozmazali sme náhodných 20 % prsta (priemer 5 pokusov).
  - **Pointa:** Tmavomodrý stĺpec je u každého modelu výrazne vyšší (`ConvNeXt 1,83 vs. 0,42`, `DeiT 0,89 vs. 0,37`, `SHViT 2,42 vs. 0,72 p. b.`). Ak by mapa bola len náhodný šum, oba stĺpce by boli rovnako vysoké.
- **Prečo sme rozmazávali (`blur`) a nie vyčiernili nulou?**
  - Keby sa opýtali (prepni na **Backup 6/6**): testovali sme oboje. Pri `DeiT` fungujú čisto oba (pri nule spadne top o `−11,0 p. b.` vs. náhodné `−2,0 p. b.`). Ale pri `SHViT` ostré hrany 20 % náhodných nulových výrezov rozbijú `BatchNorm` vrstvy viac než súvislé top oblasti (`−54,3` vs. `−27,1 p. b.`). Distribučne šetrné rozmazanie (`blur`) toto skreslenie odstráni a férovo overí všetky 3 architektúry.

---

## Slide 8 — *Recommendations* (`8 / 8`, ~25 s)

### Čo povedať nahlas
- Na záver jasné odporúčanie, **ktorý model zvoliť** — podložené testom aj benchmarkom na jednej **NVIDIA A40** (`batch = 1`, `FP32`):
  1. **Čisté, kontrolované snímanie a maximálna rýchlosť → `ConvNeXt-Femto` (FT):** najvyšší čistý Rank-1 (`97,4 %`), najmenej parametrov (`4,9 M`) a najrýchlejšia extrakcia (`2,87 ms` GPU).
  2. **Oklúzia, prísny open-set a cross-session → `DeiT-Tiny` (FT, `d = 512`):** na čistých dátach dorovná CNN (`97,4 %`), stojí len o `+0,25 ms` viac (`3,12 ms`), ale pri prísnom open-sete vyhráva a pri 60 % zakrytí má **6,6× vyšší open-set DIR**.
  3. **Tréning bez ImageNet váh (čisto od nuly) alebo minimálne FLOPs → `SHViT-S1` (Scratch):** jasný víťaz od nuly (`96,4 %`, len `0,48 GFLOPs` a `0,5 GB` tréningovej VRAM), hoci na GPU pri `batch = 1` je pomalší (`5,27 ms` aj po fúzii 73 `BatchNorm` vrstiev).
- Naopak neodporúčame `DeiT-Patch8` ani `DeiT` od nuly. Všetky hlavné modely zovšeobecnili z validácie na test do `±0,73 p. b.` bez overfittingu.
- **Ďakujem za pozornosť, radi odpovieme na otázky.**

---

## Rýchly tahák na otázky komisie (Backup `1/6` až `6/6`)

| Otázka komisie | Na ktorý backup prepnúť | Kľúčová odpoveď |
|---|---|---|
| *Prečo má SHViT najmenej FLOPs (`0,48 GF`), a pritom je na GPU najpomalší?* | **Backup 1/6** | Pri `batch = 1` na A40 je *kernel-launch bound* (desiatky malých `Conv+BN` operácií). Fúzia 73 BN vrstiev zrazila čas o `−27 %` (`7,21 → 5,27 ms`). Nízke FLOPs a `0,5 GB` VRAM sa prejavia na CPU/edge alebo pri väčších dávkach. |
| *Aké boli presné čísla pre `288 px`, `d = 128/256/512` a `Patch8`?* | **Backup 2/6** | Kompletná tabuľka všetkých 9 fine-tuned nastavení (`Rank-1`, `EER`, `FNMR @ 0,1 %`). |
| *Prečo ste nekalibrovali na `0,01 % FMR`?* | **Backup 3/6** | `THU-FVFDT` má len `14 520` impostor párov = len 1 povolené falošné prijatie, hlboko pod *ISO Rule of 30*. |
| *Ako dopadla oklúzia od nuly / prečo rozptýlené masky tak zrazili SHViT?* | **Backup 4/6** | Od nuly pri 25 % bloku: `SHViT 70,9 %` vs. `ConvNeXt-Matched 8,6 %`. Pri 40 % FT: prechod blok → 5 masiek stojí DeiT len `−2,5 p. b.`, ale SHViT až `−17,2 p. b.` kvôli ostrým hranám v `Conv+BN`. |
| *Nepreučili ste sa na validáciu? Prečo bol niektorý dataset ťažší?* | **Backup 5/6** | Všetkých 11 plných modelov je do `−0,65` až `+0,73 p. b.` od validácie. `MMCBNU` najľahší (`99,5 %`, single-session BMP); `FV-USM` najťažší (2+ týždne cross-session, stratové JPEG, úzky 1:3 crop). Cross-session líder: `DeiT d=512` (`97,66 %`). |
| *Ako ste vybrali predspracovanie, padding, `blur vs. zero` a nasadenie?* | **Backup 6/6** | `Deskewed LeeMask` vs. `SlimSAM` (`1,6` vs. `3,5 px` jitter), padding audit, `BF16` pre ConvNeXt, `SubViT` subdivízia, offline non-root Docker/Podman, 117 testov, jednorazový zmrazený test. |
