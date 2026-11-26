# Biometrická identifikácia podľa žíl prsta

Pracovný náčrt dokumentácie k projektu. Skúmame, pri akom množstve tréningových dát, rozlíšení a úrovni zakrytia prináša transformer lepšiu identifikáciu než konvolučná sieť. Systém zo snímky vytvára embedding prsta, porovná ho s galériou a vráti identitu so skóre alebo rozhodnutie „neznámy“. Pri predikcii vie uložiť aj mapu vysvetlenia.

## Obsah

- [Požiadavky zadania a ich splnenie](zadanie.md) spájajú jednotlivé body s implementáciou, overením a výsledkami potrebnými na obhajobu.
- [Diagram projektu](diagram-projektu.md) vizuálne zhrňuje dátový tok, predspracovanie, oklúzie, vysvetliteľnosť a voliteľnú subdivíziu.
- [Vybrané modely](modely.md) opisujú rozdiely medzi DeiT-Tiny, SHViT-S1 a oboma variantmi ConvNeXt.
- [Metodika](metodika.md) pokrýva dáta, predspracovanie (vrátane Fix 1/Fix 2 ROI), tréning, validáciu, oklúzie a interpretáciu.
- [Voľba prahu FMR](fmr.md) zdôvodňuje primárny pracovný bod `1 % FMR` a doplnkový prísnejší bod `0,1 % FMR` vzhľadom na počty impostor párov (pravidlo *Rule of 30*).
- [Experimenty a výsledky](experimenty.md) uvádzajú formálnu maticu, vykonané testy a štruktúru finálnych výsledkov.
- [Benchmark latencie a pamäte](benchmark-latencie.md) uvádza porovnateľné merania 36 checkpointov a ich validačnú kvalitu (archívna 78-behová štúdia).
- [Vyhodnotenie validácie a uzamknutie porovnaní](porovnania-validacia.md) zdôvodňuje výber referencií a šírky embeddingu a uvádza presný rozsah archívneho finálneho testu.
- [Finálny test a report](priprava-finalneho-testu.md) zaznamenáva kontrolu vstupov, syntetickú skúšku a výsledok oboch ostrých PBS jobov archívnej štúdie.
- [Spustenie a reprodukcia](reprodukovatelnost.md) opisujú používateľský program, výstupné súbory a skripty na vytvorenie tabuliek a grafov.

## Získanie dát

O prístup k dátovým sadám požiadajte vedúceho projektu a použite spôsob sprístupnenia, ktorý určí. Archívy pripravte v súkromnom pracovnom priestore podľa pokynov k príprave dát v projektovom README. Dátové sady, biometrické snímky, odvodené mapy viazané na snímky a identifikačné protokoly zostávajú v súkromnom úložisku. Do odovzdávaného archívu patria kód, konfigurácie, dokumentácia a agregované výsledky. [Zadanie](../assingment.md) · [Projektové README](../README.md)

## Stav náčrtu

- **Archívna formálna štúdia (25. 11. 2026, `runs/finalne-vysledky/`):** dokončených všetkých 78 checkpointov (200 epoch), validácia, benchmark, oklúzie, testy máp aj finálny test v oboch uzamknutých protokoloch. [Overenie finálneho reportu](priprava-finalneho-testu.md#overenie-po-dokončení)
- **Aktuálny kód a 81-behová matica (po audite):** rozšírený o zjednotenú horizontálnu orientáciu (`orientation: horizontal`), `batch_mixing: mixed_databases`, 300 epoch, `deit_patch8` pri 224 px, fúzovaný `SHViT-S1` BN benchmark, dvojitú kalibráciu (`1 %` a `0,1 % FMR`), Fix 1/Fix 2 ROI pre surové snímky `finger_vein_database` (`lee_mask_deskewed.yaml`, `roi_table.yaml`) a povinný `$SCRATCHDIR` výpočtový životný cyklus PBS skriptov (`jobs/README.md`). Pre-ROI vlna `finger-vein-2026-final` (54/75 natrénovaných, 17/75 zvalidovaných) bola predčasne ukončená a archivovaná ako baseline; na RTX 6000 prebehol validačný ROI audit (vyhral Fix 1 `Deskewed LeeMask`). [Experimenty](experimenty.md) · [Plán behu na MetaCentre](../jobs/METACENTRUM_RUN_PLAN.md)
