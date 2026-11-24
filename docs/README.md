# Biometrická identifikácia podľa žíl prsta

Pracovný náčrt dokumentácie k projektu. Skúmame, pri akom množstve tréningových dát, rozlíšení a úrovni zakrytia prináša transformer lepšiu identifikáciu než konvolučná sieť. Systém zo snímky vytvára embedding prsta, porovná ho s galériou a vráti identitu so skóre alebo rozhodnutie „neznámy“. Pri predikcii vie uložiť aj mapu vysvetlenia.

## Obsah

- [Požiadavky zadania a ich splnenie](zadanie.md) spájajú jednotlivé body s implementáciou, overením a výsledkami potrebnými na obhajobu.
- [Vybrané modely](modely.md) opisujú rozdiely medzi DeiT-Tiny, SHViT-S1 a oboma variantmi ConvNeXt.
- [Metodika](metodika.md) pokrýva dáta, predspracovanie, tréning, validáciu, oklúzie a interpretáciu.
- [Experimenty a výsledky](experimenty.md) uvádzajú formálnu maticu, vykonané testy a štruktúru finálnych výsledkov.
- [Benchmark latencie a pamäte](benchmark-latencie.md) uvádza porovnateľné merania 36 checkpointov a ich validačnú kvalitu.
- [Spustenie a reprodukcia](reprodukovatelnost.md) opisujú používateľský program, výstupné súbory a skripty na vytvorenie tabuliek a grafov.

## Získanie dát

O prístup k dátovým sadám požiadajte vedúceho projektu a použite spôsob sprístupnenia, ktorý určí. Archívy pripravte v súkromnom pracovnom priestore podľa pokynov k príprave dát v projektovom README. Dátové sady, biometrické snímky, odvodené mapy viazané na snímky a identifikačné protokoly zostávajú v súkromnom úložisku. Do odovzdávaného archívu patria kód, konfigurácie, dokumentácia a agregované výsledky. [Zadanie](../assingment.md) · [Projektové README](../README.md)

## Stav náčrtu

Tréning, formálna validácia, analýzy oklúzií a máp aj benchmark latencie a pamäte sú dokončené. Ďalšie kroky pokrývajú spoločné vyhodnotenie, výber finálnych porovnaní a test. [Stav behov a dôkazy](experimenty.md)
