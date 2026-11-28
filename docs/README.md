# Biometrická identifikácia podľa žíl prsta

Pracovný náčrt dokumentácie k projektu. Skúmame, pri akom množstve tréningových dát, rozlíšení a úrovni zakrytia prináša transformer lepšiu identifikáciu než konvolučná sieť. Systém zo snímky vytvára embedding prsta, porovná ho s galériou a vráti identitu so skóre alebo rozhodnutie „neznámy“. Pri predikcii vie uložiť aj mapu vysvetlenia.

## Obsah

- [Požiadavky zadania a ich splnenie](zadanie.md) spájajú jednotlivé body s implementáciou, overením a výsledkami potrebnými na obhajobu.
- [Diagram projektu](diagram-projektu.md) vizuálne zhrňuje dátový tok, predspracovanie, oklúzie, vysvetliteľnosť a voliteľnú subdivíziu.
- [Vybrané modely](modely.md) opisujú rozdiely medzi DeiT-Tiny, SHViT-S1 a oboma variantmi ConvNeXt.
- [Metodika](metodika.md) pokrýva dáta, predspracovanie (vrátane Fix 1/Fix 2 ROI), tréning, validáciu, oklúzie a interpretáciu.
- [Voľba prahu FMR](fmr.md) zdôvodňuje primárny pracovný bod `1 % FMR` a doplnkový prísnejší bod `0,1 % FMR` vzhľadom na počty impostor párov (pravidlo *Rule of 30*).
- [Experimenty a výsledky](experimenty.md) uvádzajú formálnu maticu, vykonané testy a štruktúru finálnych výsledkov.
- [Výsledky validácie, oklúzie a máp](vysledky-validacie.md) obsahujú kompletné validačné metriky všetkých 81 checkpointov ROI štúdie (`1 %` aj `0,1 % FMR`, EER, oklúzie, vysvetlenia).
- [Benchmark latencie a pamäte](benchmark-latencie.md) uvádza izolované merania 39 checkpointov na NVIDIA A40 vrátane fúzovaných `BatchNorm` vrstiev pre `SHViT-S1`.
- [Vyhodnotenie validácie a uzamknutie porovnaní](porovnania-validacia.md) zdôvodňuje výber referencií a šírky embeddingu (`d = 512`) a uvádza rozsah 81-behového finálneho testu.
- [Príprava a priebeh finálneho testu a reportu](priprava-finalneho-testu.md) zaznamenáva kontrolu vstupov a dokončenie ostrého finálneho testu (`81/81`) aj reportu (`26075546`, `warnings.json == []`).
- [Výsledky finálneho held-out testu a odporúčania](vysledky-testu.md) obsahujú kompletné testové tabuľky všetkých 27 konfigurácií (`1 %` aj `0,1 % FMR`), paritu `Val vs. Test`, oklúziu, overenie máp a praktické odporúčania k zadaniu.
- [Interpretácia výsledkov](interpretacia-vysledkov.md) vysvetľuje *prečo* výsledky dopadli takto (architektúra × presnosť × FLOPs × latencia, 7 kľúčových zistení a jasný rozdiel medzi `closed-set` a `open-set`).
- [Skripty na auditné grafy (val aj finálny test)](audit-scripts/README.md) obsahujú generátor všetkých 15 + 1 auditných grafov (`generate_audit_charts.py --split test`, už vygenerované v `runs/final-roi-study-2026-11-27/audit-figures/`).
- [TODO pre LaTeX dokumentáciu a poster](doku/dokuTODO.md) obsahuje sekčný checklist presných testových čísel a grafov na prepísanie do `docs/doku/doc.tex`, `docs/doku/generate_doc_figures.py` a `poster/letacek.tex`.
- [Spustenie a reprodukcia](reprodukovatelnost.md) opisujú používateľský program, výstupné súbory a skripty na vytvorenie tabuliek a grafov.

## Získanie dát

O prístup k dátovým sadám požiadajte vedúceho projektu a použite spôsob sprístupnenia, ktorý určí. Archívy pripravte v súkromnom pracovnom priestore podľa pokynov k príprave dát v projektovom README. Dátové sady, biometrické snímky, odvodené mapy viazané na snímky a identifikačné protokoly zostávajú v súkromnom úložisku. Do odovzdávaného archívu patria kód, konfigurácie, dokumentácia a agregované výsledky. [Zadanie](../assingment.md) · [Projektové README](../README.md)

## Stav náčrtu

- **Finálna 81-behová ROI štúdia (27. 11. 2026, `runs/studies/finger-vein-2026-roi/` — COMPLETE ✅):** dokončených **81/81 tréningov** (300 epoch, horizontálna orientácia, Fix 1 `Deskewed LeeMask`, `mixed_databases`), **324/324 vyhodnotení** (`162 val + 162 held-out test`, `1 %` a `0,1 % FMR`, `2 880` oklúznych + `1 080` explanačných riadkov), **39 A40 latency benchmarkov** (vrátane `fused_bn`) a finálny report (`26075546`, `Exit_status = 0`, `warnings.json == []`). Lokálny kompletný balík vrátane všetkých 16 testovacích auditných grafov je v [`runs/final-roi-study-2026-11-27/`](../runs/final-roi-study-2026-11-27/). [Výsledky validácie](vysledky-validacie.md) · [Výsledky finálneho testu](vysledky-testu.md) · [Príprava a dokončenie finálneho testu](priprava-finalneho-testu.md) · [LaTeX TODO](doku/dokuTODO.md)
- **Archívna referenčná štúdia (25. 11. 2026, `runs/finalne-vysledky/`):** pôvodných 78 checkpointov (200 epoch, bez ROI a otočenia) so zachovanými výsledkami pre porovnanie. [Experimenty](experimenty.md) · [Plán behu na MetaCentre](../jobs/METACENTRUM_RUN_PLAN.md)
