# Zadání projektu: biometrická identifikace pomocí transformerů

## Popis

Cílem projektu je zjistit, za jakých podmínek se vyplatí stavět biometrický extraktor příznaků na transformerové architektuře místo konvoluční sítě. Zkoumá se vliv způsobu tokenizace vstupu a strategie předtrénování na přesnost a odolnost vůči částečnému zakrytí vzorku.

## Požadavky

1. **Architektury:** Natrénujte alespoň 2 transformerové architektury (z toho alespoň jednu publikovanou v posledních 3 letech) a jako referenci konvoluční síť s přibližně stejným počtem parametrů. Výstupem každé sítě je embedding identity.
2. **Tokenizace:** U transformerů porovnejte alespoň 2 varianty rozdělení vstupu na tokeny (např. různá velikost nebo překryv patchů, případně jiné rozlišení vstupu) a vyhodnoťte, zda jemné textury nesoucí identitu vyžadují menší tokeny.
3. **Předtrénování:** Porovnejte alespoň 2 strategie (např. trénování od nuly, doladění předtrénovaného modelu, samoučící se předtrénování na doméně) a vyhodnoťte, jak se výsledek mění s množstvím trénovacích dat – trénujte alespoň se 3 velikostmi trénovací sady.
4. **Odolnost vůči okluzi:** Simulujte částečné zakrytí vzorku alespoň ve 4 úrovních intenzity a alespoň 2 typech (např. souvislý blok, náhodné výpadky tokenů). Porovnejte pokles přesnosti u transformerů a u konvoluční reference.
5. **Vyhodnocení:** Všechny varianty vyhodnoťte v uzavřené i otevřené množině. Práh nastavte na validační části dat pro pevnou FMR a na testovací data ho aplikujte beze změny; uveďte skutečně dosažené FMR a FNMR.
6. **Interpretace:** Z map pozornosti určete, které oblasti vzorku přispívají k rozhodnutí nejvíc, a ověřte je nezávisle (např. zakrytím právě těchto oblastí). Popište, zda odpovídají oblastem, které jsou pro danou modalitu považovány za diskriminativní.
7. **Doporučení:** Doporučte, kdy dává transformer pro danou úlohu smysl a kdy je vhodnější konvoluční síť; doporučení podložte naměřenými výsledky včetně počtu parametrů a latence extrakce embeddingu.

## Návrh experimentů a rozdělení dat

Návrh architektur, výběr strategií předtrénování, metrik a způsobu trénování je vaší prací; zdůvodníte ho v dokumentaci a u obhajoby. Trénovací, validační a testovací část musí být disjunktní podle identit a testovací data použijte pouze pro závěrečné vyhodnocení.

## Data

Datové sady dodá vedoucí projektu po kontaktování. Data nešiřte, nezveřejňujte a neodevzdávejte v archivu; v README uveďte pouze postup, jak je získat.

## Očekávaný výstup

Program, který pro vstupní vzorek vrátí:

- embedding;
- rozhodnutí (nejbližší identita se skóre, nebo „neznámý“);
- mapu pozornosti.

Dále skript, který vygeneruje všechny výsledky z dokumentace (srovnání architektur, variant tokenizace a strategií předtrénování, závislost přesnosti na úrovni okluze a na velikosti trénovací sady).

## Doplňující informace z e-mailu

> Jde o to natrénovat neuronovou síť založenou na transformerech, která bude identifikovat osobu. Předpokládá se, že výstupem bude x-dimenzionální vektor, který bude určovat identitu. Data byste si tak měli rozdělit na trénovací a validační. A zkusit různé velikosti vektorů a jejich vliv na přesnost.
