# 4. Príprava finálneho testu a reportu

MetaCentrum, 24. 11. 2026. Kontrola pripravenosti a skúška pracovného postupu pred ostrým meraním. [Uzamknuté porovnania](porovnania-validacia.md)

## Reálne vstupy

CPU job `25932136.pbs-m1.metacentrum.cz` overil **78 checkpointov a kalibrácií**, **156 validačných exportov** vrátane surových skóre, vybrané analýzy a kohortu benchmarku. Súhlasia aj hashe oboch testovacích protokolov a verzie generátora reportu. Archív pre scratch obsahuje všetkých **17 362 súborov z manifestu** a samotný manifest má uzamknutý kontrolný súčet.

Zámky zostali zhodné s bodom 3 a počet reálnych testových exportov pri kontrole bol **0**.

## Skúšobné spustenie

GPU job `25932137.pbs-m1.metacentrum.cz` prešiel na NVIDIA L40S za 11 minút a 8 sekúnd s kódom 0. Použil rovnaké skripty ako pripravená ostrá fáza.

Skúška používa dve malé siete a vygenerované snímky s vlastným tréningovým, validačným a testovacím rozdelením. Používa rovnaký vstup do finálneho vyhodnotenia ako ostrá fáza. Preveruje načítanie dát zo scratchu, uzavretý aj otvorený protokol, oklúzie, mazanie oblastí máp, zachovanie validačných prahov a spoločný report.

Skúška simuluje aj prerušenie medzi zápisom surových skóre a súboru s metrikami. Postup uloží neuzavretý export do obnovovacieho priečinka a znovu spracuje rozpracovaný protokol. V skúške sa obnovil jeden rozpracovaný export. Všetkých 18 ostatných kontrolovaných artefaktov ostalo identických vrátane času zápisu. Syntetický report ukončil kontrolu s 8 vyhodnoteniami, 128 riadkami oklúzií, 96 riadkami testov máp a nulovým počtom upozornení.

## Pripravené joby na ostrú fázu

| Fáza | Zdroje | PBS walltime |
|---|---|---:|
| Vyhodnotenie všetkých 78 checkpointov vrátane plánovaných analýz | 1 GPU, 4 CPU vlákna, 16 GB RAM a 4 GB lokálneho scratchu | 10 h |
| Report po úspešnom ukončení GPU jobu | 4 CPU vlákna, 16 GB RAM | 30 min |

Súčet strojových časov validačných GPU jobov bol **146,6 minúty**. V teste je približne **1,94-krát viac sond**, 3,77 až 4,01-krát viac verifikačných párov a 200 bootstrapových opakovaní oproti 100 pri validácii. Pre sekvenčný test na jednom GPU je plánovaný odhad 8 h a 25 % rezerva. Pre report je odhad 24 minút a rovnaká rezerva.

Na MetaCentre sú pod `runs/studies/finger-vein/queue/final-20261124/` pripravené `final-score.pbs`, `final-report.pbs` a `launch-contract.json`. GPU job použije uložený `final-test.json` a plný rozsah štúdie. CPU job sa pri ostrom spustení zaradí za úspešný GPU job cez `depend=afterok`. Report skontroluje rozsah oboch protokolov, výstupy analýz a benchmark a vytvorí tabuľky uzamknutých porovnaní po seedoch a databázach v `locked-comparisons-seeds.csv` a `locked-comparisons-summary.csv`. Súhrn oboch skúšok a hashe pripravených skriptov sú v `preflight-status.json`.

Po dokončení sa v reporte očakáva **312 čistých vyhodnotení** za validáciu a test, **2 880 oklúznych riadkov**, **1 080 riadkov testov máp** a **36 benchmarkových meraní**. [Plán](../plan.md#17-remaining-metacentrum-jobs)

Lokálne prešlo aj šesť existujúcich testov orchestrácie a limitov PBS.

## Odoslanie na MetaCentrum

PBS prijalo ostrý GPU test `25932510.pbs-m1.metacentrum.cz` a CPU report `25932511.pbs-m1.metacentrum.cz`. Kontrola potvrdila limity 10 hodín a 30 minút a závislosť `afterok`. Report dostane povolenie na spustenie po úspešnom dokončení testu.

## Overenie po dokončení

Oba joby skončili 25. 11. 2026 s návratovým kódom 0.

| Job | Pridelený čas | Namerený čas | Výsledok |
|---|---:|---:|---|
| GPU `25932510.pbs-m1.metacentrum.cz` | 10 h | 4 h 25 min 13 s | 156 testových exportov pre 78 checkpointov v closed-set a open-set na NVIDIA RTX 2080 Ti |
| CPU `25932511.pbs-m1.metacentrum.cz` | 30 min | 11 min 13 s | Finálny report so stavom `complete` a 0 upozorneniami v `warnings.json` |

Report obsahuje 312 vyhodnotení za validáciu a test, 2 880 riadkov oklúzií, 1 080 riadkov testov máp a 36 benchmarkových meraní. Pokrýva všetkých 46 uzamknutých porovnaní v dvoch tabuľkách s 11 040 riadkami po seedoch a 3 680 súhrnnými riadkami.

Nezávislá kontrola porovnala 156 testových exportov s uzamknutými identifikátormi checkpointov a protokolov, prahy s validačnými kalibráciami a kontrolné súčty so skutočnými súbormi surových skóre. Overila aj zhodu testových metrík v tabuľke so zdrojovými exportmi a prepočítala rozdiely všetkých uzamknutých dvojíc. Súhrn kontroly je v `completion-audit.json`.

PBS zaznamenalo pri CPU jobe využitie celého prideleného 16 GB limitu a do logu po vypísaní stavu `complete` zapísalo hlášku `Cgroup memsw limit exceeded`. Obe tabuľky párových porovnaní, metriky, analýzy a všetkých 157 PNG grafov sú kompletné. Lokálna kópia prešla kontrolou počtov riadkov a kontrolných súčtov oboch manifestov a PNG blokov.

Agregované výsledky, manifesty, stav reportu a oba PBS logy sú uložené v lokálnom `runs/final-2026-11-25/`. Na MetaCentre sú v adresári štúdie `queue/final-20261124/`. Surové skóre zostáva v súkromnom adresári štúdie.
