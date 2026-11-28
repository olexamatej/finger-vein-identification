# Spustenie a reprodukcia

Podrobné príkazy sú v projektovom README a v návode pre MetaCentrum. Príklady nižšie predpokladajú spustenie z koreňa repozitára, pripravené prostredie a súkromné dáta sprístupnené vedúcim projektu. [Projektové README](../README.md) · [MetaCentrum](../jobs/README.md)

## Ukážka programu

Na ukážku použijeme hotový transformerový checkpoint, galériu a kalibráciu tej istej databázy. Príkaz zapíše embedding, identifikačné rozhodnutie a mapu pozornosti do nových výstupných adresárov.

```bash
uv run python scripts/infer.py predict \
  --checkpoint BEST_CHECKPOINT \
  --image SUKROMNA_SNIMKA \
  --gallery GALERIA \
  --calibration VALIDACNA_KALIBRACIA \
  --output runs/demo/prediction \
  --explanation-dir runs/demo/attention
```

| Výstup | Obsah |
| --- | --- |
| `embeddings.pt` | Normalizované embeddingy sond a ich väzba na predspracovanie |
| `predictions.json` | Rozhodnutie pre snímku, kandidát so skóre, použitý prah a odkaz na riadok embeddingu |
| `attention/*.png` a `attention/*.pt` | Prekrytie na pôvodnej snímke a numerická mapa s metadátami |

Galériu pripraví `infer.py enroll` zo snímok s identitami alebo z uloženého protokolu. Pri skóre pod prahom zapíše predikcia rozhodnutie `unknown` a uloží skóre najbližšieho kandidáta. Skupinu osoby doplní, ak ju galéria obsahuje. Pri CNN treba k predikcii použiť `--explanation-method score`, ktorý uloží atribúciu ku skóre. Pomocné režimy `encode` a `match` umožňujú overiť extrakciu a porovnanie samostatne. [Inferenčné CLI](../scripts/infer.py) · [Inferenčný kód](../src/inference.py)

## Reprodukcia štúdie

1. **Pripraviť plán.** Režim `plan` v `scripts/reproduce_results.py` vytvorí `study.json` s ID behov a uloží konkrétne konfigurácie. Zviaže plán s hashom manifestu, zdrojového kódu a zámku závislostí. GPU štúdia má v konfigurácii explicitný CUDA runtime.
2. **Trénovať po ID.** Režim `train` s `--run-id ID` trénuje podľa uloženého receptu. Pri existujúcom `latest.pt` obnoví beh, pri overenom `trained.json` preskočí hotový tréning. Na MetaCentre každý PBS job (`jobs/experiments-pair.pbs`, `jobs/experiments.pbs`, `jobs/train.pbs`) skopíruje dataset aj prípadný `latest.pt` do lokálneho `$SCRATCHDIR`, prepne sa cez `cd "$SCRATCHDIR"`, všetky medzicheckpointy a logy zapisuje výhradne lokálne a až pri ukončení (cez `EXIT`/`TERM` trap) raz zosynchronizuje finálne artefakty na `/storage` a zavolá `clean_scratch`. [Politika `$SCRATCHDIR`](../jobs/README.md#mandatory-scratchdir-compute-policy-do-not-compute-on-storagebrno2) · [Plán 81-behovej štúdie](../jobs/METACENTRUM_RUN_PLAN.md)
3. **Získať validačné výsledky.** `evaluate --split val` použije `best.pt` a disjunktnú validačnú kalibráciu, uloží obidva protokoly a podľa výberu v štúdii spustí oklúziu a mazanie. Pri dvanástich kandidátoch na šírku treba najprv získať ich closed-set validačný výsledok.
4. **Spustiť zvolené šírky.** Režim `select` vytvorí `embedding-selection.json` so šiestimi novými ID. Nasleduje tréning a validácia týchto variantov.
5. **Zmerať výpočtové náklady.** Režim `benchmark` použije rovnakú súkromnú netestovaciu snímku, batch 1, rovnaké rozlíšenie, hardvér, presnosť, počet vlákien, warmup a počet meraní. Meria prípravu obrázka, prenos, samotnú extrakciu aj celkovú latenciu oddelene; pri modeloch s `BatchNorm` (`SHViT-S1`) navyše meria fúzovaný `Conv+BN` priechod (`fused_bn`). Výsledky eviduje podľa kohorty merania.
6. **Uzamknúť porovnania a testovacie protokoly.** Pred finálnym testom sa zafixujú hashe checkpointov, kalibrácií (hlavný bod FMR 1 % aj doplnkový FMR 0,1 %) a protokolov v `final-test.json`. [Rozhodnutia a kontrolné súčty](porovnania-validacia.md)
7. **Vyhodnotiť záverečný test.** Pripravený PBS skript spustí `evaluate --split test --final-test` pre celý zoznam 81 behov, overí uzamknutý manifest a použije uložené validačné prahy. Dokončený testovací report je lokálne verzovaný v [`runs/final-roi-study-2026-11-27/`](../runs/final-roi-study-2026-11-27/). [Priebeh finálneho testu](priprava-finalneho-testu.md) · [Výsledky testu](vysledky-testu.md)
8. **Vygenerovať tabuľky a grafy.** Režim `report` alebo `plots` spracuje uložené výsledky (`warnings.json == []` potvrdzuje úplnosť). Dodatočných **16 auditných grafov** (`01`–`16`) generuje [`docs/audit-scripts/generate_audit_charts.py`](audit-scripts/generate_audit_charts.py). Pre validačné ladenie LR pred uzamknutím tréningu slúži `scripts/tune_lr.py`; pre offline ROI tabuľku (Fix 2) `scripts/build_roi_table.py`. [Voľba prahu FMR](fmr.md)

[Orchestrátor experimentov](../scripts/reproduce_results.py) · [Príkazy štúdie](../experiments.md#orchestrator-commands) · [Meranie latencie](../src/benchmark.py)

Report pre existujúcu štúdiu vytvoríme týmto príkazom.

```bash
uv run python scripts/reproduce_results.py --mode report --output STUDY_DIR
```

## Súbory pre výslednú dokumentáciu

| Súbor alebo skupina | Využitie |
| --- | --- |
| `study.json`, `inputs.json`, `val-protocols.json`, `final-test.json` | Dôkaz uzamknutých nastavení, vstupov a finálneho testu |
| `runs/<run_id>/history.json`, `trained.json`, `best.pt` | Priebeh tréningu, ukončenie všetkých epoch a identita checkpointu |
| `runs/<run_id>/calibration.json`, `val-closed.json`, `val-open.json` a testovacie analógie | Prahy, výsledky vyhodnotenia a počty na stanovenie skutočného FMR a FNMR |
| `report/runs.csv`, `metrics.csv`, `operating-points.csv`, `summary.csv`, `paired-deltas.csv` | Stav matice, metriky po databázach, doplnkové pracovné body (FMR 0,1 %), súhrny podľa seedov a párové rozdiely |
| `report/occlusion.csv`, `explanations.csv`, `latency-summary.csv` | Porovnanie zakrytia, výsledky mazania oblastí a náklady extrakcie vrátane fúzovanej BN latencie |
| Grafy v `report/` | Krivky pri rozličných podieloch dát a nastaveniach, prehľadné ROC/DET (nízke FMR 0–10 %), CMC, open-set `fpir-dir-*.png`, efekty oklúzie a mazania a porovnateľné merania latencie |

S tabuľkami sa uchovávajú väzby na checkpoint, protokol, kalibráciu a surové skóre. V odovzdávanej dokumentácii stačí uviesť agregované merania a postup ich reprodukcie. [Výstupy štúdie](../experiments.md#study-outputs-to-inspect) · [Generátor reportov](../src/reporting.py)
