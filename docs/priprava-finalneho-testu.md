# 4. Príprava a priebeh finálneho testu a reportu

MetaCentrum, 27. 11. 2026. Kontrola pripravenosti a spustenie finálneho held-out testu pre **81-behovú ROI-štandardizovanú štúdiu** `runs/studies/finger-vein-2026-roi/`. [Uzamknuté porovnania](porovnania-validacia.md)

## Kontrola vstupov pred ostrým testom (81/81)

Celý validačný a benchmarkový pipeline prebehol v lokálnom `$SCRATCHDIR` podľa [jobs/README.md](../jobs/README.md) a [jobs/METACENTRUM_RUN_PLAN.md](../jobs/METACENTRUM_RUN_PLAN.md):

| Fáza / PBS job | Stav | Výsledok |
|---|---|---|
| Tréning + validácia 75 počiatočných behov (`experiments-pair.pbs`) | Dokončené (`0`) | 75/75 natrénovaných (300 epoch) a zvalidovaných (`closed` + `open`, oklúzie, vysvetlenia) |
| Výber šírky `26041262.pbs-m1.metacentrum.cz` | Dokončené (`0`) | Zvolený `DeiT-Tiny ImageNet`; pridaných 6 behov (`d = 128` a `d = 512` × 3 seedy) |
| Tréning + validácia 6 behov šírky `26041297–26041302` | Dokončené (`0`) | 6/6 natrénovaných a zvalidovaných → **81/81 behov hotových** |
| Benchmark latencie `26041303.pbs-m1.metacentrum.cz` | Dokončené (`0`) | 39/39 plno-dátových checkpointov na jednej **NVIDIA A40** vrátane `fused_bn` (73 BN vrstiev pre SHViT) |
| Validačný report `26041304.pbs-m1.metacentrum.cz` | Dokončené (`0`) | 81/81 behov, `162` validačných exportov, `1 440` oklúznych a `540` explanačných riadkov, **`warnings.json == []`** |

V čase odoslania ostrého testu neexistovali žiadne predčasné testovacie exporty (`0/81`) a všetky validačné prahy (`1 %` aj `0,1 % FMR`) boli zmrazené.

## Priebeh a dokončenie ostrého finálneho testu (**100 % COMPLETE ✅**)

| Fáza / beh | Zdroje | Čas | Stav (27. 11. 2026, 23:31 CET) |
|---|---|---:|---|
| Finálny test — 65/81 behov (`26044014.pbs-m1.metacentrum.cz`, `grogu1`) | 1 GPU, 4 CPU, 24 GB RAM, `$SCRATCHDIR` | 5 h 20 min | **Dokončené & stagované** (`65/81` testov, `16/18` oklúzií, `9/9` closed vysvetlení + `final-test.json`) |
| Finálny test — zvyšných 17/81 `SHViT-S1` behov (paralelne, 15 workerov) | `NVIDIA A100-PCIE-40GB`, 30 vCPU, 221 GB RAM | 11 min 08 s | **Dokončené (`17/17`, `failed=0`)** a zlúčené späť na MetaCentrum (`81/81` komplet) |
| Finálny report (`26075546.pbs-m1.metacentrum.cz`, `elmu1-6`) | 4 CPU, 20 GB RAM, `$SCRATCHDIR` | 3 min 59 s | **Dokončené (`Exit_status = 0`, `warnings.json == []`)** |

Overené výstupy zlúčeného finálneho balíka (`runs/studies/finger-vein-2026-roi/report/` a lokálna kópia v `runs/final-roi-study-2026-11-27/`):
- **324 / 324 čistých vyhodnotení** (`162` validácia + `162` test, `540` súhrnov v `summary.csv`),
- **2 880 / 2 880 riadkov oklúzie** (`1 440 val + 1 440 test` v `occlusion.csv`),
- **1 080 / 1 080 riadkov testov máp** (`540 val + 540 test` v `explanations.csv`),
- **39 / 39 A40 latency benchmarkov** (`latency.csv` / `latency-summary.csv`),
- **`warnings.json == []`** a jednotný `final_test_manifest_sha256` (`0c0cce8624178334...`) na všetkých `162/162` test riadkoch (`0` na val).
- Všetkých **16 auditných grafov pregenerovaných na testovacej sade** v `runs/final-roi-study-2026-11-27/audit-figures/` (vrátane `16_val_vs_test_parity.png`) a spísaný `runs/final-roi-study-2026-11-27/FINAL-TEST-AUDIT.md`.

## Pregenerovanie všetkých auditných grafov po dobehnutí testu

Všetky auditné grafy (`01`–`15` + bonusový `16_val_vs_test_parity.png`) je možné jedným príkazom pregenerovať na finálnej testovacej sade pomocou skriptu [docs/audit-scripts/generate_audit_charts.py](audit-scripts/generate_audit_charts.py) (podrobný návod v [docs/audit-scripts/README.md](audit-scripts/README.md)):

```bash
# 1. Stiahnuť finálny report/ (CSV + JSON) z MetaCentra a overiť warnings.json == []
mkdir -p runs/final-test-report
rsync -avz --include='*.csv' --include='*.json' --exclude='*' \
  olexamatej@skirit.metacentrum.cz:/path/to/storage \
  runs/final-test-report/

# 2. Pregenerovať všetkých 16 grafov na held-out testovacej sade (--split test)
python3 docs/audit-scripts/generate_audit_charts.py \
  --split test \
  --report-dir runs/final-test-report \
  --forensics runs/audit-27-11-data/runs_forensics_v2.json \
  --out-dir runs/final-test-audit-figures
```

*(Skript je zámerne uložený v `docs/audit-scripts/`, nie v `scripts/`, aby nemenil `source_sha256` štúdie `47d2748`.)*

---

## Archívny referenčný beh (78-behová pred-ROI štúdia, 25. 11. 2026)

Predchádzajúca formálna 78-behová štúdia (200 epoch, bez horizontálneho otočenia a bez ROI orezu) prešla kompletným finálnym testom na MetaCentre a zostáva zachovaná ako historický baseline v `runs/final-2026-11-25/` a `runs/finalne-vysledky/`:

| Archívny job | Pridelený čas | Namerený čas | Výsledok |
|---|---:|---:|---|
| GPU `25932510.pbs-m1.metacentrum.cz` | 10 h | 4 h 25 min 13 s | 156 testových exportov pre 78 checkpointov na RTX 2080 Ti (kód `0`) |
| CPU `25932511.pbs-m1.metacentrum.cz` | 30 min | 11 min 13 s | Finálny report `complete`, `warnings.json == []`, 312 čistých vyhodnotení, 36 benchmarkov |
