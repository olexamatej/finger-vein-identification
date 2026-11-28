# 2. Benchmark latencie a pamäte (NVIDIA A40, 39 checkpointov)

MetaCentrum, 27. 11. 2026. PBS job `26041303.pbs-m1.metacentrum.cz` zmeral v jednej izolovanej GPU kohorte **39 checkpointov** v **13 plno-dátových nastaveniach** (všetky 3 seedy: 42, 67, 69; zahŕňa `DeiT-Patch8`, šírky `d = 128/256/512` aj fúzované `Conv+BN` vrstvy pre `SHViT-S1`).

## Podmienky merania

- Jeden akcelerátor **NVIDIA A40**, CPU **AMD EPYC 7543 32-Core Processor**, Linux 6.12, PyTorch `2.14.1+cu130`, CUDA `13.0`.
- `FP32` s vypnutým TF32 (`float32_matmul_precision: highest`), dve CPU vlákna, batch 1 a jedna pevná validačná sonda z `FV-USM` (`sha256: d93887779195f9b5...`) načítaná z lokálneho `$SCRATCHDIR`.
- 30 zahrievacích a 200 meraných opakovaní pre každý meraný úsek s explicitnou CUDA synchronizáciou.
- Pre **`SHViT-S1`** benchmark naviac zmeral inferenciu po reparametrizácii `timm.utils.reparameterize_model` (fúzia všetkých **73 vrstiev `BatchNorm2d`** do predchádzajúcich konvolúcií, overená numerická zhodnosť `< 10⁻⁴`).

## Latencia, pamäť a validačná kvalita

Latencie sú v ms vo formáte **medián / p95** (medián cez 3 seedy z `latency.csv`). Validačné metriky sú makropriemery zo 4 databáz a 3 seedov z `summary.csv`.

| Model | Inicializácia | px / dim. | Samotný embedding (ms) | Od obrázka po embedding (ms) | Fúzovaný BN (GPU / celkom) | Špička VRAM (MiB) | Rank‑1 | DIR | FPIR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Femto | ImageNet | 224 / 256 | **2,868 / 2,923** | **3,942 / 3,989** | — | 36,2 | 97,59 % | 97,39 % | 22,91 % |
| ConvNeXt-Femto | ImageNet | 288 / 256 | 2,875 / 3,034 | 4,025 / 4,147 | — | 40,1 | 97,86 % | **98,04 %** | 21,38 % |
| ConvNeXt-Femto | Od nuly | 224 / 256 | 2,860 / 2,904 | 3,898 / 4,057 | — | 36,2 | 92,95 % | 93,95 % | 34,50 % |
| ConvNeXt Matched | Od nuly | 224 / 256 | 2,887 / 2,949 | 3,901 / 4,022 | — | 40,2 | 93,32 % | 93,25 % | 29,49 % |
| DeiT-Patch8 | ImageNet | 224 / 256 | 3,138 / 3,172 | 4,135 / 4,197 | — | 38,6 | 87,16 % | 86,91 % | 30,48 % |
| DeiT-Tiny | ImageNet | 224 / 128 | 3,097 / 3,132 | 4,157 / 4,297 | — | 32,7 | 95,42 % | 94,97 % | 22,52 % |
| DeiT-Tiny | ImageNet | 224 / 256 | 3,117 / 3,162 | 4,208 / 4,306 | — | 33,5 | 97,18 % | 96,47 % | 24,71 % |
| **DeiT-Tiny** | **ImageNet** | **224 / 512** | **3,118 / 3,269** | **4,158 / 4,284** | — | **35,0** | **97,94 %** | 97,88 % | 16,36 % |
| DeiT-Tiny | ImageNet | 288 / 256 | 3,215 / 3,255 | 4,384 / 4,465 | — | 35,0 | 96,29 % | 96,78 % | 25,49 % |
| DeiT-Tiny | Od nuly | 224 / 256 | 3,119 / 3,152 | 4,156 / 4,264 | — | 33,5 | 82,64 % | 82,84 % | 28,76 % |
| SHViT-S1 | ImageNet | 224 / 256 | 7,209 / 7,484 | 8,219 / 8,433 | **5,261 / 6,326** | 35,5 | 95,67 % | 95,00 % | 17,58 % |
| SHViT-S1 | ImageNet | 288 / 256 | 7,167 / 7,393 | 8,261 / 8,709 | **5,201 / 6,316** | 36,9 | 96,46 % | 96,24 % | **14,93 %** |
| SHViT-S1 | Od nuly | 224 / 256 | 7,176 / 7,380 | 8,289 / 8,749 | **5,281 / 6,317** | 35,5 | 95,67 % | 95,54 % | 20,68 % |

Samotný embedding sa meral so vstupným tensorom už na GPU; celková latencia zahŕňa načítanie obrázka, predspracovanie (vrátane orientácie a letterboxu), prenos na GPU a výpočet embeddingu. Špička VRAM je maximum alokovanej pamäte PyTorch cez tri seedy.

## Parametre, FLOPs a rozpad réžie

| Model | Inicializácia | px / dim. | Parametre extraktora (mil.) | GFLOPs | Príprava (ms) | Prenos (ms) | Fúzované BN vrstvy |
|---|---|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Femto | ImageNet | 224 / 256 | 4,932 | 1,559 | 0,824 | 0,065 | 0 |
| ConvNeXt-Femto | ImageNet | 288 / 256 | 4,932 | 2,576 | 0,885 | 0,120 | 0 |
| ConvNeXt-Femto | Od nuly | 224 / 256 | 4,932 | 1,559 | 0,815 | 0,080 | 0 |
| ConvNeXt Matched | Od nuly | 224 / 256 | 5,767 | 1,822 | 0,817 | 0,065 | 0 |
| DeiT-Patch8 | ImageNet | 224 / 256 | 5,551 | **14,071** | 0,811 | 0,080 | 0 |
| DeiT-Tiny | ImageNet | 224 / 128 | 5,550 | 2,507 | 0,814 | 0,080 | 0 |
| DeiT-Tiny | ImageNet | 224 / 256 | 5,574 | 2,507 | 0,833 | 0,080 | 0 |
| DeiT-Tiny | ImageNet | 224 / 512 | 5,624 | 2,507 | 0,817 | 0,080 | 0 |
| DeiT-Tiny | ImageNet | 288 / 256 | 5,574 | 4,520 | 0,890 | 0,121 | 0 |
| DeiT-Tiny | Od nuly | 224 / 256 | 5,574 | 2,507 | 0,816 | 0,080 | 0 |
| SHViT-S1 | ImageNet | 224 / 256 | 6,092 | **0,482** | 0,809 | 0,080 | **73** |
| SHViT-S1 | ImageNet | 288 / 256 | 6,092 | 0,788 | 0,885 | 0,120 | **73** |
| SHViT-S1 | Od nuly | 224 / 256 | 6,092 | **0,482** | 0,812 | 0,065 | **73** |

## Hlavné závery z merania rýchlosti

- **Rýchlosť vs. presnosť pri 224 px:** `ConvNeXt-Femto` je najrýchlejší (`2,87 ms` GPU / `3,94 ms` celkom), `DeiT-Tiny` zaostáva len o **`0,25 ms`** (`3,12 ms` GPU / `4,16–4,21 ms` celkom).
- **Rozšírenie embeddingu (`d = 128 → 256 → 512`) je zadarmo:** na A40 sa GPU latencia nezmenila (`3,097 → 3,117 → 3,118 ms`) a VRAM narástla iba o `1,5 MiB` (`33,5 → 35,0 MiB`), pričom `d = 512` priniesol najvyšší Rank‑1 celej štúdie (`97,94 %`) a znížil FPIR o `8,35 p. b.`.
- **FLOPs ≠ batch-1 GPU latencia:** `SHViT-S1` má najnižšie FLOPs (`0,482 GFLOPs`), no najviac drobných kernelov (73 BN vrstiev), takže pred fúziou trvá `7,21 ms`. Reparametrizácia `fused_bn` zrazí GPU čas o **`−27 %`** na **`5,26 ms`** (`6,33 ms` celkom). Naopak `DeiT-Patch8` má **5,6× viac FLOPs** než `DeiT-Tiny` (`14,071` vs. `2,507 GFLOPs`), no na silnej A40 pri `batch = 1` sa stále drží na `3,14 ms` (rozdiel sa prejaví až pri väčších dávkach alebo na CPU/edge zariadeniach).

## Artefakty

Surové merania sú v [`runs/final-roi-study-2026-11-27/report/latency.csv`](../runs/final-roi-study-2026-11-27/report/latency.csv) a agregát v [`latency-summary.csv`](../runs/final-roi-study-2026-11-27/report/latency-summary.csv) (MetaCentrum PBS job `26041303`). Archívny benchmark 36 checkpointov na RTX 2080 Ti ostáva zachovaný v `runs/finalne-vysledky/report/`. [Výsledky validácie](vysledky-validacie.md) · [Porovnania](porovnania-validacia.md) · [Výsledky finálneho testu](vysledky-testu.md)
