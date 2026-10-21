# attention-is-all-you-face

Biometric identity embeddings with transformers, compared with a convolutional
baseline. See [the assignment](assingment.md) for the project requirements.

## Setup

This project uses [uv](https://docs.astral.sh/uv/) to manage Python, dependencies,
and the virtual environment. On Linux/macOS (or WSL), run:

```bash
bash setup.sh
source .venv/bin/activate
```

The script installs uv locally in `.tools/bin/` if needed, obtains Python 3.12
if it is not installed, creates `.venv`, installs the exact versions from
`uv.lock`, and creates `datasets/`. It does not change your shell profiles.
Downloads require internet access and `curl` when bootstrapping uv. The default
setup uses the CPU-only PyTorch wheels, so it does not download the large CUDA
runtime packages. HTTP downloads use a 120-second timeout and five retries;
override `UV_HTTP_TIMEOUT` or `UV_HTTP_RETRIES` if your connection needs more.

`pyproject.toml` defines dependencies; `uv.lock` locks the resolved versions.
`requirements.txt` is a generated compatibility export. To change dependencies
or run code, use uv (replace `uv` with `.tools/bin/uv` if installed locally):

```bash
uv add PACKAGE
uv run python path/to/script.py
uv export --locked --format requirements-txt --no-hashes --output-file requirements.txt
```

## Repository layout

```text
src/              Python source code
scripts/          Dataset preparation and command-line utilities
tests/            Dataset preparation integration tests
dataset/          Original private dataset bundle (ignored by Git)
datasets/         Private local data (empty in the shared repository)
pyproject.toml    Project metadata and dependencies
uv.lock           Reproducible dependency versions
.python-version   Python 3.12
requirements.txt  Generated compatibility export
setup.sh          uv bootstrap and environment setup
assingment.md     Assignment and the additional email note
```

Git does not track empty directories, so `setup.sh` recreates `datasets/` on a
fresh clone. There are no placeholder files inside it.

PyTorch uses its default PyPI builds. GPU availability also depends on your
hardware and driver; check it after setup with:

```bash
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

For a specific CUDA/ROCm build, replace the PyTorch source in `pyproject.toml`
following [uv's PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/),
then regenerate the lockfile and requirements export.

## Obtaining data

Contact the project supervisor to obtain the datasets and access instructions.
Store any supplied data locally in `datasets/`. Do not publish, redistribute,
or include datasets in a submission archive. Both `datasets/` and the legacy
`dataset/` path are ignored by Git. Keep the shared repository's dataset
directory empty; `.gitignore` does not exclude data from manually created archives.

## Experiments

Keep implementation code in `src/` and generated results in `outputs/`,
`checkpoints/`, or `runs/` (ignored by Git). Split data by identity into disjoint
training, validation, and test sets; use the test set only for final evaluation.

## Príprava datasetu

Skript spracuje dodaný `dataset/FingerVein.zip` vrátane vnorených ZIPov.
Dokáže načítať aj priečinok so samostatnými vnútornými ZIPmi.
Pôvodné archívy nemení. Vyžaduje projektové Python prostredie s Pillow a
pre šifrované archívy aj príkaz `7z` alebo `7zz` dostupný v `PATH`
(na Ubuntu/WSL balík `p7zip-full`).

1. Skopírujte `.env.example` do `.env` a nastavte
   `DATASET_ARCHIVE_PASSWORD` na heslo dodané s dátami. Existujúci `.env`
   neprepisujte. Premenná prostredia má prednosť pred `.env`.
2. Spustite z koreňa repozitára:

   ```bash
   .venv/bin/python scripts/prepare_dataset.py
   ```

Pomer je definovaný priamo v `scripts/prepare_dataset.py` konštantou
`SPLIT_RATIOS`: **60 % train, 20 % val, 20 % test**. `SEED = 42` zaručuje
rovnaké rozdelenie pri rovnakých vstupoch a nastaveniach. Rozdelenie prebieha
**podľa osôb v každej databáze**, so zaokrúhlením najväčších zvyškov.
Počty obrázkov preto nemusia dosiahnuť presne 60:20:20. Všetky prsty,
snímky a sessions osoby zostávajú spolu. Číselné identifikátory sú oddelené
menným priestorom databázy; medzi rôznymi databázami sa nepredpokladá
spoločná osoba. Ak by sa dodatočne zistil prekryv dobrovoľníkov medzi
zdrojmi, treba doplniť ich spoločné mapovanie pred ďalšími experimentmi.

Predvolené spracovanie dodaného balíka:

| Zdroj | Použité dáta a identita |
| --- | --- |
| Finger Vein Database | Snímky oboch rúk; trieda = osoba + ruka + prst. |
| MMCBNU_6000 | Iba `ROIs`; trieda = osoba + ruka + prst. `Captured images` sú alternatívne pohľady, nie ďalšie nezávislé vzorky. |
| FV-USM_full | Iba `extractedvein`, obe sessions; trieda = osoba + číslo prsta. |
| FV1, FV2 | Žilové snímky THU, pôvodné Train/Test sa spoja a rozdelia nanovo. Rovnaké číselné ID vo FV1/FV2 sa konzervatívne považuje za tú istú osobu. Názvy neuvádzajú prst, trieda preto ostáva na úrovni dodaného ID. |
| BD-FV-USM | Vynechaná odvodená podmnožina FV-USM s odlišnými názvami prstov; používa sa úplná verzia vyššie. |
| FDT1, FDT2 | Vynechané: textúra povrchu prsta, nie žily. |
| NUPT-FPV | Demo obsahuje 20 ID prstov bez overeného mapovania na osoby. Žilové vzorky sa vynechajú, kým sa nedoplní kompletné `NUPT_SUBJECT_MAP`; odtlačky a ilustračné obrázky sa vynechajú vždy. |

Výber pohľadov možno zmeniť pomocou `MMCBNU_VIEW`, `USM_VIEW` a
`THU_VARIANTS` v skripte. Metadáta macOS, `.git`, `Thumbs.db`, dokumenty
a ďalšie súbory mimo vzoriek sa nekopírujú. Každý vybraný obrázok sa celý
dekóduje na kontrolu integrity. Originálne rozlíšenie, formát a bajty sa
zachovajú; resize, normalizácia a augmentácie patria až do tréningového
loadera. Rovnaké dekódované pixely v rovnakej triede sa uložia iba raz.
Rovnaké pixely s rôznymi identitami alebo poškodené obrázky zastavia
prípravu, aby sa chybné označenia nedostali do experimentov.

Výstup:

```text
datasets/prepared/
  train/<databáza>__<osoba>__<prst>/<pohľad>__<session>__<id>.<formát>
  val/<databáza>__<osoba>__<prst>/...
  test/<databáza>__<osoba>__<prst>/...
  manifest.csv
  excluded.csv
  summary.json
```

Každý split možno načítať cez `torchvision.datasets.ImageFolder`.
`manifest.csv` obsahuje pôvodný archív a cestu, osobu, prst, session,
pohľad, split, relatívnu výstupnú cestu, rozlíšenie a hashe súboru aj
pixelov. `excluded.csv` vysvetľuje každý vynechaný súbor a `summary.json`
uvádza nastavenia a výsledné počty. Všetky tieto súbory sú súkromné dáta
v ignorovanom priečinku `datasets/`.

**Identita prsta a osoba sú odlišné pojmy:** pri žilách rôznych prstov
vznikajú samostatné biometrické triedy, ale rozdelenie sa robí prísnejšie
podľa celej osoby. Triedy vo val/test sú nové, model sa na nich netrénuje.
Pre closed-set vyhodnotenie embeddingov vytvorte gallery/probe z rôznych
snímok tej istej identity *v rámci* val alebo test; pre open-set oddeľte
aj nezaregistrované identity. Prah nastavte iba na val. Sady obsahujú
rôzne rozlíšenia a pohľady; pri porovnávaní modelov filtrujte manifest
na rovnaké zdroje/pohľady a použite rovnaké spracovanie vstupov.
`ImageFolder` prideľuje číselné labely samostatne pre každý split; globálny
identifikátor je stĺpec `identity` v manifeste.

Ďalšie možnosti:

```bash
.venv/bin/python scripts/prepare_dataset.py --help
.venv/bin/python scripts/prepare_dataset.py --output datasets/prepared_v2 --seed 123
.venv/bin/python scripts/prepare_dataset.py --input dataset/FingerVein.zip --temp-dir /tmp
.venv/bin/python -m unittest discover -s tests -v
```

Existujúci výstup sa nikdy neprepisuje; pri novom pomere alebo seede zvoľte
nový `--output`. Príprava potrebuje niekoľko GB dočasného miesta. Výsledný
adresár sa sprístupní až po úspešnom spracovaní a kontrole, že sa osoby,
identity ani identické obrázky neprekrývajú medzi sadami.
