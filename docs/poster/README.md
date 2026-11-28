# Project Poster (`BIO 2026/2027`, FIT BUT)

A1 portrait (`594 × 841 mm`) academic poster summarizing the final-test findings of **Transformers for Biometric Recognition: Tokenization, Pretraining, and Robustness to Occlusion** (78 checkpoints, 4 finger-vein databases, 3 seeds).

## Files in `poster/`

- [`poster.pdf`](poster.pdf) — Print-ready A1 vector PDF (selectable text, crisp vector charts, directly importable into Canva).
- [`poster.png`](poster.png) — Rendered preview image of the poster.
- [`poster.tex`](poster.tex) — Editable LaTeX source (`tcolorbox` + `TikZ` + `SourceSansPro`).
- [`generate_figures.py`](generate_figures.py) — Reproducible Matplotlib script that builds all poster-styled charts from `../runs/finalne-vysledky/report/` and crops the synthetic attention map overlay from `../docs/doku/obrazky/mapy-pozornosti.pdf`.
- `figures/` — Poster-sized vector PDFs and 300 DPI PNGs (`pretraining_datasize`, `occlusion_robustness`, `deletion_test`, `attention_maps`).

## Using This Poster in Canva

Canva natively converts vector PDFs into editable designs (text boxes, shapes, and charts become separate layers):

1. Open [canva.com](https://www.canva.com) and click **Create a design → Import file** (or drag and drop `poster/poster.pdf` onto the Canva home screen).
2. Open the imported design under **Projects** — Canva preserves the A1 canvas size and converts titles, bullets, cards, and callouts into editable elements.
3. Replace `Author Names (xlogin00)` in the header banner with your team's names and FIT logins, and optionally add the FIT BUT logo.
4. If you want to swap or resize individual charts inside Canva, upload the high-resolution transparent/white PNGs from `poster/figures/` directly.

### Color Palette & Typography (for Canva restyling)

| Role | Hex | Usage |
| --- | --- | --- |
| Deep Navy | `#0F2942` | Header banner, section bars, primary headings |
| Biometric Teal | `#1F6F78` | ConvNeXt-Femto series, clean baseline accents |
| Warm Terracotta | `#C44D29` | DeiT-Tiny series, occlusion highlight callouts |
| Slate Indigo | `#5B4B9A` | SHViT-S1 series, scratch-training callout |
| Soft Canvas | `#F3F6FA` | Page background |
| Card Border | `#D5DFE9` | Subtle 1 pt card outlines |
| Font | **Source Sans Pro** (or **Source Sans 3** in Canva) | Headings & body |

## Editing & Rebuilding Locally (LaTeX)

1. Update author names on line 137 of `poster.tex` (`Author Names (xlogin00)`).
2. Regenerate charts (only needed if results CSVs change):
   ```bash
   ../.venv/bin/python generate_figures.py
   ```
3. Compile the A1 PDF and preview PNG:
   ```bash
   latexmk -pdf poster.tex
   pdftoppm -png -r 120 -singlefile poster.pdf poster
   ```
