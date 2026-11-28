# Finger-vein recognition leaflet

A one-page A4 handout for readers without a research background. It explains the problem, follows a scan from input to decision, and compares ConvNeXt, DeiT and SHViT at five levels of coverage. A diagram shows the two ways we covered parts of a scan.

- [Print-ready vector PDF](poster.pdf)
- [PNG preview](poster.png)
- [Editable LaTeX source](poster.tex)

The leaflet uses the means of the 81-run final ROI study. The clear-scan comparison comes from [metrics.csv](../../runs/final-roi-study-2026-11-27/report/metrics.csv), the covered-scan comparison from [occlusion.csv](../../runs/final-roi-study-2026-11-27/report/occlusion.csv), and processing times from the [technical report](../doku/dokumentacia.pdf). The vein drawings are schematic illustrations.

## Build from `docs/poster`

The LaTeX source contains the chart and diagrams. Use a TeX installation with Source Sans Pro, TikZ and tcolorbox.

```bash
latexmk -pdf poster.tex
pdftoppm -png -r 150 -singlefile poster.pdf poster
```

## Design palette

| Role | Colour |
| --- | --- |
| Banner and section headers | Navy `#0F2942` |
| ConvNeXt and clear-scan accents | Teal `#1F6F78` |
| DeiT and cover-test accents | Terracotta `#C44D29` |
| SHViT accents | Indigo `#5B4B9A` |
| Page background | `#F3F6FA` |
| Card outlines | `#D5DFE9` |
| Typography | Source Sans Pro |
