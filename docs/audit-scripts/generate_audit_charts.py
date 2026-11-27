#!/usr/bin/env python3
"""Unified reproducible generator for all audit figures (01..15 + 16 val-vs-test parity).

Works identically on `--split val` and `--split test` once MetaCentrum finishes
`vein-roi-test` + `vein-roi-report` and `report/` CSVs are synced locally.

Example (re-generate everything on the final held-out test split):
    python3 docs/audit-scripts/generate_audit_charts.py \
        --split test \
        --report-dir runs/studies/finger-vein-2026-roi/report \
        --forensics runs/audit-27-11-data/runs_forensics_v2.json \
        --out-dir runs/final-test-audit-figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FAFBFD",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#E2E8F0",
    "figure.dpi": 180,
})

COLORS = {
    "deit_tiny": "#2563EB",
    "convnext_femto": "#EA580C",
    "shvit_s1": "#0D9488",
    "convnext_matched": "#7C3AED",
    "deit_patch8": "#B91C1C",
}
MODEL_LABEL = {
    "deit_tiny": "DeiT-Tiny",
    "convnext_femto": "ConvNeXt-Femto",
    "shvit_s1": "SHViT-S1",
    "convnext_matched": "ConvNeXt-Matched",
    "deit_patch8": "DeiT-Patch8",
}
DB_LABEL = {
    "finger_vein_database": "finger_vein_db (ROI)",
    "fv_usm": "FV-USM (cross-sess.)",
    "mmcbnu": "MMCBNU_6000",
    "thu": "THU-FVFDT2",
}
DBS = ["finger_vein_database", "fv_usm", "mmcbnu", "thu"]


def cfg_label(row) -> str:
    m = MODEL_LABEL.get(row["model"], row["model"])
    init = "IN" if row["initialization"] == "imagenet" else "Scr"
    parts = [f"{m} ({init})"]
    if int(row["input_size"]) != 224:
        parts.append(f"{int(row['input_size'])}px")
    if int(row["embedding_dim"]) != 256:
        parts.append(f"d={int(row['embedding_dim'])}")
    return " ".join(parts)


class AuditPlotter:
    def __init__(self, report_dir: Path, out_dir: Path, split: str, forensics_path: Path | None):
        self.report_dir = report_dir
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.split = split
        self.split_tag = "VAL" if split == "val" else "TEST (held-out)"

        self.summary_all = pd.read_csv(report_dir / "summary.csv")
        self.metrics_all = pd.read_csv(report_dir / "metrics.csv")
        self.op_sum_all = pd.read_csv(report_dir / "operating-points-summary.csv")
        self.occl_all = pd.read_csv(report_dir / "occlusion.csv")
        self.expl_all = pd.read_csv(report_dir / "explanations.csv")
        self.lat_sum = pd.read_csv(report_dir / "latency-summary.csv")
        self.deltas_all = pd.read_csv(report_dir / "paired-deltas.csv")

        self.sum = self.summary_all[
            (self.summary_all["split"] == split) & (self.summary_all["completed"] > 0)
        ].copy()
        self.met = self.metrics_all[self.metrics_all["split"] == split].copy()
        self.op_sum = self.op_sum_all[self.op_sum_all["split"] == split].copy()
        self.occl = self.occl_all[self.occl_all["split"] == split].copy()
        self.expl = self.expl_all[self.expl_all["split"] == split].copy()
        self.deltas = self.deltas_all[self.deltas_all["split"] == split].copy()

        if self.sum.empty or self.met.empty:
            raise SystemExit(
                f"No completed rows for split='{split}' in {report_dir / 'summary.csv'}. "
                "Wait until final-test and report finish before running with --split test."
            )

        self.forensics = None
        if forensics_path is not None and forensics_path.is_file():
            self.forensics = json.loads(forensics_path.read_text())

    # ------------------------------------------------------------------ 01
    def plot_01_data_efficiency(self):
        fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.6))
        fig.suptitle(f"01 · Dátová efektivita (25 % → 50 % → 100 %, 224 px, d=256) · [{self.split_tag}]",
                     fontsize=13, fontweight="bold", y=0.985)
        core = self.sum[
            (self.sum["protocol"] == "closed")
            & (self.sum["database"] == "macro")
            & (self.sum["input_size"] == 224)
            & (self.sum["embedding_dim"] == 256)
            & (self.sum["model"].isin(["deit_tiny", "convnext_femto", "shvit_s1", "convnext_matched"]))
        ]
        series = [
            ("deit_tiny", "imagenet", "DeiT-Tiny (IN)", "-"),
            ("convnext_femto", "imagenet", "ConvNeXt-Femto (IN)", "-"),
            ("shvit_s1", "imagenet", "SHViT-S1 (IN)", "-"),
            ("shvit_s1", "scratch", "SHViT-S1 (Scr)", "--"),
            ("convnext_matched", "scratch", "ConvNeXt-Matched (Scr)", "--"),
            ("convnext_femto", "scratch", "ConvNeXt-Femto (Scr)", ":"),
            ("deit_tiny", "scratch", "DeiT-Tiny (Scr)", ":"),
        ]
        specs = [
            ("rank1_mean", "rank1_std", "Closed-set Rank-1 (%)", "(a) Rank-1 (vyššie je lepšie)"),
            ("fnmr_mean", "fnmr_std", "FNMR @ 1 % FMR (%)", "(b) FNMR @ 1 % FMR (nižšie je lepšie)"),
            ("eer_mean", "eer_std", "EER (%)", "(c) Equal Error Rate (nižšie je lepšie)"),
        ]
        for ax, (mc, sc, ylabel, title) in zip(axes, specs):
            for m, init, lbl, ls in series:
                sub = core[(core["model"] == m) & (core["initialization"] == init)].sort_values("data_fraction")
                if sub.empty:
                    continue
                xs = sub["data_fraction"].values * 100.0
                ys = sub[mc].values * 100.0
                es = sub[sc].fillna(0.0).values * 100.0
                ax.errorbar(xs, ys, yerr=es, color=COLORS[m], ls=ls, marker="o", lw=2.0, capsize=3, label=lbl)
            ax.set_xticks([25, 50, 100])
            ax.set_xticklabels(["25 %", "50 %", "100 %"])
            ax.set_xlabel("Podiel tréningových dát")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.legend(fontsize=7.6)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(self.out_dir / "01_data_efficiency_core.png")
        plt.close(fig)

    # ------------------------------------------------------------------ 02
    def plot_02_leaderboard(self):
        fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.8))
        fig.suptitle(f"02 · Celkový rebríček všetkých 13 full-data konfigurácií (100 % dát) · [{self.split_tag}]",
                     fontsize=13, fontweight="bold", y=0.985)
        c1 = self.sum[(self.sum["data_fraction"] == 1.0) & (self.sum["protocol"] == "closed") & (self.sum["database"] == "macro")].copy()
        o1 = self.sum[(self.sum["data_fraction"] == 1.0) & (self.sum["protocol"] == "open") & (self.sum["database"] == "macro")].copy()
        c1["cfg"] = c1.apply(cfg_label, axis=1)
        o1["cfg"] = o1.apply(cfg_label, axis=1)
        m = c1.merge(o1[["cfg", "dir_mean", "fpir_mean"]], on="cfg", suffixes=("", "_open")).sort_values("rank1_mean", ascending=True)
        y = np.arange(len(m))
        rgba = [mcolors.to_rgba(COLORS[mod], 0.90 if ini == "imagenet" else 0.52)
                for mod, ini in zip(m["model"], m["initialization"])]

        ax = axes[0]
        ax.barh(y, m["rank1_mean"] * 100.0, color=rgba, edgecolor="#0F172A", lw=0.5)
        ax.errorbar(m["rank1_mean"] * 100.0, y, xerr=m["rank1_std"].fillna(0.0) * 100.0,
                    fmt="none", ecolor="#0F172A", capsize=3)
        for i, row in enumerate(m.itertuples()):
            ax.text(row.rank1_mean * 100 + (row.rank1_std or 0) * 100 + 0.4, i,
                    f"{row.rank1_mean*100:.2f} ± {(row.rank1_std or 0)*100:.2f}%", va="center", fontsize=8.0)
        ax.set_yticks(y)
        ax.set_yticklabels(m["cfg"], fontsize=8.4)
        ax.set_xlim(75, 106)
        ax.set_xlabel("Closed-set Makro Rank-1 (%)")
        ax.set_title("(a) Identifikácia (Closed Rank-1)")

        ax = axes[1]
        ax.barh(y + 0.18, m["fnmr_mean"] * 100.0, height=0.35, color="#DC2626", alpha=0.85, label="FNMR @ 1 % FMR (%)")
        ax.barh(y - 0.18, m["eer_mean"] * 100.0, height=0.35, color="#2563EB", alpha=0.85, label="EER (%)")
        for i, row in enumerate(m.itertuples()):
            ax.text(max(row.fnmr_mean, row.eer_mean) * 100 + 0.35, i,
                    f"FNMR {row.fnmr_mean*100:.2f}% · EER {row.eer_mean*100:.2f}% · FPIR {row.fpir_mean*100:.1f}%",
                    va="center", fontsize=7.6)
        ax.set_yticks(y)
        ax.set_yticklabels([])
        ax.set_xlim(0, m["fnmr_mean"].max() * 100 + 13)
        ax.set_xlabel("Chybovosť (%) — nižšie je lepšie")
        ax.set_title("(b) Verifikácia (FNMR@1 %, EER) + Open FPIR")
        ax.legend(loc="upper right", fontsize=8.2)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(self.out_dir / "02_full_data_leaderboard.png")
        plt.close(fig)

    # ------------------------------------------------------------------ 03
    def plot_03_per_database_heatmap(self):
        fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.8))
        fig.suptitle(f"03 · Výkonnosť naprieč 4 databázami (Rank-1 a EER, 100 % dát) · [{self.split_tag}]",
                     fontsize=13, fontweight="bold", y=0.985)
        sub = self.sum[(self.sum["data_fraction"] == 1.0) & (self.sum["protocol"] == "closed")].copy()
        sub["cfg"] = sub.apply(cfg_label, axis=1)
        order = sub[sub["database"] == "macro"].sort_values("rank1_mean", ascending=False)["cfg"].tolist()
        for ax, metric, cmap, title, vmin, vmax in [
            (axes[0], "rank1_mean", "YlGnBu", "(a) Closed-set Rank-1 (%)", 75, 100),
            (axes[1], "eer_mean", "YlOrRd", "(b) Equal Error Rate — EER (%)", 0, 10),
        ]:
            piv = sub[sub["database"].isin(DBS)].pivot(index="cfg", columns="database", values=metric).reindex(index=order, columns=DBS) * 100.0
            im = ax.imshow(piv.values, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
            ax.grid(False)
            ax.set_xticks(range(len(DBS)))
            ax.set_xticklabels([DB_LABEL[d] for d in DBS], fontsize=8.5, rotation=12, ha="right")
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels(order if metric == "rank1_mean" else [], fontsize=8.3)
            for i in range(piv.shape[0]):
                for j in range(piv.shape[1]):
                    val = piv.values[i, j]
                    dark = (val > (vmin + vmax) * 0.58) if metric == "rank1_mean" else (val > (vmin + vmax) * 0.55)
                    ax.text(j, i, f"{val:.2f}%", ha="center", va="center",
                            color="#FFFFFF" if dark else "#0F172A", fontsize=8.2, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
            ax.set_title(title)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(self.out_dir / "03_per_database_heatmap.png")
        plt.close(fig)

    # ------------------------------------------------------------------ 04
    def plot_04_resolution_and_ablations(self):
        fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
        fig.suptitle(f"04 · Ablácie: rozlíšenie 224 vs 288 px, DeiT-Patch8 a Scratch kontrola · [{self.split_tag}]",
                     fontsize=13, fontweight="bold", y=0.985)
        c = self.sum[(self.sum["data_fraction"] == 1.0) & (self.sum["protocol"] == "closed") & (self.sum["database"] == "macro") & (self.sum["embedding_dim"] == 256)]

        ax = axes[0]
        mods = ["convnext_femto", "deit_tiny", "shvit_s1"]
        x = np.arange(len(mods))
        w = 0.34
        for j, sz in enumerate([224, 288]):
            vals, errs = [], []
            for m in mods:
                row = c[(c["model"] == m) & (c["initialization"] == "imagenet") & (c["input_size"] == sz)]
                vals.append(row["rank1_mean"].values[0] * 100.0 if len(row) else np.nan)
                errs.append((row["rank1_std"].values[0] or 0) * 100.0 if len(row) else 0.0)
            ax.bar(x + (j - 0.5) * w, vals, width=w, yerr=errs, capsize=3,
                   color="#2563EB" if sz == 224 else "#0D9488", alpha=0.88, label=f"{sz}×{sz} px", edgecolor="#0F172A", lw=0.5)
            for xi, v in zip(x + (j - 0.5) * w, vals):
                ax.text(xi, v + 0.35, f"{v:.2f}%", ha="center", fontsize=8.3, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABEL[m] for m in mods])
        ax.set_ylim(92, 100.5)
        ax.set_ylabel("Closed-set Makro Rank-1 (%)")
        ax.set_title("(a) Vplyv rozlíšenia 224 → 288 px (ImageNet)")
        ax.legend(fontsize=8.5)

        ax = axes[1]
        ab = [
            ("DeiT-Tiny\n(IN, 16×16)", "deit_tiny", "imagenet"),
            ("DeiT-Patch8\n(IN, 8×8)", "deit_patch8", "imagenet"),
            ("SHViT-S1\n(Scratch)", "shvit_s1", "scratch"),
            ("ConvNeXt-Matched\n(Scratch)", "convnext_matched", "scratch"),
            ("ConvNeXt-Femto\n(Scratch)", "convnext_femto", "scratch"),
            ("DeiT-Tiny\n(Scratch)", "deit_tiny", "scratch"),
        ]
        xa = np.arange(len(ab))
        vals, errs, cols = [], [], []
        for _, m, ini in ab:
            row = c[(c["model"] == m) & (c["initialization"] == ini) & (c["input_size"] == 224)]
            vals.append(row["rank1_mean"].values[0] * 100.0)
            errs.append((row["rank1_std"].values[0] or 0) * 100.0)
            cols.append(COLORS[m])
        ax.bar(xa, vals, yerr=errs, capsize=4, color=cols, alpha=0.85, edgecolor="#0F172A", lw=0.5)
        for xi, v, e in zip(xa, vals, errs):
            ax.text(xi, v + e + 0.7, f"{v:.2f}%\n±{e:.2f}", ha="center", fontsize=7.8, fontweight="bold")
        ax.set_xticks(xa)
        ax.set_xticklabels([a[0] for a in ab], fontsize=8.2)
        ax.set_ylim(74, 104)
        ax.set_ylabel("Closed-set Makro Rank-1 (%)")
        ax.set_title("(b) Tokenizácia (Patch8) a tréning zo Scratchu")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(self.out_dir / "04_resolution_and_ablations.png")
        plt.close(fig)

    # ------------------------------------------------------------------ 05
    def plot_05_occlusion_macro(self):
        if self.occl.empty:
            return
        fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0))
        fig.suptitle(f"05 · Odolnosť voči oklúzii — makro súhrn (1 blok vs 5 rozptýlených, Closed & Open) · [{self.split_tag}]",
                     fontsize=13, fontweight="bold", y=0.985)
        series = [
            ("deit_tiny", "imagenet", "DeiT-Tiny (IN)", "-"),
            ("convnext_femto", "imagenet", "ConvNeXt-Femto (IN)", "-"),
            ("shvit_s1", "imagenet", "SHViT-S1 (IN)", "-"),
            ("shvit_s1", "scratch", "SHViT-S1 (Scr)", "--"),
            ("convnext_matched", "scratch", "ConvNeXt-Matched (Scr)", "--"),
            ("deit_tiny", "scratch", "DeiT-Tiny (Scr)", ":"),
        ]
        panels = [
            ("closed", "block", "rank1_mean", "Closed Rank-1 (%)", "(a) Closed-set · 1 súvislý blok"),
            ("closed", "scattered", "rank1_mean", "Closed Rank-1 (%)", "(b) Closed-set · 5 rozptýlených blokov"),
            ("open", "block", "dir_mean", "Open-set DIR (%)", "(c) Open-set DIR · 1 súvislý blok"),
            ("open", "scattered", "dir_mean", "Open-set DIR (%)", "(d) Open-set DIR · 5 rozptýlených blokov"),
        ]
        percents = [0, 10, 25, 40, 60]
        for ax, (proto, otype, col_m, ylabel, title) in zip(axes.flat, panels):
            clean = self.sum[(self.sum["protocol"] == proto) & (self.sum["database"] == "macro")
                             & (self.sum["data_fraction"] == 1.0) & (self.sum["input_size"] == 224)
                             & (self.sum["embedding_dim"] == 256)]
            sub_o = self.occl[(self.occl["protocol"] == proto) & (self.occl["database"] == "macro") & (self.occl["type"] == otype)]
            for m, ini, lbl, ls in series:
                c0 = clean[(clean["model"] == m) & (clean["initialization"] == ini)][col_m].values[0] * 100.0
                g = sub_o[(sub_o["model"] == m) & (sub_o["initialization"] == ini)].groupby("percent")[col_m].mean() * 100.0
                ys = [c0] + [g.get(p, np.nan) for p in (10, 25, 40, 60)]
                ax.plot(percents, ys, color=COLORS[m], ls=ls, marker="o", lw=2.1, label=lbl)
            ax.set_xticks(percents)
            ax.set_xticklabels(["0 %", "10 %", "25 %", "40 %", "60 %"])
            ax.set_ylim(0, 103)
            ax.set_xlabel("Zakrytá plocha prsta")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.legend(fontsize=7.8, loc="lower left", ncol=2)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(self.out_dir / "05_occlusion_robustness.png")
        plt.close(fig)

    # ------------------------------------------------------------------ 06
    def plot_06_explanation_deletion(self):
        if self.expl.empty:
            return
        fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
        fig.suptitle(f"06 · Verifikácia vysvetlení (Deletion test @ 20 %, blur vs zero, Closed-set) · [{self.split_tag}]",
                     fontsize=13, fontweight="bold", y=0.985)
        ex_c = self.expl[(self.expl["protocol"] == "closed") & (self.expl["database"] == "macro")]
        mods = [("convnext_femto", "ConvNeXt-Femto\n(grad×input)"),
                ("deit_tiny", "DeiT-Tiny\n(CLS rollout)"),
                ("shvit_s1", "SHViT-S1\n(SHSA attn)")]
        regs = [("top", "Top 20 %", "#DC2626"), ("random_mean", "Random 20 % (5×)", "#64748B"), ("bottom", "Bottom 20 %", "#16A34A")]
        x = np.arange(len(mods))
        w = 0.25
        for ax, fill, title in [(axes[0], "blur", "(a) Výplň BLUR (Δ Rank-1 p. b.)"),
                                (axes[1], "zero", "(b) Výplň ZERO (Δ Rank-1 p. b.)")]:
            for j, (reg, rlbl, col) in enumerate(regs):
                vals = [ex_c[(ex_c["model"] == m) & (ex_c["fill"] == fill) & (ex_c["region"] == reg)]["rank1_delta_vs_clean"].mean() * 100.0
                        for m, _ in mods]
                ax.bar(x + (j - 1) * w, vals, width=w, color=col, alpha=0.88, label=rlbl, edgecolor="#0F172A", lw=0.5)
                for xi, v in zip(x + (j - 1) * w, vals):
                    ax.text(xi, v + (0.06 if v >= 0 else (-0.18 if fill == "blur" else -2.5)),
                            f"{v:+.2f}" if fill == "blur" else f"{v:+.1f}", ha="center", fontsize=7.8, fontweight="bold")
            ax.axhline(0, color="#0F172A", lw=1.0)
            ax.set_xticks(x)
            ax.set_xticklabels([ml for _, ml in mods])
            ax.set_ylabel("Δ Closed-set Makro Rank-1 vs Clean (p. b.)")
            ax.set_title(title)
            ax.legend(fontsize=8.2)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(self.out_dir / "06_explanation_deletion.png")
        plt.close(fig)

    # ------------------------------------------------------------------ 07
    def plot_07_embedding_width_and_latency(self):
        fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
        fig.suptitle(f"07 · Šírka embeddingu DeiT-Tiny (128/256/512) a A40 latency benchmark · [{self.split_tag}]",
                     fontsize=13, fontweight="bold", y=0.985)
        dims = [128, 256, 512]
        c = self.sum[(self.sum["model"] == "deit_tiny") & (self.sum["initialization"] == "imagenet")
                     & (self.sum["data_fraction"] == 1.0) & (self.sum["input_size"] == 224)
                     & (self.sum["protocol"] == "closed") & (self.sum["database"] == "macro")].set_index("embedding_dim").reindex(dims)
        o = self.sum[(self.sum["model"] == "deit_tiny") & (self.sum["initialization"] == "imagenet")
                     & (self.sum["data_fraction"] == 1.0) & (self.sum["input_size"] == 224)
                     & (self.sum["protocol"] == "open") & (self.sum["database"] == "macro")].set_index("embedding_dim").reindex(dims)

        ax = axes[0]
        x = np.arange(len(dims))
        ax.plot(x, c["rank1_mean"] * 100, marker="o", lw=2.4, color="#2563EB", label="Closed Rank-1 (%)")
        ax.plot(x, o["dir_mean"] * 100, marker="s", lw=2.2, ls="--", color="#0D9488", label="Open DIR @ 1 % (%)")
        for xi, r1, dr in zip(x, c["rank1_mean"] * 100, o["dir_mean"] * 100):
            ax.text(xi, r1 + 0.25, f"{r1:.2f}%", ha="center", fontsize=8.3, color="#1D4ED8", fontweight="bold")
            ax.text(xi, dr - 0.55, f"{dr:.2f}%", ha="center", fontsize=8.0, color="#0F766E")
        ax2 = ax.twinx()
        ax2.spines["right"].set_visible(True)
        ax2.plot(x, o["fpir_mean"] * 100, marker="D", lw=2.2, ls=":", color="#DC2626", label="Open FPIR @ 1 % (%)")
        for xi, fp in zip(x, o["fpir_mean"] * 100):
            ax2.text(xi, fp + 0.6, f"FPIR {fp:.1f}%", ha="center", fontsize=8.0, color="#B91C1C", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["d = 128", "d = 256", "d = 512"])
        ax.set_ylim(93.5, 99.2)
        ax2.set_ylim(10, 30)
        ax.set_ylabel("Rank-1 / Open DIR (%)")
        ax2.set_ylabel("Open FPIR @ 1 % FMR (%)", color="#B91C1C")
        ax.set_title("(a) Vplyv šírky embeddingu DeiT-Tiny (IN, 224 px)")
        lines1, lbl1 = ax.get_legend_handles_labels()
        lines2, lbl2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, lbl1 + lbl2, loc="lower left", fontsize=7.8)

        ax = axes[1]
        ls = self.lat_sum.copy()
        ls["cfg"] = ls.apply(cfg_label, axis=1)
        ls = ls.sort_values("median_ms_mean", ascending=True)
        y = np.arange(len(ls))
        ax.barh(y, ls["median_ms_mean"], color=[COLORS[m] for m in ls["model"]], alpha=0.82, label="Unfused GPU ms")
        fused_mask = ls["fused_median_ms_mean"].notna()
        if fused_mask.any():
            ax.scatter(ls.loc[fused_mask, "fused_median_ms_mean"], y[fused_mask],
                       color="#0F172A", marker="D", s=45, zorder=5, label="SHViT fused_bn (73 vrstiev)")
        for i, row in enumerate(ls.itertuples()):
            txt = f"{row.median_ms_mean:.2f} ms"
            if pd.notna(row.fused_median_ms_mean):
                txt += f" → {row.fused_median_ms_mean:.2f} ms (fused)"
            ax.text(row.median_ms_mean + 0.12, i, txt, va="center", fontsize=7.6)
        ax.set_yticks(y)
        ax.set_yticklabels(ls["cfg"], fontsize=7.8)
        ax.set_xlim(0, ls["median_ms_mean"].max() * 1.48)
        ax.set_xlabel("GPU extrakcia medián (ms, NVIDIA A40, fp32)")
        ax.set_title("(b) NVIDIA A40 latencia (39 checkpointov, 1 kohorta)")
        ax.legend(loc="lower right", fontsize=7.8)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(self.out_dir / "07_embedding_width_and_latency.png")
        plt.close(fig)

    # ------------------------------------------------------------------ 08
    def plot_08_training_dynamics(self):
        if not self.forensics:
            print("Skipping 08_training_dynamics_and_convergence.png (no --forensics JSON)")
            return
        fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
        fig.suptitle("08 · Tréningová dynamika, konvergencia a výpočtový profil (81 / 81 behov, 300 epoch)",
                     fontsize=13.5, fontweight="bold", y=0.985)

        curves_spec = [
            ("deit_tiny", "imagenet", 256, "DeiT-Tiny (IN, d=256)", COLORS["deit_tiny"], "-"),
            ("deit_tiny", "imagenet", 512, "DeiT-Tiny (IN, d=512)", "#1D4ED8", "-."),
            ("convnext_femto", "imagenet", 256, "ConvNeXt-Femto (IN)", COLORS["convnext_femto"], "-"),
            ("shvit_s1", "imagenet", 256, "SHViT-S1 (IN)", COLORS["shvit_s1"], "-"),
            ("shvit_s1", "scratch", 256, "SHViT-S1 (Scratch)", COLORS["shvit_s1"], "--"),
            ("convnext_matched", "scratch", 256, "ConvNeXt-Matched (Scr)", COLORS["convnext_matched"], "--"),
            ("deit_tiny", "scratch", 256, "DeiT-Tiny (Scratch)", COLORS["deit_tiny"], ":"),
            ("deit_patch8", "imagenet", 256, "DeiT-Patch8 (IN)", COLORS["deit_patch8"], ":"),
        ]
        ax_loss, ax_r1 = axes[0, 0], axes[0, 1]
        for model, init, dim, label, color, ls in curves_spec:
            runs = [r for r in self.forensics if r["model"] == model and r["init"] == init
                    and r["frac"] == 1.0 and r["size"] == 224 and r["dim"] == dim]
            if not runs:
                continue
            eps = sorted({pt["ep"] for pt in runs[0]["curve"]})
            loss_arr = np.array([[{pt["ep"]: pt for pt in r["curve"]}[e]["loss"] for e in eps] for r in runs], dtype=float)
            r1_arr = np.array([[{pt["ep"]: pt for pt in r["curve"]}[e]["r1"] * 100.0 for e in eps] for r in runs], dtype=float)
            ax_loss.plot(eps, loss_arr.mean(0), color=color, ls=ls, lw=2.0, label=label)
            ax_loss.fill_between(eps, loss_arr.min(0), loss_arr.max(0), color=color, alpha=0.10)
            ax_r1.plot(eps, r1_arr.mean(0), color=color, ls=ls, lw=2.0, label=label)
            ax_r1.fill_between(eps, r1_arr.min(0), r1_arr.max(0), color=color, alpha=0.10)

        ax_loss.set_yscale("log")
        ax_loss.set_title("(a) Tréningová strata (100 % dát, 224 px, log os)")
        ax_loss.set_xlabel("Epocha")
        ax_loss.set_ylabel("CosFace + Triplet Loss (min–max pásmo cez 3 seedy)")
        ax_loss.set_xlim(1, 300)
        ax_loss.legend(fontsize=7.8, ncol=2, loc="lower left")

        ax_r1.set_title("(b) Validačná Rank-1 trajektória (100 % dát, 224 px)")
        ax_r1.set_xlabel("Epocha")
        ax_r1.set_ylabel("Makro Val Rank-1 (%)")
        ax_r1.set_xlim(1, 300)
        ax_r1.set_ylim(45, 100)
        ax_r1.legend(fontsize=7.8, ncol=2, loc="lower right")

        ax_be = axes[1, 0]
        cats = [
            ("DeiT-Tiny\n(IN, n=18)", lambda r: r["model"] == "deit_tiny" and r["init"] == "imagenet", COLORS["deit_tiny"]),
            ("DeiT-Tiny\n(Scr, n=9)", lambda r: r["model"] == "deit_tiny" and r["init"] == "scratch", "#60A5FA"),
            ("ConvNeXt-F\n(IN, n=12)", lambda r: r["model"] == "convnext_femto" and r["init"] == "imagenet", COLORS["convnext_femto"]),
            ("ConvNeXt-F\n(Scr, n=9)", lambda r: r["model"] == "convnext_femto" and r["init"] == "scratch", "#FDBA74"),
            ("ConvNeXt-M\n(Scr, n=9)", lambda r: r["model"] == "convnext_matched", COLORS["convnext_matched"]),
            ("SHViT-S1\n(IN, n=12)", lambda r: r["model"] == "shvit_s1" and r["init"] == "imagenet", COLORS["shvit_s1"]),
            ("SHViT-S1\n(Scr, n=9)", lambda r: r["model"] == "shvit_s1" and r["init"] == "scratch", "#5EEAD4"),
            ("DeiT-P8\n(IN, n=3)", lambda r: r["model"] == "deit_patch8", COLORS["deit_patch8"]),
        ]
        rng = np.random.default_rng(42)
        for idx, (lbl, pred, col) in enumerate(cats):
            vals = [r["best_epoch"] for r in self.forensics if pred(r)]
            ax_be.scatter(np.full(len(vals), idx) + rng.uniform(-0.18, 0.18, size=len(vals)),
                          vals, color=col, s=38, alpha=0.85, edgecolors="#1E293B", lw=0.5, zorder=3)
            med = np.median(vals)
            ax_be.hlines(med, idx - 0.3, idx + 0.3, colors="#0F172A", lw=2.2, zorder=4)
            ax_be.text(idx, med + 7, f"{int(med)}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax_be.axhline(200, color="#64748B", ls="--", lw=1.0, alpha=0.7)
        ax_be.set_xticks(range(len(cats)))
        ax_be.set_xticklabels([c[0] for c in cats], fontsize=8)
        ax_be.set_ylim(40, 315)
        ax_be.set_ylabel("Najlepšia validačná epocha (best.pt)")
        ax_be.set_title("(c) Kedy vznikol najlepší checkpoint (všetkých 81 behov, medián čiarou)")

        ax_t = axes[1, 1]
        groups = []
        for (m, init, sz, dim), grp in pd.DataFrame(self.forensics).groupby(["model", "init", "size", "dim"]):
            full = grp[grp["frac"] == 1.0]
            if full.empty:
                continue
            lbl = f"{MODEL_LABEL[m]} ({'IN' if init=='imagenet' else 'Scr'})"
            if sz != 224:
                lbl += f" {sz}px"
            if dim != 256:
                lbl += f" d={dim}"
            groups.append({
                "label": lbl, "train_min": full["train_seconds"].mean() / 60.0,
                "val_min": full["val_seconds"].mean() / 60.0,
                "vram_gb": full["peak_vram_mb"].mean() / 1024.0, "prec": full["precision"].iloc[0],
            })
        gdf = pd.DataFrame(groups).sort_values("train_min", ascending=True)
        y = np.arange(len(gdf))
        ax_t.barh(y, gdf["train_min"], color="#2563EB", alpha=0.85, label="Tréning (300 ep.)")
        ax_t.barh(y, gdf["val_min"], left=gdf["train_min"], color="#94A3B8", alpha=0.80, label="Validácia počas tréningu")
        for i, row in enumerate(gdf.itertuples()):
            tot = row.train_min + row.val_min
            badge = "BF16" if row.prec == "bfloat16" else "FP16"
            ax_t.text(tot + 2.5, i, f"{tot:.0f}m · {row.vram_gb:.1f}GB · {badge}", va="center", fontsize=7.8)
        ax_t.set_yticks(y)
        ax_t.set_yticklabels(gdf["label"], fontsize=8.2)
        ax_t.set_xlim(0, gdf["train_min"].add(gdf["val_min"]).max() * 1.36)
        ax_t.set_xlabel("Priemerný čas na 1 beh (minúty) · 100 % dát")
        ax_t.set_title("(d) Rozpad času (Train vs Val), Peak VRAM a AMP presnosť")
        ax_t.legend(loc="lower right", fontsize=8.2)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(self.out_dir / "08_training_dynamics_and_convergence.png")
        plt.close(fig)

    # ------------------------------------------------------------------ 09
    def plot_09_per_database_deep_dive(self):
        fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5))
        fig.suptitle(f"09 · Hĺbkový rozpad podľa databázy (13 full-data konfigurácií) · [{self.split_tag}]",
                     fontsize=13.5, fontweight="bold", y=0.985)
        sub_c = self.sum[(self.sum["data_fraction"] == 1.0) & (self.sum["protocol"] == "closed")].copy()
        sub_op = self.op_sum[(self.op_sum["data_fraction"] == 1.0) & (self.op_sum["protocol"] == "closed")].copy()
        sub_c["cfg"] = sub_c.apply(cfg_label, axis=1)
        sub_op["cfg"] = sub_op.apply(cfg_label, axis=1)
        macro_order = sub_c[sub_c["database"] == "macro"].sort_values("rank1_mean", ascending=True)["cfg"].tolist()

        for ax, db in zip(axes.flat, DBS):
            dc = sub_c[sub_c["database"] == db].set_index("cfg").reindex(macro_order)
            dop = sub_op[sub_op["database"] == db].set_index("cfg").reindex(macro_order)
            y = np.arange(len(macro_order))
            rgba = [mcolors.to_rgba(COLORS[m], 0.90 if i == "imagenet" else 0.52)
                    for m, i in zip(dc["model"], dc["initialization"])]
            ax.barh(y, dc["rank1_mean"] * 100.0, height=0.62, color=rgba, edgecolor="#0F172A", linewidth=0.5)
            ax.errorbar(dc["rank1_mean"] * 100.0, y, xerr=dc["rank1_std"].fillna(0.0) * 100.0,
                        fmt="none", ecolor="#0F172A", elinewidth=1.1, capsize=2.5)
            xmin = 55 if db == "fv_usm" else (78 if db in ("finger_vein_database", "thu") else 92)
            xmax = 120 if db != "mmcbnu" else 109.5
            ax.set_xlim(xmin, xmax)
            for i, (r1, sd, fn1, fn01, eer) in enumerate(zip(
                dc["rank1_mean"] * 100.0, dc["rank1_std"].fillna(0.0) * 100.0,
                dc["fnmr_mean"] * 100.0, dop["fnmr_mean"] * 100.0, dc["eer_mean"] * 100.0,
            )):
                txt = f"{r1:5.2f}% | F1:{fn1:4.1f}% F0.1:{fn01:4.1f}% EER:{eer:4.2f}%"
                ax.text(r1 + sd + 0.55, i, txt, va="center", fontsize=7.2, color="#0F172A", family="monospace")
            ax.set_yticks(y)
            ax.set_yticklabels(macro_order, fontsize=8.0)
            ax.set_xlabel("Closed-set Rank-1 (%) · anotácia: Rank-1 | FNMR@1% | FNMR@0,1% | EER")
            ax.set_title(DB_LABEL[db])
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(self.out_dir / "09_per_database_deep_dive.png")
        plt.close(fig)

    # ------------------------------------------------------------------ 10
    def plot_10_operating_points(self):
        fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.4))
        fig.suptitle(f"10 · Operačné body (1 % vs 0,1 % FMR), Open-set trade-off a kalibračný drift · [{self.split_tag}]",
                     fontsize=13, fontweight="bold", y=0.985)
        ax = axes[0]
        c1 = self.sum[(self.sum["data_fraction"] == 1.0) & (self.sum["protocol"] == "closed") & (self.sum["database"] == "macro")].copy()
        c01 = self.op_sum[(self.op_sum["data_fraction"] == 1.0) & (self.op_sum["protocol"] == "closed") & (self.op_sum["database"] == "macro")].copy()
        c1["cfg"] = c1.apply(cfg_label, axis=1)
        c01["cfg"] = c01.apply(cfg_label, axis=1)
        m = c1[["cfg", "model", "initialization", "fnmr_mean"]].merge(c01[["cfg", "fnmr_mean"]], on="cfg", suffixes=("_1", "_01")).sort_values("fnmr_mean_01", ascending=False)
        y = np.arange(len(m))
        for i, row in enumerate(m.itertuples()):
            ax.plot([row.fnmr_mean_1 * 100, row.fnmr_mean_01 * 100], [i, i], color="#64748B", lw=2.0, zorder=2)
        ax.scatter(m["fnmr_mean_1"] * 100, y, color="#2563EB", s=65, zorder=3, label="FNMR @ 1 % FMR")
        ax.scatter(m["fnmr_mean_01"] * 100, y, color="#DC2626", s=65, marker="D", zorder=3, label="FNMR @ 0,1 % FMR")
        for i, row in enumerate(m.itertuples()):
            ax.text(row.fnmr_mean_01 * 100 + 0.8, i, f"{row.fnmr_mean_1*100:.1f}→{row.fnmr_mean_01*100:.1f}%", va="center", fontsize=7.6)
        ax.set_yticks(y)
        ax.set_yticklabels(m["cfg"], fontsize=8.0)
        ax.set_xlim(0, m["fnmr_mean_01"].max() * 100 + 9)
        ax.set_xlabel("FNMR (%) — nižšie je lepšie")
        ax.set_title("(a) Skok FNMR: 1 % → 0,1 % FMR")
        ax.legend(loc="upper right", fontsize=8)

        ax = axes[1]
        o1 = self.sum[(self.sum["data_fraction"] == 1.0) & (self.sum["protocol"] == "open") & (self.sum["database"] == "macro")].copy()
        o01 = self.op_sum[(self.op_sum["data_fraction"] == 1.0) & (self.op_sum["protocol"] == "open") & (self.op_sum["database"] == "macro")].copy()
        o1["cfg"] = o1.apply(cfg_label, axis=1)
        o01["cfg"] = o01.apply(cfg_label, axis=1)
        mo = o1[["cfg", "model", "initialization", "dir_mean", "fpir_mean"]].merge(o01[["cfg", "dir_mean", "fpir_mean"]], on="cfg", suffixes=("_1", "_01"))
        focus = [
            "DeiT-Tiny (IN) d=512", "ConvNeXt-Femto (IN) 288px", "ConvNeXt-Femto (IN)",
            "DeiT-Tiny (IN)", "SHViT-S1 (Scr)", "SHViT-S1 (IN)", "ConvNeXt-Matched (Scr)", "DeiT-Tiny (IN) d=128",
        ]
        mof = mo[mo["cfg"].isin(focus)]
        for row in mof.itertuples():
            col = COLORS[row.model]
            ax.annotate("", xy=(row.fpir_mean_01 * 100, row.dir_mean_01 * 100),
                        xytext=(row.fpir_mean_1 * 100, row.dir_mean_1 * 100),
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.6, alpha=0.8))
            ax.scatter(row.fpir_mean_1 * 100, row.dir_mean_1 * 100, color=col, s=60,
                       marker="o" if row.initialization == "imagenet" else "s", edgecolors="#0F172A", lw=0.6, zorder=4)
            ax.scatter(row.fpir_mean_01 * 100, row.dir_mean_01 * 100, color=col, s=55, marker="D",
                       edgecolors="#0F172A", lw=0.6, zorder=4)
            ax.text(row.fpir_mean_1 * 100 + 0.4, row.dir_mean_1 * 100 + 0.35,
                    row.cfg.replace("ConvNeXt-Femto", "CNX-F").replace("ConvNeXt-Matched", "CNX-M"),
                    fontsize=7.1, color=col, fontweight="bold")
        ax.scatter([], [], color="#334155", marker="o", label="1 % FMR (štart)")
        ax.scatter([], [], color="#334155", marker="D", label="0,1 % FMR (cieľ)")
        ax.set_xlabel("Open-set FPIR (%) — nižšie je lepšie")
        ax.set_ylabel("Open-set DIR (%) — vyššie je lepšie")
        ax.set_xlim(0, max(33.5, mof["fpir_mean_1"].max() * 100 + 6))
        ax.set_ylim(min(78, mof["dir_mean_01"].min() * 100 - 4), 100.5)
        ax.set_title("(b) Open-set DIR vs FPIR pri 1 % → 0,1 % FMR")
        ax.legend(loc="lower right", fontsize=8)

        ax = axes[2]
        vc_db = self.met[(self.met["protocol"] == "closed") & (self.met["database"] != "macro")].copy()
        rng = np.random.default_rng(7)
        for idx, db in enumerate(DBS):
            sub_in = vc_db[(vc_db["database"] == db) & (vc_db["initialization"] == "imagenet")]["fmr"] * 100.0
            sub_sc = vc_db[(vc_db["database"] == db) & (vc_db["initialization"] == "scratch")]["fmr"] * 100.0
            ax.scatter(idx - 0.16 + rng.uniform(-0.1, 0.1, len(sub_in)), sub_in, color="#2563EB", alpha=0.65, s=22, label="ImageNet" if idx == 0 else "")
            ax.scatter(idx + 0.16 + rng.uniform(-0.1, 0.1, len(sub_sc)), sub_sc, color="#EA580C", alpha=0.70, s=22, marker="^", label="Scratch" if idx == 0 else "")
            all_db = vc_db[vc_db["database"] == db]["fmr"] * 100.0
            ax.hlines(all_db.mean(), idx - 0.34, idx + 0.34, color="#0F172A", lw=2.0)
            ax.text(idx, all_db.max() + 0.14, f"μ={all_db.mean():.2f}%", ha="center", fontsize=8, fontweight="bold")
        ax.axhline(1.0, color="#16A34A", ls="--", lw=1.4, label="Cieľ 1,0 % FMR")
        ax.axhline(2.5, color="#DC2626", ls=":", lw=1.2, label="Upozornenie 2,5 %")
        ax.set_xticks(range(len(DBS)))
        ax.set_xticklabels(["finger_vein_db", "fv_usm", "mmcbnu", "thu"], fontsize=8.5)
        ax.set_ylabel(f"Dosiahnuté {self.split.upper()} FMR (%)")
        ax.set_ylim(0, max(3.85, vc_db["fmr"].max() * 100 + 0.5))
        ax.set_title("(c) Prenos kalibrovaného prahu (324 párov)")
        ax.legend(loc="upper right", fontsize=7.6)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(self.out_dir / "10_operating_points_1pct_vs_01pct.png")
        plt.close(fig)

    # ------------------------------------------------------------------ 11
    def plot_11_seed_stability(self):
        fig, axes = plt.subplots(1, 2, figsize=(16.5, 9.2), gridspec_kw={"width_ratios": [1.25, 1.0]})
        fig.suptitle(f"11 · Stabilita naprieč seedmi (42/67/69) a 95 % person-bootstrap CI · [{self.split_tag}]",
                     fontsize=13.2, fontweight="bold", y=0.985)
        ax = axes[0]
        cm = self.met[(self.met["protocol"] == "closed") & (self.met["database"] == "macro")].copy()
        cm["cfg_full"] = cm.apply(lambda r: f"{cfg_label(r)} · {int(r['data_fraction']*100)}%", axis=1)
        grp = cm.groupby(["cfg_full", "model", "initialization"]).agg(mean=("rank1", "mean"), std=("rank1", "std")).reset_index().sort_values("mean", ascending=True)
        seed_marker = {42: "o", 67: "s", 69: "^"}
        seed_col = {42: "#2563EB", 67: "#059669", 69: "#DC2626"}
        for i, row in enumerate(grp.itertuples()):
            sub = cm[cm["cfg_full"] == row.cfg_full]
            sd = 0.0 if pd.isna(row.std) else row.std
            ax.hlines(i, (row.mean - sd) * 100, (row.mean + sd) * 100, color="#64748B", lw=2.2, alpha=0.7)
            for srow in sub.itertuples():
                ax.scatter(srow.rank1 * 100, i, marker=seed_marker[srow.seed], color=seed_col[srow.seed], s=42, zorder=4, edgecolors="#0F172A", lw=0.4)
            flag = "  (!)" if sd * 100 > 2.0 else ""
            ax.text(max(sub["rank1"] * 100) + 0.6, i, f"{row.mean*100:.2f} ± {sd*100:.2f}%{flag}",
                    va="center", fontsize=7.6, color="#B91C1C" if sd * 100 > 2.0 else "#1E293B",
                    fontweight="bold" if sd * 100 > 2.0 else "normal")
        for s in (42, 67, 69):
            ax.scatter([], [], marker=seed_marker[s], color=seed_col[s], s=45, label=f"Seed {s}")
        ax.set_yticks(range(len(grp)))
        ax.set_yticklabels(grp["cfg_full"], fontsize=7.8)
        ax.set_xlim(min(42, cm["rank1"].min() * 100 - 4), 108)
        ax.set_xlabel(f"Makro {self.split.upper()} Closed-set Rank-1 (%) — červeno: SD > 2,0 p. b.")
        ax.set_title("(a) Všetkých 81 behov (27 konfigurácií × 3 seedy)")
        ax.legend(loc="lower right", fontsize=8.5)

        ax = axes[1]
        top_cfgs = [
            "DeiT-Tiny (IN) d=512", "ConvNeXt-Femto (IN) 288px", "ConvNeXt-Femto (IN)",
            "DeiT-Tiny (IN)", "SHViT-S1 (IN) 288px", "SHViT-S1 (IN)",
            "SHViT-S1 (Scr)", "ConvNeXt-Matched (Scr)", "DeiT-Tiny (Scr)",
        ]
        mc = self.met[(self.met["protocol"] == "closed") & (self.met["database"] == "macro") & (self.met["data_fraction"] == 1.0)].copy()
        mo = self.met[(self.met["protocol"] == "open") & (self.met["database"] == "macro") & (self.met["data_fraction"] == 1.0)].copy()
        mc["cfg"] = mc.apply(cfg_label, axis=1)
        mo["cfg"] = mo.apply(cfg_label, axis=1)
        mc_g = mc.groupby("cfg")[["rank1", "rank1_ci_lower", "rank1_ci_upper"]].mean().reindex(top_cfgs[::-1])
        mo_g = mo.groupby("cfg")[["dir", "dir_ci_lower", "dir_ci_upper"]].mean().reindex(top_cfgs[::-1])
        y = np.arange(len(top_cfgs))
        ax.errorbar(mc_g["rank1"] * 100, y + 0.14,
                    xerr=[(mc_g["rank1"] - mc_g["rank1_ci_lower"]) * 100, (mc_g["rank1_ci_upper"] - mc_g["rank1"]) * 100],
                    fmt="o", color="#2563EB", lw=2.0, capsize=4, markersize=6, label="Closed Rank-1 (95 % bootstrap CI)")
        ax.errorbar(mo_g["dir"] * 100, y - 0.14,
                    xerr=[(mo_g["dir"] - mo_g["dir_ci_lower"]) * 100, (mo_g["dir_ci_upper"] - mo_g["dir"]) * 100],
                    fmt="s", color="#0D9488", lw=2.0, capsize=4, markersize=5.5, label="Open-set DIR (95 % bootstrap CI)")
        for i, (r1, lo, hi) in enumerate(zip(mc_g["rank1"] * 100, mc_g["rank1_ci_lower"] * 100, mc_g["rank1_ci_upper"] * 100)):
            ax.text(hi + 0.35, i + 0.14, f"{r1:.2f}% [{lo:.1f}, {hi:.1f}]", va="center", fontsize=7.5, color="#1D4ED8")
        ax.set_yticks(y)
        ax.set_yticklabels(top_cfgs[::-1], fontsize=8.5)
        ax.set_xlim(70, 106.5)
        ax.set_xlabel("Skóre (%) · 95 % person-cluster bootstrap CI")
        ax.set_title("(b) Štatistická neistota: 95 % person-bootstrap CI (100 % dát)")
        ax.legend(loc="upper left", fontsize=8.2)
        fig.tight_layout(rect=[0, 0, 1, 0.955])
        fig.savefig(self.out_dir / "11_seed_stability_and_uncertainty.png")
        plt.close(fig)

    # ------------------------------------------------------------------ 12
    def plot_12_paired_deltas(self):
        fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.2))
        fig.suptitle(f"12 · Párové head-to-head delty na rovnakých seedoch (224 px, d=256) · [{self.split_tag}]",
                     fontsize=13, fontweight="bold", y=0.985)
        vd = self.deltas[(self.deltas["protocol"] == "closed") & (self.deltas["input_size"] == 224) & (self.deltas["embedding_dim"] == 256)].copy()
        fracs = [0.25, 0.5, 1.0]
        x = np.arange(len(fracs))
        w = 0.25

        for ax, ini, pairs, cols, title, loc in [
            (axes[0], "imagenet",
             [("convnext_femto", "deit_tiny", "DeiT − ConvNeXt"),
              ("convnext_femto", "shvit_s1", "SHViT − ConvNeXt"),
              ("deit_tiny", "shvit_s1", "SHViT − DeiT")],
             ["#2563EB", "#0D9488", "#7C3AED"], "(a) ImageNet · párové rozdiely Rank-1", "lower left"),
            (axes[1], "scratch",
             [("convnext_matched", "shvit_s1", "SHViT − ConvNeXt-Matched"),
              ("convnext_femto", "shvit_s1", "SHViT − ConvNeXt-Femto"),
              ("convnext_femto", "deit_tiny", "DeiT − ConvNeXt-Femto")],
             ["#0D9488", "#10B981", "#DC2626"], "(b) From Scratch · párové rozdiely Rank-1", "lower right"),
        ]:
            for j, (l, r, lbl) in enumerate(pairs):
                sub = vd[(vd["initialization"] == ini) & (vd["database"] == "macro")
                         & (vd["metric"] == "rank1") & (vd["left_model"] == l) & (vd["right_model"] == r)]
                means = [sub[sub["data_fraction"] == fr]["delta_right_minus_left"].mean() * 100.0 for fr in fracs]
                stds = [sub[sub["data_fraction"] == fr]["delta_right_minus_left"].std() * 100.0 for fr in fracs]
                ax.bar(x + (j - 1) * w, means, width=w, yerr=stds, capsize=3, color=cols[j], alpha=0.85, label=lbl, edgecolor="#0F172A", lw=0.5)
                for xi, mv in zip(x + (j - 1) * w, means):
                    if np.isfinite(mv):
                        off = 0.35 if ini == "imagenet" else 0.7
                        ax.text(xi, mv + (off if mv >= 0 else -off * 1.6), f"{mv:+.1f}", ha="center", fontsize=7.5, fontweight="bold")
            ax.axhline(0, color="#0F172A", lw=1.0)
            ax.set_xticks(x)
            ax.set_xticklabels(["25 % dát", "50 % dát", "100 % dát"])
            ax.set_ylabel("Δ Makro Rank-1 (p. b., pravý − ľavý)")
            ax.set_title(title)
            ax.legend(fontsize=8.0, loc=loc)

        ax = axes[2]
        m100 = self.met[(self.met["protocol"] == "closed") & (self.met["data_fraction"] == 1.0) & (self.met["input_size"] == 224)]

        def paired_db_delta(ca, cb):
            a = m100[ca].set_index(["seed", "database"])["rank1"]
            b = m100[cb].set_index(["seed", "database"])["rank1"]
            diff = (b - a) * 100.0
            return [diff.xs(db, level="database").mean() for db in DBS], [diff.xs(db, level="database").std() for db in DBS]

        hyps = [
            ("DeiT d=512 − DeiT d=256 (IN)",
             (m100["model"] == "deit_tiny") & (m100["initialization"] == "imagenet") & (m100["embedding_dim"] == 256),
             (m100["model"] == "deit_tiny") & (m100["initialization"] == "imagenet") & (m100["embedding_dim"] == 512), "#2563EB"),
            ("DeiT d=512 − ConvNeXt d=256 (IN)",
             (m100["model"] == "convnext_femto") & (m100["initialization"] == "imagenet") & (m100["embedding_dim"] == 256),
             (m100["model"] == "deit_tiny") & (m100["initialization"] == "imagenet") & (m100["embedding_dim"] == 512), "#EA580C"),
            ("SHViT − ConvNeXt-Matched (Scr)",
             (m100["model"] == "convnext_matched") & (m100["initialization"] == "scratch"),
             (m100["model"] == "shvit_s1") & (m100["initialization"] == "scratch"), "#0D9488"),
        ]
        xd = np.arange(len(DBS))
        for j, (lbl, ca, cb, col) in enumerate(hyps):
            ms, ss = paired_db_delta(ca, cb)
            ax.bar(xd + (j - 1) * w, ms, width=w, yerr=ss, capsize=3, color=col, alpha=0.85, label=lbl, edgecolor="#0F172A", lw=0.5)
            for xi, mv in zip(xd + (j - 1) * w, ms):
                ax.text(xi, mv + (0.25 if mv >= 0 else -0.55), f"{mv:+.1f}", ha="center", fontsize=7.3, fontweight="bold")
        ax.axhline(0, color="#0F172A", lw=1.0)
        ax.set_xticks(xd)
        ax.set_xticklabels(["finger_vein_db", "fv_usm", "mmcbnu", "thu"], fontsize=8.3)
        ax.set_ylabel("Δ Rank-1 (p. b., 100 % dát)")
        ax.set_title("(c) Kľúčové hypotézy podľa databázy (100 % dát)")
        ax.legend(fontsize=7.6, loc="upper right")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(self.out_dir / "12_paired_deltas_head_to_head.png")
        plt.close(fig)

    # ------------------------------------------------------------------ 13
    def plot_13_occlusion_per_database(self):
        if self.occl.empty:
            return
        fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2))
        fig.suptitle(f"13 · Odolnosť voči oklúzii podľa databázy (plná = 1 blok, čiark. = 5 rozpt.) · [{self.split_tag}]",
                     fontsize=13.5, fontweight="bold", y=0.985)
        oc = self.occl[self.occl["protocol"] == "closed"].copy()
        clean_c = self.sum[(self.sum["protocol"] == "closed") & (self.sum["data_fraction"] == 1.0)
                           & (self.sum["input_size"] == 224) & (self.sum["embedding_dim"] == 256)]
        series = [
            ("deit_tiny", "imagenet", "DeiT-Tiny (IN)", COLORS["deit_tiny"]),
            ("convnext_femto", "imagenet", "ConvNeXt-Femto (IN)", COLORS["convnext_femto"]),
            ("shvit_s1", "imagenet", "SHViT-S1 (IN)", COLORS["shvit_s1"]),
            ("shvit_s1", "scratch", "SHViT-S1 (Scr)", "#0F766E"),
            ("convnext_matched", "scratch", "ConvNeXt-Matched (Scr)", COLORS["convnext_matched"]),
            ("deit_tiny", "scratch", "DeiT-Tiny (Scr)", "#93C5FD"),
        ]
        percents = [0, 10, 25, 40, 60]
        for ax, db in zip(axes.flat, DBS):
            for model, init, label, col in series:
                c0 = clean_c[(clean_c["model"] == model) & (clean_c["initialization"] == init) & (clean_c["database"] == db)]["rank1_mean"].values[0] * 100.0
                for otype, ls, mk in (("block", "-", "o"), ("scattered", "--", "x")):
                    sub = oc[(oc["model"] == model) & (oc["initialization"] == init) & (oc["database"] == db) & (oc["type"] == otype)]
                    g = sub.groupby("percent")["rank1_mean"].mean() * 100.0
                    ys = [c0] + [g.get(p, np.nan) for p in (10, 25, 40, 60)]
                    ax.plot(percents, ys, color=col, ls=ls, marker=mk, lw=2.0 if otype == "block" else 1.35,
                            markersize=4.5, alpha=0.95 if otype == "block" else 0.72, label=label if otype == "block" else None)
            ax.set_title(DB_LABEL[db])
            ax.set_xticks(percents)
            ax.set_xticklabels(["0 %", "10 %", "25 %", "40 %", "60 %"])
            ax.set_ylim(0, 103)
            ax.set_xlabel("Podiel zakrytej plochy prsta")
            ax.set_ylabel("Closed-set Rank-1 (%)")
            ax.legend(fontsize=7.8, loc="lower left", ncol=2)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(self.out_dir / "13_occlusion_per_database.png")
        plt.close(fig)

    # ------------------------------------------------------------------ 14
    def plot_14_explanations_deep_dive(self):
        if self.expl.empty:
            return
        fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.2))
        fig.suptitle(f"14 · Verifikácia vysvetlení (Deletion @ 20 %): per-databáza a posun kosínového skóre · [{self.split_tag}]",
                     fontsize=13, fontweight="bold", y=0.985)
        ex_c = self.expl[self.expl["protocol"] == "closed"].copy()
        models = [("convnext_femto", "ConvNeXt-Femto\n(grad×input)"),
                  ("deit_tiny", "DeiT-Tiny\n(CLS rollout)"),
                  ("shvit_s1", "SHViT-S1\n(SHSA attn)")]
        x = np.arange(len(DBS))
        w = 0.25

        ax = axes[0]
        max_gap = 2.4
        for j, (m, mlbl) in enumerate(models):
            gaps = []
            for db in DBS:
                sub = ex_c[(ex_c["model"] == m) & (ex_c["database"] == db) & (ex_c["fill"] == "blur")]
                top = sub[sub["region"] == "top"]["rank1_mean"].mean() * 100.0
                rnd = sub[sub["region"] == "random_mean"]["rank1_mean"].mean() * 100.0
                gaps.append(rnd - top)
            max_gap = max(max_gap, max(gaps))
            ax.bar(x + (j - 1) * w, gaps, width=w, color=COLORS[m], alpha=0.88, label=mlbl.replace("\n", " "), edgecolor="#0F172A", lw=0.5)
            for xi, v in zip(x + (j - 1) * w, gaps):
                ax.text(xi, v + 0.08, f"{v:+.2f}", ha="center", fontsize=7.5, fontweight="bold")
        ax.axhline(0, color="#0F172A", lw=1.0)
        ax.set_ylim(min(0, -0.3), max_gap + 0.55)
        ax.set_xticks(x)
        ax.set_xticklabels(["finger_vein_db", "fv_usm", "mmcbnu", "thu"], fontsize=8.5)
        ax.set_ylabel("Fidelity gap: Random − Top [p. b. Rank-1]")
        ax.set_title("(a) Fidelity gap podľa databázy (blur @ 20 %)")
        ax.legend(fontsize=7.6, loc="upper right")

        ax = axes[1]
        ex_db = ex_c[ex_c["database"] != "macro"]
        x2 = np.arange(len(models))
        w2 = 0.24
        for j, (reg, rlbl, col) in enumerate([("top", "Top 20 %", "#DC2626"), ("random_mean", "Random 20 %", "#64748B"), ("bottom", "Bottom 20 %", "#16A34A")]):
            bv = [ex_db[(ex_db["model"] == m) & (ex_db["fill"] == "blur") & (ex_db["region"] == reg)]["genuine_score_delta"].mean() for m, _ in models]
            zv = [ex_db[(ex_db["model"] == m) & (ex_db["fill"] == "zero") & (ex_db["region"] == reg)]["genuine_score_delta"].mean() for m, _ in models]
            ax.bar(x2 + (j - 1) * w2 - 0.03, bv, width=w2 * 0.48, color=col, alpha=0.92, label=f"{rlbl} (blur)", edgecolor="#0F172A", lw=0.4)
            ax.bar(x2 + (j - 1) * w2 + 0.09, zv, width=w2 * 0.48, color=col, alpha=0.40, hatch="//", label=f"{rlbl} (zero)" if j == 0 else None, edgecolor="#0F172A", lw=0.4)
        ax.axhline(0, color="#0F172A", lw=1.0)
        ax.set_xticks(x2)
        ax.set_xticklabels([ml for _, ml in models], fontsize=8.3)
        ax.set_ylabel("Δ Kosínové skóre genuine párov")
        ax.set_title("(b) Pokles genuine kosínovej podobnosti (blur vs zero)")
        ax.legend(fontsize=7.3, loc="lower left")

        ax = axes[2]
        cats = []
        for fill in ("blur", "zero"):
            for proto in ("closed", "open"):
                sub = self.expl[(self.expl["protocol"] == proto) & (self.expl["database"] == "macro") & (self.expl["fill"] == fill)]
                row = {"cond": f"{fill.upper()}\n({proto})"}
                for m, _ in models:
                    sm = sub[sub["model"] == m]
                    row[m] = (sm[sm["region"] == "random_mean"]["rank1_mean"].mean() - sm[sm["region"] == "top"]["rank1_mean"].mean()) * 100.0
                cats.append(row)
        cdf = pd.DataFrame(cats)
        xc = np.arange(len(cdf))
        for j, (m, _) in enumerate(models):
            vals = cdf[m].values
            ax.bar(xc + (j - 1) * w, vals, width=w, color=COLORS[m], alpha=0.88, label=MODEL_LABEL[m], edgecolor="#0F172A", lw=0.5)
            for xi, v in zip(xc + (j - 1) * w, vals):
                ax.text(xi, v + (0.8 if v >= 0 else -2.3), f"{v:+.1f}", ha="center", fontsize=7.6, fontweight="bold")
        ax.axhline(0, color="#0F172A", lw=1.0)
        ax.set_xticks(xc)
        ax.set_xticklabels(cdf["cond"], fontsize=8.5)
        ax.set_ylabel("Fidelity gap: Random − Top [p. b. Rank-1]")
        ax.set_title("(c) Konzistencia Closed vs Open (anomália SHViT pri zero)")
        ax.legend(fontsize=8.0, loc="lower left")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(self.out_dir / "14_explanations_per_database_and_scores.png")
        plt.close(fig)

    # ------------------------------------------------------------------ 15
    def plot_15_pareto_and_infra(self):
        ncols = 3 if self.forensics else 2
        fig, axes = plt.subplots(1, ncols, figsize=(17.5 if ncols == 3 else 13.5, 6.2))
        fig.suptitle(f"15 · Pareto front efektivity (NVIDIA A40), rozpad latencie a infraštruktúra · [{self.split_tag}]",
                     fontsize=13, fontweight="bold", y=0.985)
        vc100 = self.sum[(self.sum["data_fraction"] == 1.0) & (self.sum["protocol"] == "closed") & (self.sum["database"] == "macro")].copy()
        merged = self.lat_sum.merge(
            vc100[["model", "initialization", "input_size", "embedding_dim", "rank1_mean", "fnmr_mean", "eer_mean"]],
            on=["model", "initialization", "input_size", "embedding_dim"], how="inner"
        )
        merged["cfg"] = merged.apply(cfg_label, axis=1)
        merged["gflops"] = merged["forward_flops_mean"] / 1e9

        ax = axes[0]
        for row in merged.itertuples():
            col = COLORS[row.model]
            mk = "o" if row.initialization == "imagenet" else "s"
            sz = max(45, row.gflops * 45)
            ax.scatter(row.median_ms_mean, row.rank1_mean * 100.0, s=sz, color=col, marker=mk, alpha=0.82, edgecolors="#0F172A", lw=0.7, zorder=4)
            if pd.notna(row.fused_median_ms_mean):
                ax.scatter(row.fused_median_ms_mean, row.rank1_mean * 100.0, s=sz * 0.85, color=col, marker="D", alpha=0.95, edgecolors="#0F172A", lw=0.8, zorder=5)
                ax.annotate("", xy=(row.fused_median_ms_mean, row.rank1_mean * 100.0),
                            xytext=(row.median_ms_mean, row.rank1_mean * 100.0),
                            arrowprops=dict(arrowstyle="->", color=col, lw=1.4, ls="--"))
        for row in merged.itertuples():
            if row.cfg in ("DeiT-Tiny (IN) d=512", "ConvNeXt-Femto (IN) 288px", "ConvNeXt-Femto (IN)",
                           "DeiT-Tiny (IN)", "SHViT-S1 (IN) 288px", "SHViT-S1 (Scr)", "ConvNeXt-Matched (Scr)",
                           "DeiT-Patch8 (IN)", "DeiT-Tiny (Scr)"):
                xpt = row.fused_median_ms_mean if (row.cfg == "SHViT-S1 (Scr)" and pd.notna(row.fused_median_ms_mean)) else row.median_ms_mean
                ax.text(xpt + 0.18, row.rank1_mean * 100 + 0.25,
                        row.cfg.replace("ConvNeXt-Femto", "CNX-F").replace("ConvNeXt-Matched", "CNX-M"),
                        fontsize=7.1, fontweight="bold", color=COLORS[row.model])
        ax.set_xlabel("GPU extrakcia medián (ms, A40, fp32) · diamanty = SHViT fused_bn")
        ax.set_ylabel(f"Closed-set {self.split.upper()} Makro Rank-1 (%)")
        ax.set_xlim(2.2, 8.8)
        ax.set_ylim(min(80.5, merged["rank1_mean"].min() * 100 - 2.5), 99.8)
        ax.set_title("(a) Pareto front: Latencia × Presnosť × GFLOPs")

        ax = axes[1]
        ms = merged.sort_values("end_to_end_median_ms_mean", ascending=True)
        y = np.arange(len(ms))
        gpu_ms = np.where(ms["fused_median_ms_mean"].notna(), ms["fused_median_ms_mean"], ms["median_ms_mean"])
        e2e_ms = np.where(ms["fused_end_to_end_median_ms_mean"].notna(), ms["fused_end_to_end_median_ms_mean"], ms["end_to_end_median_ms_mean"])
        prep = ms["preprocessing_median_ms_mean"].values
        h2d = ms["device_transfer_median_ms_mean"].values
        other = np.maximum(0.0, e2e_ms - prep - h2d - gpu_ms)
        ax.barh(y, prep, color="#64748B", label="CPU ROI prep")
        ax.barh(y, h2d, left=prep, color="#F59E0B", label="H2D prenos")
        ax.barh(y, gpu_ms, left=prep + h2d, color="#2563EB", label="GPU forward (SHViT fused)")
        ax.barh(y, other, left=prep + h2d + gpu_ms, color="#CBD5E1", label="Python/sync")
        for i, (tot, gf) in enumerate(zip(e2e_ms, ms["gflops"])):
            ax.text(tot + 0.14, i, f"{tot:.2f}ms ({gf:.2f} GF)", va="center", fontsize=7.3)
        ax.set_yticks(y)
        ax.set_yticklabels(ms["cfg"], fontsize=7.8)
        ax.set_xlim(0, 9.6)
        ax.set_xlabel("End-to-end medián na 1 obrázok (ms, A40)")
        ax.set_title("(b) Rozpad end-to-end latencie na komponenty")
        ax.legend(loc="lower right", fontsize=7.2)

        if self.forensics:
            ax = axes[2]
            fdf = pd.DataFrame(self.forensics)
            fdf["cluster"] = fdf["hostname"].str.replace(r"\d+\..*", "", regex=True)
            ch = fdf.groupby("cluster").agg(
                runs=("id", "count"),
                train_h=("train_seconds", lambda s: s.sum() / 3600.0),
                val_h=("val_seconds", lambda s: s.sum() / 3600.0),
            ).sort_values("runs", ascending=True)
            yc = np.arange(len(ch))
            ax.barh(yc, ch["train_h"], color="#0D9488", alpha=0.88, label="Tréning (68,7 h)")
            ax.barh(yc, ch["val_h"], left=ch["train_h"], color="#94A3B8", alpha=0.80, label="Validácia (48,0 h)")
            for i, row in enumerate(ch.itertuples()):
                tot = row.train_h + row.val_h
                ax.text(tot + 0.5, i, f"{tot:.1f} h ({row.runs} behov)", va="center", fontsize=8.0, fontweight="bold")
            ax.set_yticks(yc)
            ax.set_yticklabels(ch.index, fontsize=9.0)
            ax.set_xlim(0, (ch["train_h"] + ch["val_h"]).max() * 1.35)
            ax.set_xlabel("Spotrebované GPU-hodiny na MetaCentre (spolu 116,75 h)")
            ax.set_title("(c) Rozloženie 81 behov naprieč klastrami MetaCentra")
            ax.legend(loc="lower right", fontsize=8.0)

        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(self.out_dir / "15_pareto_efficiency_and_compute_budget.png")
        plt.close(fig)

    # ------------------------------------------------------------------ 16 (val vs test parity!)
    def plot_16_val_vs_test_parity(self):
        v = self.summary_all[(self.summary_all["split"] == "val") & (self.summary_all["completed"] > 0) & (self.summary_all["protocol"] == "closed") & (self.summary_all["database"] == "macro")].copy()
        t = self.summary_all[(self.summary_all["split"] == "test") & (self.summary_all["completed"] > 0) & (self.summary_all["protocol"] == "closed") & (self.summary_all["database"] == "macro")].copy()
        if v.empty or t.empty:
            return
        keys = ["model", "initialization", "data_fraction", "input_size", "embedding_dim"]
        m = v.merge(t, on=keys, suffixes=("_val", "_test"))
        m["cfg"] = m.apply(lambda r: f"{cfg_label(r)} · {int(r['data_fraction']*100)}%", axis=1)
        m["delta_r1"] = (m["rank1_mean_test"] - m["rank1_mean_val"]) * 100.0
        m["delta_fnmr"] = (m["fnmr_mean_test"] - m["fnmr_mean_val"]) * 100.0

        fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.8))
        fig.suptitle("16 · Validačná vs Testovacia parita (kontrola generalizácie všetkých 27 konfigurácií)",
                     fontsize=13, fontweight="bold", y=0.985)

        ax = axes[0]
        lo = min(m["rank1_mean_val"].min(), m["rank1_mean_test"].min()) * 100 - 2
        ax.plot([lo, 100], [lo, 100], ls="--", color="#64748B", lw=1.2, label="Ideálna zhoda (Test = Val)")
        for row in m.itertuples():
            ax.scatter(row.rank1_mean_val * 100, row.rank1_mean_test * 100,
                       color=COLORS[row.model], marker="o" if row.initialization == "imagenet" else "^",
                       s=65 if row.data_fraction == 1.0 else 35, edgecolors="#0F172A", lw=0.5)
        ax.set_xlim(lo, 100.5)
        ax.set_ylim(lo, 100.5)
        ax.set_xlabel("Validačný Makro Rank-1 (%)")
        ax.set_ylabel("Testovací Makro Rank-1 (%)")
        ax.set_title("(a) Scatter Val vs Held-out Test (27 konfigurácií)")
        ax.legend(fontsize=8.5)

        ax = axes[1]
        m100 = m[m["data_fraction"] == 1.0].sort_values("delta_r1", ascending=True)
        y = np.arange(len(m100))
        cols = ["#16A34A" if d >= 0 else "#DC2626" for d in m100["delta_r1"]]
        ax.barh(y, m100["delta_r1"], color=cols, alpha=0.85, edgecolor="#0F172A", lw=0.5)
        ax.axvline(0, color="#0F172A", lw=1.0)
        for i, row in enumerate(m100.itertuples()):
            ax.text(row.delta_r1 + (0.08 if row.delta_r1 >= 0 else -0.08), i,
                    f"{row.delta_r1:+.2f} p.b. (ΔFNMR {row.delta_fnmr:+.2f})",
                    va="center", ha="left" if row.delta_r1 >= 0 else "right", fontsize=7.6)
        ax.set_yticks(y)
        ax.set_yticklabels([c.replace(" · 100%", "") for c in m100["cfg"]], fontsize=8.0)
        ax.set_xlabel("Δ Rank-1 = Test − Val (p. b.)")
        ax.set_title("(b) Posun generalizácie (100 % dát, Test − Val)")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(self.out_dir / "16_val_vs_test_parity.png")
        plt.close(fig)

    def run_all(self):
        self.plot_01_data_efficiency()
        self.plot_02_leaderboard()
        self.plot_03_per_database_heatmap()
        self.plot_04_resolution_and_ablations()
        self.plot_05_occlusion_macro()
        self.plot_06_explanation_deletion()
        self.plot_07_embedding_width_and_latency()
        self.plot_08_training_dynamics()
        self.plot_09_per_database_deep_dive()
        self.plot_10_operating_points()
        self.plot_11_seed_stability()
        self.plot_12_paired_deltas()
        self.plot_13_occlusion_per_database()
        self.plot_14_explanations_deep_dive()
        self.plot_15_pareto_and_infra()
        if self.split == "test":
            self.plot_16_val_vs_test_parity()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val",
                        help="Split to visualize from report CSVs (default: val)")
    parser.add_argument("--report-dir", type=Path,
                        default=ROOT / "runs" / "audit-27-11-data" / "report",
                        help="Directory containing summary.csv, metrics.csv, occlusion.csv, etc.")
    parser.add_argument("--forensics", type=Path,
                        default=ROOT / "runs" / "audit-27-11-data" / "runs_forensics_v2.json",
                        help="Optional per-run training history JSON for charts 08 & 15(c)")
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "runs" / "27-11-audit-figures",
                        help="Output directory for generated PNGs")
    return parser.parse_args()


def main():
    args = parse_args()
    plotter = AuditPlotter(args.report_dir, args.out_dir, args.split, args.forensics)
    plotter.run_all()
    print(f"Generated {args.split.upper()} audit figures in {args.out_dir}:")
    for p in sorted(args.out_dir.glob("*.png")):
        print(f"  {p.name:48s} {p.stat().st_size / 1024:6.1f} KB")


if __name__ == "__main__":
    main()
