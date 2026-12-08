"""Build every figure (Indonesian labels) from the saved analysis results.

Usage:
    python figures.py <results dir> <figures dir> <team asteroids dir>
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter, ScalarFormatter  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

COL_W = 2.95  # inches, one column of the two-column template (7.5 cm)
FULL_W = 6.3  # inches, full text width (16 cm)
DPI = 300
KELAS = ["AMAN", "PANTAU", "BERBAHAYA"]
C_KELAS = ["#9aa5b1", "#e69f00", "#c0392b"]
VERSI = ["DENGAN_MOID", "TANPA_MOID", "FISIKA_SIMPEL", "FISIKA_PENUH"]
C_VERSI = {"DENGAN_MOID": "#222222", "TANPA_MOID": "#0072b2",
           "FISIKA_SIMPEL": "#009e73", "FISIKA_PENUH": "#d55e00"}
SEQ = LinearSegmentedColormap.from_list("seq", ["#f7fbff", "#6baed6", "#08306b"])
IMP_CMAP = LinearSegmentedColormap.from_list("w", ["#ffffff", "#fdae6b", "#7f2704"])
PETA_CMAP = "magma"
PETA_LINE = "c"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7, "axes.titlesize": 7.5,
    "axes.labelsize": 7, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
    "legend.fontsize": 6, "axes.linewidth": 0.6, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "lines.linewidth": 1.0, "savefig.dpi": DPI,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "axes.spines.top": False,
    "axes.spines.right": False,
})


def idn(x: float, nd: int = 3) -> str:
    """Indonesian decimal comma."""
    out = f"{x:.{nd}f}".replace(".", ",")
    return out[1:] if out.startswith("-") and set(out[1:]) <= {"0", ","} else out.replace("-", "−")


def _comma(v: float, _pos=None) -> str:
    return f"{v:g}".replace(".", ",").replace("-", "−")


def save(fig, out: Path, name: str) -> None:
    """Indonesian decimal commas on linear numeric axes."""
    for ax in fig.axes:
        for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if scale == "linear" and isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(FuncFormatter(_comma))
    fig.savefig(out / f"{name}.png")
    plt.close(fig)


def load_team(src: Path):
    spec = importlib.util.spec_from_file_location("evaluasi", src / "evaluasi_lanjutan-2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- figures
def fig_alur(out: Path) -> None:
    steps = [
        ("Katalog JPL SBDB (Kaggle)\n958.524 objek, 45 kolom", "#eaeaea"),
        ("Pembersihan: status NEO/PHA ada,\norbit elips (0 ≤ e < 1, a > 0)", "#eaeaea"),
        ("Pelabelan 3 kelas:\nAMAN · PANTAU · BERBAHAYA", "#fde2c4"),
        ("Sampel bertingkat 200.000 objek\n(proporsi kelas dipertahankan)", "#fde2c4"),
        ("Rekayasa fitur fisika: q, Q, r±,\n$d_{simpul}$, MOID hitung", "#d4ecdf"),
        ("4 set fitur × HistGradientBoosting\n(bobot kelas seimbang)", "#d4ecdf"),
        ("Validasi silang bertingkat 5-fold\n→ prediksi out-of-fold (OOF)", "#d6e6f5"),
        ("Penyetelan ambang BERBAHAYA\n(maks. $F_2$ pada OOF)", "#d6e6f5"),
        ("Interpretasi & ketahanan: permutation\nimportance, peta bahaya, uji derau", "#f3d6d6"),
    ]
    fig, ax = plt.subplots(figsize=(COL_W, 4.1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(steps))
    ax.axis("off")
    for k, (txt, col) in enumerate(steps):
        y = len(steps) - k - 0.5
        ax.add_patch(mpatches.FancyBboxPatch((0.06, y - 0.36), 0.88, 0.72,
                                             boxstyle="round,pad=0.01,rounding_size=0.06",
                                             fc=col, ec="#444444", lw=0.6))
        ax.text(0.5, y, txt, ha="center", va="center", fontsize=6.4)
        if k < len(steps) - 1:
            ax.annotate("", xy=(0.5, y - 0.62), xytext=(0.5, y - 0.38),
                        arrowprops={"arrowstyle": "-|>", "lw": 0.7, "color": "#444444"})
    save(fig, out, "fig01_alur")


def fig_ruang_orbit(sample: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(COL_W, 2.35))
    rng = np.random.default_rng(0)
    aman = sample[sample.label == 0]
    aman = aman.iloc[rng.choice(len(aman), 25_000, replace=False)]
    for k, d, s, a in [(0, aman, 0.6, 0.25), (1, sample[sample.label == 1], 1.2, 0.6),
                       (2, sample[sample.label == 2], 3.0, 0.9)]:
        lab = KELAS[k] + (" (25 rb sampel)" if k == 0 else "")
        ax.scatter(d.a, d.e, s=s, c=C_KELAS[k], alpha=a, lw=0, label=lab, rasterized=True)
    aa = np.linspace(0.5, 4.5, 300)
    ax.plot(aa, 1 - 1.3 / aa, "k--", lw=0.7, label="q = 1,3 AU (batas NEO)")
    ax.plot(aa, 1 - 1.017 / aa, color="#c0392b", ls=":", lw=0.8, label="q = 1,017 AU (aphelion Bumi)")
    ax.plot(aa, 0.983 / aa - 1, color="#0072b2", ls=":", lw=0.8, label="Q = 0,983 AU (perihelion Bumi)")
    ax.set_xlim(0.5, 4.5)
    ax.set_ylim(0, 1)
    ax.set_xlabel("sumbu semi-mayor a (AU)")
    ax.set_ylabel("eksentrisitas e")
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), markerscale=3, frameon=False,
                    fontsize=5.6, ncol=2, columnspacing=1.0, handlelength=1.8)
    for h in leg.legend_handles[:3]:
        h.set_alpha(1)
    save(fig, out, "fig02_ruang_orbit")


def fig_moid_h(sample: pd.DataFrame, out: Path) -> None:
    neo = sample[sample.label >= 1]
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    for k in (1, 2):
        d = neo[neo.label == k]
        ax.scatter(d.moid, d.H, s=2 if k == 1 else 3.5, c=C_KELAS[k], alpha=0.6 if k == 1 else 0.9,
                   lw=0, label=f"{KELAS[k]} (n = {len(d):,})".replace(",", "."), rasterized=True)
    ax.add_patch(mpatches.Rectangle((1e-5, 10), 0.05 - 1e-5, 12, fill=False, ec="k", lw=0.8, ls="--"))
    ax.text(2e-5, 12.0, "MOID ≤ 0,05 AU dan H ≤ 22", fontsize=6, va="top")
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 1.0)
    ax.set_ylim(31, 10)
    ax.axvline(0.05, color="k", lw=0.4)
    ax.axhline(22, color="k", lw=0.4)
    ax.set_xlabel("MOID katalog (AU, skala log)")
    ax.set_ylabel("magnitudo absolut H")
    ax.legend(loc="lower left", markerscale=3, frameon=True, framealpha=1.0, facecolor="white",
              edgecolor="none")
    save(fig, out, "fig03_moid_h")


def fig_korelasi(sample: pd.DataFrame, mod, out: Path) -> None:
    neo = sample[sample.label >= 1].reset_index(drop=True)
    X = mod.fitur(neo, "FISIKA_PENUH")
    X["MOID katalog"] = neo.moid
    X["PHA"] = (neo.label == 2).astype(int)
    ren = {"jarak_simpul": "$d_{simpul}$", "moid_hitung": "MOID hitung", "r_simpul_naik": "$r_+$",
           "r_simpul_turun": "$r_-$", "sin_w": "sin ω", "cos_w": "cos ω", "om": "Ω", "w": "ω"}
    cols = ["a", "e", "i", "q", "Q", "H", "om", "w", "sin_w", "cos_w", "r_simpul_naik",
            "r_simpul_turun", "jarak_simpul", "moid_hitung", "MOID katalog", "PHA"]
    C = X[cols].rename(columns=ren).corr(method="spearman")
    fig, ax = plt.subplots(figsize=(COL_W, 2.85))
    im = ax.imshow(C.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(C)), C.columns, rotation=90, fontsize=5.6)
    ax.set_yticks(range(len(C)), C.columns, fontsize=5.6)
    for i in range(len(C)):
        for j in range(len(C)):
            v = C.values[i, j]
            ax.text(j, i, f"{v:.1f}".replace(".", ",").replace("-0,0", "0,0"), ha="center",
                    va="center", fontsize=3.9, color="white" if abs(v) > 0.6 else "black")
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("ρ Spearman", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    save(fig, out, "fig04_korelasi")


def fig_cv_skema(cv: dict, out: Path) -> None:
    comp = pd.DataFrame(cv["DENGAN_MOID"]["composition"])
    W = 0.82  # width of one fold block
    fig, ax = plt.subplots(figsize=(FULL_W, 2.75))
    ax.set_xlim(-0.95, 11.0)
    ax.set_ylim(-1.75, 6.45)
    ax.axis("off")
    ax.add_patch(mpatches.Rectangle((0, 5.8), 5 * W, 0.5, fc="#fde2c4", ec="#444", lw=0.6))
    ax.text(2.5 * W, 6.05, "Sampel bertingkat N = 200.000", ha="center", va="center", fontsize=6.4,
            weight="bold")
    ax.text(5 * W + 0.15, 6.05, "AMAN 195.122 · PANTAU 4.438 · BERBAHAYA 440  (proporsi = katalog penuh)",
            ha="left", va="center", fontsize=6)
    ax.text(2.5 * W, 5.42, "↓ dibagi acak bertingkat menjadi 5 lipatan (fold) berukuran sama",
            ha="center", va="center", fontsize=5.8, style="italic")
    ax.text(5 * W + 0.15, 4.95, "jumlah objek AMAN / PANTAU / BERBAHAYA", fontsize=5.8, style="italic")
    for f in range(5):
        y = 4.15 - f * 0.92
        ax.text(-0.1, y + 0.3, f"Iterasi {f + 1}", ha="right", va="center", fontsize=6.2)
        for b in range(5):
            val = b == f
            ax.add_patch(mpatches.Rectangle((b * W, y), W, 0.6, fc="#c0392b" if val else "#6baed6",
                                            ec="white", lw=1.2, alpha=0.92 if val else 0.8))
            ax.text(b * W + W / 2, y + 0.3, "validasi" if val else f"latih", ha="center",
                    va="center", fontsize=5.6, color="white", weight="bold" if val else None)
        r = comp.iloc[f]
        txt = (f"latih {r.train_0:,} / {r.train_1:,} / {r.train_2:,}     "
               f"validasi {r.val_0:,} / {r.val_1:,} / {r.val_2:,}").replace(",", ".")
        ax.text(5 * W + 0.15, y + 0.3, txt, ha="left", va="center", fontsize=5.9)
        ax.annotate("", xy=(9.5, y + 0.3), xytext=(9.2, y + 0.3),
                    arrowprops={"arrowstyle": "-|>", "lw": 0.6, "color": "#444"})
    ax.add_patch(mpatches.FancyBboxPatch((9.55, 0.42), 1.4, 4.25, boxstyle="round,pad=0.02",
                                         fc="#d6e6f5", ec="#444", lw=0.6))
    oof_txt = "\n".join(["prediksi", "out-of-fold", "(OOF)", "", "setiap objek", "diprediksi",
                         "tepat sekali", "oleh model", "yang tidak", "pernah", "melihatnya"])
    ax.text(10.25, 2.55, oof_txt, ha="center", va="center", fontsize=5.7)
    steps = ["Ringkasan antar-fold:\nrata-rata ± simpangan baku",
             "Penyetelan ambang\nBERBAHAYA (maks. $F_2$)",
             "Confusion matrix &\nmetrik akhir (OOF)"]
    for k, s in enumerate(steps):
        x = -0.6 + k * 3.05
        ax.add_patch(mpatches.FancyBboxPatch((x, -1.6), 2.65, 0.85, boxstyle="round,pad=0.02",
                                             fc="#eef5ea", ec="#444", lw=0.6))
        ax.text(x + 1.325, -1.175, s, ha="center", va="center", fontsize=6)
        if k < 2:
            ax.annotate("", xy=(x + 3.0, -1.175), xytext=(x + 2.7, -1.175),
                        arrowprops={"arrowstyle": "-|>", "lw": 0.6, "color": "#444"})
    ax.annotate("", xy=(8.55, -1.175), xytext=(10.25, 0.38),
                arrowprops={"arrowstyle": "-|>", "lw": 0.6, "color": "#444",
                            "connectionstyle": "arc3,rad=-0.35"})
    save(fig, out, "fig05_skema_cv")


def _heat(ax, M, rows, cols, fmt, cmap, vmin, vmax, fs=5.8):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                continue
            norm = (v - vmin) / (vmax - vmin)
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=fs,
                    color="white" if norm > 0.6 else "black")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    return im


def fig_cv_perfold(cv: dict, out: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 2.7))
    for ax, key, title, vmin in [(axes[0], "recall_BERBAHAYA", "(a) recall BERBAHAYA per fold", 0.7),
                                 (axes[1], "balanced_acc", "(b) balanced accuracy per fold", 0.88)]:
        M = np.array([[f[key] for f in cv[v]["folds"]] for v in VERSI])
        M = np.column_stack([M, M.mean(1), M.std(1, ddof=1)])
        cols = [f"F{k}" for k in range(1, 6)] + ["rerata", "s.b."]
        Mshow = M.copy()
        Mshow[:, -1] = np.nan
        _heat(ax, Mshow, VERSI, cols, lambda v: idn(v), SEQ, vmin, 1.0)
        for i in range(len(VERSI)):
            ax.text(6, i, idn(M[i, -1]), ha="center", va="center", fontsize=5.8)
        ax.axvline(4.5, color="white", lw=2)
        ax.set_title(title, loc="left")
        ax.tick_params(axis="y", labelsize=5.8)
    fig.tight_layout(h_pad=0.8)
    save(fig, out, "fig06_cv_perfold")


def fig_threshold(oof: dict, cv: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    for v in VERSI:
        P, y = oof[v]
        yb = (y == 2).astype(int)
        prec, rec, thr = precision_recall_curve(yb, P[:, 2])
        f2 = 5 * prec[:-1] * rec[:-1] / np.clip(4 * prec[:-1] + rec[:-1], 1e-12, None)
        ax.plot(thr, f2, color=C_VERSI[v], label=v)
        t = cv[v]["threshold"]
        k = np.searchsorted(thr, t)
        ax.plot(t, f2[min(k, len(f2) - 1)], "o", ms=3.2, color=C_VERSI[v], mec="white", mew=0.4)
    ax.axvline(0.5, color="gray", ls="--", lw=0.6)
    ax.text(0.51, 0.965, "ambang standar 0,5", fontsize=5.5, color="gray", va="top")
    ax.set_xlim(0, 1)
    ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("ambang P(BERBAHAYA)")
    ax.set_ylabel("$F_2$ (OOF)")
    ax.legend(frameon=False, loc="lower left", ncol=2, bbox_to_anchor=(0.0, 0.0))
    save(fig, out, "fig08_ambang_f2")


def fig_pr_roc(oof: dict, cv: dict, out: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 3.9))
    for v in VERSI:
        P, y = oof[v]
        yb = (y == 2).astype(int)
        prec, rec, _ = precision_recall_curve(yb, P[:, 2])
        axes[0].plot(rec, prec, color=C_VERSI[v], label=f"{v} (AP = {idn(cv[v]['ap_berbahaya'])})")
        neo = y >= 1
        fpr, tpr, _ = roc_curve(yb[neo], P[neo, 2])
        axes[1].plot(fpr, tpr, color=C_VERSI[v], label=f"{v} (AUC = {idn(cv[v]['auc_berbahaya_neo'])})")
    axes[0].axhline(440 / 200_000, color="gray", ls=":", lw=0.6)
    axes[0].set_xlabel("recall BERBAHAYA")
    axes[0].set_ylabel("presisi BERBAHAYA")
    axes[0].set_title("(a) kurva presisi–recall (seluruh sampel)", loc="left")
    axes[0].set_xlim(0, 1.01)
    axes[0].set_ylim(0, 1.02)
    axes[1].plot([0, 1], [0, 1], color="gray", ls=":", lw=0.6)
    axes[1].set_xlabel("laju positif palsu (di antara NEO)")
    axes[1].set_ylabel("laju positif benar")
    axes[1].set_title("(b) kurva ROC di antara NEO saja", loc="left")
    for ax in axes:
        ax.legend(frameon=False, loc="lower left" if ax is axes[0] else "lower right", fontsize=5.6)
        ax.grid(alpha=0.25, lw=0.4)
    fig.tight_layout(h_pad=1.2)
    save(fig, out, "fig09_pr_roc")


def fig_confusion(cv: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(FULL_W, 1.85))
    for ax, v in zip(axes, VERSI):
        cm = np.array(cv[v]["cm_tuned"])
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap=SEQ, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:,}".replace(",", ".") + f"\n({idn(100 * norm[i, j], 1)}%)",
                        ha="center", va="center", fontsize=5.3,
                        color="white" if norm[i, j] > 0.6 else "black")
        ax.set_xticks(range(3), ["AMAN", "PANTAU", "BERB."])
        ax.set_yticks(range(3), ["AMAN", "PANTAU", "BERB."] if v == VERSI[0] else [])
        ax.set_title(f"{v}\nambang = {idn(cv[v]['threshold'])}", fontsize=6.3)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=5.6)
        ax.set_xlabel("prediksi", fontsize=6)
    axes[0].set_ylabel("kelas asli", fontsize=6)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig10_confusion")


def fig_metrik_heatmap(cv: dict, out: Path) -> None:
    cols = ["BA", "Rec.\nAMAN", "Rec.\nPANTAU", "Rec.\nBERB.", "Pres.\nBERB.", "F1\nBERB.",
            "AP\nBERB.", "AUC\nNEO"]
    M = []
    for v in VERSI:
        c = cv[v]["cls_tuned"]
        M.append([cv[v]["ba_tuned"], *c["recall"], c["precision"][2], c["f1"][2],
                  cv[v]["ap_berbahaya"], cv[v]["auc_berbahaya_neo"]])
    M = np.array(M)
    fig, ax = plt.subplots(figsize=(COL_W, 1.45))
    _heat(ax, M, VERSI, cols, lambda v: idn(v), SEQ, 0.45, 1.0, fs=5.5)
    ax.tick_params(axis="x", labelsize=5.4)
    ax.tick_params(axis="y", labelsize=5.6)
    ax.xaxis.tick_top()
    save(fig, out, "fig11_metrik_heatmap")


def fig_importance(team_out: Path, out: Path) -> None:
    ren = {"jarak_simpul": "$d_{simpul}$", "moid_hitung": "MOID hitung", "moid": "MOID katalog",
           "r_simpul_naik": "$r_+$", "r_simpul_turun": "$r_-$", "sin_w": "sin ω", "cos_w": "cos ω",
           "om": "Ω", "w": "ω"}
    tabs = {v: pd.read_csv(team_out / f"2_importance_{v}.csv").set_index("fitur")["penurunan_skor"]
            for v in VERSI}
    D = pd.DataFrame(tabs)
    if "moid" in D.index and "moid_hitung" in D.index:
        pass
    order = ["q", "moid", "moid_hitung", "H", "jarak_simpul", "i", "e", "a", "Q", "sin_w", "cos_w",
             "w", "om", "r_simpul_naik", "r_simpul_turun"]
    D = D.reindex([o for o in order if o in D.index])
    fig, ax = plt.subplots(figsize=(COL_W, 2.65))
    M = D.to_numpy(dtype=float)
    im = _heat(ax, M, [ren.get(i, i) for i in D.index], [v.replace("_", "\n") for v in VERSI],
               lambda v: idn(v), IMP_CMAP,
               0, 0.56, fs=5.6)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                ax.text(j, i, "–", ha="center", va="center", fontsize=6, color="#999")
    ax.tick_params(axis="x", labelsize=5.6)
    ax.tick_params(axis="y", labelsize=6)
    ax.xaxis.tick_top()
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("penurunan balanced accuracy", fontsize=5.8)
    cb.ax.tick_params(labelsize=5.5)
    save(fig, out, "fig12_importance")


def fig_moid_validasi(res: Path, out: Path) -> None:
    d = pd.read_csv(res / "moid_validasi.csv")
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.6), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    for k in (1, 2):
        s = d[d.label == k]
        ax.scatter(s.moid_katalog, s.moid_hitung, s=0.8, c=C_KELAS[k], alpha=0.6, lw=0,
                   rasterized=True, label=KELAS[k])
    ax.plot([0, 0.5], [0, 0.5], "k--", lw=0.5)
    ax.axvline(0.05, color="gray", lw=0.4)
    ax.axhline(0.05, color="gray", lw=0.4)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 0.5)
    ax.set_xlabel("MOID katalog (AU)")
    ax.set_ylabel("MOID hitung (AU)")
    ax.set_title("(a)", loc="left")
    ax.legend(markerscale=4, frameon=False, fontsize=5.2, loc="upper left")
    diff = d.moid_hitung - d.moid_katalog
    axes[1].hist(diff.clip(-0.05, 0.05), bins=60, color="#6baed6", ec="none")
    axes[1].axvline(0, color="k", lw=0.5)
    axes[1].set_xlabel("selisih (AU)")
    axes[1].set_ylabel("jumlah NEO")
    axes[1].set_title("(b)", loc="left")
    fig.tight_layout(w_pad=0.8)
    save(fig, out, "fig07_validasi_moid")


def fig_peta(res: Path, out: Path) -> None:
    Z = np.load(res / "hazard_maps.npz")
    ag, eg = np.linspace(0.6, 3.5, 45), np.linspace(0.0, 0.95, 40)
    aa = np.linspace(0.6, 3.5, 200)
    fig, axes = plt.subplots(1, 4, figsize=(FULL_W, 1.75), sharey=True)
    for ax, v in zip(axes, VERSI):
        im = ax.pcolormesh(ag, eg, Z[v], cmap=PETA_CMAP, shading="auto", vmin=0, vmax=1, rasterized=True)
        ax.plot(aa, 1 - 1.017 / aa, color=PETA_LINE, ls="--", lw=0.7)
        ax.plot(aa, 0.983 / aa - 1, color=PETA_LINE, ls=":", lw=0.9)
        ax.set_xlim(0.6, 3.5)
        ax.set_ylim(0, 0.95)
        ax.set_title(v, fontsize=6.3)
        ax.set_xlabel("a (AU)")
    axes[0].set_ylabel("e")
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("P(BERBAHAYA) rata-rata", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    save(fig, out, "fig13_peta_bahaya")


def fig_ketahanan(res: Path, out: Path) -> None:
    rob = json.loads((res / "robustness.json").read_text())
    lab = ["kat.", "1 thn", "1 bln", "1 mgg", "2 hr"]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.75), sharex=True)
    x = np.arange(5)
    for v in VERSI:
        r = rob[v]
        axes[0].plot(x, r["%_BERBAHAYA_turun"], "o-", ms=2.4, color=C_VERSI[v], label=v)
        axes[1].plot(x, r["%_PANTAU_turun_ke_AMAN"], "o-", ms=2.4, color=C_VERSI[v])
    axes[0].set_ylabel("% objek")
    axes[0].set_title("(a) BERBAHAYA turun kelas", loc="left", fontsize=6.3)
    axes[1].set_title("(b) PANTAU turun ke AMAN", loc="left", fontsize=6.3)
    for ax in axes:
        ax.set_xticks(x, lab, fontsize=5.6)
        ax.set_xlabel("busur pengamatan", fontsize=6)
        ax.grid(alpha=0.25, lw=0.4)
    axes[0].legend(frameon=False, fontsize=4.9, loc="upper left")
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig14_ketahanan")


def fig_learning(res: Path, out: Path) -> None:
    lc = pd.read_csv(res / "learning_curve.csv")
    cvj = json.loads((res / "cv_results.json").read_text())
    full = []
    for v in VERSI:
        for f in cvj[v]["folds"]:
            comp = cvj[v]["composition"][f["fold"] - 1]
            full.append({"versi": v, "fold": f["fold"], "frac": 1.0, "n_berbahaya_train": comp["train_2"],
                         "recall_BERBAHAYA": f["recall_BERBAHAYA"], "balanced_acc": f["balanced_acc"]})
    lc = pd.concat([lc, pd.DataFrame(full)], ignore_index=True)
    g = lc.groupby(["versi", "frac"]).agg(n=("n_berbahaya_train", "mean"),
                                         m=("recall_BERBAHAYA", "mean"),
                                         s=("recall_BERBAHAYA", "std")).reset_index()
    fig, ax = plt.subplots(figsize=(COL_W, 1.95))
    for v in VERSI:
        d = g[g.versi == v].sort_values("n")
        ax.plot(d.n, d.m, "o-", ms=2.6, color=C_VERSI[v], label=v)
        ax.fill_between(d.n, d.m - d.s, d.m + d.s, color=C_VERSI[v], alpha=0.12, lw=0)
    ax.set_xscale("log")
    ticks = sorted(g.n.unique())
    ax.set_xticks(ticks, [f"{int(round(t))}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("objek BERBAHAYA dalam data latih (log)")
    ax.set_ylabel("recall BERBAHAYA (validasi)")
    ax.grid(alpha=0.25, lw=0.4)
    ax.legend(frameon=False, loc="lower right")
    save(fig, out, "fig15_kurva_belajar")


def fig_bins(res: Path, summary: dict, cv: dict, out: Path) -> None:
    s = pd.read_csv(res / "sample.csv.gz", usecols=["label", "moid", "H"])
    y = s.label.to_numpy()
    pred = predict_tuned(np.load(res / "oof_DENGAN_MOID.npz")["P"], cv["DENGAN_MOID"]["threshold"])
    neo = y >= 1
    wrong = neo & (pred != y) & (pred >= 1)
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.8))
    rng = np.random.default_rng(1)
    for ax, col, lo, hi, thr in [(axes[0], "moid", 0.0, 0.12, 0.05), (axes[1], "H", 19.5, 24.5, 22.0)]:
        b = summary["bins"][col]
        for k in (1, 2):
            m = neo & (y == k) & ~wrong
            ax.scatter(s[col].to_numpy()[m], k + rng.uniform(-0.3, 0.3, m.sum()), s=0.8,
                       c=C_KELAS[k], alpha=0.45, lw=0, rasterized=True)
        ax.scatter(s[col].to_numpy()[wrong], y[wrong] + rng.uniform(-0.3, 0.3, wrong.sum()), s=6,
                   marker="x", c="k", lw=0.5, label="salah prediksi PANTAU↔BERBAHAYA")
        ax.axvspan(b["bin_lo"], b["bin_hi"], color="#08306b", alpha=0.15, lw=0,
                   label="bin yang memuat ambang")
        for e in b["neighbours"]:
            ax.axvline(e, color="#08306b", lw=0.35, alpha=0.7)
        ax.axvline(thr, color="#c0392b", lw=0.8, ls="--", label="ambang definisi PHA")
        ax.set_xlim(lo, hi)
        ax.set_ylim(0.5, 2.5)
        ax.set_yticks([1, 2], ["PANTAU", "BERB."] if col == "moid" else ["", ""])
        ax.set_xlabel("MOID katalog (AU)" if col == "moid" else "magnitudo absolut H")
    axes[0].set_title("(a)", loc="left")
    axes[1].set_title("(b)", loc="left")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=5.2,
               bbox_to_anchor=(0.5, -0.02), markerscale=1.2, handlelength=1.5)
    fig.tight_layout(w_pad=0.6, rect=(0, 0.08, 1, 1))
    save(fig, out, "fig16_bin")


def predict_tuned(P: np.ndarray, t: float) -> np.ndarray:
    """Team decision rule: BERBAHAYA if P2 >= t, else the larger of AMAN/PANTAU."""
    pred = np.where(P[:, 0] >= P[:, 1], 0, 1)
    pred[P[:, 2] >= t] = 2
    return pred


def main() -> None:
    res, out, src = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((res / "summary.json").read_text())
    cv = json.loads((res / "cv_results.json").read_text())
    sample = pd.read_csv(res / "sample.csv.gz")
    oof = {}
    for v in VERSI:
        z = np.load(res / f"oof_{v}.npz")
        oof[v] = (z["P"], z["y"])
    mod = load_team(src)
    fig_alur(out)
    fig_ruang_orbit(sample, out)
    fig_moid_h(sample, out)
    fig_korelasi(sample, mod, out)
    fig_cv_skema(cv, out)
    fig_cv_perfold(cv, out)
    fig_moid_validasi(res, out)
    fig_threshold(oof, cv, out)
    fig_pr_roc(oof, cv, out)
    fig_confusion(cv, out)
    fig_metrik_heatmap(cv, out)
    fig_importance(res / "team_outputs", out)
    if (res / "hazard_maps.npz").exists():
        fig_peta(res, out)
    if (res / "robustness.json").exists():
        fig_ketahanan(res, out)
    if (res / "learning_curve.csv").exists():
        fig_learning(res, out)
    fig_bins(res, summary, cv, out)


if __name__ == "__main__":
    main()
