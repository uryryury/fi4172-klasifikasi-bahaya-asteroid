"""Re-run the team's asteroid-hazard evaluation and save every number used in the results.

The pipeline (data loading, labels, 200k stratified sample, four feature sets,
HistGradientBoosting settings, class weights, F2 threshold tuning, robustness test)
is imported unchanged from the team's ``evaluasi_lanjutan-2.py``. This script only
adds bookkeeping: per-fold confusion matrices, OOF probabilities, fold composition,
a rule baseline, a histogram-bin diagnosis and a learning curve.

Usage:
    python -I analysis.py <path/to/asteroids folder> <results dir>
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

SEED = 42
FOLDS = 5
SAMPLE = 200_000
LC_FRACTIONS = (0.05, 0.1, 0.25, 0.5)
MOID_CHUNK = 4_000  # smaller than the original 50k to fit in limited RAM


def load_team_module(src_dir: Path):
    spec = importlib.util.spec_from_file_location("evaluasi", src_dir / "evaluasi_lanjutan-2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    original = mod.moid_lingkaran

    def moid_small_chunks(a, e, i_deg, w_deg, n_f=720, chunk=MOID_CHUNK):
        return original(a, e, i_deg, w_deg, n_f=n_f, chunk=chunk)

    mod.moid_lingkaran = moid_small_chunks
    return mod


def load_full(csv: Path) -> pd.DataFrame:
    """Same filtering as the team's ``muat`` plus a few EDA-only columns."""
    kol = ["full_name", "neo", "pha", "H", "e", "a", "i", "om", "w", "moid",
           "sigma_a", "sigma_e", "sigma_i", "sigma_om", "sigma_w", "sigma_q",
           "class", "diameter", "albedo"]
    df = pd.read_csv(csv, usecols=lambda c: c in kol, low_memory=False)
    num = [c for c in kol if c not in ("full_name", "neo", "pha", "class")]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def full_stats(df: pd.DataFrame) -> dict:
    n_raw = len(df)
    no_status = int(df[["neo", "pha"]].isna().any(axis=1).sum())
    d = df.dropna(subset=["a", "e", "pha", "neo"])
    hyper = int(((d.e < 0) | (d.e >= 1) | (d.a <= 0)).sum())
    d = d[(d.e >= 0) & (d.e < 1) & (d.a > 0)]
    yb = lambda s: s.astype(str).str.strip().str.upper().isin(["Y", "TRUE", "T", "1"])
    pha, neo = yb(d.pha), yb(d.neo)
    rule = (d.moid <= 0.05) & (d.H <= 22)
    return {
        "n_raw": n_raw, "n_no_status": no_status, "n_non_elliptic": hyper, "n_clean": len(d),
        "n_neo": int(neo.sum()), "n_pha": int(pha.sum()),
        "pha_rule_agreement": float((rule == pha).mean()),
        "pha_rule_disagree": int((rule != pha).sum()),
        "frac_missing": {c: float(d[c].isna().mean()) for c in
                         ["H", "diameter", "albedo", "moid", "i", "w", "om", "sigma_a"]},
        "class_counts": d["class"].value_counts().to_dict(),
    }


def sample_like_team(df_full: pd.DataFrame) -> pd.DataFrame:
    """Exactly the team's ``muat`` row selection (incl. stratified 200k sample)."""
    df = df_full.dropna(subset=["a", "e", "pha", "neo"])
    df = df[(df.e >= 0) & (df.e < 1) & (df.a > 0)].reset_index(drop=True)
    yb = lambda s: s.astype(str).str.strip().str.upper().isin(["Y", "TRUE", "T", "1"])
    df["label"] = np.select([yb(df.pha), yb(df.neo)], [2, 1], default=0)
    df, _ = train_test_split(df, train_size=SAMPLE, stratify=df.label, random_state=SEED)
    return df.reset_index(drop=True)


def class_metrics(y, pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    return {"precision": p.tolist(), "recall": r.tolist(), "f1": f.tolist(), "support": s.tolist()}


def run_cv(mod, df, versi, out: Path) -> dict:
    X, y = mod.fitur(df, versi), df.label.to_numpy()
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    P = np.zeros((len(y), 3))
    folds, comp, cms = [], [], []
    fold_id = np.zeros(len(y), dtype=int)
    for f, (tr, te) in enumerate(skf.split(X, y), 1):
        t0 = time.time()
        m = mod.model_baru().fit(X.iloc[tr], y[tr], sample_weight=mod.bobot(y[tr]))
        P[te] = m.predict_proba(X.iloc[te])
        fold_id[te] = f
        pred = P[te].argmax(1)
        cm = confusion_matrix(y[te], pred, labels=[0, 1, 2])
        rec = cm.diagonal() / cm.sum(1).clip(min=1)
        prec2 = cm[2, 2] / max(cm[:, 2].sum(), 1)
        folds.append({"fold": f, "balanced_acc": balanced_accuracy_score(y[te], pred),
                      "recall_AMAN": rec[0], "recall_PANTAU": rec[1], "recall_BERBAHAYA": rec[2],
                      "precision_BERBAHAYA": prec2,
                      "BERBAHAYA_lolos": int(cm[2, 0] + cm[2, 1]),
                      "alarm_palsu": int(cm[0, 2] + cm[1, 2]),
                      "n_iter": int(m.n_iter_), "detik": time.time() - t0})
        cms.append(cm.tolist())
        comp.append({"fold": f, **{f"train_{k}": int((y[tr] == k).sum()) for k in range(3)},
                     **{f"val_{k}": int((y[te] == k).sum()) for k in range(3)}})
        print(f"[{versi}] fold {f}: BA={folds[-1]['balanced_acc']:.4f} "
              f"recall_B={rec[2]:.4f} ({folds[-1]['detik']:.0f}s)", flush=True)

    yb = (y == 2).astype(int)
    from sklearn.metrics import precision_recall_curve
    prec, rec, thr = precision_recall_curve(yb, P[:, 2])
    beta = 2
    f2 = (1 + beta**2) * prec[:-1] * rec[:-1] / np.clip(beta**2 * prec[:-1] + rec[:-1], 1e-12, None)
    t_best = min(0.5, float(thr[np.where(f2 >= f2.max() - 1e-9)[0]].min()))

    res = {"versi": versi, "threshold": t_best, "folds": folds, "fold_cm": cms,
           "composition": comp, "features": list(X.columns)}
    for name, t in [("t050", 0.5), ("tuned", t_best)]:
        pred = mod.prediksi_dengan_ambang(P, t)
        cm = confusion_matrix(y, pred, labels=[0, 1, 2])
        res[f"cm_{name}"] = cm.tolist()
        res[f"cls_{name}"] = class_metrics(y, pred)
        res[f"ba_{name}"] = balanced_accuracy_score(y, pred)
    res["ap_berbahaya"] = float(average_precision_score(yb, P[:, 2]))
    res["auc_berbahaya"] = float(roc_auc_score(yb, P[:, 2]))
    neo = y >= 1
    res["auc_berbahaya_neo"] = float(roc_auc_score(yb[neo], P[neo, 2]))
    res["ap_berbahaya_neo"] = float(average_precision_score(yb[neo], P[neo, 2]))
    np.savez_compressed(out / f"oof_{versi}.npz", P=P, y=y, fold=fold_id)
    return res


def learning_curve(mod, df, versi) -> list[dict]:
    X, y = mod.fitur(df, versi), df.label.to_numpy()
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    rows = []
    for f, (tr, te) in enumerate(skf.split(X, y), 1):
        for frac in LC_FRACTIONS:
            sub, _ = train_test_split(tr, train_size=frac, stratify=y[tr], random_state=SEED)
            m = mod.model_baru().fit(X.iloc[sub], y[sub], sample_weight=mod.bobot(y[sub]))
            pred = m.predict_proba(X.iloc[te]).argmax(1)
            cm = confusion_matrix(y[te], pred, labels=[0, 1, 2])
            rows.append({"versi": versi, "fold": f, "frac": frac,
                         "n_train": len(sub), "n_berbahaya_train": int((y[sub] == 2).sum()),
                         "recall_BERBAHAYA": cm[2, 2] / cm[2].sum(),
                         "balanced_acc": balanced_accuracy_score(y[te], pred)})
        print(f"[LC {versi}] fold {f} done", flush=True)
    return rows


def bin_diagnosis(mod, df, cv_threshold: float) -> dict:
    """Bin edges the fitted DENGAN_MOID models actually use, per fold, and where errors fall.

    HistGradientBoosting maps x <= edge to the lower bin, so a bin is (lo, hi]. Edges come from
    each fold model's own bin mapper (after its internal early-stopping hold-out), and each
    fold's validation errors are checked against that fold's bins.
    """
    X, y = mod.fitur(df, "DENGAN_MOID"), df.label.to_numpy()
    cols = list(X.columns)
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds, tot = [], {"errors": 0, "in_m": 0, "in_h": 0, "either": 0, "neo_in": 0, "neo_out": 0,
                      "err_out": 0}
    for f, (tr, te) in enumerate(skf.split(X, y), 1):
        m = mod.model_baru().fit(X.iloc[tr], y[tr], sample_weight=mod.bobot(y[tr]))
        edges = m._bin_mapper.bin_thresholds_  # private sklearn attribute
        P = m.predict_proba(X.iloc[te])
        pred = mod.prediksi_dengan_ambang(P, cv_threshold)
        yt = y[te]
        info = {"fold": f}
        inside = {}
        for col, thr in [("moid", 0.05), ("H", 22.0)]:
            e = edges[cols.index(col)]
            k = int(np.searchsorted(e, thr, side="left"))  # first edge >= thr
            lo, hi = float(e[k - 1]), float(e[k])
            v = X.iloc[te][col].to_numpy()
            inside[col] = (v > lo) & (v <= hi)
            info[col] = {"bin_lo": lo, "bin_hi": hi,
                         "neighbours": [float(t) for t in e[max(k - 3, 0): k + 3]]}
        neo = yt >= 1
        wrong = neo & (pred >= 1) & (pred != yt)
        either = inside["moid"] | inside["H"]
        tot["errors"] += int(wrong.sum())
        tot["in_m"] += int((wrong & inside["moid"]).sum())
        tot["in_h"] += int((wrong & inside["H"]).sum())
        tot["either"] += int((wrong & either).sum())
        tot["neo_in"] += int((neo & either).sum())
        tot["neo_out"] += int((neo & ~either).sum())
        tot["err_out"] += int((wrong & ~either).sum())
        folds.append(info)
    tot["rate_in"] = tot["either"] / tot["neo_in"]
    tot["rate_out"] = tot["err_out"] / tot["neo_out"]
    return {"moid": folds[0]["moid"], "H": folds[0]["H"], "per_fold": folds, "errors": tot}


def rule_baseline(df) -> dict:
    y = df.label.to_numpy()
    neo = y >= 1
    rule = ((df.moid <= 0.05) & (df.H <= 22)).to_numpy()
    pred = np.where(rule, 2, np.where(neo, 1, 0))
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    return {"cm": cm.tolist(), "recall_BERBAHAYA": cm[2, 2] / cm[2].sum(),
            "precision_BERBAHAYA": cm[2, 2] / cm[:, 2].sum(),
            "note": "NEO flag taken from catalogue; PHA from MOID<=0.05 & H<=22"}


def moid_validation(mod, df, out: Path) -> dict:
    neo = df[(df.label >= 1) & df.moid.notna() & df.i.notna() & df.w.notna()]
    mh = mod.moid_lingkaran(neo.a, neo.e, neo.i, neo.w)
    pd.DataFrame({"moid_katalog": neo.moid.to_numpy(), "moid_hitung": mh,
                  "label": neo.label.to_numpy(), "H": neo.H.to_numpy(),
                  "a": neo.a.to_numpy(), "e": neo.e.to_numpy(), "i": neo.i.to_numpy(),
                  "w": neo.w.to_numpy()}).to_csv(out / "moid_validasi.csv", index=False)
    d = np.abs(mh - neo.moid.to_numpy())
    famous = {n: float(mod.moid_lingkaran([a], [e], [i], [w])[0]) for n, a, e, i, w in
              [("Apophis", 0.9224, 0.1911, 3.339, 126.4), ("Eros", 1.4580, 0.2227, 10.83, 178.9)]}
    return {"n": int(len(neo)), "pearson": float(np.corrcoef(mh, neo.moid)[0, 1]),
            "median_abs": float(np.median(d)), "frac_lt_001": float((d < 0.01).mean()),
            "agree_005": float(((mh <= 0.05) == (neo.moid.to_numpy() <= 0.05)).mean()),
            "famous": famous}


def hazard_maps(mod, df, versi, model) -> np.ndarray:
    """Team's step-2 hazard map, returned as an array instead of only a PNG."""
    y = df.label.to_numpy()
    neo = df[y >= 1].sample(min(300, (y >= 1).sum()), random_state=SEED).copy()
    neo["H"] = 20.0
    ag, eg = np.linspace(0.6, 3.5, 45), np.linspace(0.0, 0.95, 40)
    Z = np.zeros((len(eg), len(ag)))
    for ii, ev in enumerate(eg):
        for jj, av in enumerate(ag):
            T = neo.copy()
            T["a"], T["e"] = av, ev
            if versi == "DENGAN_MOID":
                T["moid"] = mod.moid_lingkaran(T.a, T.e, T.i, T.w)
            Z[ii, jj] = model.predict_proba(mod.fitur(T, versi))[:, 2].mean()
    return Z


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    mod = load_team_module(src)
    mod.OUT = str(out / "team_outputs")
    Path(mod.OUT).mkdir(exist_ok=True)

    full = load_full(src / "dataset.csv")
    summary = {"full": full_stats(full)}
    df = sample_like_team(full)
    del full
    df[["label", "a", "e", "i", "om", "w", "H", "moid", "diameter", "albedo", "class",
        "sigma_a", "sigma_e", "sigma_i", "sigma_w"]].to_csv(out / "sample.csv.gz", index=False)
    summary["sample_counts"] = df.label.value_counts().sort_index().tolist()
    summary["moid_validation"] = moid_validation(mod, df, out)
    summary["rule_baseline"] = rule_baseline(df)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=1, default=float)[:3000], flush=True)

    cv = {}
    for versi in mod.VERSI:
        cv[versi] = run_cv(mod, df, versi, out)
        (out / "cv_results.json").write_text(json.dumps(cv, indent=1, default=float))
    summary["bins"] = bin_diagnosis(mod, df, cv["DENGAN_MOID"]["threshold"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    maps, imp, rob = {}, {}, {}
    for versi in mod.VERSI:
        t = cv[versi]["threshold"]
        model = mod.langkah2(df, versi, t)  # permutation importance CSV + team PNG
        maps[versi] = hazard_maps(mod, df, versi, model)
        rob[versi] = mod.langkah3(df, versi, t).to_dict(orient="list")
    np.savez_compressed(out / "hazard_maps.npz", **maps)
    (out / "robustness.json").write_text(json.dumps(rob, indent=1, default=float))

    lc = []
    for versi in mod.VERSI:
        lc += learning_curve(mod, df, versi)
        pd.DataFrame(lc).to_csv(out / "learning_curve.csv", index=False)
    print("SELESAI", flush=True)


if __name__ == "__main__":
    main()
