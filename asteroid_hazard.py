"""
asteroid_hazard.py — Klasifikasi tingkat bahaya asteroid dengan machine learning.

Dataset: Kaggle "sakhawat18/asteroid-dataset" (file: dataset.csv, ~958 ribu baris,
sumber asli JPL Small-Body Database).

Kategori yang diprediksi (dibentuk dari kolom `neo` dan `pha`):
0  AMAN        -> bukan Near-Earth Object
1  PANTAU      -> NEO, tapi bukan Potentially Hazardous Asteroid
2  BERBAHAYA   -> Potentially Hazardous Asteroid (PHA)

Cara pakai:
pip install pandas scikit-learn joblib

# 1) Training (sekali saja; hasilnya disimpan ke model_asteroid.joblib)
python asteroid_hazard.py train dataset.csv
# 2) Cek satu asteroid baru dari parameternyapython asteroid_hazard.py predict --a 1.2 --e 0.35 --i 8.5 --H 20.1 --moid 0.03
python asteroid_hazard.py predict --a 1.2 --e 0.35 --i 8.5 --H 20.1 --moid 0.03
# 3) Cek banyak asteroid sekaligus dari CSV (kolom: a, e, i, H, moid, ...)
python asteroid_hazard.py batch asteroid_baru.csv hasil.csv
"""

import argparse
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                            confusion_matrix)
from sklearn.model_selection import train_test_split

MODEL_PATH = "model_asteroid.joblib"
LABELS = {0: "AMAN", 1: "PANTAU", 2: "BERBAHAYA"}

# Fitur orbit + fisik. Sudut om, w, ma sengaja tidak dipakai: nilainya berubah
# terhadap waktu/epoch dan tidak menentukan bahaya.
FEATURES = ["a", "e", "i", "q", "ad", "per_y", "n", "moid", "H", "diameter", "albedo"]

# Hanya kolom ini yang dibaca dari CSV -> hemat RAM untuk file yang besar.
USECOLS = FEATURES + ["neo", "pha", "full_name"]


# ---------------------------------------------------------------- utilitas
def lengkapi_orbit(df: pd.DataFrame) -> pd.DataFrame:
    """Pastikan semua fitur ada & numerik, lalu hitung q, ad, per_y, n dari a dan e kalau kosong."""
    df = df.copy()
    for col in FEATURES:
        if col not in df:
            df[col] = np.nan
        # Nilai yang bukan angka (mis. "abc", "") jadi NaN, bukan bikin crash.
        df[col] = pd.to_numeric(df[col], errors="coerce")
    a, e = df["a"], df["e"]
    df["q"] = df["q"].fillna(a * (1 - e))            # perihelion (AU)
    df["ad"] = df["ad"].fillna(a * (1 + e))          # aphelion (AU)
    df["per_y"] = df["per_y"].fillna(a ** 1.5)       # periode (tahun), Hukum Kepler III
    df["n"] = df["n"].fillna(0.9856076686 / a ** 1.5)  # gerak rata-rata (derajat/hari)
    return df


def aturan_resmi(moid, H):
    """Definisi resmi PHA (NASA/CNEOS): MOID <= 0.05 AU dan H <= 22.0."""
    if moid is None or H is None or pd.isna(moid) or pd.isna(H):
        return None
    return bool(moid <= 0.05 and H <= 22.0)


# ---------------------------------------------------------------- training
def train(csv_path, sample=None):
    print(f"Membaca {csv_path} ...")
    df = pd.read_csv(csv_path, usecols=lambda c: c in USECOLS, low_memory=False)
    df = df.dropna(subset=["neo", "pha", "a", "e"])
    if sample:
        df = df.sample(n=min(sample, len(df)), random_state=42)

    df["kategori"] = np.select(
        [df["pha"] == "Y", df["neo"] == "Y"], [2, 1], default=0
    )
    df = lengkapi_orbit(df)  # sekaligus mengubah semua fitur jadi numerik
    # Buang fitur yang kosong total (kalau ada) supaya training tidak error.
    feats = [c for c in FEATURES if df[c].notna().any()]
    X, y = df[feats], df["kategori"]

    print(f"Total data: {len(df):,}")
    for k, v in y.value_counts().sort_index().items():
        print(f"  {LABELS[k]:<10} {v:>9,}  ({v / len(y):.3%})")

    # stratify butuh minimal 2 baris per kelas; kelas yang hilang total juga
    # membuat model tidak bisa memprediksinya -> beri pesan jelas, jangan crash.
    counts = y.value_counts()
    kurang = [LABELS[k] for k in LABELS if counts.get(k, 0) < 2]
    if kurang:
        sys.exit(f"Data terlalu sedikit untuk kelas: {', '.join(kurang)}. "
                "Perbesar --sample atau pakai seluruh dataset.")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # HistGradientBoosting: cepat untuk ratusan ribu baris dan bisa menangani
    # nilai kosong (NaN) — penting karena diameter/albedo banyak yang kosong.
    # class_weight="balanced" karena PHA cuma ~0,2% dari data.
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.1, class_weight="balanced",
        early_stopping=True, random_state=42,
    )
    print("\nTraining model ...")
    model.fit(X_tr, y_tr)

    pred = model.predict(X_te)
    print("\n=== Evaluasi pada data uji (20%) ===")
    labels = list(LABELS)
    print(classification_report(
        y_te, pred, labels=labels, target_names=list(LABELS.values()),
        digits=4, zero_division=0))
    print("Balanced accuracy:", round(balanced_accuracy_score(y_te, pred), 4))
    print("Confusion matrix (baris = asli, kolom = prediksi):")
    print(pd.DataFrame(confusion_matrix(y_te, pred, labels=labels),
                    index=list(LABELS.values()), columns=list(LABELS.values())))

    joblib.dump({"model": model, "features": feats}, MODEL_PATH)
    print(f"\nModel disimpan ke {MODEL_PATH}")


# ---------------------------------------------------------------- prediksi
def _muat_model():
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        sys.exit(f"Model belum ada. Jalankan dulu: python {sys.argv[0]} train dataset.csv")


def prediksi_df(df: pd.DataFrame) -> pd.DataFrame:
    bundle = _muat_model()
    model, feats = bundle["model"], bundle["features"]
    df = lengkapi_orbit(df)
    proba = model.predict_proba(df[feats])
    # Kolom proba mengikuti urutan model.classes_, bukan selalu 0,1,2.
    kolom = {int(c): j for j, c in enumerate(model.classes_)}
    out = df.copy()
    out["kategori"] = [LABELS[int(c)] for c in model.classes_[proba.argmax(axis=1)]]
    for i, name in LABELS.items():
        out[f"prob_{name}"] = proba[:, kolom[i]].round(4) if i in kolom else 0.0
    out["aturan_resmi_PHA"] = [aturan_resmi(m, h) for m, h in zip(df["moid"], df["H"])]
    return out


def predict_satu(args):
    data = {k: [getattr(args, k)] for k in FEATURES if getattr(args, k, None) is not None}
    hasil = prediksi_df(pd.DataFrame(data)).iloc[0]

    print("\n=== HASIL KLASIFIKASI ===")
    print(f"Kategori model : {hasil['kategori']}")
    for name in LABELS.values():
        print(f"  P({name:<9}) = {hasil[f'prob_{name}']:.2%}")
    resmi = hasil["aturan_resmi_PHA"]
    if resmi is None:
        print("Cek aturan resmi: tidak bisa (butuh MOID dan H).")
    else:
        print(f"Cek aturan resmi (MOID<=0.05 AU & H<=22): {'PHA' if resmi else 'bukan PHA'}")
    if hasil["q"] <= 1.3:
        print(f"Catatan: perihelion q = {hasil['q']:.3f} AU (<= 1.3 AU -> masuk kriteria NEO)")


def batch(in_csv, out_csv):
    hasil = prediksi_df(pd.read_csv(in_csv))
    hasil.to_csv(out_csv, index=False)
    print(f"{len(hasil)} asteroid diproses -> {out_csv}")
    print(hasil["kategori"].value_counts().to_string())


# ---------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description="Klasifikasi bahaya asteroid")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="latih model dari dataset Kaggle")
    t.add_argument("csv")
    t.add_argument("--sample", type=int, help="pakai sebagian data saja (uji cepat)")

    pr = sub.add_parser("predict", help="cek satu asteroid")
    pr.add_argument("--a", type=float, required=True, help="semi-major axis (AU)")
    pr.add_argument("--e", type=float, required=True, help="eksentrisitas")
    pr.add_argument("--i", type=float, help="inklinasi (derajat)")
    pr.add_argument("--H", type=float, help="magnitudo absolut")
    pr.add_argument("--moid", type=float, help="MOID terhadap Bumi (AU)")
    pr.add_argument("--diameter", type=float, help="diameter (km), opsional")
    pr.add_argument("--albedo", type=float, help="albedo, opsional")

    b = sub.add_parser("batch", help="cek banyak asteroid dari CSV")
    b.add_argument("input_csv")
    b.add_argument("output_csv")

    args = p.parse_args()
    if args.cmd == "train":
        train(args.csv, args.sample)
    elif args.cmd == "predict":
        predict_satu(args)
    else:
        batch(args.input_csv, args.output_csv)


if __name__ == "__main__":
    main()
