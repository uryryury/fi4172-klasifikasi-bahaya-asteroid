"""
EVALUASI LANJUTAN — sistem klasifikasi bahaya asteroid
Dataset: Kaggle sakhawat18/asteroid-dataset (dataset.csv)

  LANGKAH 1  Evaluasi kuat: stratified 5-fold CV + penyetelan ambang BERBAHAYA
  LANGKAH 2  Apa yang dipelajari model: permutation importance + peta probabilitas
  LANGKAH 3  Uji ketahanan: bagaimana jika orbit masih kasar (asteroid baru ditemukan)?

Setiap langkah dijalankan untuk EMPAT model (tangga "ML murni -> ML + fisika"):
  - DENGAN_MOID   : a, e, i, H, moid katalog (+ q, Q)
  - TANPA_MOID    : a, e, i, H, om, w (+ q, Q)       -> model harus "menemukan" geometri sendiri
  - FISIKA_SIMPEL : TANPA_MOID + jarak titik simpul ke orbit Bumi
                    r_simpul = a(1-e^2) / (1 ± e cos w)
  - FISIKA_PENUH  : FISIKA_SIMPEL + MOID yang DIHITUNG SENDIRI dari a, e, i, w
                    (orbit Bumi dianggap lingkaran r = 1 AU di bidang ekliptika)

Label (sama dengan definisi resmi):
  BERBAHAYA = pha == Y              (MOID <= 0.05 AU dan H <= 22)
  PANTAU    = neo == Y tapi bukan PHA
  AMAN      = selain itu

Pakai:
    python evaluasi_lanjutan.py dataset.csv --sample 200000   # uji cepat (~beberapa menit)
    python evaluasi_lanjutan.py dataset.csv                   # data penuh (lebih lama)

Butuh: pandas, numpy, matplotlib, scikit-learn
Hasil: folder hasil_evaluasi/
"""
import argparse, os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             precision_recall_curve, classification_report)
from sklearn.inspection import permutation_importance

KELAS = ["AMAN", "PANTAU", "BERBAHAYA"]
OUT = "hasil_evaluasi"
SEED = 42

def judul(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78, flush=True)

# =============================================================================
# 0. DATA
# =============================================================================
def muat(path, sample):
    judul("0. MEMUAT DATA")
    kol = ["full_name", "neo", "pha", "H", "e", "a", "i", "om", "w", "moid",
           "sigma_a", "sigma_e", "sigma_i", "sigma_om", "sigma_w", "sigma_q"]
    df = pd.read_csv(path, usecols=lambda c: c in kol, low_memory=False)
    for c in kol[3:]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["a", "e", "pha", "neo"])
    df = df[(df.e >= 0) & (df.e < 1) & (df.a > 0)].reset_index(drop=True)

    yb = lambda s: s.astype(str).str.strip().str.upper().isin(["Y", "TRUE", "T", "1"])
    pha, neo = yb(df.pha), yb(df.neo)
    df["label"] = np.select([pha, neo], [2, 1], default=0)   # 0 AMAN, 1 PANTAU, 2 BERBAHAYA

    if sample and sample < len(df):
        # sampel bertingkat: semua BERBAHAYA & PANTAU tetap diambil sebanyak proporsinya
        df, _ = train_test_split(df, train_size=sample, stratify=df.label, random_state=SEED)
        df = df.reset_index(drop=True)

    print(f"Total data: {len(df):,}")
    for k, nama in enumerate(KELAS):
        n = (df.label == k).sum()
        print(f"  {nama:<10}{n:>10,}  ({100*n/len(df):.3f}%)")
    return df

VERSI = ["DENGAN_MOID", "TANPA_MOID", "FISIKA_SIMPEL", "FISIKA_PENUH"]

def moid_lingkaran(a, e, i_deg, w_deg, n_f=720, chunk=50_000):
    """
    MOID terhadap orbit Bumi yang dianggap lingkaran (r = 1 AU, di bidang ekliptika).
    Untuk setiap titik orbit asteroid (anomali benar f):
        r = a(1-e^2)/(1+e cos f)           jarak ke Matahari
        z = r sin(i) sin(w+f)              ketinggian di atas bidang ekliptika
        rho = sqrt(r^2 - z^2)              jarak terproyeksi di bidang ekliptika
        d = sqrt((rho-1)^2 + z^2)          jarak terdekat titik itu ke lingkaran r = 1
    MOID ~ minimum d di sepanjang orbit. (om tidak berpengaruh karena orbit Bumi lingkaran.)
    """
    a, e = np.asarray(a, float), np.asarray(e, float)
    i, w = np.radians(np.asarray(i_deg, float)), np.radians(np.asarray(w_deg, float))
    f = np.linspace(0, 2 * np.pi, n_f, endpoint=False)
    out = np.empty(len(a))
    for s in range(0, len(a), chunk):
        sl = slice(s, s + chunk)
        p = (a[sl] * (1 - e[sl] ** 2))[:, None]
        r = p / (1 + e[sl][:, None] * np.cos(f))
        z = r * np.sin(i[sl])[:, None] * np.sin(w[sl][:, None] + f)
        rho = np.sqrt(np.clip(r ** 2 - z ** 2, 0, None))
        out[sl] = np.sqrt((rho - 1) ** 2 + z ** 2).min(axis=1)
    return out

def fitur(df, versi):
    X = pd.DataFrame(index=df.index)
    X["a"], X["e"], X["i"], X["H"] = df.a, df.e, df.i, df.H
    X["q"] = df.a * (1 - df.e)          # perihelion  (dihitung dari a, e — bukan info baru)
    X["Q"] = df.a * (1 + df.e)          # aphelion
    if versi == "DENGAN_MOID":
        X["moid"] = df.moid
        return X
    # Tanpa MOID katalog: beri sudut orientasi orbit; MOID secara geometri bergantung padanya
    X["om"] = df.om
    X["w"] = df.w
    X["sin_w"], X["cos_w"] = np.sin(np.radians(df.w)), np.cos(np.radians(df.w))
    if versi in ("FISIKA_SIMPEL", "FISIKA_PENUH"):
        p = df.a * (1 - df.e ** 2)
        cw = np.cos(np.radians(df.w))
        X["r_simpul_naik"] = p / (1 + df.e * cw)     # titik simpul naik  (f = -w)
        X["r_simpul_turun"] = p / (1 - df.e * cw)    # titik simpul turun (f = 180 - w)
        X["jarak_simpul"] = np.minimum((X.r_simpul_naik - 1).abs(),
                                       (X.r_simpul_turun - 1).abs())
    if versi == "FISIKA_PENUH":
        X["moid_hitung"] = moid_lingkaran(df.a, df.e, df.i, df.w)
    return X

def model_baru():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                          max_leaf_nodes=31, random_state=SEED)

def bobot(y):
    # kelas langka diberi bobot lebih besar (setara class_weight='balanced')
    frek = np.bincount(y, minlength=3) / len(y)
    return (1 / (3 * frek))[y]

def prediksi_dengan_ambang(P, t):
    """BERBAHAYA jika P(BERBAHAYA) >= t; selain itu pilih yang terbesar dari AMAN/PANTAU."""
    pred = np.where(P[:, 0] >= P[:, 1], 0, 1)
    pred[P[:, 2] >= t] = 2
    return pred

# =============================================================================
# 1. CROSS-VALIDATION + AMBANG
# =============================================================================
def langkah1(df, versi, folds):
    judul(f"LANGKAH 1 [{versi}] — Stratified {folds}-fold cross-validation")
    X, y = fitur(df, versi), df.label.to_numpy()
    P_oof = np.zeros((len(y), 3))
    skor = []
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    for f, (tr, te) in enumerate(skf.split(X, y), 1):
        t0 = time.time()
        m = model_baru().fit(X.iloc[tr], y[tr], sample_weight=bobot(y[tr]))
        P_oof[te] = m.predict_proba(X.iloc[te])
        pred = P_oof[te].argmax(1)
        cm = confusion_matrix(y[te], pred, labels=[0, 1, 2])
        rec = cm.diagonal() / cm.sum(1).clip(min=1)
        skor.append({"fold": f, "balanced_acc": balanced_accuracy_score(y[te], pred),
                    "recall_AMAN": rec[0], "recall_PANTAU": rec[1], "recall_BERBAHAYA": rec[2],
                    "BERBAHAYA_lolos": cm[2, 0] + cm[2, 1]})
        print(f"  fold {f}: balanced acc = {skor[-1]['balanced_acc']:.4f}, "
            f"recall BERBAHAYA = {rec[2]:.4f}  ({time.time()-t0:.0f} dtk)", flush=True)

    s = pd.DataFrame(skor)
    print("\nRingkasan (rata-rata ± simpangan baku antar-fold):")
    for c in ["balanced_acc", "recall_AMAN", "recall_PANTAU", "recall_BERBAHAYA"]:
        print(f"  {c:<18} {s[c].mean():.4f} ± {s[c].std():.4f}")
    print(f"  Total BERBAHAYA yang lolos (diprediksi bukan berbahaya): {s.BERBAHAYA_lolos.sum()}")
    s.to_csv(f"{OUT}/1_cv_per_fold_{versi}.csv", index=False)

    # --- penyetelan ambang BERBAHAYA dari prediksi out-of-fold
    yb = (y == 2).astype(int)
    prec, rec, thr = precision_recall_curve(yb, P_oof[:, 2])
    # F2-score: recall dianggap 2x lebih penting daripada precision
    # (kebobolan objek berbahaya lebih buruk daripada alarm palsu, tapi alarm palsu tetap dihitung)
    beta = 2
    f2 = (1 + beta**2) * prec[:-1] * rec[:-1] / np.clip(beta**2 * prec[:-1] + rec[:-1], 1e-12, None)
    # jika beberapa ambang sama baiknya, ambil yang terendah (lebih waspada)
    # dan jangan pernah lebih ketat dari ambang standar 0.5
    t_best = min(0.5, float(thr[np.where(f2 >= f2.max() - 1e-9)[0]].min()))
    print(f"\nAmbang BERBAHAYA standar 0.5 vs ambang disetel (memaksimalkan F2-score):")
    for nama, t in [("standar 0.50", 0.5), (f"disetel {t_best:.3f}", t_best)]:
        pred = prediksi_dengan_ambang(P_oof, t)
        cm = confusion_matrix(y, pred, labels=[0, 1, 2])
        r = cm[2, 2] / cm[2].sum(); p = cm[2, 2] / max(cm[:, 2].sum(), 1)
        print(f"  {nama:<16} recall={r:.4f}  precision={p:.4f}  "
              f"lolos={cm[2,0]+cm[2,1]}  alarm_palsu={cm[0,2]+cm[1,2]}")
    pred = prediksi_dengan_ambang(P_oof, t_best)
    print("\nLaporan akhir (ambang disetel, semua data out-of-fold):")
    print(classification_report(y, pred, target_names=KELAS, digits=4))
    cm = pd.DataFrame(confusion_matrix(y, pred, labels=[0, 1, 2]), index=KELAS, columns=KELAS)
    print("Confusion matrix (baris = asli, kolom = prediksi):\n", cm.to_string())
    cm.to_csv(f"{OUT}/1_confusion_{versi}.csv")

    # objek yang salah — untuk diperiksa manual
    salah = df.loc[pred != y, ["full_name", "a", "e", "i", "H", "moid"]].copy()
    salah["asli"] = [KELAS[k] for k in y[pred != y]]
    salah["prediksi"] = [KELAS[k] for k in pred[pred != y]]
    salah["P_BERBAHAYA"] = P_oof[pred != y, 2]
    salah.to_csv(f"{OUT}/1_salah_prediksi_{versi}.csv", index=False)

    plt.figure(figsize=(6, 5))
    plt.plot(rec, prec); plt.scatter([cm.iloc[2, 2] / cm.iloc[2].sum()],
                                     [cm.iloc[2, 2] / max(cm.iloc[:, 2].sum(), 1)],
                                     c="r", zorder=3, label=f"ambang {t_best:.3f}")
    plt.xlabel("Recall BERBAHAYA"); plt.ylabel("Precision BERBAHAYA")
    plt.title(f"Kurva precision–recall ({versi})"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{OUT}/1_kurva_PR_{versi}.png", dpi=150); plt.close()
    return s, t_best

# =============================================================================
# 2. APA YANG DIPELAJARI MODEL
# =============================================================================
def langkah2(df, versi, t_best):
    judul(f"LANGKAH 2 [{versi}] — Apa yang dipelajari model?")
    X, y = fitur(df, versi), df.label.to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    m = model_baru().fit(Xtr, ytr, sample_weight=bobot(ytr))

    # Permutation importance: acak satu fitur -> seberapa turun performa?
    # Dihitung pada subset uji yang diperkaya kelas langka agar cepat & bermakna.
    idx = np.concatenate([np.where(yte == k)[0][:4000] for k in range(3)])
    pi = permutation_importance(m, Xte.iloc[idx], yte[idx], scoring="balanced_accuracy",
                                n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({"fitur": X.columns, "penurunan_skor": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("penurunan_skor", ascending=False)
    print("Permutation importance (penurunan balanced accuracy jika fitur diacak):")
    print(imp.to_string(index=False, float_format="%.4f"))
    imp.to_csv(f"{OUT}/2_importance_{versi}.csv", index=False)

    plt.figure(figsize=(7, 4))
    plt.barh(imp.fitur[::-1], imp.penurunan_skor[::-1], xerr=imp["std"][::-1], color="#2c7fb8")
    plt.xlabel("penurunan balanced accuracy"); plt.title(f"Fitur terpenting ({versi})")
    plt.tight_layout(); plt.savefig(f"{OUT}/2_importance_{versi}.png", dpi=150); plt.close()

    # Peta P(BERBAHAYA) di ruang a–e, dirata-rata atas sampel NEO nyata
    # (H dikunci 20 = objek besar, supaya yang terlihat murni efek orbit)
    neo = df[y >= 1].sample(min(300, (y >= 1).sum()), random_state=SEED).copy()
    neo["H"] = 20.0
    ag, eg = np.linspace(0.6, 3.5, 45), np.linspace(0.0, 0.95, 40)
    Z = np.zeros((len(eg), len(ag)))
    for ii, ev in enumerate(eg):
        for jj, av in enumerate(ag):
            T = neo.copy(); T["a"], T["e"] = av, ev
            if versi == "DENGAN_MOID":   # MOID katalog tidak bisa ikut berubah -> pakai versi hitung
                T["moid"] = moid_lingkaran(T.a, T.e, T.i, T.w)
            Z[ii, jj] = m.predict_proba(fitur(T, versi))[:, 2].mean()
    plt.figure(figsize=(9, 5.5))
    plt.pcolormesh(ag, eg, Z, cmap="magma", shading="auto", vmin=0, vmax=1)
    plt.colorbar(label="P(BERBAHAYA) rata-rata")
    aa = np.linspace(0.6, 3.5, 200)
    plt.plot(aa, 1 - 1.017 / aa, "c--", lw=1, label="q = 1.017 (perihelion di orbit Bumi)")
    plt.plot(aa, 0.983 / aa - 1, "c:", lw=1, label="Q = 0.983 (aphelion di orbit Bumi)")
    plt.ylim(0, 0.95); plt.xlim(0.6, 3.5)
    plt.xlabel("a (AU)"); plt.ylabel("e")
    plt.title(f"Wilayah orbit yang dianggap berbahaya oleh model ({versi}, H = 20)")
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/2_peta_bahaya_{versi}.png", dpi=150); plt.close()
    print(f"Peta probabilitas disimpan: 2_peta_bahaya_{versi}.png")
    return m

# =============================================================================
# 3. UJI KETAHANAN
# =============================================================================
def langkah3(df, versi, t_best):
    judul(f"LANGKAH 3 [{versi}] — Uji ketahanan terhadap orbit yang belum pasti")
    print("""Asteroid baru punya busur pengamatan pendek -> ketidakpastian orbit besar.
Simulasi: elemen orbit NEO uji diberi noise acak, lalu diprediksi ulang.
Skenario (besaran kasar/ilustratif, makin pendek busur makin besar noise):
  katalog      : sigma asli dari dataset (MOID didekati sigma_q), H tanpa noise
  busur_1thn   : sa/a 0.1%,  se 0.001, si 0.01 deg, sw/som 0.1 deg, smoid 0.001 AU, sH 0.3
  busur_1bln   : sa/a 1%,    se 0.01,  si 0.1 deg,  sw/som 1 deg,   smoid 0.005 AU, sH 0.3
  busur_1mgg   : sa/a 5%,    se 0.05,  si 0.5 deg,  sw/som 5 deg,   smoid 0.02 AU,  sH 0.4
  busur_2hari  : sa/a 20%,   se 0.15,  si 2 deg,    sw/som 20 deg,  smoid 0.05 AU,  sH 0.5""")
    X, y = fitur(df, versi), df.label.to_numpy()
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
    m = model_baru().fit(X.iloc[tr], y[tr], sample_weight=bobot(y[tr]))

    # fokus pada NEO uji (PANTAU & BERBAHAYA) — di sinilah keputusan penting
    uji = df.iloc[te][y[te] >= 1].copy()
    base = prediksi_dengan_ambang(m.predict_proba(fitur(uji, versi)), t_best)
    rng = np.random.default_rng(SEED)
    N = lambda: rng.normal(0, 1, len(uji))

    def sig(col):
        s = uji[col] if col in uji else pd.Series(np.nan, index=uji.index)
        return s.fillna(s.median() if s.notna().any() else 0.0)

    #          nama          sa/a   se     si    sw_om  smoid  sH
    SKEN = [("katalog",     None,  None,  None, None,  None,  0.0),
            ("busur_1thn",  0.001, 0.001, 0.01, 0.1,   0.001, 0.3),
            ("busur_1bln",  0.01,  0.01,  0.1,  1.0,   0.005, 0.3),
            ("busur_1mgg",  0.05,  0.05,  0.5,  5.0,   0.02,  0.4),
            ("busur_2hari", 0.20,  0.15,  2.0,  20.0,  0.05,  0.5)]
    hasil = []
    for nama, sa, se, si, sw, sm, sH in SKEN:
        G = uji.copy()
        if sa is None:   # sigma katalog
            for el, sc in [("a", "sigma_a"), ("e", "sigma_e"), ("i", "sigma_i"),
                           ("om", "sigma_om"), ("w", "sigma_w")]:
                G[el] = G[el] + N() * sig(sc)
            G["moid"] = G["moid"] + N() * sig("sigma_q")
        else:
            G["a"] = G["a"] * (1 + sa * N())
            G["e"] = G["e"] + se * N()
            G["i"] = G["i"] + si * N()
            G["om"] = (G["om"] + sw * N()) % 360
            G["w"] = (G["w"] + sw * N()) % 360
            G["moid"] = G["moid"] + sm * N()
        G["moid"] = G["moid"].abs()
        G["e"] = G["e"].clip(0, 0.999); G["a"] = G["a"].clip(lower=0.1); G["i"] = G["i"].abs()
        G["H"] = G["H"] + sH * N()
        pred = prediksi_dengan_ambang(m.predict_proba(fitur(G, versi)), t_best)
        ber, pan = base == 2, base == 1
        hasil.append({"skenario": nama,
                      "%_kategori_berubah": 100 * (pred != base).mean(),
                      "%_BERBAHAYA_turun": 100 * (pred[ber] != 2).mean() if ber.any() else np.nan,
                      "%_PANTAU_naik_ke_BERBAHAYA": 100 * (pred[pan] == 2).mean() if pan.any() else np.nan,
                      "%_PANTAU_turun_ke_AMAN": 100 * (pred[pan] == 0).mean() if pan.any() else np.nan})
    h = pd.DataFrame(hasil)
    print(h.to_string(index=False, float_format="%.2f"))
    h.to_csv(f"{OUT}/3_ketahanan_{versi}.csv", index=False)
    return h

# =============================================================================
def validasi_moid(df):
    judul("VALIDASI FISIKA — MOID hitung sendiri vs MOID katalog JPL")
    print("Uji rumus pada dua objek terkenal (elemen orbit dibulatkan):")
    for nama, a, e, i, w, ref in [("Apophis", 0.9224, 0.1911, 3.339, 126.4, "~0.0002 AU"),
                                  ("Eros", 1.4580, 0.2227, 10.83, 178.9, "~0.15 AU")]:
        print(f"  {nama:<8} MOID hitung = {moid_lingkaran([a], [e], [i], [w])[0]:.4f} AU"
              f"   (nilai katalog {ref})")
    neo = df[(df.label >= 1) & df.moid.notna() & df.i.notna() & df.w.notna()]
    if len(neo) == 0:
        return
    mh = moid_lingkaran(neo.a, neo.e, neo.i, neo.w)
    selisih = np.abs(mh - neo.moid)
    print(f"\nPada {len(neo):,} NEO di dataset:")
    print(f"  korelasi Pearson           : {np.corrcoef(mh, neo.moid)[0, 1]:.4f}")
    print(f"  median selisih mutlak      : {np.median(selisih):.5f} AU")
    print(f"  selisih < 0.01 AU          : {100 * (selisih < 0.01).mean():.1f}% objek")
    sama = ((mh <= 0.05) == (neo.moid <= 0.05)).mean()
    print(f"  setuju soal MOID <= 0.05   : {100 * sama:.2f}% objek")
    print("  (selisih berasal dari penyederhanaan: orbit Bumi dianggap lingkaran, e_Bumi = 0.0167)")
    plt.figure(figsize=(5.5, 5))
    plt.scatter(neo.moid, mh, s=1, alpha=.4)
    lim = [0, 0.5]; plt.plot(lim, lim, "r--", lw=1)
    plt.xlim(lim); plt.ylim(lim)
    plt.xlabel("MOID katalog JPL (AU)"); plt.ylabel("MOID hitung sendiri (AU)")
    plt.title("Validasi rumus MOID (NEO)")
    plt.tight_layout(); plt.savefig(f"{OUT}/0_validasi_moid.png", dpi=150); plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--sample", type=int, default=None, help="ambil sebagian data (uji cepat)")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    df = muat(args.csv, args.sample)
    validasi_moid(df)
    ringkas, tahan, ambang = {}, {}, {}
    for versi in VERSI:
        s, t = langkah1(df, versi, args.folds)
        langkah2(df, versi, t)
        tahan[versi] = langkah3(df, versi, t)
        ringkas[versi], ambang[versi] = s, t

    judul("PERBANDINGAN AKHIR: tangga ML murni -> ML + fisika")
    rows = []
    for v, s in ringkas.items():
        rows.append({"model": v,
                     "balanced_acc": f"{s.balanced_acc.mean():.4f} ± {s.balanced_acc.std():.4f}",
                     "recall_BERBAHAYA": f"{s.recall_BERBAHAYA.mean():.4f} ± {s.recall_BERBAHAYA.std():.4f}",
                     "recall_PANTAU": f"{s.recall_PANTAU.mean():.4f} ± {s.recall_PANTAU.std():.4f}",
                     "BERBAHAYA_lolos": int(s.BERBAHAYA_lolos.sum()),
                     "ambang": round(ambang[v], 3)})
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))
    tab.to_csv(f"{OUT}/0_perbandingan_akhir.csv", index=False)
    print("""
Cara membaca:
  DENGAN_MOID   : batas atas — MOID katalog adalah 'setengah jawaban' dari definisi PHA
  TANPA_MOID    : seberapa jauh ML murni bisa menemukan geometri sendiri
  FISIKA_SIMPEL : seberapa banyak satu rumus sederhana (jarak titik simpul) membantu
  FISIKA_PENUH  : jika mendekati DENGAN_MOID, berarti bahaya asteroid bisa ditentukan
                  dari elemen orbit saja + fisika, tanpa MOID katalog.""")

    plt.figure(figsize=(7, 4))
    x = np.arange(len(tab))
    rb = [ringkas[v].recall_BERBAHAYA for v in tab.model]
    plt.bar(x, [r.mean() for r in rb], yerr=[r.std() for r in rb], color="#2c7fb8", capsize=4)
    plt.xticks(x, tab.model, rotation=15); plt.ylim(0, 1.05)
    plt.ylabel("recall BERBAHAYA (5-fold)")
    plt.title("Dari ML murni ke ML + fisika")
    plt.tight_layout(); plt.savefig(f"{OUT}/0_tangga_model.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 4))
    for v, h in tahan.items():
        plt.plot(h.skenario, h["%_kategori_berubah"], "o-", label=v)
    plt.xlabel("skenario ketidakpastian orbit (makin kanan = makin baru ditemukan)")
    plt.ylabel("% NEO yang kategorinya berubah"); plt.grid(alpha=.3); plt.legend()
    plt.title("Langkah 3: ketahanan prediksi terhadap orbit yang kasar")
    plt.tight_layout(); plt.savefig(f"{OUT}/3_ketahanan.png", dpi=150); plt.close()
    print(f"\nSelesai. Semua hasil di folder: {os.path.abspath(OUT)}")

if __name__ == "__main__":
    main()
