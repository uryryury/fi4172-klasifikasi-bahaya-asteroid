# Klasifikasi Bahaya Asteroid Dekat Bumi

Kode untuk makalah *Klasifikasi Bahaya Asteroid Dekat Bumi Menggunakan Gradient Boosting dan Fitur Fisika Orbit*.
Tugas Project RBL, FI4172 Topik Khusus Sains Data Fisika, Program Studi Fisika, Institut Teknologi Bandung.

Penulis: Muhammad Surya Kusuma (10223032), Najmicitta Khalif Fauzana (10223052), Magnalia Beatifica Dei (10223027), Kayla Sabira Yusuf (10223094).

## Isi

Kode tim:

- `asteroid_hazard.py`: melatih model dan memprediksi kelas asteroid baru (AMAN, PANTAU, BERBAHAYA).
- `evaluasi_lanjutan.py`: evaluasi dua set fitur (DENGAN_MOID, TANPA_MOID).
- `evaluasi_lanjutan-2.py`: evaluasi empat set fitur; dipakai oleh `analysis.py` dan `figures.py`.

Analisis:

1. `analysis.py`: validasi silang bertingkat 5-fold, matriks konfusi per fold, prediksi OOF, validasi MOID, diagnosis bin histogram, kurva belajar. Hasil disimpan ke folder hasil.
2. `update_bins.py`: menghitung ulang diagnosis bin saja (opsional).
3. `figures.py`: membuat semua gambar dari folder hasil.

## Data

Katalog JPL Small-Body Database dari Kaggle ([sakhawat18/asteroid-dataset](https://www.kaggle.com/datasets/sakhawat18/asteroid-dataset), `dataset.csv`, ±450 MB, tidak disertakan). Folder data (`<data>`) harus berisi `dataset.csv` dan `evaluasi_lanjutan-2.py`.

## Menjalankan

```bash
pip install numpy pandas scikit-learn matplotlib joblib
python analysis.py <data> results
python figures.py results figures <data>
```
