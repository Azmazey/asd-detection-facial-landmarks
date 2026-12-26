## 1. Ringkasan hasil baseline

3 model × 10 fold × seed 42, 43, 44 = **90 run**, semuanya selesai (202,5 menit di Colab GPU). Semua angka dari **fold uji**; format mean ± std dari 30 run per model.

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| ResNet-18 | 0,831 ± 0,024 | 0,828 ± 0,031 | 0,839 ± 0,042 | 0,832 ± 0,024 | 0,913 ± 0,017 |
| Vanilla ViT | 0,859 ± 0,018 | 0,843 ± 0,028 | 0,884 ± 0,043 | 0,862 ± 0,019 | 0,926 ± 0,019 |
| **ViT + SE Attention** | **0,861 ± 0,019** | 0,848 ± 0,033 | 0,883 ± 0,046 | **0,864 ± 0,019** | 0,925 ± 0,019 |

Std antar seed (F1 rata-rata per seed) kecil: 0,0053 (ResNet-18), 0,0058 (Vanilla ViT), 0,0035 (ViT + SE).

**Uji berpasangan** (pasangan = seed × fold yang sama, F1, Wilcoxon):

| Pasangan (A vs B) | Selisih F1 (A − B) | A menang | p |
|---|---|---|---|
| ResNet-18 vs Vanilla ViT | −0,030 | 2/30 | < 0,0001 |
| ResNet-18 vs ViT + SE | −0,032 | 3/30 | < 0,0001 |
| Vanilla ViT vs ViT + SE | −0,002 | 14/30 | 0,685 |

Kesimpulan yang aman: kedua ViT **jelas lebih baik** dari ResNet-18; **ViT + SE dan Vanilla ViT setara** (selisih 0,002, tidak signifikan).

**Cek overfitting:** selisih F1 validasi vs uji hanya 0,012 sampai 0,019 (pemilihan epoch tidak terlalu optimis). Akurasi latih berjalan lebih tinggi dari uji sebesar 0,137 (ResNet-18), 0,087 (Vanilla ViT), 0,094 (ViT + SE): tidak ada tanda overfit mencolok, ResNet-18 paling mendekati ambang kasar 0,15. Epoch terbaik rata-rata sekitar 5 (ViT) dan sekitar 10 (ResNet-18), jadi ViT cepat konvergen dan early stopping aktif lebih awal.

## 2. Baseline terbaik: ViT + SE Attention

Kriteria: F1 rata-rata tertinggi (0,8639). Statusnya `lengkap` di `best_baseline.json`. Karena selisih dengan Vanilla ViT tidak signifikan, pemilihan ini bersifat formal dan sejalan dengan rencana mentor (E4 = ViT + SE sebagai basis). **Pakai ViT + SE sebagai backbone Notebook 02.**

## 3. File di branch ini

| File | Isi |
|---|---|
| `notebooks/01_baseline_experiments.ipynb` | notebook baseline (versi dengan output hasil run) |
| `results/baseline/cv_results_azma.csv` | 90 baris, satu per run (model, seed, fold, metrik, diagnosis, `fold_fp`) |
| `results/baseline/history_azma.csv` | riwayat loss/akurasi per epoch |
| `results/baseline/best_baseline.json` | baseline terbaik, status, fold fingerprint, versi scikit-learn |
| `results/baseline/fold_fingerprints.json` | sidik jari fold per seed |

Checkpoint (`*.pt`) tidak ada di repo; diminta lewat Google Drive.

---

# Panduan untuk Rafi: Notebook 02 (Landmark Attention)

## A. Syarat agar bisa dibandingkan dengan baseline

| Hal | Nilai yang harus sama |
|---|---|
| Data | 2.940 gambar bersih (1.470 + 1.470); cek dengan `python scripts/verify_dataset.py` |
| Kode data | salin cell **"KODE DATA BERSAMA"** (2a sampai 2e) dari Notebook 01 **tanpa diubah** |
| Versi scikit-learn | **1.6.1** (versi di Colab Azma). Notebook mencetak versinya; jika beda, jalankan `!pip install scikit-learn==1.6.1` lalu restart runtime |
| Fold fingerprint | seed 42: `35e850dd07`, seed 43: `4ddeca0394`, seed 44: `93316223c0` |
| Seed dan fold | 42, 43, 44 × 10 fold (30 run) |
| Hyperparameter | AdamW lr 1e-4, weight decay 0,05, cosine 20 epoch, label smoothing 0,1, batch 32, mixed precision, clip 1,0, early stopping sabar 5 pada F1 validasi |
| Augmentasi | hanya ColorJitter pada data latih; **tanpa flip/rotasi** (landmark harus tetap selaras) |
| Backbone | ViT-Small/16 pretrained + SE (`SEResidual`, reduction 16, bias gerbang awal 2,0), `drop_rate=0,1`, normalisasi 0,5/0,5 di dalam model (kelas `Normalized`) |

Jika fingerprint berbeda, **berhenti dan cek** (versi scikit-learn atau data), jangan lanjut run.

## B. Yang dikerjakan (urut)

1. **Siapkan notebook:** salin dari Notebook 01 cell konfigurasi, KODE DATA BERSAMA, utilitas training (Bagian 3), dan definisi `Normalized`, `SEResidual`.
2. **Ekstraksi landmark:** MediaPipe Face Landmarker (468 titik), simpan cache. **Semua 2.940 gambar harus terdeteksi.** Jika ada yang gagal, cetak jumlahnya dan laporkan ke Azma; jangan diam-diam membuangnya (sampel jadi berbeda dari baseline).
3. **Kembangkan landmark attention** dan integrasikan ke backbone ViT + SE (token patch dari `forward_features`: 196 token, grid 14×14). Uji dulu dengan sedikit data (`DEBUG_SUBSET`) sampai forward/backward jalan.
4. **Run penuh:** model `ViT + SE Attention + Landmark Attention` × 10 fold × seed 42, 43, 44 = 30 run, mode seed demi seed seperti Notebook 01. Opsional: varian tanpa prior spasial (`... (tanpa prior)`), nama model dibedakan.
5. **Simpan hasil** ke `results/landmark/cv_results_rafi.csv` dengan **kolom yang sama** seperti `cv_results_azma.csv` (`model, seed, fold, acc, precision, recall, f1, auc, ... , fold_fp`).
6. **Bandingkan** dengan baris `model == "ViT + SE Attention"` di `cv_results_azma.csv` (potongan kode di bawah), lalu buat grafik.
7. **Visualisasi attention** dan tulis bagian metode.

Catatan: modul baru boleh memakai learning rate lebih besar (mis. ×10) asalkan backbone tetap lr 1e-4 dan hal itu dicatat. Pilih model/epoch hanya dari **validasi**, tidak dari data uji.

## C. Potongan kode perbandingan

```python
import pandas as pd
from scipy.stats import wilcoxon

base = pd.read_csv("results/baseline/cv_results_azma.csv").query("model == 'ViT + SE Attention'")
new  = pd.read_csv("results/landmark/cv_results_rafi.csv").query("model == 'ViT + SE Attention + Landmark Attention'")

m = base.merge(new, on=["seed", "fold"], suffixes=("_base", "_la"))
assert len(m) == 30 and (m["fold_fp_base"] == m["fold_fp_la"]).all(), "fold tidak identik, perbandingan tidak sah"

for metric in ["f1", "auc", "acc"]:
    d = m[f"{metric}_la"] - m[f"{metric}_base"]
    print(f"{metric}: selisih {d.mean():+.4f} | menang {(d > 0).sum()}/30 | p Wilcoxon {wilcoxon(d).pvalue:.4f}")
```

Landmark attention dianggap membantu bila F1/AUC naik, naik di sebagian besar pasangan seed × fold, dan p kecil. Jika tidak, tulis apa adanya: belum ada bukti peningkatan. Fold dalam satu seed tidak sepenuhnya independen, jadi p-value adalah indikasi, bukan bukti pasti.

## D. Serah terima ke Azma

Commit ke branch `landmark`: Notebook 02, `cv_results_rafi.csv`, tabel dan grafik perbandingan, gambar visualisasi attention.

## E. Perkiraan waktu

Baseline 90 run memakan 202,5 menit (rata-rata 2,3 menit/run). Modul landmark menambah komputasi, jadi 30 run diperkirakan sekitar 1 sampai 2 jam (**perkiraan kasar**, tergantung desain modul).

## F. Keterbatasan yang harus tetap dicatat

Dataset dari web dengan diagnosis tidak terverifikasi; tidak ada ID subjek (near-duplicate ditangani, subject leakage tidak terkendali); hyperparameter belum di-tuning.
