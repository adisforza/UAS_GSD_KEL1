# Prediksi Assist Antar-Pemain NBA Sebelum Pertandingan Menggunakan Heterogeneous Graph Neural Network

Repositori ini berisi implementasi proyek akhir mata kuliah **Graf Sains Data (S1 Sains Data, Universitas Negeri Surabaya)**. Proyek ini memprediksi kemungkinan terjadinya assist (Link Prediction) dan estimasi jumlah assist (Count Prediction) antar-rekan setim untuk pertandingan mendatang hanya dengan menggunakan informasi sebelum pertandingan (pra-laga) melalui pendekatan **Heterogeneous Graph Neural Network (HeteroGraphSAGE)** secara *inductive*.

---

## Anggota Kelompok (Kelompok 1)

| Nama | NIM |
|---|---|
| Ivan Andika Setyawan | 24031554085 |
| Salma Latifa Kamil | 24031554089 |
| E. Adi Sforza Syahrul Ramadhan | 24031554113 |
| Faiz Azmin Ahmad | 24031554175 |
| Indah Faizah Salsabillah Ramdhany Wadjo | 24031554210 |

---

## Ringkasan Proyek

### 1. Masalah & Tantangan
* **Link Prediction & Count Prediction**: Memprediksi ada/tidaknya assist terarah ($u \to v$) dan jumlahnya antar-rekan setim pada laga mendatang.
* **Extreme Class Imbalance & Sparsity**: Sekitar 18% dari seluruh kandidat pasangan rekan setim yang memiliki assist ($\approx 82\%$ bernilai 0).
* **Temporal Split**: Menghindari kebocoran data (*data leakage*) masa depan dengan membagi dataset secara kronologis:
  * **Train**: 863 graf (22 Oktober 2024 – 25 Februari 2025)
  * **Validation**: 189 graf (26 Februari 2025 – 21 Maret 2025)
  * **Test**: 178 graf (22 Maret 2025 – 13 April 2025)

### 2. Skema Graf Heterogen
* **Node Types**:
  * `player` (23 fitur: profil statis, konteks pra-laga, performa 1 laga terakhir, rata-rata $K$ laga terakhir).
  * `team` (9 fitur: status kandang/tandang, hari istirahat, rekor kemenangan laga terakhir dan $K$ laga).
  * `position` (5 fitur: *one-hot encoding* posisi per tim PG, SG, SF, PF, C).
* **Edge Types**:
  * `(player, plays_for, team)` & `(team, rev_plays_for, player)`
  * `(player, has_position, position)` & `(position, rev_has_position, player)`
  * `(player, teammate, player)` (memiliki 4 atribut: detik bermain bersama & assist $u \to v$ pada 1 laga dan $K$ laga terakhir)
  * `(player, opponent, player)`
  * `(player, candidate, player)` (pasangan kandidat prediksi terarah)

### 3. Arsitektur & Pelatihan
* **Model**: `HeteroGraphSAGE` 2-layer dengan *skip connection* pada layer pertama. Pesan pada edge `teammate` dibobot menggunakan fungsi sigmoid dari 4 atribut relasi.
* **Loss Function**: Multi-task Loss gabungan antara Binary Cross-Entropy (link) dan Poisson NLL Loss (count):
  $$
  \mathcal{L} = \text{BCEWithLogits}(\text{pos\_weight}=2.1) + \lambda \times \text{PoissonNLL}(\lambda=0.5)
  $$
* **Konfigurasi Terbaik (`configs/best.yaml`)**:
  * $K = 10$, $\lambda = 0.5$, $\text{pos\_weight} = 2.1$, $\text{hidden\_dim} = 64$, $\text{embedding\_dim} = 32$, $\text{lr} = 0.001$, $\text{dropout} = 0.2$.

---

## Struktur Folder

```text
├── configs/
│   ├── default.yaml
│   └── best.yaml                                # Hyperparameter terbaik hasil grid tuning
├── data/
│   ├── raw/                                     # Dataset PBP NBA & metadata profil pemain
│   └── processed/
├── notebooks/
│   ├── STEP 1_01.ipynb                          # Preprocessing Play-by-Play & profil pemain
│   ├── STEP 1_02.ipynb                          # Ekstraksi fitur pra-laga & history K-laga
│   ├── STEP 1_03.ipynb                          # Konstruksi graf heterogen & leakage testing
│   ├── STEP 2_01.ipynb                          # Evaluasi 6 model baseline sederhana
│   ├── STEP 2_02.ipynb                          # Hyperparameter tuning GNN & validasi 5-seed
│   ├── STEP 3_01.ipynb                          # Ablation study & evaluasi test set final
│   └── STEP 3_02.ipynb                          # Analisis kualitatif & visualisasi embedding
├── results/
│   ├── leakage_tests.json                       # Verifikasi 15 pengujian anti-leakage
│   ├── main_val.csv                             # Hasil validasi 5-seed model utama
│   ├── main_test.csv                            # Evaluasi test final model utama
│   ├── baselines_test.csv                       # Evaluasi test model baseline
│   ├── model_baseline_comparison_test.csv       # Perbandingan model utama vs baseline (Test)
│   ├── ablation_val.csv                         # Hasil ablation study pada validation set
│   ├── ablation_test.csv                        # Hasil ablation study pada test set
│   └── runs/                                    # Checkpoint model (.pt) dan riwayat training (.json)
├── README.md
└── requirements.txt
```

---

## Hasil Eksperimen

### 1. Perbandingan Model Utama vs Baseline (Data Test Final)

| Model / Baseline | AUC-ROC | Average Precision (AP) | Hits@3 | Hits@5 | MRR | Count MAE | Count Poisson Dev. |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Heterogeneous GraphSAGE (5 seeds)** | **0.7862** | **0.4860** | **0.7907** | **0.9075** | **0.6479** | **0.3314** | **0.6672** |
| MLP (tanpa graf) | 0.7758 | 0.4795 | 0.7944 | 0.9094 | 0.6538 | 0.3132 | 0.6866 |
| Historical Mean Assists | 0.7436 | 0.4335 | 0.7530 | 0.8819 | 0.6212 | 0.3155 | 1.2798 |
| Last Game Seconds Together | 0.6708 | 0.3385 | 0.7146 | 0.8599 | 0.5914 | - | - |
| Last Game Assists | 0.5908 | 0.2589 | 0.6533 | 0.8174 | 0.5472 | 0.3268 | 6.4382 |
| Train Mean Count | - | - | - | - | - | 0.4101 | 0.9132 |

*Catatan: Nilai kosong pada baseline tertentu menandakan metode tersebut tidak memprediksi kuantitas (hanya link) atau sebaliknya.*
