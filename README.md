# Pengecekan Emosi & Nada Ulasan Produk E-Commerce (NLP Bahasa Indonesia)

Aplikasi web lengkap berbasis **Natural Language Processing (NLP)** untuk mendeteksi emosi dan nada ulasan produk e-commerce berbahasa Indonesia — mendukung pengecekan **1 teks ulasan** maupun **analisis massal dari file CSV** menggunakan pretrained model dari **Hugging Face**.

---

## Fitur Utama

- **Deteksi Emosi & Nada Berbasis Transformer**: Mengklasifikasikan ulasan ke dalam kategori **Positif (Senang)**, **Sangat Positif (Suka)**, **Marah**, **Kesal / Kecewa**, **Khawatir / Ragu**, dan **Netral** (untuk skor probabilitas ambigu `< 45%`).
- **Parameter Output Lengkap**:
  - `predicted_label`: Label kategori emosi utama.
  - `confidence_score`: Skor probabilitas label utama (`0–100%`).
  - `all_scores`: Rincian skor probabilitas seluruh kategori emosi.
  - `cleaned_text`: Teks bersih hasil preprocessing (dekode entitas HTML, hapus URL, bersihkan emoji berlebihan, normalisasi tanda baca & spasi).
  - `preprocessing_steps`: Rincian 5 tahap preprocessing NLP (**Tokenisasi → Case Folding & Noise Removal → Normalisasi Slang E-Commerce → Filtering/Stopword Removal → Stemming PySastrawi**).
  - **Mode Offline Aman**: Model Hugging Face otomatis dimuat dari cache lokal (`local_files_only=True`) setelah unduhan pertama, sehingga server menyala instan dan tetap berjalan tanpa koneksi internet saat demo.
  - `keywords` & `keyword_details`: Kata kunci pemicu dominan beserta bobot **Corpus TF-IDF** terhadap dataset `tokopedia-product-reviews-2019.csv`.
  - `similar_reviews`: Top-3 ulasan paling mirip di dataset Tokopedia menggunakan **Cosine Similarity** (0.000–1.000) beserta rating, kategori, dan kata dasar yang cocok.
  - `word_count`: Jumlah kata pada teks bersih.
- **Analisis Massal CSV + Visualisasi Interaktif**:
  - Deteksi otomatis kolom teks ulasan (atau tentukan manual lewat parameter `column_name`).
  - Dukungan batas baris (`max_rows`) & mode sampling untuk file CSV berukuran besar (seperti `tokopedia-product-reviews-2019.csv` berisi 40.607 ulasan).
  - Grafik **Bar Chart** & **Doughnut Chart** interaktif menggunakan Chart.js, ringkasan kata kunci global, tabel pratinjau yang dapat difilter/dicari, serta fitur **Unduh Hasil (.csv)**.
- **Skrip Sekali Jalan (`run.sh`)**: Cukup 1 perintah di terminal untuk menyiapkan environment, menjalankan server, dan langsung membuka URL di browser.

---

## Pretrained Model Hugging Face

- **Nama Model**: `w11wo/indonesian-roberta-base-prdect-id`
- **Tautan Hugging Face**: [https://huggingface.co/w11wo/indonesian-roberta-base-prdect-id](https://huggingface.co/w11wo/indonesian-roberta-base-prdect-id)
- **Arsitektur**: `RobertaForSequenceClassification` (Indonesian RoBERTa Base, 124M parameter, lisensi Apache-2.0)
- **Dataset Pelatihan Model**: **PRDECT-ID** (*Product Reviews Dataset for Emotions Classification Tasks — Indonesian*, Tokopedia, Sutoyo et al., 2022)
- **Pemetaan Label Emosi**:

| Label Native Model | Label Aplikasi (Bahasa Indonesia) | Warna Badge UI |
| :--- | :--- | :--- |
| `Happy` | **Positif (Senang)** | Hijau |
| `Love` | **Sangat Positif (Suka)** | Teal / Emerald |
| `Anger` | **Marah** | Merah |
| `Sadness` | **Kesal / Kecewa** | Oranye |
| `Fear` | **Khawatir / Ragu** | Amber / Kuning |
| *(Skor maks < 45%)* | **Netral** | Abu-abu |

---

## Dataset Proyek

Aplikasi ini terintegrasi langsung dengan dataset lokal **`tokopedia-product-reviews-2019.csv`**:

- **Nama File**: `tokopedia-product-reviews-2019.csv`
- **Jumlah Data**: **40.607 ulasan produk** dari 5 kategori (`elektronik`, `fashion`, `olahraga`, `handphone`, `pertukangan`) dengan rating 1–5.
- **Kolom Ulasan Utama**: `text` (terdeteksi otomatis oleh sistem).
- **File Sampel Uji Cepat**: `sample_reviews.csv` (15 ulasan asli lintas rating 1–5 dan lintas kategori dari `tokopedia-product-reviews-2019.csv`).
- **Peran Dataset pada Setiap Input**:
  - **Tab Input Teks**: Dataset diindeks sekali saat startup (tersimpan otomatis di `.cache/tokopedia_tfidf_index.joblib`) untuk menghitung bobot **Corpus TF-IDF** dan mencari **Top-3 Ulasan Terdekat (Cosine Similarity)** terhadap setiap ulasan yang diketik pengguna.
  - **Tab Upload CSV**: Dapat dianalisis secara massal via unggah file maupun tombol **Uji Cepat Dataset Tokopedia 2019**.
- **Tautan Dataset Kaggle**:
  - Sumber: [Tokopedia Product Reviews 2019 — Kaggle](https://www.kaggle.com/datasets/farhan999/tokopedia-product-reviews) *(ganti dengan tautan spesifik Kaggle yang digunakan kelompok bila berbeda)*

---

## Struktur File Proyek

```text
Project/
├── preprocessing.py                    # Pembersihan teks (HTML entities, URL, emoji, spasi, stopwords)
├── model_service.py                    # Singleton pipeline model Hugging Face + ekstraksi kata kunci TF-IDF
├── main.py                             # Server REST API FastAPI + CORS + validasi + serving Web UI
├── static/
│   └── index.html                      # Web UI 2 tab (Input Teks & Upload CSV) + Chart.js
├── requirements.txt                    # Daftar lengkap dependensi Python
├── run.sh                              # Skrip sekali jalan (setup .venv + jalankan server)
├── sample_reviews.csv                  # 15 ulasan contoh dari dataset Tokopedia 2019
├── tokopedia-product-reviews-2019.csv  # Dataset lengkap Tokopedia Product Reviews 2019 (40.607 baris)
└── README.md                           # Dokumentasi proyek
```

---

## Panduan Instalasi & Menjalankan Aplikasi

### Cara Cepat (1 Perintah — Direkomendasikan untuk macOS / Linux)

Cukup jalankan skrip `run.sh`. Skrip akan otomatis membuat `.venv`, menginstal `requirements.txt` (jika belum ada), lalu menyalakan server:

```bash
chmod +x run.sh
./run.sh
```

Setelah server siap, langsung buka di browser:
- **Web UI**: `http://127.0.0.1:8000`
- **Dokumentasi Swagger API**: `http://127.0.0.1:8000/docs`

*(Opsional: gunakan port lain dengan `./run.sh 8001`)*

---

### Cara Manual (Dari Nol — macOS / Linux / Windows)

1. **Buat dan aktifkan virtual environment Python (Python 3.9+)**

   **macOS / Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. **Instal seluruh dependensi**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Jalankan server FastAPI**
   ```bash
   uvicorn main:app --host 127.0.0.1 --port 8000 --reload
   ```
   > Saat pertama kali dijalankan, model `w11wo/indonesian-roberta-base-prdect-id` (~475 MB) akan diunduh otomatis dari Hugging Face dan di-cache secara lokal untuk eksekusi berikutnya.

4. **Buka Web UI di browser**
   Akses `http://127.0.0.1:8000`.

---

## Dokumentasi Kontrak REST API

### 1. `GET /health`
Memeriksa kesiapan server, status model, dan ketersediaan dataset Tokopedia.

```bash
curl http://127.0.0.1:8000/health
```

### 2. `POST /predict-text`
Menganalisis 1 teks ulasan produk.

```bash
curl -X POST http://127.0.0.1:8000/predict-text \
  -H "Content-Type: application/json" \
  -d '{"text": "Barang datang rusak parah dan penjual tidak merespons komplain sama sekali!"}'
```

### 3. `POST /predict-csv`
Menganalisis file `.csv` (deteksi otomatis kolom ulasan atau tentukan manual via `column_name`, dengan opsi `max_rows` & `sample_mode`).

```bash
curl -X POST http://127.0.0.1:8000/predict-csv \
  -F "file=@sample_reviews.csv"
```

Dengan nama kolom eksplisit & batas baris (cocok untuk dataset besar):
```bash
curl -X POST http://127.0.0.1:8000/predict-csv \
  -F "file=@tokopedia-product-reviews-2019.csv" \
  -F "column_name=text" \
  -F "max_rows=50" \
  -F "sample_mode=random"
```

### 4. `POST /predict-tokopedia-sample`
Mengambil sampel berimbang lintas rating 1–5 langsung dari `tokopedia-product-reviews-2019.csv`.

```bash
curl -X POST http://127.0.0.1:8000/predict-tokopedia-sample \
  -H "Content-Type: application/json" \
  -d '{"max_rows": 50, "balanced": true}'
```

---

## Daftar Anggota Kelompok & Pembagian Tugas

> *(Silakan lengkapi sesuai data kelompok Anda)*

| No | Nama Lengkap | NIM | Peran / Pembagian Tugas |
| :-: | :--- | :--- | :--- |
| 1 | `[Nama Anggota 1]` | `[NIM 1]` | Koordinator, Eksplorasi Dataset (`tokopedia-product-reviews-2019.csv`) & Preprocessing (`preprocessing.py`) |
| 2 | `[Nama Anggota 2]` | `[NIM 2]` | Integrasi Pretrained Model Hugging Face & Ekstraksi Kata Kunci TF-IDF (`model_service.py`) |
| 3 | `[Nama Anggota 3]` | `[NIM 3]` | Pengembangan REST API FastAPI, Validasi CSV & Pengujian Endpoint (`main.py`) |
| 4 | `[Nama Anggota 4]` | `[NIM 4]` | Desain Web UI, Visualisasi Chart.js (`static/index.html`) & Dokumentasi (`README.md`) |

---

## Lisensi & Atribusi

- Pretrained Model: [`w11wo/indonesian-roberta-base-prdect-id`](https://huggingface.co/w11wo/indonesian-roberta-base-prdect-id) (Apache-2.0) oleh Wilson Wongso.
- Dataset PRDECT-ID: Sutoyo et al. (2022), *Data in Brief*, DOI `10.1016/j.dib.2022.108554`.
- Dataset Ulasan: `tokopedia-product-reviews-2019.csv`.
