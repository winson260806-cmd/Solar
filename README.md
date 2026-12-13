# Solar Forecast Tester

Website untuk menguji prediksi produksi energi surya (SolarGeneration) satu jam ke depan, berdasarkan data 24 jam terakhir. Backend memakai FastAPI dan PyTorch, frontend berupa satu halaman HTML.

## Model

| Model | Keterangan |
|---|---|
| LSTM | LSTM 2 layer, memakai 9 fitur |
| CNN-BiLSTM-Attn | CNN 1D, BiLSTM, dan attention, memakai 9 fitur |
| Transformer | Transformer encoder, memakai 9 fitur |
| Chronos (pretrained) | `amazon/chronos-bolt-small`, zero-shot (tanpa training ulang), hanya memakai SolarGeneration 24 jam terakhir |
| Ensemble | Rata-rata LSTM, CNN-BiLSTM-Attn, dan Transformer (Chronos tidak ikut) |

Ke-9 fitur: SolarGeneration, ApparentTemperature, AirTemperature, DewPointTemperature, RelativeHumidity, ditambah hour_sin, hour_cos, month_sin, dan month_cos.

Semua prediksi di-clip agar tidak bernilai negatif.

## Struktur Proyek

```
Solar-main/
├── app.py              # backend FastAPI + definisi model
├── model_solar.zip     # bobot model (.pt), scaler.pkl, hasil_akhir.csv
├── requirements.txt
├── README.md
└── static/
    └── index.html      # tampilan website
```

## Cara Menjalankan

1. Buat dan aktifkan virtual environment:

   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # Mac/Linux
   source venv/bin/activate
   ```

2. Install dependensi:

   ```bash
   pip install -r requirements.txt
   ```

3. Jalankan server:

   ```bash
   uvicorn app:app --reload
   ```

4. Buka http://127.0.0.1:8000 di browser.

Catatan: saat pertama kali dijalankan, bobot Chronos diunduh dari HuggingFace, jadi dibutuhkan koneksi internet dan startup bisa memakan waktu beberapa menit. Setelah itu bobot tersimpan di cache. Status di pojok atas halaman akan menampilkan "4/4 model dimuat" jika semua model berhasil dimuat.

## Cara Memakai

- **Skenario cepat**: pilih Cerah Terik, Berawan, Mendung/Hujan, atau Menjelang Malam. Data 24 jam dibuat otomatis dari statistik scaler (perkiraan, bukan data asli).
- **Edit manual**: ubah nilai jam terakhir dengan slider, prediksi diperbarui otomatis.
- **Upload CSV**: unggah data asli dengan kolom `timestamp, SolarGeneration, ApparentTemperature, AirTemperature, DewPointTemperature, RelativeHumidity` (minimal 24 baris per jam). Contoh file bisa diunduh dari halaman.

## Endpoint API

| Method | Endpoint | Fungsi |
|---|---|---|
| POST | `/api/predict` | Prediksi dari data JSON (minimal 24 baris) |
| POST | `/api/predict-csv` | Prediksi dari file CSV |
| GET | `/api/sample-csv` | Unduh contoh CSV 24 jam |
| GET | `/api/meta` | Info model yang dimuat dan statistik scaler |
| GET | `/api/metrics` | Isi tabel evaluasi (`hasil_akhir.csv`) |

## Konfigurasi (opsional)

| Environment variable | Default | Fungsi |
|---|---|---|
| `MODEL_ZIP` | `model_solar.zip` | Lokasi file zip model |
| `CHRONOS_MODEL` | `amazon/chronos-bolt-small` | Model Chronos yang dipakai |

## Evaluasi

Tabel evaluasi di website dibaca dari `hasil_akhir.csv` di dalam `model_solar.zip`. Untuk memperbaruinya, ubah file tersebut lalu restart server.

Link Colab : https://colab.research.google.com/drive/1Nqu5aHJluPdj0hCLMft3o658wPcN3Ld8#scrollTo=Pu2RgsPz70Za

## Dataset

Data latih berasal dari dataset UniSolar (`cdaclab/unisolar` di Kaggle), campus 2 site 1, dengan window 24 jam dan horizon 1 jam.
