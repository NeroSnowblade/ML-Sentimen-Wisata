# Aspect Sentiment API

API Python untuk menganalisis ulasan pariwisata bahasa Indonesia per aspek (Akomodasi, Transportasi, Kuliner, Atraksi) menggunakan pendekatan Random Forest sebagaimana dijelaskan pada `method.txt`. API ini:

- menerima berkas CSV atau XLSX dengan kolom `lokasi` dan `review`;
- menormalkan bahasa gaul / slang agar model mampu menangani ragam bahasa informal;
- memprediksi sentimen per aspek (`Positif`, `Netral`, `Negatif`, `Null`);
- mengembalikan ringkasan per review dan agregasi akhir per lokasi.

## Struktur Proyek

```
app/
├── main.py                # FastAPI entry-point
├── models/
│   ├── aspect_sentiment.py # Model Random Forest per aspek
│   └── artifacts/          # Lokasi penyimpanan model terlatih (.joblib)
├── preprocessing/
│   └── text_cleaner.py     # Normalisasi dan tokenisasi slang
└── utils/
    ├── analysis.py         # Agregasi per lokasi
    └── aspect_config.py    # Kata kunci aspek & data latih sintetis
```

## Prasyarat

1. Python 3.10+ disarankan.
2. Pastikan berada pada root repo ini lalu install dependensi:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Menjalankan API

```powershell
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Endpoint utama:

- `GET /health` – pengecekan sederhana.
- `POST /analyze` – unggah file CSV/XLSX.

### Contoh permintaan `POST /analyze`

Gunakan `curl`:

```powershell
curl -X POST "http://localhost:8000/analyze" `
  -H "accept: application/json" `
  -H "Content-Type: multipart/form-data" `
  -F "file=@data komentar.csv"
```

Respons JSON mencakup:

- `per_review`: daftar ulasan beserta sentimen per aspek.
- `per_location`: agregasi per lokasi dengan distribusi sentimen dan mayoritas.

## Catatan Teknis

- `AspectSentimentModel` melatih Random Forest per aspek menggunakan korpus sintetis yang mengandung variasi slang dan ekspresi informal. Model disimpan di `app/models/artifacts` setelah pelatihan pertama agar startup berikutnya lebih cepat.
- Aspek `Null` otomatis diberikan ketika kata kunci aspek tidak muncul dalam review. Jika ada kata kunci terdeteksi, review akan dinilai menggunakan klasifier Random Forest (`Positif`, `Netral`, `Negatif`).
- Normalisasi teks meliputi penurunan huruf, penghapusan karakter non-alfanumerik, dan pemetaan slang populer ke bentuk baku.

## Analisis Lokal Tanpa API

Jika ingin menjalankan analisis secara skrip (mis. untuk batch processing), Anda dapat memanfaatkan kelas `AspectSentimentModel` langsung:

```python
from app.models.aspect_sentiment import AspectSentimentModel

model = AspectSentimentModel()
model.ensure_ready()
predictions = model.predict([
    "Pelayanan staff ramah dan fasilitasnya lengkap",
    "Jalan menuju lokasi rusak parah, macet pula",
])
print(predictions)
```

## Pengujian

Belum ada pengujian otomatis yang disediakan. Anda dapat menambahkan `pytest` sesuai kebutuhan.

## Lisensi

Tidak ada lisensi khusus; gunakan sesuai kebutuhan proyek Anda.
