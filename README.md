**Lightweight, CPU-only Python library and REST API for extracting text from PDFs (native and scanned) and images.** Automatically uses the fast native-text path when available and falls back to OCR (PaddleOCR) only for scanned/photographed pages — designed to run on small VPS instances (1-2GB RAM, no GPU). Exposes both a Python library/CLI and a FastAPI wrapper for use from other services (e.g. a Go backend).

---

# pdf-extractor

Library + API ringan untuk ekstraksi teks dari PDF (native maupun hasil scan),
foto dokumen, dan gambar biasa. Didesain jalan di VPS kecil (CPU only, RAM 1-2GB).

## Strategi utama: pakai jalur termurah dulu

```
Input file
   |
   +-- PDF? -----> ada text layer native (bukan hasil scan)?
   |                  |-- YA  -> ekstrak langsung (PyMuPDF), TANPA OCR (hampir gratis)
   |                  |-- TIDAK -> render halaman jadi gambar -> lanjut ke OCR
   |
   +-- Image? ----> langsung ke OCR
                        |
                        v
                 preprocess (deskew, denoise, resize cap)
                        |
                        v
                 OCR (PaddleOCR, model "mobile", CPU)
```

Kenapa begini: banyak PDF (invoice digital, hasil export Word/Excel, dsb)
sudah punya text layer asli — ekstraksi ini secara teknis "gratis" (tidak
perlu model apapun). OCR baru dijalankan untuk halaman yang benar-benar
berupa gambar (hasil scan/foto), jadi resource cuma dipakai kalau memang perlu.

## Instalasi

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> Catatan: pastikan yang terinstall adalah `paddlepaddle` (CPU), BUKAN
> `paddlepaddle-gpu` — versi GPU jauh lebih besar dan tidak kepakai di VPS tanpa GPU.

## Pemakaian sebagai library

```python
from pdf_extractor import Extractor

extractor = Extractor(lang="en")  # "en" = model Latin, mencakup Indonesia + Inggris
result = extractor.extract_file("invoice.pdf")

print(result.text)              # semua teks, digabung
print(result.to_dict())         # struktur JSON lengkap per halaman/block
```

Untuk PDF yang dilindungi password:
```python
result = extractor.extract_file("invoice.pdf", password="secret123")
```

## Pemakaian lewat CLI

```bash
python -m pdf_extractor.cli invoice.pdf --out result.json -v
python -m pdf_extractor.cli scan.jpg --out result.json
python -m pdf_extractor.cli invoice.pdf --binarize --lang en --password secret123
```

## Pemakaian sebagai REST API (dipanggil dari Go)

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1
```

```bash
curl -X POST http://localhost:8000/extract \
  -F "file=@scan.jpg"
```

Response (sama untuk PDF maupun image):

```json
{
  "filename": "scan.jpg",
  "extraction_type": "image_ocr",
  "total_pages": 1,
  "page_count": 1,
  "processing_type": "immediate",
  "password_protected": false,
  "data": [
    {
      "page": 1,
      "texts": [
        {
          "uuid": "abc123",
          "text": "Hello World",
          "position": {"x0": 34.5, "y0": 85.34, "x1": 181.74, "y1": 91.94, "width": 147.24, "height": 6.6}
        }
      ],
      "words": [
        {
          "uuid": "def456",
          "text": "Hello",
          "position": {"x0": 34.5, "y0": 85.34, "x1": 100.0, "y1": 91.94, "width": 65.5, "height": 6.6}
        }
      ],
      "images": [],
      "drawings": []
    }
  ]
}
```

Untuk PDF, `extraction_type` akan menjadi `"pdf_objects"` dan `data` akan
mengandung `texts`, `words`, `images`, dan `drawings` yang diekstrak dari
native text layer (jika tersedia) atau dari OCR (untuk halaman hasil scan).

**PENTING**: tetap `--workers 1` di VPS 1-2GB. Tiap worker Uvicorn punya
salinan model OCR sendiri di memori (~beberapa ratus MB) — dua worker
berisiko besar bikin OOM/swap. Kalau butuh throughput lebih tinggi, upgrade
RAM dulu baru tambah worker.

## Kenapa hemat resource

| Komponen | Pilihan | Alasan |
|---|---|---|
| Model OCR | PaddleOCR PP-OCRv4 **mobile** | ~15-20MB vs ~150MB+ model "server" |
| Angle classifier | dimatikan (`use_angle_cls=False`) | rotasi sudah ditangani `preprocess.py` (deskew) |
| Ukuran gambar | dibatasi maks 2000px sisi terpanjang | akurasi OCR nyaris tidak naik lagi di atas itu, tapi RAM/CPU naik kuadratik |
| Denoise | `medianBlur` (bukan `fastNlMeansDenoising`) | jauh lebih ringan, hasil cukup baik untuk dokumen |
| Proses halaman | satu per satu, tanpa multiprocessing | paralelisasi di RAM terbatas justru lebih mungkin OOM daripada mempercepat |
| Model loading | lazy + singleton (dimuat sekali, dipakai ulang) | reload per-request adalah biaya terbesar yang paling gampang dihindari |

## Scaling up (kalau nanti pindah ke VPS lebih besar)

- Naikkan `cpu_threads` di `ocr_engine.py` sesuai jumlah core.
- Tambah worker Uvicorn (`--workers N`) — hanya kalau RAM cukup untuk N x (~500MB-1GB per model).
- Pertimbangkan model PP-OCRv4 **server** (bukan mobile) untuk akurasi lebih tinggi
  jika resource sudah tidak jadi kendala.
- Untuk volume tinggi, tambahkan job queue (Redis/RQ atau Celery) di depan
  endpoint `/extract` supaya request tidak saling rebutan model yang sama.

## Struktur repo

```
pdf-extractor/
├── pdf_extractor/       # library inti
│   ├── core.py          # orchestrator: native text -> OCR fallback
│   ├── text_layer.py    # ekstraksi native PDF (text, words, images, drawings) + render halaman ke gambar
│   ├── ocr_engine.py    # wrapper PaddleOCR (lazy-loaded, mobile model)
│   ├── preprocess.py    # deskew, denoise, resize cap
│   ├── schema.py         # struktur output JSON seragam (format sample.json)
│   └── cli.py            # entrypoint command-line
├── api/
│   └── main.py            # REST API (FastAPI), untuk dipanggil dari Go
├── tests/
│   └── test_basic.py
└── requirements.txt
```

## Batasan yang perlu disadari

- Model Latin (`lang="en"`) tidak punya kamus khusus bahasa Indonesia —
  OCR berbasis karakter jadi ini biasanya tidak masalah, tapi kalau ada
  istilah dengan diakritik/karakter khusus, cek ulang hasilnya.
- Tabel kompleks (garis-garis, sel bertumpuk) belum ditangani secara
  khusus — hasil OCR akan berupa teks per baris, bukan struktur tabel.
  Kalau butuh ekstraksi tabel terstruktur, ini area pengembangan lanjutan
  (bisa pakai heuristik bbox untuk deteksi kolom).
- `MIN_CHARS_FOR_NATIVE` (di `text_layer.py`) adalah heuristik sederhana
  untuk mendeteksi PDF "text layer kosong/nyaris kosong" — sesuaikan
  nilainya kalau ketemu kasus edge di data kamu.
- Word position di native PDF path menggunakan `page.get_text('words')`
  dari PyMuPDF yang akurat (bukan perkiraan proporsional). Untuk OCR
  path, word bbox berasal langsung dari PaddleOCR.
