# Hasil perbandingan CNN dan pipeline Whisper

## Ringkasan

**Pada split dan konfigurasi yang diuji, CNN lama memberikan hasil lebih baik daripada Whisper tiny.en beku + diagnostik transkripsi + Logistic Regression.** Akurasi per file masing-masing **98,57%** dan **69,64%**, dengan selisih **28,93 poin persentase**.

Evaluasi Whisper dijalankan pengguna di Kaggle. Hasil ekspor dan notebook eksekusinya sudah diperiksa ulang secara lokal, **tanpa memuat joblib, melatih ulang, atau mengganti threshold berdasarkan test**. `run_status.json` menyatakan `completed`; seluruh sel kode pada notebook lampiran mempunyai output eksekusi tanpa output error.

## Tabel perbandingan

Precision, recall dan F1 berikut khusus untuk **kelas positif fake**, bukan macro-F1. Angka persentase dibulatkan ke dua desimal; ROC-AUC ke empat desimal.

| Pendekatan | Tingkat evaluasi | Jumlah contoh | Akurasi | Precision fake | Recall fake | F1 fake | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN lama | Chunk | 507 | 98,82% | 97,12% | 100,00% | 98,54% | 0,9987 |
| Whisper tiny.en beku + diagnostik transkripsi + LR | Chunk | 507 | 67,85% | 58,52% | 66,34% | 62,18% | 0,7399 |
| CNN lama | File | 280 | 98,57% | 97,22% | 100,00% | 98,59% | 0,9971 |
| Whisper tiny.en beku + diagnostik transkripsi + LR | File | 280 | 69,64% | 69,78% | 69,29% | 69,53% | 0,7445 |

Hasil CNN bersumber dari output notebook sebelumnya, yang sudah direproduksi dari model beku; CNN tidak dijalankan ulang pada sesi GPU Kaggle ini. Hasil pipeline Whisper berasal dari run Kaggle yang baru diserahkan. LR = Logistic Regression.

## Confusion matrix

Baris menunjukkan **kelas aktual** dan kolom menunjukkan **kelas prediksi**, dengan urutan `real`, `fake`.

### Per file — 280 rekaman

| Aktual | CNN: prediksi real | CNN: prediksi fake | Whisper + LR: prediksi real | Whisper + LR: prediksi fake |
| --- | ---: | ---: | ---: | ---: |
| Real | 136 | 4 | 98 | 42 |
| Fake | 0 | 140 | 43 | 97 |

Interpretasinya:

- **CNN:** 136 dari 140 rekaman real dikenali dengan benar; 4 salah ditandai fake. Seluruh 140 rekaman fake terdeteksi pada test ini.
- **Whisper + LR:** 98 dari 140 rekaman real dikenali dengan benar; 42 salah ditandai fake. Sebanyak 97 dari 140 rekaman fake terdeteksi, sedangkan 43 salah dianggap real.
- Kesalahan per file berjumlah **4 untuk CNN** dan **85 untuk pipeline Whisper** pada test ini.

### Per chunk — 507 potongan

| Aktual | CNN: prediksi real | CNN: prediksi fake | Whisper + LR: prediksi real | Whisper + LR: prediksi fake |
| --- | ---: | ---: | ---: | ---: |
| Real | 299 | 6 | 210 | 95 |
| Fake | 0 | 202 | 68 | 134 |

Kedua gambar PNG hasil Kaggle sudah diperiksa secara visual dan angkanya sesuai dengan JSON/CSV serta hasil hitung ulang.

## Protokol dan pemeriksaan konsistensi

- Dataset: `garystafford/deepfake-audio-detection`, revisi `fcf5344bb7f82b54b6b932291326d29750ef1e82`.
- Train: **1.306 file / 2.415 chunk**; validation: **280 file / 512 chunk**; test: **280 file / 507 chunk**.
- Label, urutan file ID, nomor chunk, jumlah contoh, dan SHA-256 split cocok dengan artefak CNN asli. Tidak ada irisan file ID antar-split.
- StandardScaler mean/std dihitung ulang dari fitur training dan cocok dengan ekspor metadata.
- Skor classifier direkonstruksi dari fitur serta koefisien/intercept JSON menggunakan fungsi sigmoid, tanpa deserialisasi joblib. Skor cocok dengan ekspor hingga toleransi `1e-12`.
- Threshold validation dihitung ulang dengan grid dan macro-F1 yang sama: nilai tersimpan **`0.5599999999999999`** (sekitar 0,56). Keputusan memakai operator **`>`**. Threshold CNN tetap nilai ekspor lamanya, sekitar 0,51.
- Rata-rata skor per file, label prediksi, confusion matrix, accuracy, F1 dan ROC-AUC cocok dengan `metrics.json` serta kedua CSV prediksi. Jumlah file test dan chunk test tetap sama dengan CNN.
- **3.434** baris transkripsi/diagnostik cocok dengan urutan dan nilai fitur train/validation/test.
- Source semua sel notebook hasil Kaggle sama dengan notebook yang disiapkan; tidak ditemukan perubahan source atau output error.
- Metadata menyatakan bobot Whisper tidak berubah; yang dilatih hanya Logistic Regression. Pemeriksaan lokal ini tidak menjalankan ulang Whisper pada seluruh dataset untuk membuktikan ulang hash bobot runtime GPU.

Runtime Kaggle tercatat memakai Python 3.13.16, Whisper 20250625, Torch/TorchAudio 2.11.0+cu130, NumPy 2.1.3, dan scikit-learn 1.6.1. Waktu ekstraksi dan classifier **367,55 detik** atau sekitar **6,13 menit**; ini bukan waktu seluruh Run All dan tidak dipakai sebagai perbandingan latency dengan CNN.

## Paragraf siap pakai untuk laporan

> Evaluasi dilakukan pada split uji yang sama, yaitu 507 potongan audio dari 280 rekaman. CNN memperoleh akurasi dan F1 kelas fake sebesar 98,82% dan 98,54% pada tingkat potongan, serta 98,57% dan 98,59% pada tingkat rekaman. Sebagai pembanding, Whisper tiny.en tanpa fine-tuning digunakan untuk mengekstraksi tiga diagnostik transkripsi, yaitu avg_logprob, no_speech_prob, dan compression_ratio, yang kemudian diklasifikasikan menggunakan Logistic Regression. Pipeline tersebut memperoleh akurasi dan F1 kelas fake sebesar 67,85% dan 62,18% pada tingkat potongan, serta 69,64% dan 69,53% pada tingkat rekaman. Hasil ini menunjukkan bahwa CNN memberikan kinerja lebih baik pada konfigurasi dan split yang diuji. Temuan tersebut terbatas pada pipeline diagnostik transkripsi yang digunakan, bukan kesimpulan mengenai seluruh pendekatan deteksi deepfake berbasis Whisper.

## Batas kesimpulan

1. Pembanding ini **bukan Whisper murni** dan tidak menggunakan representasi encoder sebagai fitur classifier. Skor ASR bukan skor keaslian audio secara langsung.
2. Cakupan tetap maksimum empat chunk awal, hingga 6,25 detik; tidak menilai seluruh rekaman panjang.
3. Split yang bebas irisan file ID tidak membuktikan speaker/sumber independen. Generalisasi ke sumber baru atau bahasa Indonesia belum diuji.
4. Kinerja yang lebih rendah merupakan hasil eksperimen yang perlu dilaporkan, bukan alasan mengganti threshold berdasarkan test atau menyembunyikan contoh yang salah.

## Sumber dan bukti

Hasil asli berasal dari folder yang diserahkan pengguna, `C:/Users/Carlen/Downloads/whisper_comparison_results/`, dan notebook lampiran `notebookbe260c4632.ipynb`. Salinan byte-identik disimpan di:

`artifacts/kaggle-run-20261113T135552Z/`

Sumber utama angka: `comparison.csv`, `metrics.json`, `predictions_chunk.csv`, `predictions_file.csv`, `meta.json`, `split_manifest.json`, `cnn_reference.json` dan `transcriptions.jsonl`. `audit.json` memuat ringkasan hitung ulang serta hash berkas hasil. Notebook eksekusi diarsipkan sebagai `executed-notebook.ipynb`.

Laporan proyek utama, notebook sumber, model CNN dan hasil Kaggle asli tidak diubah. Tidak ada commit/push pada tahap pemeriksaan hasil ini.
