# Eksperimen pembanding CNN dan Whisper

Notebook utama: **`tpdk-rek-sismul-whisper.ipynb`**. Notebook mandiri ini disiapkan untuk **dijalankan pengguna di Kaggle**, mengikuti plan yang telah disetujui.

**Hasil Kaggle sudah diterima dan diverifikasi.** Akurasi per file: CNN **98,57%**, pipeline Whisper **69,64%**. Tabel lengkap, confusion matrix, batas interpretasi dan paragraf siap pakai tersedia di [HASIL_PERBANDINGAN.md](HASIL_PERBANDINGAN.md). Salinan hasil serta notebook yang sudah dieksekusi berada di `artifacts/kaggle-run-20261113T135552Z/` dan diabaikan Git.

## Metode

- Whisper **tiny.en** dibekukan; tidak fine-tuning.
- Tiga fitur diagnostik transkripsi: `avg_logprob`, `no_speech_prob`, `compression_ratio`.
- Hanya **StandardScaler + Logistic Regression** yang dilatih, menggunakan split training asli.
- CNN lama tidak dilatih ulang. Baseline berasal dari output nyata notebook lama dan sebelumnya direproduksi dari model beku.
- Label: 0=`real`, 1=`fake`. Skor diagnostik ASR **tidak langsung** dianggap probabilitas deepfake.
- Audio, keanggotaan split, jumlah chunk, seleksi threshold validation, operator `>`, serta agregasi rata-rata skor per file mengikuti eksperimen lama.

Nama pembanding yang benar: **Whisper tiny.en beku + diagnostik transkripsi + Logistic Regression**. Hasilnya membandingkan dua pipeline yang ditentukan, bukan membuktikan kemampuan semua pendekatan berbasis Whisper.

## Cara menjalankan di Kaggle

1. Import **`tpdk-rek-sismul-whisper.ipynb`**.
2. Pilih akselerator **GPU** dan aktifkan **Internet**. Notebook mengunduh dataset pada revisi tertentu, package Whisper, dan bobot pretrained. Tidak perlu kunci OpenAI API.
3. Tambahkan keluaran notebook asli **`japrul/tpdk-rek-sismul`** sebagai input, atau unggah **`artifacts/cnn-split-input.zip`** sebagai dataset Kaggle pribadi lalu tambahkan dataset itu ke notebook.
4. Input harus berisi **`train.npz`, `val.npz`, dan `test.npz` asli dalam satu folder**. Paket ZIP yang disediakan sudah memuat ketiganya; tidak perlu membuat split lagi.
5. Jalankan **Run All**. `INPUT_DIR=None` mencari folder yang cocok hash. Bila beberapa input identik ditemukan, isi `INPUT_DIR` pada sel konfigurasi dengan folder yang dipilih.
6. Setelah semua sel berhasil, unduh **`/kaggle/working/whisper_comparison_results.zip`**. Periksa juga `run_status.json`: nilainya harus `completed`.

Notebook sumber tetap berisi **20 sel dan semua output kosong**, untuk memudahkan eksekusi ulang. Notebook hasil eksekusi pengguna diarsipkan terpisah; confusion matrix dan tabel yang diterima berasal dari Run All Kaggle, bukan hasil ilustratif.

### Jika ingin mempersingkat tampilan

Ubah `RUN_EDA=False` untuk melewati pemutaran contoh, statistik dan grafik EDA. Ini **tidak** melewati pemeriksaan split, kesetaraan mel, inferensi, atau evaluasi. Pengujian lokal juga mencakup jalur tanpa EDA.

Parameter transkripsi berada di satu sel: model, temperature, beam size dan best-of. Default memakai satu konfigurasi ringan; tidak ada pencarian parameter besar. Perubahan parameter harus dinilai dari validation, bukan dipilih setelah melihat hasil test.

## Input dan pemeriksaan kesetaraan

| Split | File | Chunk |
| --- | ---: | ---: |
| Train | 1.306 | 2.415 |
| Validation | 280 | 512 |
| Test | 280 | 507 |

Notebook memeriksa SHA-256 NPZ, label, tidak adanya irisan file ID, urutan chunk, dan kesetaraan mel audio mentah terhadap fitur CNN untuk **setiap file yang diproses**. File bermasalah tidak dilewati. Jika pemeriksaan gagal, evaluasi dihentikan agar denominator dan perbandingan tidak berubah diam-diam.

FLAC didekode memakai SoundFile untuk menghindari masalah pasangan TorchCodec/CUDA pada Kaggle. Rata-rata kanal dan resampling tetap menggunakan TorchAudio seperti notebook lama; pergantian decoder harus lolos pemeriksaan mel, bukan dianggap setara tanpa bukti. Guard estimasi kernel resampling menolak kebutuhan memori berlebihan tanpa mengganti algoritma resampling untuk input yang diterima.

Preprocessing membatasi **empat chunk pertama**, masing-masing 2,5 detik dengan langkah 1,25 detik; cakupan maksimum 6,25 detik. Ekor tidak lengkap dibuang. Padding internal Whisper tidak menambah audio asli yang diperiksa. Mel CNN 128 × 157 hanya digunakan untuk EDA/validasi, **bukan input Whisper**.

Cache diagnostik terikat pada waveform, bobot, konfigurasi dan versi library. Pada sesi yang masih mempunyai cache, Run All ulang tidak perlu mendekode ulang chunk yang identik. Cache baru tetap memerlukan pemeriksaan sumber audio. Tidak ada jaminan cache bertahan ketika sesi Kaggle dihapus; simpan keluaran sesi bila ingin memakainya kembali.

## Hasil setelah Run All

Folder **`/kaggle/working/whisper_comparison/`** berisi:

- `comparison.csv`, `comparison.md`: tabel CNN versus pipeline Whisper, per chunk dan per file. Metrik dalam skala **0–1**, bukan persen.
- `confusion_matrix_chunk.png`, `confusion_matrix_file.png`: CM dua pendekatan berdampingan, sumbu aktual/prediksi, kelas real/fake.
- `metrics.json`: classification report, CM, ROC-AUC, threshold, skor, dan label.
- `predictions_chunk.csv`, `predictions_file.csv`: prediksi yang dapat diperiksa ulang.
- `whisper_classifier.joblib`: scaler dan classifier terlatih. **Hanya muat joblib dari sumber sendiri/tepercaya.**
- `meta.json`, `split_manifest.json`, `cnn_reference.json`, `environment.txt`: parameter, hash, identitas split, asal baseline, dan versi runtime efektif.
- `features_train.npz`, `features_val.npz`, `features_test.npz`: diagnostik, label, file ID dan nomor chunk.
- `transcriptions.jsonl`: teks serta diagnostik untuk audit, bukan transkrip ground truth.
- `run_status.json`: status penyelesaian.

Arsip `whisper_comparison_results.zip` mengecualikan bobot pretrained dan cache per file agar lebih ringan. Tidak dibuat kurva epoch/loss Whisper karena Whisper tidak dilatih. Jika run baru gagal, jangan memakai tabel lama sebagai hasil konfigurasi baru; periksa status dan metadata konfigurasi.

Untuk pembahasan hasil, kirim arsip hasil tersebut, atau minimal **`comparison.csv`, `metrics.json`, dan kedua PNG confusion matrix**. Interpretasi/tabel laporan final menggunakan hasil nyata ini, bukan angka smoke test.

## Verifikasi yang sudah dilakukan

1. **Enam pengujian lokal lulus**: pemulihan split/hash/irisan, classifier dan evaluasi sesuai protokol lama, batas chunk dan frontend, cache, struktur notebook, serta evaluasi/ekspor tanpa EDA.
2. **Schema nbformat dan kompilasi sel diperiksa.** Notebook mandiri, tanpa path Windows pribadi, dan output eksekusi tetap kosong.
3. **Smoke test Whisper asli tiny.en pada CPU lokal** memakai empat audio referensi publik (ID 1, 933, 40, 201), bukan audio sintetis buatan pengujian. Diagnostik finite dan bobot Whisper tidak berubah. Pemeriksaan mel cocok dengan referensi NPZ pada audio tersebut.
4. Sel evaluasi dan ekspor diuji menggunakan **fixture sintetis khusus pengujian** di scratch. Hasil fixture ini tidak dikirim sebagai hasil Whisper dan tidak dimasukkan ke notebook.
5. **Run All pengguna pada GPU Kaggle telah selesai**, dan hasil ekspornya diperiksa ulang tanpa memuat joblib. Hash split, label/file ID, scaler training, seleksi threshold validation, skor classifier dari koefisien JSON, agregasi per file, CSV prediksi dan metrik konsisten. Sebanyak 3.434 baris transkripsi/diagnostik cocok dengan fitur. Source notebook tidak berubah dan tidak ditemukan output error. Ini verifikasi artefak run pengguna, bukan eksekusi ulang seluruh dataset secara lokal; hasilnya tidak menjamin kompatibilitas semua runtime Kaggle.

Bukti lokal terbatas berada di `artifacts/verification/smoke.json`. Paket input sudah diperiksa integritas ZIP dan hash sumbernya. Model, data dan hasil audit besar berada di `artifacts/` yang diabaikan Git. Instalasi verifikasi Whisper dilakukan di direktori vendor scratch terpisah; tidak memasang ulang stack aplikasi ADADeH.

## Batas interpretasi

- Statistik transkripsi dapat dipengaruhi isi, konteks pendek, keheningan, serta halusinasi ASR. Ini baseline eksploratif, bukan detektor deepfake siap forensik.
- Split file yang sama tidak membuktikan speaker/sumber independen. Hasil hanya berlaku untuk protokol dan dataset yang diuji.
- Dataset eksperimen berbahasa Inggris; tidak mengklaim generalisasi ke bahasa Indonesia.
- Tidak ada jaminan Whisper lebih baik daripada CNN. Selisih hasil tidak boleh digeneralisasi menjadi klaim semua metode berbasis Whisper.
- Tidak mengubah aplikasi, model CNN, laporan, atau notebook asli. Tidak ada commit/push otomatis.

## Untuk pemeliharaan notebook

Notebook tidak memerlukan file source pendamping ketika diunggah ke Kaggle. Di repositori, `scripts/cells/*.py` adalah **fragmen sel yang dieksekusi berurutan**, bukan modul mandiri. Builder menggunakan Python standar:

```bash
python experiments/whisper/scripts/build_notebook.py
```

Pengujian fungsi mengeksekusi sel bertag `definitions`, bukan Run All atau instalasi Kaggle. Jalankan dalam lingkungan verifikasi dengan NumPy, scikit-learn, Torch/TorchAudio, Librosa, SoundFile, Matplotlib, IPython dan pytest:

```bash
python -m pytest experiments/whisper/tests -q
```

`smoke_model.py` adalah verifikasi lokal opsional yang memakai referensi audio dan NPZ dalam artefak proyek; bukan bagian wajib notebook Kaggle. Rancangan serta sumber metodologi tersedia di `PLAN.md`.
