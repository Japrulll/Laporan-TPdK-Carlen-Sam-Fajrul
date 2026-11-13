# Plan eksperimen pembanding CNN dan Whisper

**Status: DISETUJUI PENGGUNA melalui pesan “saya setuju”. Implementasi notebook diizinkan, termasuk Logistic Regression pada diagnostik transkripsi; tidak fine-tuning Whisper atau melatih ulang CNN. Eksperimen penuh tetap dijalankan pengguna di Kaggle.**

## 1. Keputusan pengguna dan ruang lingkup

Notebook baru harus menjadi adaptasi minimal `tpdk-rek-sismul-2.ipynb`, bukan proyek aplikasi baru. Targetnya membandingkan klasifikasi audio **real/fake** antara CNN lama dan pendekatan berbasis Whisper. Pengguna memilih:

- Notebook untuk dijalankan sendiri di **Kaggle**, bukan dieksekusi oleh asisten saat tahap ini.
- Eksperimen cepat; varian Whisper dipilihkan; tidak fine-tuning Whisper.
- Istilah “parameter tempelan” berarti **pengaturan transkripsi**.
- Dataset, identitas file pada split train/validation/test, cakupan audio, bentuk evaluasi, dan penyajian mengikuti notebook lama.
- Evaluasi tetap per **chunk** dan per **file**, dengan classification report, confusion matrix, dan ROC-AUC; tidak menambah EER sebagai persyaratan eksperimen ini.
- Hasil dipakai untuk **tabel perbandingan**, bukan integrasi aplikasi.
- Notebook lama dan laporan tidak ditimpa. Perubahan aplikasi mikrofon/cakupan audio berada di luar tugas ini.

## 2. Pilihan metode: cepat, tetapi tidak salah menafsirkan Whisper

### 2.1 Model dan pengaturan transkripsi

Pilih **Whisper `tiny.en`** untuk eksperimen awal. Dokumentasi resmi mencatat 39 juta parameter dan perkiraan kebutuhan VRAM sekitar 1 GB; angka tersebut adalah estimasi model, bukan hasil pengukuran notebook kita. Dataset yang dipakai berbahasa Inggris. Pemilihan ini ditujukan pada eksperimen ringan, **bukan klaim bahwa tiny.en terbaik untuk deteksi deepfake**.[1][3]

Gunakan library lokal `openai-whisper`, bukan layanan API berbayar. Jalur yang diusulkan memakai `whisper.decode` agar statistik hasil decoding tersedia langsung untuk tiap chunk, termasuk ketika transkripsinya kosong. Source resmi mendefinisikan opsi decoding dan keluaran `text`, `avg_logprob`, `no_speech_prob`, serta `compression_ratio`.[1][2]

Satu konfigurasi awal, tanpa pencarian besar:

| Parameter | Usulan awal |
| --- | --- |
| Model | `tiny.en` |
| Task/bahasa | `transcribe` / `en` |
| Temperature | `0.0` |
| Beam search | Tidak dipakai: `beam_size=None`, jalur greedy |
| Best-of sampling | Tidak dipakai: `best_of=None` |
| Timestamp | `without_timestamps=True` |
| Prompt/prefix | Tidak ada; tiap chunk independen |
| Presisi | FP16 pada GPU yang mendukung, FP32 untuk jalur CPU |

Pengaturan transkripsi ditempatkan di satu sel konfigurasi agar mudah diganti. Tahap awal **tidak** menjalankan beberapa ukuran model atau menyapu banyak nilai temperature. Jika nanti ada perubahan konfigurasi, pemilihannya memakai validation, bukan melihat mana yang paling bagus di test.[2]

### 2.2 Penghubung transkripsi ke real/fake

Whisper menghasilkan transkripsi dan diagnostik decoding, bukan probabilitas asli untuk kelas real/fake. Karena itu, `no_speech_prob` tidak boleh dianggap `p_fake`, dan teks kosong tidak otomatis berarti fake.[1][2]

**Desain yang disetujui:**

1. Bekukan seluruh bobot Whisper: `eval()` dan inferensi tanpa gradient; tidak optimizer, backward, atau fine-tuning Whisper.
2. Ambil tiga fitur numerik per chunk: **`avg_logprob`, `no_speech_prob`, `compression_ratio`**. Teks transkripsi disimpan untuk inspeksi, tetapi tidak dijadikan fitur leksikal pada eksperimen awal.[2]
3. Latih **StandardScaler + Logistic Regression** pada fitur chunk **training saja**. Usulan konfigurasi classifier: `C=1.0`, `class_weight="balanced"`, `solver="lbfgs"`, `max_iter=1000`, seed eksplisit. Logistic Regression adalah classifier tambahan, bukan perubahan bobot Whisper.[4]
4. Ambil probabilitas kelas fake dari classifier dengan memeriksa urutan `classes_`, bukan berasumsi urutan kolom.
5. Pilih threshold dari validation seperti notebook lama, lalu evaluasi test satu kali setelah konfigurasi dibekukan.

Nama baris pembanding harus jelas: **“Whisper tiny.en beku + diagnostik transkripsi + Logistic Regression”**, bukan “Whisper murni” atau “Whisper zero-shot real/fake”. Pelatihan classifier tambahan tetap merupakan pembelajaran terawasi; hanya Whisper yang tidak di-fine-tune. Ini baseline eksploratif, bukan metode deteksi deepfake yang keberhasilannya sudah terbukti.

Jika pengguna bermaksud **tidak boleh ada pelatihan komponen apa pun**, desain ini tidak berlaku dan perlu disepakati aturan keputusan lain sebelum implementasi. Jangan menampilkan confusion matrix yang dibuat dari aturan tanpa dasar.

## 3. Data dan kesetaraan dengan eksperimen CNN

### 3.1 Sumber dan pembagian yang benar-benar tersedia

Dataset tetap `garystafford/deepfake-audio-detection`, yang mendefinisikan kelas 0=`real`, 1=`fake`.[3] Notebook lama memakai `tr`, `va`, `te`, tetapi sel pembentukan indeksnya tidak tersimpan. Oleh karena itu, **jangan membuat random split baru** hanya karena mengimpor `train_test_split`.[5]

Pulihkan keanggotaan dan urutan file dari `file_id` pada output lama:

| Split | File unik | Chunk | Chunk real/fake |
| --- | ---: | ---: | --- |
| Train | 1.306 | 2.415 | 1.442 / 973 |
| Validation | 280 | 512 | 301 / 211 |
| Test | 280 | 507 | 305 / 202 |

Angka ini diperiksa langsung dari `train.npz`, `val.npz`, dan `test.npz` lokal; inventaris asal berada pada audit artefak.[6]

Input Kaggle yang harus tersedia adalah tiga NPZ asli tersebut, ditambah metadata/reference CNN. Kemas sebagai input read-only atau input keluaran notebook lama; notebook memakai lokasi yang dapat dikonfigurasi dan berhenti dengan pesan jelas jika tidak ditemukan. Tidak membuat split pengganti diam-diam dan tidak memasukkan kredensial ke notebook.

Dataset mentah diambil dengan revisi yang dikunci. Kandidat revisi yang sebelumnya dipakai pada pemeriksaan referensi publik adalah `fcf5344bb7f82b54b6b932291326d29750ef1e82`, tetapi kecocokannya dengan urutan file training asli tetap harus diverifikasi. Jumlah file yang sama saja bukan bukti urutan identik. Validasi pasangan label, jumlah chunk per file, dan fitur mel pembanding dari audio mentah terhadap NPZ lama sebelum mengklaim perbandingan setara. Ketidakcocokan menghentikan evaluasi komparatif, bukan diatasi dengan melewati file.

### 3.2 Yang tetap sama

Mengikuti sel 8–11 notebook lama dan metadata model:[5][6]

- Waveform mono melalui rata-rata kanal.
- Sample rate 16.000 Hz, dengan resampling TorchAudio jika diperlukan.
- Chunk 40.000 sampel atau 2,5 detik.
- Langkah 20.000 sampel atau 1,25 detik.
- Maksimum empat chunk pertama; ekor tak lengkap dibuang.
- Tidak menambahkan denoise, silence trimming, atau normalisasi level.
- Pemetaan `(file_id, chunk_index)` dipertahankan untuk pencocokan baris.

Cakupan maksimum tetap 6,25 detik. Permintaan aplikasi sebelumnya mengenai seluruh rekaman **tidak dibawa** ke eksperimen ini karena pengguna secara khusus memilih mengikuti notebook lama.

### 3.3 Yang harus berbeda dan ditulis terbuka

Mel CNN lama berukuran 128 × 157 dan dinormalisasi dengan `mu/sd` ekspor. **Mel tersebut tidak diberikan langsung ke Whisper.** Whisper menggunakan frontend log-Mel sendiri dan penyesuaian panjang input internal sesuai API resmi.[1]

Setiap potongan waveform yang sama diberikan ke frontend Whisper; padding internal sampai panjang konteks model tidak menambah cakupan audio asli yang dianalisis. `mu/sd` CNN tidak dipakai pada Whisper. Scaler fitur diagnostik dipelajari hanya dari training. Notebook membedakan visualisasi mel lama sebagai EDA dari tensor yang benar-benar masuk ke model.

## 4. Struktur notebook: perubahan sesedikit mungkin

Sumber acuan: lampiran 20 sel, SHA-256 `6cd94c9c6a5d8e96be1c53428ff6ce07326664d57e29a73c256236a4b9b3f62e`.[5] Targetnya menjaga urutan dan gaya, bukan mempertahankan bug atau memaksa jumlah sel sama persis.

| Bagian notebook lama | Perlakuan pada notebook baru |
| --- | --- |
| Judul, anggota, sumber dataset | Dipertahankan; tambah keterangan eksperimen pembanding dan metode. |
| I. Inisialisasi | Pertahankan pemuatan/inspeksi dataset; tambah pemeriksaan input Kaggle, versi library, GPU, model, dan konfigurasi. |
| II. Pra-Pemrosesan | Pertahankan contoh pemutaran audio, waveform, statistik durasi/sample rate, visualisasi chunk dan mel. Pertahankan chunking lama. |
| Pembuatan split | Gunakan file ID NPZ asli; ganti keluaran fitur model menjadi tiga diagnostik Whisper dengan label/file ID yang tetap bisa dilacak. |
| III. Pelatihan Data | Ubah judul secukupnya menjadi “Ekstraksi Whisper dan Pelatihan Classifier”; tampilkan bahwa bobot Whisper tetap beku dan hanya classifier kecil yang dilatih. |
| Evaluasi | Pertahankan threshold validation, classification report, CM, dan ROC-AUC per chunk/per file. Tambah tabel dua pendekatan dan gambar CM agar mudah dimasukkan ke laporan. |
| Ekspor | Ekspor classifier/scaler, metadata, fitur, prediksi, metrik, confusion matrix, dan tabel perbandingan; tidak menimpa keluaran CNN. |

Perbaikan minimal pada kode lama: definisi split yang hilang diatasi melalui NPZ; pemanggilan visualisasi mel untuk audio tail diperbaiki karena sel 10 lama berisi assignment tuple, bukan pemanggilan fungsi. Tidak menyalin sel training CNN lalu menjalankannya lagi.[5]

## 5. Evaluasi dan tabel perbandingan

### 5.1 Protokol yang sama

Mengikuti sel 17 notebook lama:[5]

1. Prediksi probabilitas fake pada **chunk validation**.
2. Pilih threshold dari `np.linspace(0.05, 0.95, 91)` berdasarkan macro-F1 validation; pertahankan aturan tie `argmax` pertama.
3. Gunakan keputusan strict **`p > threshold`**.
4. Evaluasi chunk test: classification report, confusion matrix, ROC-AUC.
5. Untuk setiap file test, rata-ratakan probabilitas fake seluruh chunk file yang termasuk cakupan lama; gunakan threshold yang sama; cetak metrik yang sama.

Threshold Whisper ditentukan sendiri dari validation; tidak menyalin threshold CNN sekitar 0,51. Test tidak digunakan untuk memilih model, parameter transkripsi, scaler, classifier, atau threshold. Gagal decode, fitur NaN, dan file hilang menyebabkan validasi gagal dengan daftar masalah, bukan pengurangan denominator diam-diam.

### 5.2 Pembanding CNN tanpa training ulang

Gunakan hasil CNN lama yang benar-benar tersimpan; evaluasi lokal model beku juga sudah mereproduksi CM tersebut. Tidak perlu memasang TensorFlow dan melatih CNN lagi hanya untuk memperoleh tabel.[5][7]

| Level | CM CNN, urutan real/fake | ROC-AUC CNN |
| --- | --- | ---: |
| Chunk, 507 contoh | `[[299, 6], [0, 202]]` | 0,9987015094952119 |
| File, 280 contoh | `[[136, 4], [0, 140]]` | 0,9971428571428571 |

Baris Whisper **belum memiliki angka** sampai pengguna menjalankan notebook. Tabel akhir memuat pendekatan, tingkat chunk/file, jumlah contoh, accuracy, precision fake, recall fake, F1 fake, ROC-AUC, threshold, dan asal hasil. Nilai turunan CNN dihitung dari CM atau skor asli; tidak mengisi metrik Whisper dengan angka ilustratif. Tampilkan dua CM berdampingan pada setiap level dengan label sumbu aktual/prediksi dan urutan kelas konsisten.

Kesimpulan hanya mencakup split dataset ini. File berbeda belum membuktikan speaker/sumber independen; identitas sumber dapat menjadi faktor pengganggu. Skor transkripsi juga tidak mengukur secara langsung keaslian audio. Tidak ada janji Whisper akan mengungguli CNN.

## 6. Keluaran yang direncanakan

Struktur lokal utama; source builder, fragmen sel dan pengujian pendamping dijelaskan di `README.md`:

```text
experiments/whisper/
├── PLAN.md
├── README.md
├── .gitignore
├── tpdk-rek-sismul-whisper.ipynb
└── artifacts/                       # diabaikan Git
```

Notebook menulis ke `/kaggle/working/whisper_comparison/`:

- `whisper_classifier.joblib`: scaler dan classifier; hanya boleh dimuat dari artefak sendiri/tepercaya.
- `meta.json`: checkpoint/hash Whisper, urutan fitur/kelas, parameter decoding, chunking, scaler/classifier, threshold/operator, seed, identitas dataset, hash input, dan versi library.
- `split_manifest.json`: file ID dan hash sumber split asli.
- `features_{train,val,test}.npz`: tiga fitur diagnostik beserta label, file ID, dan nomor chunk.
- `transcriptions.jsonl`: teks dan diagnostik tiap chunk untuk audit; bukan transkrip ground truth.
- `predictions_chunk.csv` dan `predictions_file.csv`: label sebenarnya, skor fake, label prediksi, ID dan cakupan.
- `metrics.json`, `comparison.csv`, `comparison.md`.
- `confusion_matrix_chunk.png`, `confusion_matrix_file.png`.
- `environment.txt`: versi runtime Kaggle yang benar-benar dipakai, bukan diklaim sama dengan runtime training lama.

Bobot Whisper boleh tetap di cache Kaggle dan diidentifikasi dalam metadata; tidak perlu menyalin bobot besar ke Git. Tidak membuat `history.json` berisi epoch/loss Whisper fiktif, karena tidak ada training Whisper. Dokumen README menjelaskan input Kaggle, GPU/Internet, urutan Run All, hasil unduhan, dan batas penafsirannya.

## 7. Tahapan dan kriteria selesai

| Tahap | Pekerjaan sesudah persetujuan | Kriteria selesai |
| --- | --- | --- |
| 1. Adaptasi kerangka | Buat notebook terpisah berdasarkan sumber; tambahkan konfigurasi, provenance, dan input Kaggle. | JSON notebook valid; source asli tidak berubah; sel dapat dibaca berurutan dan tidak merujuk `tr/va/te` yang belum didefinisikan. |
| 2. Data dan frontend | Pulihkan split asli; implementasikan chunking yang sama, pemeriksaan kesetaraan, dan frontend Whisper. | Jumlah file/chunk/label cocok; tidak ada irisan split; seluruh baris dapat ditelusuri ke `(file_id, chunk_index)`; tidak memakai mel CNN sebagai input Whisper. |
| 3. Whisper dan classifier | Ekstrak diagnostik dengan konfigurasi tunggal, cache hasil per identitas konfigurasi, fit scaler/classifier hanya pada train. | Smoke test model nyata pada sedikit audio berhasil; fitur finite; bobot Whisper tidak berubah; perubahan konfigurasi tidak menggunakan cache lama. |
| 4. Evaluasi dan ekspor | Seleksi threshold pada validation; evaluasi test per chunk/file; bentuk CM/tabel dan ekspor. | Uji agregasi/threshold/urutan kelas lulus; output tidak mengarang angka dan tidak menimpa CNN. |
| 5. Serah terima Kaggle | Periksa notebook dan README; berikan notebook tanpa output eksperimen palsu. | Notebook siap dijalankan pengguna; batas uji lokal vs Run All Kaggle dinyatakan jelas. Setelah pengguna menjalankan, hasil sebenarnya baru ditinjau untuk tabel laporan. |

Pengujian lokal setelah persetujuan dibatasi pada struktur notebook, fungsi murni, dan smoke test yang layak; tidak otomatis memulai evaluasi penuh di laptop, menghabiskan kuota Kaggle, atau menjalankan kernel jarak jauh. Run All Kaggle tetap dilakukan pengguna sesuai pilihan B7. Jika model/dependensi tidak dapat diunduh untuk smoke test, laporkan blocker; jangan mengganti hasil dengan simulasi.

## 8. Risiko dan batas penerimaan

- Model kecil dipilih untuk ringan, bukan untuk mencapai target akurasi tertentu. Pada run Kaggle yang kemudian diserahkan pengguna, waktu ekstraksi dan classifier tercatat 367,55 detik; ini bukan durasi seluruh Run All atau jaminan waktu pada semua GPU. Estimasi VRAM resmi tetap bukan pengukuran perangkat pengguna.[1]
- Menjaga chunk 2,5 detik berarti Whisper mendapat konteks pendek. Padding, teks kosong, atau halusinasi transkripsi dapat memengaruhi diagnostik. Ini keterbatasan eksperimen, bukan alasan menghapus kasus sulit.
- Keanggotaan split, urutan dataset, dan audio asal harus cocok. File ID lama tidak boleh digunakan pada revisi data yang berbeda tanpa pemeriksaan.
- Versi runtime Kaggle asli belum lengkap; tampilkan versi efektif dan tingkat verifikasi. Jangan menjanjikan kesamaan bitwise dengan notebook lama.
- Pelatihan classifier boleh dilakukan hanya bila desain plan ini disetujui; tidak menyebut eksperimen “tanpa pelatihan sama sekali”. Tidak fine-tuning Whisper atau melatih ulang CNN.
- Aplikasi, mikrofon, seluruh rekaman, laporan proyek, commit, dan push tidak termasuk pekerjaan ini.

## 9. Keputusan persetujuan

Persetujuan pengguna mencakup **classifier Logistic Regression kecil pada diagnostik transkripsi Whisper beku untuk menghasilkan label real/fake**. Ini penghubung yang diperlukan oleh desain di atas, karena parameter transkripsi saja tidak mendefinisikan label keaslian.

Pengguna telah menyetujui desain tersebut. Implementasi mengikuti tahapan di atas; hasil smoke test lokal harus dipisahkan dari hasil evaluasi penuh Kaggle.

## 10. Status pelaksanaan

- Notebook mandiri 20 sel telah dibuat; output eksekusi dikosongkan untuk Run All pengguna.
- Enam pengujian lokal lulus, termasuk sel evaluasi/ekspor dengan fixture sintetis khusus uji. Fixture bukan hasil Whisper dan tidak dimasukkan ke notebook.
- Smoke test Whisper asli pada empat audio referensi lulus; ekstraksi dan cache pada subset tersebut diperiksa tanpa mengubah bobot atau melatih classifier eksperimen penuh.
- Paket ZIP input split CNN dibuat dari artefak asli dan diperiksa integritasnya. Artefak besar diabaikan Git.
- Run All GPU Kaggle telah dilakukan pengguna dan hasilnya diperiksa ulang. Akurasi per file CNN 98,57% versus pipeline Whisper 69,64%; F1 fake masing-masing 98,59% versus 69,53%. Rincian audit dan batas kesimpulan tersedia di `HASIL_PERBANDINGAN.md`. Tidak ada training ulang atau perubahan threshold berdasarkan test pada tahap audit lokal.

## Sources

[1] https://github.com/openai/whisper/blob/main/README.md — Whisper resmi: model dan penggunaan
[2] https://github.com/openai/whisper/blob/main/whisper/decoding.py — Whisper resmi: opsi decoding dan hasil
[3] https://huggingface.co/datasets/garystafford/deepfake-audio-detection — Dataset asli: deskripsi dan bahasa
[4] https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html — scikit-learn: LogisticRegression
[5] file:///C:/Users/Carlen/AppData/Local/hermes/attachments/tpdk-rek-sismul-2.ipynb — Notebook pengguna, source dan output asli
[6] file:///C:/Users/Carlen/Documents/GitHub/Laporan-TPdK-Carlen-Sam-Fajrul/adadeh-app/artifacts/audit/artifact-audit.json — Audit split dan artefak CNN
[7] file:///C:/Users/Carlen/Documents/GitHub/Laporan-TPdK-Carlen-Sam-Fajrul/adadeh-app/artifacts/evaluation/test-report.json — Evaluasi lokal model CNN beku
