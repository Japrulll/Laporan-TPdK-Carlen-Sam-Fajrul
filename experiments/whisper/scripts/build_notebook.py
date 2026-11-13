"""Bangun notebook mandiri; source sel disimpan agar dapat diuji tanpa Run All."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / 'scripts' / 'cells'


def markdown(source):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': source.splitlines(True)}


def code(source, definitions=False):
    return {'cell_type': 'code', 'execution_count': None, 'outputs': [],
            'metadata': {'tags': ['definitions']} if definitions else {},
            'source': source.splitlines(True)}


def build():
    def source(name, definitions=False):
        return code((CELLS / f'{name}.py').read_text(encoding='utf-8'), definitions)

    cells = [
        markdown('''# **Tugas Proyek dalam Kelompok:** ADADeH — Audio Deepfake Anomaly Detection Harness

## Pembanding CNN dan Whisper tiny.en beku + Logistic Regression

**Anggota Kelompok**
- Samuel Chris M.B.S. (18223011)
- Carlen Asadel Axelle (18223017)
- Ananda Fajrul Zidan (18223067)

**Source Data:** Hugging Face `garystafford/deepfake-audio-detection`, FLAC, real/fake.

Adaptasi notebook asli: susunan inisialisasi, pra-pemrosesan, contoh audio, waveform,
mel, classifier, evaluasi per chunk/per file, dan ekspor dipertahankan.
Whisper tidak di-fine-tune; hanya classifier kecil dari diagnostik transkripsi yang dilatih.
Skor ASR **bukan** skor keaslian. Hasil baru muncul setelah Run All, bukan hasil contoh.
'''),
        markdown('''### Sebelum Run All di Kaggle
1. Import notebook ini; pilih akselerator GPU dan aktifkan Internet.
2. Tambahkan keluaran notebook CNN `japrul/tpdk-rek-sismul` sebagai input,
   atau tambahkan dataset input berisi **train.npz, val.npz, test.npz asli**.
   Paket input ZIP yang disediakan dapat diunggah sebagai dataset Kaggle terpisah.
3. Jalankan sel berurutan. `INPUT_DIR=None` mencari folder yang cocok SHA-256;
   isi lokasi folder secara manual bila ada beberapa input identik.
4. Hasil ada di `/kaggle/working/whisper_comparison/` dan arsip hasil di akhir notebook.

File split tidak dibuat ulang. Maksimum empat chunk awal (cakupan 6,25 detik),
seperti CNN lama. Tidak ada pelatihan ulang CNN atau integrasi aplikasi dalam notebook ini.
'''),
        markdown('## **I. Inisialisasi**'), source('setup'), source('contract', True),
        source('config'), source('dataset'),
        markdown('''## **II. Pra-Pemrosesan**

Chunking tetap 2,5 detik, langkah 1,25 detik, maksimum empat; ekor dibuang.
FLAC didekode SoundFile agar tidak bergantung pada pasangan TorchCodec/CUDA Kaggle.
Rata-rata kanal dan resampling mengikuti TorchAudio; mel dari **setiap file** diperiksa
terhadap NPZ lama, sehingga perubahan decoder tidak diasumsikan otomatis setara.
Mel CNN di bawah hanya EDA/pemeriksaan kesetaraan; Whisper memakai frontend sendiri.
'''),
        source('audio_features', True), source('eda'),
        markdown('''## **III. Pelatihan Classifier dari Diagnostik Whisper**

Whisper tetap beku. Setiap chunk dipad internal sesuai konteks Whisper, tanpa menambah
rentang audio asli. Fitur: avg_logprob, no_speech_prob, compression_ratio; bukan teks,
nama file, label, atau file ID. StandardScaler dan Logistic Regression hanya fit pada train.
Cache dipisahkan menurut konfigurasi, versi, bobot dan waveform; perubahan konfigurasi
membatalkan cache terkait. File gagal tidak dilewati diam-diam.
'''),
        source('protocol', True), source('extraction', True), source('model_setup'), source('extract_run'),
        markdown('''## **IV. Evaluasi dan Perbandingan**

Threshold dipilih dari validation dengan macro-F1, seperti notebook lama.
Test memakai keputusan strict `>`; skor per file adalah rata-rata skor per chunk.
Tabel membandingkan CNN lama dengan hasil run ini, **bukan Whisper murni**.
Hasil CNN lama disalin dari output nyata sel 17 dan telah direproduksi lokal;
asal hasil ditulis agar tidak terkesan CNN dijalankan ulang pada sesi GPU yang sama.
'''), source('evaluate_run'),
        markdown('''## **V. Ekspor Hasil**

Simpan classifier, metadata, split manifest, fitur, transkripsi, prediksi,
confusion matrix dan tabel perbandingan. Tidak menyimpan sejarah epoch/loss Whisper
karena Whisper tidak dilatih. Joblib hanya boleh dibuka dari sumber tepercaya.
Arsip ringkas mengecualikan bobot pretrained dan cache per file.
'''), source('export_run'),
        markdown('''### Batas interpretasi dan sumber

- Tidak ada jaminan metode diagnostik ASR mengungguli CNN.
- Split file yang sama tidak membuktikan speaker/sumber independen; generalisasi belum diuji.
- Dataset berbahasa Inggris; tidak mengklaim valid untuk bahasa Indonesia.
- Jika input/audio tidak cocok, perbaiki sumber/revisi/runtime; jangan menghapus file sulit.
- Parameter tidak dipilih berdasarkan test. Untuk eksperimen lanjutan gunakan validation.

Sumber: [Whisper resmi](https://github.com/openai/whisper),
[opsi dan hasil decoding](https://github.com/openai/whisper/blob/main/whisper/decoding.py),
[dataset](https://huggingface.co/datasets/garystafford/deepfake-audio-detection),
[Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html).
'''),
    ]
    notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3',
                'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}},
                'nbformat': 4, 'nbformat_minor': 5}
    for index, cell in enumerate(cells):
        cell['id'] = f'whisper-{index:02d}'
    path = ROOT / 'tpdk-rek-sismul-whisper.ipynb'
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(path)


if __name__ == '__main__':
    build()
