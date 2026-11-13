# Ubah pengaturan transkripsi di sini, bukan berdasarkan hasil test.
INPUT_DIR = None  # Otomatis mencari satu folder input Kaggle yang cocok hash.
OUTPUT_DIR = Path('/kaggle/working/whisper_comparison')
DATASET_ID = 'garystafford/deepfake-audio-detection'
DATASET_REVISION = 'fcf5344bb7f82b54b6b932291326d29750ef1e82'
MODEL_NAME = 'tiny.en'
TEMPERATURE = 0.0
BEAM_SIZE = None
BEST_OF = None
RUN_EDA = True
SEED = 42
SOURCE_NOTEBOOK_SHA256 = '6cd94c9c6a5d8e96be1c53428ff6ce07326664d57e29a73c256236a4b9b3f62e'
EXPECTED_HASHES = {
    'train': '70d67c17e0dae7196483a57982ea4acf63eebf9984b6b6c1e772518cddd6ab6b',
    'val': 'fef044f351fc4f0bf8bb4c5732b3eccb11506359004310652c1b124ce00b3d4b',
    'test': 'f4f7d9eb8bd6d9226666beca25245a7bc2b2c3e98fc5cc00e8fea6c460479065',
}
EXPECTED_COUNTS = {'train': (1306, 2415), 'val': (280, 512), 'test': (280, 507)}
CNN_REFERENCE = {
    'name': 'CNN lama',
    'origin': 'Output sel 17 notebook asli; CM/AUC direproduksi lokal dari model beku.',
    'source_notebook_sha256': SOURCE_NOTEBOOK_SHA256,
    'model_sha256': 'adffd47c27d7dd14eca8d91e4de22dc366ab5d92d4e51c02138ab04e0863eb30',
    'threshold': 0.5099999999999999,
    'chunk': {'confusion_matrix': [[299, 6], [0, 202]], 'roc_auc': 0.9987015094952119},
    'file': {'confusion_matrix': [[136, 4], [0, 140]], 'roc_auc': 0.9971428571428571},
}
if not Path('/kaggle').is_dir():
    raise RuntimeError('Run All disiapkan untuk Kaggle. Tes lokal memakai fungsi murni/smoke test terpisah.')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / 'run_status.json').write_text(json.dumps({'status': 'in_progress'}), encoding='utf-8')
previous_archive = OUTPUT_DIR.parent / 'whisper_comparison_results.zip'
if previous_archive.exists():
    previous_archive.unlink()
input_dir = find_input_dir(INPUT_DIR, EXPECTED_HASHES)
splits = load_splits(input_dir, EXPECTED_HASHES)
for name, reference in splits.items():
    actual = (len(np.unique(reference['file_id'])), len(reference['label']))
    if actual != EXPECTED_COUNTS[name]:
        raise ValueError(f'Jumlah file/chunk {name} berubah: {actual}')
    print(name, 'file/chunk:', actual, '| kelas:', np.bincount(reference['label']))
