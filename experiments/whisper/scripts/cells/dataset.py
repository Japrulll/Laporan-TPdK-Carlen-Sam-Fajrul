from datasets import Audio, load_dataset

# Decode=False menghindari ketergantungan TorchCodec/CUDA tambahan.
# FLAC didekode SoundFile; seluruh mel per file tetap diperiksa terhadap NPZ CNN.
ds = load_dataset(DATASET_ID, revision=DATASET_REVISION, split='train')
ds = ds.cast_column('audio', Audio(decode=False))
if len(ds) != 1866 or ds.features['label'].names != CLASSES:
    raise ValueError('Identitas/kelas dataset berbeda dari eksperimen CNN.')
if max(int(part['file_id'].max()) for part in splits.values()) >= len(ds):
    raise ValueError('File ID split melebihi ukuran dataset.')
print(ds)
print(ds.features)
print('Kelas:', ds.features['label'].names)
print('Head/tail:', [(i, CLASSES[int(ds[i]['label'])]) for i in [0, len(ds) - 1]])
