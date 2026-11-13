"""Smoke test nyata yang terbatas; bukan evaluasi penuh atau angka pembanding."""
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import whisper

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
notebook = json.loads((ROOT / 'tpdk-rek-sismul-whisper.ipynb').read_text(encoding='utf-8'))
ns = {}
for cell in notebook['cells']:
    if 'definitions' in cell.get('metadata', {}).get('tags', []):
        exec(compile(''.join(cell['source']), '<notebook>', 'exec'), ns)
output = ROOT / 'artifacts' / 'verification'
output.mkdir(parents=True, exist_ok=True)
cache = ROOT / 'artifacts' / 'model_cache'
torch.set_num_threads(4)
started = perf_counter()
model = whisper.load_model('tiny.en', device='cpu', download_root=str(cache))
model.eval()
model.requires_grad_(False)
before = ns['weight_hash'](model)
decoding = {'task': 'transcribe', 'language': 'en', 'temperature': 0.,
            'beam_size': None, 'best_of': None, 'without_timestamps': True,
            'prompt': None, 'prefix': None, 'fp16': False}
source = REPO / 'adadeh-app/artifacts/reference_audio'
manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
rows = {row['file_id']: {'audio': {'path': str(source / row['path'])}, 'label': row['label']}
        for row in manifest['files']}
with np.load(REPO / 'adadeh-app/artifacts/kaggle_output/test.npz', allow_pickle=False) as archive:
    reference = {name: archive[name] for name in ['array', 'label', 'file_id']}
records = []
for file_id in rows:
    channels, rate, label = ns['read_audio'](rows, file_id)
    waveform = ns['prepare_waveform'](channels, rate)
    chunks = ns['chunk_waveform'](waveform)
    ns['validate_file_reference'](chunks, label, reference, file_id)
    # Satu chunk per file cukup untuk smoke model; bukan evaluasi keseluruhan file.
    vector, record = ns['decode_chunk'](model, chunks[0], decoding)
    assert vector.shape == (3,) and np.isfinite(vector).all()
    records.append({'file_id': file_id, 'chunk_index': 0, 'source_label': label,
                    'cnn_feature_alignment': True, **record})
    print(json.dumps(records[-1], ensure_ascii=False), flush=True)
subset_mask = np.isin(reference['file_id'], list(rows))
subset = {key: value[subset_mask] for key, value in reference.items()}
configuration = {'decoding': decoding, 'weights_sha256': before,
                 'purpose': 'local_limited_smoke_not_full_evaluation'}
feature_batch, transcriptions = ns['extract_split'](rows, subset, model, configuration, output / 'cache')
cache_times = {p.name: p.stat().st_mtime_ns for p in (output / 'cache').glob('*.json')}
repeated, _ = ns['extract_split'](rows, subset, model, configuration, output / 'cache')
np.testing.assert_array_equal(feature_batch['array'], repeated['array'])
assert cache_times == {p.name: p.stat().st_mtime_ns for p in (output / 'cache').glob('*.json')}
assert before == ns['weight_hash'](model)
assert not model.training and not any(p.requires_grad for p in model.parameters())
report = {'kind': 'limited_real_model_smoke_not_full_evaluation', 'model': 'tiny.en',
          'runtime': 'CPU lokal, bukan GPU Kaggle', 'versions': {
              name: importlib.metadata.version(name) for name in ['openai-whisper', 'torch', 'numpy', 'librosa']},
          'records': records, 'extraction_chunks': len(feature_batch['label']),
          'cache_reused_without_rewrite': True, 'weights_unchanged': True, 'whisper_training_performed': False,
          'classifier_training_performed': False, 'seconds': perf_counter() - started}
(output / 'smoke.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
print('SMOKE_PASS', len(records), 'chunk nyata; bobot tetap; bukan hasil confusion matrix.', flush=True)
