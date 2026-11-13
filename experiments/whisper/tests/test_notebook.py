import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'tpdk-rek-sismul-whisper.ipynb'


def namespace():
    assert NOTEBOOK.exists(), 'Notebook pembanding belum dibuat'
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    result = {}
    for cell in notebook['cells']:
        if 'definitions' in cell.get('metadata', {}).get('tags', []):
            exec(compile(''.join(cell['source']), '<notebook-definitions>', 'exec'), result)
    return result


def test_recover_original_split_and_reject_hash_or_overlap(tmp_path):
    ns = namespace()
    hashes = {}
    for name, ids in [('train', [2, 2, 0]), ('val', [1]), ('test', [3])]:
        path = tmp_path / f'{name}.npz'
        np.savez_compressed(path, array=np.zeros((len(ids), 128, 157), np.float32),
                            label=np.array([i % 2 for i in ids]), file_id=np.array(ids))
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    splits = ns['load_splits'](tmp_path, hashes)
    assert ns['ordered_file_ids'](splits['train']['file_id']) == [2, 0]
    with pytest.raises(ValueError, match='SHA-256'):
        ns['load_splits'](tmp_path, {**hashes, 'test': '0' * 64})
    data = splits['test']
    data['file_id'][:] = 1
    np.savez_compressed(tmp_path / 'test.npz', **data)
    hashes['test'] = hashlib.sha256((tmp_path / 'test.npz').read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='irisan'):
        ns['load_splits'](tmp_path, hashes)


def test_classifier_fits_only_training_and_matches_original_evaluation():
    ns = namespace()
    train_x = np.array([[-3, .1, 1], [-2, .2, 1], [2, .8, 2], [3, .9, 2]])
    classifier = ns['fit_classifier'](train_x, np.array([0, 0, 1, 1]))
    np.testing.assert_allclose(classifier.named_steps['scale'].mean_, train_x.mean(0))
    scores = ns['fake_probabilities'](classifier, train_x)
    assert np.all(scores[:2] < scores[2:])
    threshold = ns['select_threshold'](np.array([0, 1]), np.array([.05, .8]))
    assert threshold == .05
    result = ns['evaluate_predictions'](np.array([0, 0, 1, 1]),
                                      np.array([.05, .15, .8, .9]),
                                      np.array([2, 2, 1, 1]), .1)
    assert result['chunk']['confusion_matrix'] == [[1, 1], [0, 2]]
    assert result['file']['confusion_matrix'] == [[1, 0], [0, 1]]
    assert result['file']['file_id'] == [1, 2]
    assert result['file']['score_fake'] == pytest.approx([.85, .1])
    reference = ns['cnn_reference_metrics']([[136, 4], [0, 140]], .9971428571428571)
    assert reference['accuracy'] == pytest.approx(276 / 280)
    assert reference['f1_fake'] == pytest.approx(280 / 284)


def test_waveform_chunks_alignment_and_diagnostic_contract():
    from types import SimpleNamespace
    ns = namespace()
    for size, count in [(40000, 1), (40001, 1), (59999, 1), (60000, 2), (100000, 4), (160000, 4)]:
        signal = np.sin(np.arange(size, dtype=np.float32) / 20)
        chunks = ns['chunk_waveform'](signal)
        assert chunks.shape == (count, 40000)
        np.testing.assert_array_equal(chunks[-1], signal[(count - 1) * 20000:(count - 1) * 20000 + 40000])
    with pytest.raises(ValueError, match='2,5'):
        ns['chunk_waveform'](np.zeros(39999, np.float32))
    original = np.stack([np.zeros(40000), np.ones(40000)]).astype(np.float32)
    copy = original.copy()
    mono = ns['prepare_waveform'](original, 16000)
    np.testing.assert_array_equal(mono, np.full(40000, .5, np.float32))
    np.testing.assert_array_equal(original, copy)
    with pytest.raises(ValueError, match='kernel'):
        ns['prepare_waveform'](np.zeros((1, 600000), np.float32), 191999)
    chunk = ns['chunk_waveform'](mono)
    raw = np.stack([ns['legacy_mel'](part) for part in chunk])
    ref = {'array': raw, 'label': np.array([0]), 'file_id': np.array([8])}
    ns['validate_file_reference'](chunk, 0, ref, 8)
    with pytest.raises(ValueError, match='label'):
        ns['validate_file_reference'](chunk, 1, ref, 8)
    vector = ns['diagnostic_vector'](SimpleNamespace(avg_logprob=-.5, no_speech_prob=.1, compression_ratio=1.2))
    np.testing.assert_allclose(vector, [-.5, .1, 1.2])
    with pytest.raises(ValueError, match='finite'):
        ns['diagnostic_vector'](SimpleNamespace(avg_logprob=float('nan'), no_speech_prob=.1, compression_ratio=1))
    assert ns['cache_key'](mono, {'temperature': 0}) != ns['cache_key'](mono, {'temperature': 1})
    assert ns['cache_key'](mono, {'temperature': 0}) != ns['cache_key'](mono + 1, {'temperature': 0})


def test_cache_is_bound_to_configuration_and_chunk_count(tmp_path):
    ns = namespace()
    path = tmp_path / 'cache.json'
    row = {'avg_logprob': -.3, 'no_speech_prob': .2, 'compression_ratio': 1., 'text': 'unit fixture'}
    assert ns['load_cache'](path, 'first', 1) is None
    ns['save_cache'](path, 'first', [row])
    assert ns['load_cache'](path, 'first', 1) == [row]
    assert ns['load_cache'](path, 'second', 1) is None
    assert ns['load_cache'](path, 'first', 2) is None
    path.write_text('{broken', encoding='utf-8')
    assert ns['load_cache'](path, 'first', 1) is None


def test_finished_notebook_is_portable_unexecuted_and_has_evaluation_and_exports():
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    source = '\n'.join(''.join(c['source']) for c in notebook['cells'])
    for heading in ['I. Inisialisasi', 'II. Pra-Pemrosesan', 'III. Pelatihan', 'IV. Evaluasi', 'V. Ekspor']:
        assert heading in source
    for text in ['whisper.load_model', 'extract_split', 'fit_classifier', 'comparison.csv',
                 'predictions_file.csv', 'split_manifest.json', 'weight_hash', 'source_notebook_sha256']:
        assert text in source
    assert 'C:/Users/' not in source and 'C:\\Users\\' not in source
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            assert cell['execution_count'] is None and cell['outputs'] == []
            compile(''.join(cell['source']), '<cell>', 'exec')


def test_evaluation_and_export_run_without_eda(tmp_path, monkeypatch, capsys):
    # Data sintetis khusus uji integrasi, bukan hasil Whisper atau data laporan.
    import subprocess
    import sys
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, 'show', lambda: plt.close('all'))
    ns = namespace()
    counts = np.concatenate([np.full(55, 4), np.ones(85), np.full(62, 2), np.ones(78)]).astype(int)
    file_ids = np.repeat(np.arange(280), counts)
    labels = (file_ids >= 140).astype(int)
    values = np.column_stack([labels * 4 - 2, np.full(507, .1), np.full(507, 1.2)])
    chunk_indices = np.concatenate([np.arange(count) for count in counts])
    data = {'array': values, 'label': labels, 'file_id': file_ids, 'chunk_index': chunk_indices}
    classifier = ns['fit_classifier'](values, labels)
    ns.update({'features': {'test': data}, 'splits': {'test': data}, 'classifier': classifier,
               'OUTPUT_DIR': tmp_path / 'synthetic-export', 'best_t': .5,
               'configuration': {'synthetic_test_fixture': True}, 'SEED': 42,
               'SOURCE_NOTEBOOK_SHA256': 'synthetic-unit-test', 'weights_before': 'not-a-model',
               'MODEL_NAME': 'synthetic-unit-test',
               'weights_after': 'not-a-model', 'extraction_seconds': 0,
               'transcripts': [], 'EXPECTED_HASHES': {'test': 'synthetic-unit-test'},
               'subprocess': subprocess, 'sys': sys,
               'CNN_REFERENCE': {'threshold': .51, 'chunk': {'confusion_matrix': [[299, 6], [0, 202]],
                   'roc_auc': .9987}, 'file': {'confusion_matrix': [[136, 4], [0, 140]], 'roc_auc': .9971}}})
    ns['OUTPUT_DIR'].mkdir()
    for name in ['evaluate_run.py', 'export_run.py']:
        exec(compile((ROOT / 'scripts/cells' / name).read_text(encoding='utf-8'), name, 'exec'), ns)
    assert (ns['OUTPUT_DIR'] / 'comparison.csv').is_file()
    assert ns['comparison']['model'].str.contains('Whisper synthetic-unit-test').any()
    assert (ns['OUTPUT_DIR'] / 'confusion_matrix_file.png').stat().st_size > 0
    metadata = json.loads((ns['OUTPUT_DIR'] / 'meta.json').read_text(encoding='utf-8'))
    assert metadata['training_performed'] == {'cnn': False, 'whisper': False, 'logistic_regression': True}
    assert (tmp_path / 'whisper_comparison_results.zip').is_file()
    assert json.loads((ns['OUTPUT_DIR'] / 'run_status.json').read_text())['status'] == 'completed'
    import re
    assert re.search(r'accuracy\s+1\.00\s+507', capsys.readouterr().out)
