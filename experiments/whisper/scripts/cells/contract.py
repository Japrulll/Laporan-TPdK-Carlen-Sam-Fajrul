import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

CLASSES = ['real', 'fake']
FEATURE_NAMES = ['avg_logprob', 'no_speech_prob', 'compression_ratio']


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def ordered_file_ids(file_ids):
    return list(dict.fromkeys(int(value) for value in file_ids))


def load_splits(input_dir, expected_hashes):
    splits = {}
    for name in ('train', 'val', 'test'):
        path = Path(input_dir) / f'{name}.npz'
        if not path.is_file():
            raise FileNotFoundError(f'Input asli tidak ditemukan: {path}')
        if sha256_file(path) != expected_hashes[name]:
            raise ValueError(f'SHA-256 {name}.npz tidak cocok dengan keluaran CNN asli.')
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in ('array', 'label', 'file_id')}
        size = len(data['label'])
        if data['array'].shape != (size, 128, 157) or size == 0:
            raise ValueError(f'Bentuk fitur CNN {name} tidak sesuai.')
        if data['label'].shape != (size,) or data['file_id'].shape != (size,):
            raise ValueError(f'Bentuk label/file_id {name} tidak sesuai.')
        if not np.isfinite(data['array']).all():
            raise ValueError(f'Fitur {name} tidak finite.')
        if data['label'].dtype.kind not in 'iu' or data['file_id'].dtype.kind not in 'iu':
            raise ValueError(f'Label/file_id {name} harus integer.')
        if not np.isin(data['label'], [0, 1]).all() or (data['file_id'] < 0).any():
            raise ValueError(f'Label/file_id {name} tidak sah.')
        for file_id in ordered_file_ids(data['file_id']):
            positions = np.flatnonzero(data['file_id'] == file_id)
            if len(positions) > 4 or not np.all(np.diff(positions) == 1):
                raise ValueError('Urutan/jumlah chunk file tidak cocok dengan notebook lama.')
            if len(np.unique(data['label'][positions])) != 1:
                raise ValueError('Satu file mempunyai label yang tidak konsisten.')
        splits[name] = data
    for left, right in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        if set(splits[left]['file_id']) & set(splits[right]['file_id']):
            raise ValueError(f'Ada irisan file_id antara {left} dan {right}.')
    return splits


def find_input_dir(explicit_dir, expected_hashes):
    if explicit_dir is not None:
        return Path(explicit_dir)
    candidates = []
    for path in Path('/kaggle/input').rglob('train.npz'):
        parent = path.parent
        if all((parent / f'{name}.npz').is_file() for name in expected_hashes):
            if all(sha256_file(parent / f'{name}.npz') == value
                   for name, value in expected_hashes.items()):
                candidates.append(parent)
    if len(candidates) != 1:
        raise FileNotFoundError(
            'Tambahkan input keluaran CNN asli (train.npz, val.npz, test.npz), '
            'atau isi INPUT_DIR. Ditemukan ' + str(len(candidates)) + ' folder yang cocok.'
        )
    return candidates[0]
