def load_cache(path, fingerprint, expected_count):
    from types import SimpleNamespace
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if data['fingerprint'] != fingerprint or len(data['records']) != expected_count:
            return None
        for row in data['records']:
            diagnostic_vector(SimpleNamespace(**row))
            if not isinstance(row['text'], str):
                return None
        return data['records']
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def save_cache(path, fingerprint, records):
    import uuid
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps({'fingerprint': fingerprint, 'records': records},
                                   ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def extract_split(dataset, reference, model, configuration, cache_dir):
    from tqdm.auto import tqdm
    features, labels, file_ids, chunk_indices, transcripts = [], [], [], [], []
    for file_id in tqdm(ordered_file_ids(reference['file_id']), desc='Ekstraksi Whisper'):
        channels, rate, label = read_audio(dataset, file_id)
        waveform = prepare_waveform(channels, rate)
        chunks = chunk_waveform(waveform)
        validate_file_reference(chunks, label, reference, file_id)
        fingerprint = cache_key(waveform, configuration)
        cache_path = Path(cache_dir) / f'{file_id}_{fingerprint}.json'
        records = load_cache(cache_path, fingerprint, len(chunks))
        if records is None:
            records = [decode_chunk(model, chunk, configuration['decoding'])[1] for chunk in chunks]
            save_cache(cache_path, fingerprint, records)
        for index, row in enumerate(records):
            features.append([row[name] for name in FEATURE_NAMES])
            labels.append(label)
            file_ids.append(file_id)
            chunk_indices.append(index)
            transcripts.append({'file_id': file_id, 'chunk_index': index,
                                'start_seconds': index * 1.25, 'end_seconds': index * 1.25 + 2.5, **row})
    result = {'array': require_features(features), 'label': np.asarray(labels, dtype=np.int64),
              'file_id': np.asarray(file_ids, dtype=np.int64),
              'chunk_index': np.asarray(chunk_indices, dtype=np.int64)}
    if not np.array_equal(result['label'], reference['label']) or not np.array_equal(result['file_id'], reference['file_id']):
        raise ValueError('Urutan hasil ekstraksi tidak sama dengan split CNN; evaluasi dihentikan.')
    return result, transcripts
