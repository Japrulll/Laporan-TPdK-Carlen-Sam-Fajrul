from time import perf_counter

started = perf_counter()
features = {}
transcripts = []
for name in ('train', 'val', 'test'):
    features[name], records = extract_split(ds, splits[name], model, configuration, OUTPUT_DIR / 'cache')
    transcripts.extend({'split': name, **row} for row in records)
    np.savez_compressed(OUTPUT_DIR / f'features_{name}.npz', **features[name])
    print(name, features[name]['array'].shape, np.bincount(features[name]['label']))
weights_after = weight_hash(model)
if weights_after != weights_before:
    raise RuntimeError('Bobot Whisper berubah; hasil tidak boleh dievaluasi sebagai model beku.')
classifier = fit_classifier(features['train']['array'], features['train']['label'])
pv = fake_probabilities(classifier, features['val']['array'])
best_t = select_threshold(features['val']['label'], pv)
extraction_seconds = perf_counter() - started
print('Threshold dari validation:', best_t)
print('Whisper tidak dilatih; classifier Logistic Regression selesai dilatih.')
print('Waktu ekstraksi + classifier (detik):', extraction_seconds)
