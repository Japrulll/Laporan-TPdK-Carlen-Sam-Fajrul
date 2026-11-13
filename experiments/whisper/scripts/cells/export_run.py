import datetime
import joblib
import platform
import zipfile
from IPython.display import FileLink, display

joblib.dump(classifier, OUTPUT_DIR / 'whisper_classifier.joblib')
metadata = {
    **configuration, 'classes': CLASSES, 'threshold': best_t, 'threshold_operator': '>',
    'seed': SEED, 'source_notebook_sha256': SOURCE_NOTEBOOK_SHA256,
    'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'python': platform.python_version(), 'platform': platform.platform(),
    'classifier': classifier.named_steps['classifier'].get_params(),
    'scaler_mean': classifier.named_steps['scale'].mean_.tolist(),
    'scaler_scale': classifier.named_steps['scale'].scale_.tolist(),
    'classifier_coef': classifier.named_steps['classifier'].coef_.tolist(),
    'classifier_intercept': classifier.named_steps['classifier'].intercept_.tolist(),
    'weights_unchanged': weights_before == weights_after,
    'training_performed': {'whisper': False, 'cnn': False, 'logistic_regression': True},
    'extraction_and_classifier_seconds': extraction_seconds,
    'limitations': ['Hanya maksimal 4 chunk awal, cakupan hingga 6,25 detik.',
                    'Diagnostik ASR bukan probabilitas deepfake; classifier tambahan digunakan.',
                    'Tidak menguji speaker/sumber independen atau generalisasi bahasa Indonesia.',
                    'Hasil CNN bersumber dari notebook lama, bukan training ulang dalam run ini.'],
}
manifest = {name: {'npz_sha256': EXPECTED_HASHES[name],
                    'file_ids': ordered_file_ids(splits[name]['file_id']),
                    'file_count': len(np.unique(splits[name]['file_id'])),
                    'chunk_count': len(splits[name]['label'])} for name in splits}
for filename, payload in [('meta.json', metadata), ('split_manifest.json', manifest),
                          ('metrics.json', result), ('cnn_reference.json', CNN_REFERENCE)]:
    (OUTPUT_DIR / filename).write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
with (OUTPUT_DIR / 'transcriptions.jsonl').open('w', encoding='utf-8') as stream:
    for record in transcripts:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
pd.DataFrame({'file_id': features['test']['file_id'], 'chunk_index': features['test']['chunk_index'],
              'label': features['test']['label'], 'score_fake': pt,
              'prediction': result['chunk']['prediction']}).to_csv(OUTPUT_DIR / 'predictions_chunk.csv', index=False)
pd.DataFrame({key: result['file'][key] for key in ['file_id', 'label', 'score_fake', 'prediction']}).to_csv(
    OUTPUT_DIR / 'predictions_file.csv', index=False)
comparison.to_csv(OUTPUT_DIR / 'comparison.csv', index=False)
header = '| ' + ' | '.join(comparison.columns) + ' |'
separator = '| ' + ' | '.join(['---'] * len(comparison.columns)) + ' |'
rows = ['| ' + ' | '.join(f'{value:.6f}' if isinstance(value, float) else str(value)
                           for value in row) + ' |' for row in comparison.itertuples(index=False, name=None)]
(OUTPUT_DIR / 'comparison.md').write_text('\n'.join([header, separator, *rows]) + '\n', encoding='utf-8')
freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
(OUTPUT_DIR / 'environment.txt').write_text(freeze, encoding='utf-8')
(OUTPUT_DIR / 'run_status.json').write_text(json.dumps({'status': 'completed',
    'weights_unchanged': True, 'source_notebook_sha256': SOURCE_NOTEBOOK_SHA256}), encoding='utf-8')
# Arsip hasil tidak memasukkan bobot pretrained/cache agar tetap ringan.
archive_path = OUTPUT_DIR.parent / 'whisper_comparison_results.zip'
temporary_archive = archive_path.with_suffix('.tmp.zip')
with zipfile.ZipFile(temporary_archive, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(OUTPUT_DIR.iterdir()):
        if path.is_file():
            archive.write(path, arcname=path.name)
os.replace(temporary_archive, archive_path)
print('Hasil siap di:', OUTPUT_DIR)
print('Joblib hanya boleh dimuat dari artefak sendiri/tepercaya.')
display(FileLink(str(archive_path)))
