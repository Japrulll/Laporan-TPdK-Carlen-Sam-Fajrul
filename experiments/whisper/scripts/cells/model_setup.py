import importlib.metadata as package_metadata
import random
import torch
import whisper

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEVICE == 'cpu':
    print('PERINGATAN: CPU dipakai; ekstraksi penuh dapat memakan waktu lebih lama.')
model_cache = OUTPUT_DIR / 'model_cache'
model = whisper.load_model(MODEL_NAME, device=DEVICE, download_root=str(model_cache))
model.eval()
model.requires_grad_(False)
weights_before = weight_hash(model)
checkpoint = model_cache / f'{MODEL_NAME}.pt'
versions = {name: package_metadata.version(name) for name in [
    'openai-whisper', 'torch', 'torchaudio', 'librosa', 'numpy',
    'scikit-learn', 'datasets', 'soundfile']}
configuration = {
    'seed': SEED,
    'model_name': MODEL_NAME,
    'checkpoint_sha256': sha256_file(checkpoint),
    'weights_sha256': weights_before,
    'dataset_id': DATASET_ID,
    'dataset_revision': DATASET_REVISION,
    'feature_names': FEATURE_NAMES,
    'versions': versions,
    'preprocessing': {'sample_rate': 16000, 'chunk_samples': 40000,
                      'step_samples': 20000, 'max_chunks': 4, 'tail': 'discard',
                      'mono': 'mean_channels', 'decoder': 'SoundFile FLAC; parity mel diperiksa'},
    'device': DEVICE,
    'decoding': {'task': 'transcribe', 'language': 'en', 'temperature': TEMPERATURE,
                 'beam_size': BEAM_SIZE, 'best_of': BEST_OF, 'without_timestamps': True,
                 'prompt': None, 'prefix': None, 'fp16': DEVICE == 'cuda'},
}
print(json.dumps(configuration, indent=2))
print('Whisper beku:', not model.training, '| parameter membutuhkan gradient:',
      any(parameter.requires_grad for parameter in model.parameters()))
