import importlib.metadata as package_metadata
import importlib.util
import subprocess
import sys

# Pertahankan stack CUDA torch/torchaudio bawaan Kaggle; jangan upgrade keduanya.
requirements = {'whisper': 'openai-whisper==20250625', 'datasets': 'datasets',
                'soundfile': 'soundfile', 'librosa': 'librosa==0.11.0',
                'sklearn': 'scikit-learn', 'pandas': 'pandas',
                'matplotlib': 'matplotlib', 'joblib': 'joblib', 'tqdm': 'tqdm'}
to_install = [value for module, value in requirements.items()
              if importlib.util.find_spec(module) is None]
for distribution, required in [('openai-whisper', '20250625'), ('librosa', '0.11.0')]:
    try:
        if package_metadata.version(distribution) != required:
            to_install.append(f'{distribution}=={required}')
    except package_metadata.PackageNotFoundError:
        pass
if to_install:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', *sorted(set(to_install))])
try:
    import torch
    import torchaudio
except (ImportError, OSError) as error:
    raise RuntimeError('torch/torchaudio Kaggle tidak kompatibel; gunakan pasangan versi bawaan yang cocok.') from error
print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())
print('Whisper:', package_metadata.version('openai-whisper'))
