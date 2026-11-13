import io


def read_audio(dataset, file_id):
    import soundfile as sf
    row = dataset[int(file_id)]
    audio = row['audio']
    source = io.BytesIO(audio['bytes']) if audio.get('bytes') is not None else audio['path']
    values, rate = sf.read(source, dtype='float32', always_2d=True)
    return values.T.copy(), int(rate), int(row['label'])


def prepare_waveform(channels, sample_rate):
    import torch
    import torchaudio
    channels = np.asarray(channels, dtype=np.float32)
    if channels.ndim != 2 or not channels.size or not np.isfinite(channels).all():
        raise ValueError('Waveform harus finite dengan bentuk kanal x sampel.')
    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError('Sample rate tidak sah.')
    # Anggaran operasional kernel; algoritma resampling notebook tetap sama.
    gcd = math.gcd(sample_rate, 16000)
    orig, new = sample_rate // gcd, 16000 // gcd
    width = math.ceil(6 * orig / (min(orig, new) * .99))
    if sample_rate != 16000 and new * (2 * width + orig) * 8 > 64 * 1024 * 1024:
        raise ValueError('Estimasi kernel resampling melebihi anggaran 64 MiB.')
    waveform = torch.from_numpy(channels.copy()).mean(0, keepdim=True)
    if sample_rate != 16000:
        waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
    return waveform.squeeze(0).numpy().astype(np.float32, copy=False)


def chunk_waveform(waveform):
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim != 1 or not np.isfinite(waveform).all():
        raise ValueError('Waveform mono harus finite.')
    count = min((len(waveform) - 40000) // 20000 + 1, 4)
    if count < 1:
        raise ValueError('Audio kurang dari 2,5 detik; split tidak boleh berubah diam-diam.')
    return np.stack([waveform[i * 20000:i * 20000 + 40000] for i in range(count)])


def legacy_mel(chunk):
    import librosa
    mel = librosa.feature.melspectrogram(y=chunk, sr=16000, n_fft=1024,
                                         hop_length=256, n_mels=128, fmax=8000)
    return librosa.power_to_db(mel, ref=1.0, top_db=80).astype(np.float32)


def validate_file_reference(chunks, label, reference, file_id):
    positions = np.flatnonzero(reference['file_id'] == file_id)
    if len(positions) != len(chunks):
        raise ValueError(f'Jumlah chunk file {file_id} tidak cocok dengan CNN.')
    if not np.all(reference['label'][positions] == label):
        raise ValueError(f'label file {file_id} tidak cocok dengan CNN.')
    raw = np.stack([legacy_mel(chunk) for chunk in chunks])
    if not np.allclose(raw, reference['array'][positions], rtol=1e-5, atol=1e-5):
        difference = float(np.max(np.abs(raw - reference['array'][positions])))
        raise ValueError(f'Audio/urutan file {file_id} tidak cocok; selisih mel maksimum {difference}.')


def diagnostic_vector(result):
    values = np.array([getattr(result, name) for name in FEATURE_NAMES], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('Diagnostik Whisper tidak finite; file tidak boleh dilewati.')
    if not 0 <= values[1] <= 1 or values[2] < 0:
        raise ValueError('Rentang diagnostik Whisper tidak sah.')
    return values


def cache_key(waveform, configuration):
    digest = hashlib.sha256(json.dumps(configuration, sort_keys=True, allow_nan=False).encode())
    digest.update(np.asarray(waveform, dtype='<f4').tobytes())
    return digest.hexdigest()


def weight_hash(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def decode_chunk(model, chunk, decoding):
    import torch
    import whisper
    model.eval()
    options = whisper.DecodingOptions(**decoding)
    with torch.inference_mode():
        audio = whisper.pad_or_trim(np.asarray(chunk, dtype=np.float32))
        mel = whisper.log_mel_spectrogram(audio, n_mels=model.dims.n_mels).to(model.device)
        result = whisper.decode(model, mel, options)
    features = diagnostic_vector(result)
    record = {name: float(value) for name, value in zip(FEATURE_NAMES, features)}
    record['text'] = result.text
    return features, record
