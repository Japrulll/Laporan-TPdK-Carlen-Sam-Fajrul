if RUN_EDA:
    import matplotlib.pyplot as plt
    import librosa.display
    from IPython.display import Audio as Hear, display
    from tqdm.auto import tqdm
    import pandas as pd

    statistics = []
    for index in tqdm(range(len(ds)), desc='Statistik durasi/sample rate'):
        channels, rate, label = read_audio(ds, index)
        statistics.append({'file_id': index, 'duration': channels.shape[1] / rate,
                           'sample_rate': rate, 'label': CLASSES[label]})
    statistics = pd.DataFrame(statistics)
    print('Audio Duration Statistics')
    display(statistics[['duration', 'sample_rate']].agg(['mean', 'min', 'max']))
    for index in [0, len(ds) - 1]:
        channels, rate, label = read_audio(ds, index)
        print(f'Audio ke-{index} -> {CLASSES[label]}')
        display(Hear(data=channels.squeeze() if len(channels) == 1 else channels, rate=rate))
        waveform = prepare_waveform(channels, rate)
        plt.figure(figsize=(12, 3))
        librosa.display.waveshow(waveform, sr=16000)
        plt.title(f'Audio ke-{index} -> {CLASSES[label]}')
        plt.show()
        chunks = chunk_waveform(waveform)
        for chunk_index, chunk in enumerate(chunks):
            fig, axes = plt.subplots(1, 2, figsize=(10, 2.5))
            librosa.display.waveshow(chunk, sr=16000, ax=axes[0])
            image = librosa.display.specshow(legacy_mel(chunk), sr=16000, hop_length=256,
                                             x_axis='time', y_axis='mel', fmax=8000, ax=axes[1])
            axes[0].set_title(f'File {index}, chunk {chunk_index}')
            axes[1].set_title('Mel CNN untuk EDA, bukan input Whisper')
            fig.colorbar(image, ax=axes[1], format='%2.0f dB')
            plt.tight_layout()
            plt.show()
else:
    print('EDA dilewati; split, pemeriksaan audio, dan evaluasi tidak dilewati.')
