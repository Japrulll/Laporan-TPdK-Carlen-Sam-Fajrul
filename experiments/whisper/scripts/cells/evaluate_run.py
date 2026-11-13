import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

pt = fake_probabilities(classifier, features['test']['array'])
result = evaluate_predictions(features['test']['label'], pt, features['test']['file_id'], best_t)
comparison_rows = []
whisper_name = f'Whisper {MODEL_NAME} beku + diagnostik transkripsi + Logistic Regression'
for level in ('chunk', 'file'):
    current = result[level]
    reference = cnn_reference_metrics(CNN_REFERENCE[level]['confusion_matrix'], CNN_REFERENCE[level]['roc_auc'])
    if current['count'] != reference['count']:
        raise ValueError('Denominator Whisper/CNN berbeda; perbandingan dihentikan.')
    print('== TEST PER', level.upper(), '==')
    print(classification_report(current['label'], current['prediction'],
                                labels=[0, 1], target_names=CLASSES, zero_division=0))
    print(np.array(current['confusion_matrix']))
    print('ROC-AUC:', current['roc_auc'])
    for name, metrics, threshold, origin in [
        ('CNN lama', reference, CNN_REFERENCE['threshold'], 'Notebook lama; reproduksi lokal model beku'),
        (whisper_name, current, best_t, 'Run notebook ini')]:
        comparison_rows.append({'model': name, 'level': level, 'count': metrics['count'],
                                **{key: metrics[key] for key in ['accuracy', 'precision_fake', 'recall_fake', 'f1_fake', 'roc_auc']},
                                'threshold': threshold, 'origin': origin})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    matrices = [np.array(reference['confusion_matrix']), np.array(current['confusion_matrix'])]
    maximum = max(matrix.max() for matrix in matrices)
    for ax, title, matrix in zip(axes, ['CNN lama', 'Whisper + LR'], matrices):
        ax.imshow(matrix, cmap='Blues', vmin=0, vmax=maximum)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=CLASSES, yticklabels=CLASSES,
               xlabel='Prediksi', ylabel='Aktual', title=f'{title}: per {level}')
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                        color='white' if matrix[i, j] > maximum / 2 else 'black')
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / f'confusion_matrix_{level}.png', dpi=180)
    plt.show()
comparison = pd.DataFrame(comparison_rows)
print('Semua metrik tabel dalam skala 0–1; bukan persentase.')
display(comparison)
print('Baseline eksploratif pada split yang sama; tidak membuktikan generalisasi speaker/sumber baru.')
