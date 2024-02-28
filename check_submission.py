from pathlib import Path
import pandas as pd


def validate(result, sample, test_ids, classes):
    if not result.columns.equals(sample.columns) or result.shape != sample.shape:
        raise ValueError('Unexpected submission shape or columns')
    if not result.id.is_unique or not result.id.equals(sample.id):
        raise ValueError('Duplicate, missing or reordered IDs')
    if set(result.id) != set(test_ids):
        raise ValueError('Test IDs do not match the template')
    if not result.NObeyesdad.isin(classes).all():
        raise ValueError('Invalid class label')


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    predicted = pd.read_csv(root / 'output/submission.csv')
    validate(predicted, pd.read_csv(root / 'data/sample_submission.csv'),
             pd.read_csv(root / 'data/test.csv').id,
             pd.read_csv(root / 'data/train.csv').NObeyesdad.unique())
    print(len(predicted), 'predictions checked')
