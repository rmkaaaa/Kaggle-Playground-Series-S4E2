from pathlib import Path
import json
from hashlib import sha256
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier,
                              HistGradientBoostingClassifier)
from threadpoolctl import threadpool_limits

seed = 42
data = Path('data')
out = Path('output')
out.mkdir(exist_ok=True)
# %% Check the competition files | Проверка конкурсных файлов
target = 'NObeyesdad'
mode = 'S4E2'
files = ['train.csv', 'test.csv', 'sample_submission.csv']
train, test, sample = [pd.read_csv(data / name) for name in files]
assert train.shape == (20758, 18) and test.shape == (13840, 17)
assert train.id.is_unique and test.id.is_unique and sample.id.is_unique
assert not set(train.id) & set(test.id)
assert set(test.id) == set(sample.id) and list(sample.columns) == ['id', target]
assert set(train) == set(test) | {target} and target not in test
X = train.drop(columns=['id', target])
y = train[target]
assert not X.duplicated().any() and y.nunique() == 7
assert not train.isna().any().any() and not test.isna().any().any()
print(mode, train.shape, test.shape)
# %% Reserve one fifth of the labels | Откладываем пятую часть данных
dev, hold = train_test_split(np.arange(len(X)), test_size=0.2, stratify=y, random_state=seed)
folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X.iloc[dev], y.iloc[dev]))
print('Development', len(dev), 'Holdout', len(hold))
print(y.iloc[dev].value_counts())
# %% BMI across the seven classes | ИМТ по семи классам
labels = ['Insufficient_Weight', 'Normal_Weight', 'Overweight_Level_I', 'Overweight_Level_II',
          'Obesity_Type_I', 'Obesity_Type_II', 'Obesity_Type_III']
assert set(labels) == set(y)
assert X.Height.gt(0).all() and test.Height.gt(0).all()
X['BMI'] = X.Weight / X.Height**2
print(X.iloc[dev].groupby(y.iloc[dev]).BMI.quantile([.1, .5, .9]).unstack().loc[labels].round(2))
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.boxplot([X.iloc[dev].BMI[y.iloc[dev] == c] for c in labels], vert=False,
           labels=labels, showfliers=False, medianprops={'color':'#d65038'})
ax.set_xlabel('BMI')
fig.tight_layout()
plt.show()
# %% Define candidate features | Варианты признаков
raw = list(test.drop(columns='id'))
def metrics(actual, predicted):
    return accuracy_score(actual, predicted), f1_score(actual, predicted, average='macro')

primary, secondary = 'accuracy', 'macro_f1'
# %% Freeze the folds and record every attempt | Фиксируем разбиения и сохраняем все попытки
assert not set(dev) & set(hold)
assert np.array_equal(np.sort(np.concatenate([b for a, b in folds])), np.arange(len(dev)))
for a, b in folds:
    assert not set(dev[a]) & set(dev[b])
fingerprints = {f: sha256((data / f).read_bytes()).hexdigest() for f in files}
split_id = sha256(np.concatenate([hold] + [dev[b] for _, b in folds]).astype('<i8').tobytes()).hexdigest()
print('Split', split_id[:16])
history, models = [], {}

def trial(name, columns, estimator):
    cols = list(columns)
    cats = list(X[cols].select_dtypes(exclude='number'))
    nums = [c for c in cols if c not in cats]
    enc = ColumnTransformer([('numbers', StandardScaler(), nums),
                             ('categories', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cats)])
    pipe = make_pipeline(enc, estimator)
    models[name] = (pipe, cols)
    scores, predictions = [], np.empty(len(dev), dtype=y.to_numpy().dtype)
    for a, b in folds:
        fit_ids, val_ids = dev[a], dev[b]
        with threadpool_limits(limits=2):
            model = clone(pipe).fit(X.iloc[fit_ids][cols], y.iloc[fit_ids])
            predictions[b] = model.predict(X.iloc[val_ids][cols])
        scores.append(float(metrics(y.iloc[val_ids], predictions[b])[0]))
    value, other = metrics(y.iloc[dev], predictions)
    change = (value - history[-1][primary]) if history else 0.0
    history.append({'model':name, 'features':cols, 'estimator':str(estimator), primary:float(value), secondary:float(other),
                    'gain':float(change), 'folds':scores, 'sd':float(np.std(scores))})
    print(f'{name} | {primary} {value:.6f} | gain {change:+.6f} | {secondary} {other:.4f}')
    print('Folds', np.round(scores, 5))
# %% Majority class | Самый частый класс
trial('Majority', ['Weight'], DummyClassifier(strategy='most_frequent'))
# %% Two measurements | Только рост и вес
lr = LogisticRegression(max_iter=1500)
trial('Height + weight', ['Height','Weight'], lr)
# %% Add lifestyle and family history | Добавляем привычки и семейный анамнез
trial('Logistic', raw, lr)
# %% Add BMI | Добавляем ИМТ
full = raw + ['BMI']
trial('Logistic + BMI', full, lr)
# %% Limit tree depth | Ограничиваем глубину дерева
trial('Tree', full, DecisionTreeClassifier(max_depth=7, min_samples_leaf=12, random_state=seed))
# %% Average trees | Усредняем деревья
trial('Forest', full, RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                              n_jobs=2, random_state=seed))
# %% Boosting without BMI | Бустинг без ИМТ
boost = HistGradientBoostingClassifier(max_iter=110, learning_rate=0.08, max_leaf_nodes=15,
                                       l2_regularization=1, early_stopping=False, random_state=seed)
trial('Boost', raw, boost)
# %% Isolate the effect of BMI | Проверяем вклад ИМТ
trial('Boost + BMI', full, boost)
# %% Reduce tree size | Уменьшаем число листьев
# Previous settings / Предыдущие параметры
# max_leaf_nodes=15, max_iter=110, learning_rate=0.08
small = clone(boost).set_params(max_leaf_nodes=9, max_iter=155, learning_rate=0.06)
trial('Small leaves', raw, small)
# %% Compare all trials | Сравнение всех экспериментов
scores = pd.DataFrame(history).drop(columns=['folds', 'features', 'estimator']).set_index('model')
print(scores.round(6).to_string())
winner = (scores[primary]).idxmax()
print('Selected', winner)
fig, ax = plt.subplots(figsize=(8, 3.8))
colors = ['#d86338' if m == winner else '#22716e' for m in scores.index]
bars = ax.barh(scores.index, scores[primary] * 100, color=colors)
ax.bar_label(bars, fmt='%.2f', padding=4)
ax.invert_yaxis()
ax.set_xlabel(primary.upper() + ' (%)')
ax.margins(x=.15)
fig.tight_layout()
plt.show()
# %% Evaluate the selected model once | Проверяем выбранную модель на отложенных данных
pipe, columns = models[winner]
with threadpool_limits(limits=2):
    fitted = clone(pipe).fit(X.iloc[dev][columns], y.iloc[dev])
    predicted = fitted.predict(X.iloc[hold][columns])
actual = y.iloc[hold]
final = dict(zip((primary, secondary), map(float, metrics(actual, predicted))))
print('Holdout', len(hold), final)
# %% Inspect the most common class mix-ups | Частые ошибки между классами
cm = confusion_matrix(actual, predicted, labels=labels)
fig, ax = plt.subplots(figsize=(7, 5))
ax.imshow(cm, cmap='BuGn')
short = ['Under', 'Normal', 'Over I', 'Over II', 'Obese I', 'Obese II', 'Obese III']
ax.set(xticks=range(7), yticks=range(7), xticklabels=short, yticklabels=short,
       xlabel='Predicted', ylabel='Observed')
ax.tick_params(axis='x', rotation=35)
for i, j in np.ndindex(cm.shape):
    ax.text(j, i, cm[i,j], ha='center', va='center', color='white' if cm[i,j] > cm.max()/2 else 'black')
fig.tight_layout()
plt.show()
pairs = np.triu(cm + cm.T, k=1)
i, j = np.unravel_index(pairs.argmax(), pairs.shape)
print(labels[i], labels[j], pairs[i, j], 'of', cm.sum()-cm.trace(), 'errors')
summary = pd.DataFrame(cm, index=labels, columns=labels)
# %% Prepare unseen rows | Подготовка тестовых строк
future = test.drop(columns='id').copy()
future['BMI'] = future.Weight / future.Height**2
# %% Export and verify predictions | Сохранение и проверка прогнозов
with threadpool_limits(limits=2):
    submission_model = clone(pipe).fit(X[columns], y)
    values = submission_model.predict(future[columns])
result = pd.DataFrame({'id':test.id, target:values})
result = sample[['id']].merge(result, on='id', validate='one_to_one')
assert result.id.equals(sample.id) and result.columns.equals(sample.columns)
assert not result.isna().any().any() and set(result[target]) <= set(y)
result.to_csv(out / 'submission.csv', index=False)
print(len(result), 'predictions checked')
# %% Save the experiment log | Сохранение журнала экспериментов
report = dict(source=mode, inputs=fingerprints, split=split_id, development=len(dev),
              holdout=len(hold), trials=history, selected=winner, final=final,
              errors=json.loads(summary.to_json(orient='index')))
payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
run_id = sha256(payload.encode()).hexdigest()[:12]
(out / f'run-{run_id}.json').write_text(payload + '\n', encoding='utf-8')
print('Run', run_id)
