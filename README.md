# Multi-Class Prediction of Obesity Risk

[Kaggle · Playground Series S4E2](https://www.kaggle.com/competitions/playground-series-s4e2) · [Notebook](obesity.ipynb)

Which features distinguish adjacent weight classes? Nine experiments compare seven-class predictions using the same five validation folds. All scores are local.

Какие признаки помогают различить соседние весовые категории? В девяти экспериментах сравниваю прогнозы семи классов на одних и тех же пяти фолдах. Все оценки получены локально.

## Holdout / Отложенная выборка

**Boost · 90.848% accuracy · 0.89851 macro F1**

The model classified 3,772 of 4,152 rows correctly. Confusion between `Overweight_Level_I` and `Overweight_Level_II` accounts for 108 of the 380 errors. This is a local benchmark on competition data. No Kaggle submission was made.

Модель верно определила класс для 3772 из 4152 строк. Из 380 ошибок на пару `Overweight_Level_I` и `Overweight_Level_II` приходится 108. Это локальная оценка на данных соревнования. Прогнозы на Kaggle не отправлялись.

## Experiments / Эксперименты

| Model | OOF accuracy | Δ pp | Macro F1 | Fold SD (pp) |
|---|---:|---:|---:|---:|
| Majority | 19.493% | — | 0.04661 | 0.013 |
| Height + weight | 80.194% | +60.701 | 0.78912 | 0.320 |
| Logistic | 85.951% | +5.757 | 0.84373 | 0.501 |
| Logistic + BMI | 86.348% | +0.397 | 0.84839 | 0.446 |
| Tree | 86.095% | -0.253 | 0.84692 | 0.610 |
| Forest | 89.811% | +3.716 | 0.88695 | 0.672 |
| **Boost** | 90.515% | +0.705 | 0.89486 | 0.462 |
| Boost + BMI | 90.293% | -0.223 | 0.89231 | 0.628 |
| Small leaves | 90.509% | +0.217 | 0.89474 | 0.402 |

The same 16,606 rows and five stratified folds were used throughout. Each row was scored once per trial by a model trained on the other folds. Δ compares consecutive trials in percentage points. Fold SD describes variation across folds. Preprocessing was fitted on each training fold. IDs were excluded.

Во всех экспериментах использованы одни и те же 16 606 строк и пять стратифицированных фолдов. У каждой строки один прогноз на проверочном фолде. Δ показывает разницу с предыдущей попыткой в процентных пунктах, SD — разброс по фолдам. Кодирование и масштабирование обучались внутри фолда. Идентификаторы исключены.

BMI improved logistic regression by 0.397 pp. For boosting, adding the same feature reduced accuracy by 0.223 pp. The last trial changed three settings together, so its effect cannot be attributed to tree size alone.

Добавление ИМТ улучшило логистическую регрессию на 0.397 п. п. У бустинга тот же признак снизил точность на 0.223 п. п. В последнем эксперименте одновременно менялись число листьев, темп обучения и число итераций. Их отдельный вклад по этому сравнению определить нельзя.

[Experiment log / Журнал](results/trials.json) · [Split, checksums and confusion matrix / Разбиение, контрольные суммы и матрица ошибок](results/reference.json)

## Run / Запуск

Use Python 3.12. Unzip the [Kaggle files](https://www.kaggle.com/competitions/playground-series-s4e2/data) into `data/` so it contains `train.csv`, `test.csv` and `sample_submission.csv` directly. From the project root run the commands below. Alternatively, use the notebook in the same environment instead of running `train.py`.

Нужен Python 3.12. Положи три CSV из архива Kaggle непосредственно в папку `data/`. Из корня проекта выполни команды ниже. Вместо `train.py` можно запустить все ячейки ноутбука в том же окружении.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
python -m unittest -v
MPLBACKEND=Agg python train.py
python check_submission.py
```

The selected model is retrained on all 20,758 labels only after evaluation. The script writes 13,840 predictions to `output/submission.csv`. Each distinct report gets its own `output/run-*.json` file. The reference report stays unchanged.

После итоговой проверки выбранная модель обучается на всех 20 758 размеченных строках. В `output/submission.csv` сохраняются 13 840 прогнозов в порядке шаблона. Для каждого отличающегося отчёта создаётся отдельный `output/run-*.json`. Эталонные результаты в `results/` сохраняются.

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
