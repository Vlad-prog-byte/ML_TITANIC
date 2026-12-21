### Цель:  Подбор гиперпараметров для модели Catboost

### Предобработка данных:
- Обычная предобработка данных(заполнение пропусков, преобразование колонок)
- Категориальные признаки изменять не надо(не надо испольщовать  OneHotEncoder), тк модель умеет работать с ними

### Подбор параметров

0) Baseline. Начнем с гиперпараметров по умолчанию

```python
    cat_boost = CatBoostClassifier(random_state=42, verbose=False)
    cat_boost_pipeline = make_pipeline(common_preprocessing, cat_boost)
    params_grid = [
        {
            'catboostclassifier__cat_features': [['Sex', 'Cabin', 'Embarked']]
        }
    ]
    grid_search_cv = GridSearchCV(
        estimator=cat_boost_pipeline,
        param_grid=params_grid,
        cv=StratifiedKFold(random_state=42, shuffle=True, n_splits=5),
    )
```

| cat_features   |   mean_test_score |   std_test_score |   mean_train_score |   std_train_score |
|:-----------------------------------------|------------------:|-----------------:|-------------------:|------------------:|
| ['Sex', 'Cabin', 'Embarked']             |          0.836125 |        0.0237664 |           0.869526 |        0.00644808 |

- Лучший результат 0.836125

1) Теперь начнем подбирать гиперпараметры
* Результаты подбора гиперпараметров сохранил в results_1.cdv

```python
    {
        'catboostclassifier__num_trees': [100, 200, 500, 1000],
        'catboostclassifier__eta': [0.1, 0.5, 0.7],
        'catboostclassifier__reg_lambda': [3.0, 10, 20, 30 ,40,],
        'catboostclassifier__max_depth': [4, 8, 10, 16],
        'catboostclassifier__grow_policy': ['Lossguide'],
        'catboostclassifier__num_leaves': [1, 7, 10, 15, 20, 25, 31],
        'catboostclassifier__cat_features': [['Sex', 'Cabin', 'Embarked']]
    }
```
|   reg_lambda |   num_trees |   num_leaves |   max_depth | grow_policy   |   eta | cat_features                 |   mean_test_score |   std_test_score |   rank_test_score |   mean_train_score |   std_train_score |
|-------------:|------------:|-------------:|------------:|:--------------|------:|:-----------------------------|------------------:|-----------------:|------------------:|-------------------:|------------------:|
|           40 |         200 |           10 |          10 | Lossguide     |   0.7 | ['Sex', 'Cabin', 'Embarked'] |          0.836137 |       0.0192797  |                 1 |           0.944723 |       0.00594285  |
|           10 |        1000 |           31 |          16 | Lossguide     |   0.7 | ['Sex', 'Cabin', 'Embarked'] |          0.83163  |       0.0257354  |                 2 |           0.980077 |       0.00465134  |
|           30 |         500 |           25 |           4 | Lossguide     |   0.7 | ['Sex', 'Cabin', 'Embarked'] |          0.831624 |       0.0264915  |                 3 |           0.970818 |       0.00314215  |
|           30 |         500 |           25 |           8 | Lossguide     |   0.5 | ['Sex', 'Cabin', 'Embarked'] |          0.828259 |       0.0233405  |                 4 |           0.976149 |       0.00281689  |
|           10 |        1000 |           31 |           4 | Lossguide     |   0.7 | ['Sex', 'Cabin', 'Embarked'] |          0.826018 |       0.0259838  |                 5 |           0.975308 |       0.00169879  |
|           20 |        1000 |           31 |          16 | Lossguide     |   0.5 | ['Sex', 'Cabin', 'Embarked'] |          0.824895 |       0.0245937  |                 6 |           0.978955 |       0.00344417  |
|            3 |        1000 |           10 |           4 | Lossguide     |   0.7 | ['Sex', 'Cabin', 'Embarked'] |          0.824889 |       0.0258775  |                 7 |           0.975588 |       0.00229146  |
|           30 |         100 |            1 |          10 | Lossguide     |   0.7 | ['Sex', 'Cabin', 'Embarked'] |          0.616163 |       0.00232492 |                 8 |           0.616162 |       0.000580822 |
|           40 |         200 |            1 |          16 | Lossguide     |   0.7 | ['Sex', 'Cabin', 'Embarked'] |          0.616163 |       0.00232492 |                 8 |           0.616162 |       0.000580822 |
|           10 |         500 |            1 |           4 | Lossguide     |   0.5 | ['Sex', 'Cabin', 'Embarked'] |          0.616163 |       0.00232492 |                 8 |           0.616162 |       0.000580822 |

* После просмотра таблицы с результатами можно предположить, что eta находится около 0.5 и 0.7, num_trees  стремится вверх. Попробуем сузить поиск в этих местах.
- На данный момент лучший результат равен 0.836137. Обошли baseline совсем немного всего лишь на 0.00001

2) Пробуем еще раз

```python
    {
        'catboostclassifier__num_trees': [400, 500, 800, 1000],
        'catboostclassifier__eta': [0.4, 0.5, 0.6, 0.7, 0.8],
        'catboostclassifier__reg_lambda': [3.0, 10, 20, 30 ,40,],
        'catboostclassifier__max_depth': [4, 8, 10, 16],
        'catboostclassifier__grow_policy': ['Lossguide'],
        'catboostclassifier__num_leaves': [1, 7, 10, 15, 20, 25, 31],
        'catboostclassifier__cat_features': [['Sex', 'Cabin', 'Embarked']]
    }
```

|   reg_lambda |   num_trees |   num_leaves |   max_depth | grow_policy   |   eta | cat_features                 |   mean_test_score |   std_test_score |   rank_test_score |   mean_train_score |   std_train_score |
|-------------:|------------:|-------------:|------------:|:--------------|------:|:-----------------------------|------------------:|-----------------:|------------------:|-------------------:|------------------:|
|           30 |         500 |           31 |           4 | Lossguide     |   0.7 | ['Sex', 'Cabin', 'Embarked'] |          0.831624 |       0.0264915  |                 1 |           0.970818 |       0.00314215  |
|           40 |         800 |           31 |          10 | Lossguide     |   0.4 | ['Sex', 'Cabin', 'Embarked'] |          0.8305   |       0.0284291  |                 2 |           0.975588 |       0.00315781  |
|           10 |         800 |           31 |          10 | Lossguide     |   0.7 | ['Sex', 'Cabin', 'Embarked'] |          0.829377 |       0.0204875  |                 3 |           0.980078 |       0.00186923  |
|           30 |        1000 |           15 |           8 | Lossguide     |   0.8 | ['Sex', 'Cabin', 'Embarked'] |          0.824889 |       0.0248827  |                 4 |           0.976711 |       0.00289672  |
|            3 |         500 |           20 |          10 | Lossguide     |   0.4 | ['Sex', 'Cabin', 'Embarked'] |          0.824882 |       0.0256622  |                 5 |           0.9812   |       0.00327826  |
|           10 |         800 |           10 |          16 | Lossguide     |   0.7 | ['Sex', 'Cabin', 'Embarked'] |          0.82153  |       0.0224337  |                 6 |           0.978395 |       0.00227741  |
|           30 |         400 |           10 |           8 | Lossguide     |   0.8 | ['Sex', 'Cabin', 'Embarked'] |          0.820394 |       0.0187217  |                 7 |           0.969695 |       0.00340801  |
|            3 |         500 |           20 |           4 | Lossguide     |   0.4 | ['Sex', 'Cabin', 'Embarked'] |          0.8159   |       0.0256918  |                 8 |           0.976991 |       0.00261181  |
|           30 |         400 |            1 |           8 | Lossguide     |   0.4 | ['Sex', 'Cabin', 'Embarked'] |          0.616163 |       0.00232492 |                 9 |           0.616162 |       0.000580822 |
|           20 |        1000 |            1 |          10 | Lossguide     |   0.6 | ['Sex', 'Cabin', 'Embarked'] |          0.616163 |       0.00232492 |                 9 |           0.616162 |       0.000580822 |

* Мне кажется, что я взял слишком большое количество деревья и большую глубину. Уменьшим эти параметры, пусть будут примерно, как в random forest

3) Изменяем гиперпараметры

* Результаты созраним в results.csv

```python
    {
        'catboostclassifier__num_trees': [33, 88, 100, 120, 150],
        'catboostclassifier__eta': [0.4, 0.5, 0.6, 0.7, 0.8],
        'catboostclassifier__reg_lambda': [3.0, 10, 20, 30 ,40,],
        'catboostclassifier__max_depth': [2, 4, 5, 7, 8],
        'catboostclassifier__grow_policy': ['Lossguide'],
        'catboostclassifier__num_leaves': [1, 7, 10, 15, 20, 25, 31],
        'catboostclassifier__cat_features': [['Sex', 'Cabin', 'Embarked']]
    }
```

* Ну красота, уменьшив количество деревьем и гулбину, разница между  train и test уменьшиась и увеличились сами показатели


|   reg_lambda |   num_trees |   num_leaves |   max_depth | grow_policy   |   eta | cat_features                 |   mean_test_score |   std_test_score |   rank_test_score |   mean_train_score |   std_train_score |
|-------------:|------------:|-------------:|------------:|:--------------|------:|:-----------------------------|------------------:|-----------------:|------------------:|-------------------:|------------------:|
|            3 |          33 |           25 |           8 | Lossguide     |   0.8 | ['Sex', 'Cabin', 'Embarked'] |          0.852941 |        0.0224763 |                 1 |           0.906005 |        0.00680828 |
|            3 |         150 |           20 |           4 | Lossguide     |   0.6 | ['Sex', 'Cabin', 'Embarked'] |          0.845094 |        0.025889  |                 2 |           0.91442  |        0.0051393  |
|           10 |         100 |           15 |           8 | Lossguide     |   0.8 | ['Sex', 'Cabin', 'Embarked'] |          0.843977 |        0.0245651 |                 3 |           0.909369 |        0.00561954 |
|            3 |         120 |           10 |           5 | Lossguide     |   0.8 | ['Sex', 'Cabin', 'Embarked'] |          0.841743 |        0.0183219 |                 4 |           0.925362 |        0.00627077 |
|           30 |         120 |           31 |           8 | Lossguide     |   0.7 | ['Sex', 'Cabin', 'Embarked'] |          0.840606 |        0.0327741 |                 5 |           0.893095 |        0.00616638 |
|           30 |         100 |           15 |           7 | Lossguide     |   0.8 | ['Sex', 'Cabin', 'Embarked'] |          0.839502 |        0.0234892 |                 6 |           0.877945 |        0.00495917 |
|           10 |          33 |           25 |           7 | Lossguide     |   0.5 | ['Sex', 'Cabin', 'Embarked'] |          0.839495 |        0.0294824 |                 7 |           0.867284 |        0.00537081 |
|            3 |         150 |           20 |           7 | Lossguide     |   0.5 | ['Sex', 'Cabin', 'Embarked'] |          0.839495 |        0.0158305 |                 7 |           0.937429 |        0.00566316 |
|           40 |         150 |           31 |           7 | Lossguide     |   0.6 | ['Sex', 'Cabin', 'Embarked'] |          0.839483 |        0.0286705 |                 9 |           0.884118 |        0.00213087 |
|            3 |         100 |           15 |           5 | Lossguide     |   0.7 | ['Sex', 'Cabin', 'Embarked'] |          0.839483 |        0.0207517 |                10 |           0.923117 |        0.00926638 |

*  Текущий результат лучший результат равен  0.852941
* Попроубем уменьшить количество листьев, может это тоже создает переобучение

4) Уменьшаем количество листьев

```python
    param_distributions = [
        {
            'catboostclassifier__num_trees': [33, 88],
            'catboostclassifier__eta': [0.4, 0.5, 0.6, 0.7, 0.8],
            'catboostclassifier__reg_lambda': [3.0, 10, 20, 30 ,40,],
            'catboostclassifier__max_depth': [2, 4, 5, 8],
            'catboostclassifier__grow_policy': ['Lossguide'],
            'catboostclassifier__num_leaves': [1, 7, 10, 15],
            'catboostclassifier__cat_features': [['Sex', 'Cabin', 'Embarked']]
        }
    ]
```


|   reg_lambda |   num_trees |   num_leaves |   max_depth | grow_policy   |   eta | cat_features                 |   mean_test_score |   std_test_score |   rank_test_score |   mean_train_score |   std_train_score |
|-------------:|------------:|-------------:|------------:|:--------------|------:|:-----------------------------|------------------:|-----------------:|------------------:|-------------------:|------------------:|
|            3 |          88 |           10 |           5 | Lossguide     |   0.5 | ['Sex', 'Cabin', 'Embarked'] |          0.843983 |        0.0206173 |                 1 |           0.897585 |        0.00735066 |
|            3 |          88 |           15 |           4 | Lossguide     |   0.5 | ['Sex', 'Cabin', 'Embarked'] |          0.8406   |        0.0364428 |                 2 |           0.892817 |        0.00371728 |
|            3 |          88 |           10 |           8 | Lossguide     |   0.7 | ['Sex', 'Cabin', 'Embarked'] |          0.839508 |        0.0285459 |                 3 |           0.911896 |        0.00521801 |
|            3 |          88 |           10 |           5 | Lossguide     |   0.4 | ['Sex', 'Cabin', 'Embarked'] |          0.839502 |        0.0221048 |                 4 |           0.885802 |        0.00362214 |
|           20 |          88 |            7 |           5 | Lossguide     |   0.5 | ['Sex', 'Cabin', 'Embarked'] |          0.838378 |        0.0239763 |                 5 |           0.857743 |        0.00668755 |
|            3 |          88 |           15 |           2 | Lossguide     |   0.7 | ['Sex', 'Cabin', 'Embarked'] |          0.838365 |        0.0250779 |                 6 |           0.86167  |        0.00906327 |
|            3 |          33 |           15 |           8 | Lossguide     |   0.4 | ['Sex', 'Cabin', 'Embarked'] |          0.838359 |        0.0272778 |                 7 |           0.872334 |        0.00837465 |
|            3 |          33 |           15 |           5 | Lossguide     |   0.7 | ['Sex', 'Cabin', 'Embarked'] |          0.838359 |        0.0329385 |                 7 |           0.881032 |        0.00456022 |
|            3 |          88 |            7 |           4 | Lossguide     |   0.6 | ['Sex', 'Cabin', 'Embarked'] |          0.837248 |        0.0256984 |                 9 |           0.888609 |        0.00519844 |
|            3 |          88 |           15 |           4 | Lossguide     |   0.4 | ['Sex', 'Cabin', 'Embarked'] |          0.837248 |        0.016013  |                 9 |           0.880752 |        0.00278924 |

* Результаты стали похуже, уменьшение количества листьев не помогло. Лучший результат 0.843983.


### Результаты

| Этап | Лучшая CV accuracy |
|---|---:|
| Baseline | 0.836125 |
| Первый поиск | 0.836137 |
| Второй поиск | 0.831624  |
| Третий поиск | 0.852941 |
| Четвертый поиск | 0.843983 |

Лучший результат это Третий поиск 0.852941. Параметры:

|   reg_lambda |   num_trees |   num_leaves |   max_depth | grow_policy   |   eta | cat_features                 |   mean_test_score |   std_test_score |   rank_test_score |   mean_train_score |   std_train_score |
|-------------:|------------:|-------------:|------------:|:--------------|------:|:-----------------------------|------------------:|-----------------:|------------------:|-------------------:|------------------:|
|            3 |          33 |           25 |           8 | Lossguide     |   0.8 | ['Sex', 'Cabin', 'Embarked'] |          0.852941 |        0.0224763 |                 1 |           0.906005 |        0.00680828 |

* KFold
```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.860335 |  0.859551 |  0.814607 |  0.837079 |  0.837079 |      0.84173 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

* Kaggle 0.76076