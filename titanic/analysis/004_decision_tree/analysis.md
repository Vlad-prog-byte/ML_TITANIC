### Цель: Подобрать наилучшие гиперпараметры для  DesicionTree

### Подготовка данных:
1) Подготовка данных:
* Общая предобработка данных
* OneHotEncoding для ['Pclass', 'Cabin', 'Embarked', 'Sex']


### Анализ:

#### Начнем с baseline model. Параметры модели.

    ```python
        {
            'ccp_alpha': 0.0,
            'class_weight': None,
            'criterion': 'gini',
            'max_depth': None,
            'max_features': None,
            'max_leaf_nodes': None,
            'min_impurity_decrease': 0.0,
            'min_samples_leaf': 1,
            'min_samples_split': 2,
            'min_weight_fraction_leaf': 0.0,
            'monotonic_cst': None,
            'random_state': 42,
            'splitter': 'best'
        }
    ```
Результаты

|   split4_test_score |   mean_test_score |   std_test_score |
|--------------------:|------------------:|-----------------:|
|            0.786517 |          0.782217 |         0.033475 |

#### Теперь попробуем задать набор параметров и просмотреть результаты моделей через RandomizedSearchCV. Параметры модели

    ```python
        {
            'max_depth': [1, 4, 8, 12, 15],
            'min_samples_leaf': [1, 3, 6, 10, 15, 30],
            'min_samples_split': [2, 5, 8, 10, 12, 15, 30],
            'splitter': ['best', 'random'],
            'criterion': ['gini', 'entropy', 'log_loss'],
            'max_leaf_nodes': [None, 2, 4, 7, 10, 15, 20]
        }
    ```

Все результаты сохраним в  results_RandomizedSearchCV_1.csv.
Отобразим первые 7 лучших результатов

Результаты

|    | splitter   |   min_samples_split |   min_samples_leaf |   max_leaf_nodes |   max_depth | criterion   |   mean_test_score |   std_test_score |   rank_test_score |   mean_train_score |   std_train_score |
|---:|:-----------|--------------------:|-------------------:|-----------------:|------------:|:------------|------------------:|-----------------:|------------------:|-------------------:|------------------:|
| 60 | best       |                   8 |                  6 |               10 |           8 | gini        |          0.819283 |       0.0230074  |                 1 |           0.839507 |        0.00504814 |
| 44 | best       |                  10 |                  6 |               20 |           4 | log_loss    |          0.818153 |       0.0273609  |                 2 |           0.837542 |        0.00694391 |
| 27 | best       |                   5 |                  1 |                7 |           8 | entropy     |          0.81369  |       0.00969844 |                 3 |           0.825196 |        0.0028992  |
| 51 | best       |                   5 |                  3 |               10 |           8 | log_loss    |          0.81369  |       0.0196068  |                 3 |           0.836138 |        0.00675258 |
| 52 | best       |                  15 |                  1 |               10 |          15 | log_loss    |          0.812567 |       0.0196829  |                 5 |           0.835296 |        0.00698731 |
|  2 | best       |                  15 |                  1 |               10 |          15 | entropy     |          0.812567 |       0.0196829  |                 5 |           0.835296 |        0.00698731 |
| 12 | best       |                  12 |                  1 |               10 |           4 | gini        |          0.812567 |       0.0203142  |                 5 |           0.839504 |        0.00830006 |

#### По таблице я бы отметил, что результаты находятся у этих значений. Поэтому я бы сделал новый поиск гиперпараметров, которые находятся в этих окрестностях. Тем самым мы немного сузили поиск. Увеличим количество итераций с 70 до 120. Результаты сохраним в results_RandomizedSearchCV_2.csv

    min_samples_split: 5, 8, 10, 12, 15
    min_samples_leaf: 1, 3, 6
    max_leaf_nodes: 7, 10, 20
    max_depth: 4, 8, 15

    ```python
    [
        {
            'decisiontreeclassifier__max_depth': [1, 3, 4, 5, 7, 8, 10, 12, 14, 15],
            'decisiontreeclassifier__min_samples_leaf': [1, 2, 3, 4, 5, 6, 7],
            'decisiontreeclassifier__min_samples_split': [2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            'decisiontreeclassifier__splitter': ['best', 'random'],
            'decisiontreeclassifier__criterion': ['gini', 'entropy', 'log_loss'],
            'decisiontreeclassifier__max_leaf_nodes': [None, 2, 4, 7, 9, 10, 12, 14, 15, 17, 19, 20]
        },
    ]
    ```

|     | splitter   |   min_samples_split |   min_samples_leaf |   max_leaf_nodes |   max_depth | criterion   |   mean_test_score |   std_test_score |   rank_test_score |   mean_train_score |   std_train_score |
|----:|:-----------|--------------------:|-------------------:|-----------------:|------------:|:------------|------------------:|-----------------:|------------------:|-------------------:|------------------:|
|  35 | random     |                   7 |                  3 |                  |          15 | gini        |          0.82379  |       0.00918416 |                 1 |           0.861953 |        0.00550766 |
| 103 | best       |                   9 |                  6 |                9 |           8 | gini        |          0.821524 |       0.0248729  |                 2 |           0.837262 |        0.0064485  |
|  31 | best       |                   2 |                  6 |               17 |           4 | entropy     |          0.818153 |       0.0273609  |                 3 |           0.837542 |        0.00694391 |
|  40 | best       |                  14 |                  6 |                  |           5 | gini        |          0.817049 |       0.0105935  |                 4 |           0.843998 |        0.00684193 |
|  87 | best       |                  15 |                  5 |                  |           8 | gini        |          0.81482  |       0.0180562  |                 5 |           0.870931 |        0.00453494 |
|  28 | random     |                   8 |                  3 |                  |           8 | log_loss    |          0.814764 |       0.0256527  |                 6 |           0.853534 |        0.00417522 |
|  92 | random     |                  13 |                  2 |               17 |          15 | entropy     |          0.813697 |       0.0155943  |                 7 |           0.831368 |        0.00295183 |
|  15 | best       |                  12 |                  5 |               10 |           5 | entropy     |          0.81369  |       0.0196068  |                 8 |           0.836138 |        0.00675258 |
|  51 | best       |                   5 |                  4 |                  |           4 | gini        |          0.81369  |       0.02055    |                 8 |           0.840065 |        0.0081309  |
|  60 | best       |                   2 |                  3 |                7 |           7 | log_loss    |          0.81369  |       0.00969844 |                 8 |           0.825196 |        0.0028992  |

* Результаты получились опять неоднозначными, поэтому хочу хакончить на этом этапе поиска параметров. Мы получили в итоге такие параметры:
```python
    {
        'decisiontreeclassifier__splitter': 'random',
        'decisiontreeclassifier__min_samples_split': 7,
        'decisiontreeclassifier__min_samples_leaf': 3,
        'decisiontreeclassifier__max_leaf_nodes': None,
        'decisiontreeclassifier__max_depth': 15,
        'decisiontreeclassifier__criterion': 'gini'
    }
```

mean_test_score равен 0.82379

### Вывод:
По итогам исследования наша конечная модель обошла  baseline, но она не стала лучшей.

| Этап | Лучшая CV accuracy |
|---|---:|
| Baseline | 0.782217 |
| Первый поиск | 0.819283 |
| Второй поиск | 0.823790 |

* KFold

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.826816 |  0.837079 |  0.808989 |  0.820225 |  0.825843 |      0.82379 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

* Kaggle 0.73444