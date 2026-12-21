### Цель: Подобрать гиперпараметры для случайного леса


### Подготовка данных:
1) Подготовка данных:
* Общая предобработка данных
* OneHotEncoding для ['Pclass', 'Cabin', 'Embarked', 'Sex']

### Анализ:

#### Начнем с baseline model. Параметры модели.
1)

```python
    {
        'bootstrap': True,
        'ccp_alpha': 0.0,
        'class_weight': None,
        'criterion': 'gini',
        'max_depth': None,
        'max_features': 'sqrt',
        'max_leaf_nodes': None,
        'max_samples': None,
        'min_impurity_decrease': 0.0,
        'min_samples_leaf': 1,
        'min_samples_split': 2,
        'min_weight_fraction_leaf': 0.0,
        'monotonic_cst': None,
        'n_estimators': 100,
        'n_jobs': None,
        'oob_score': False,
        'random_state': 42,
        'verbose': 0,
        'warm_start': False
    }
```
|    |   mean_test_score |   rank_test_score |   mean_train_score |   std_train_score |
|---:|------------------:|------------------:|-------------------:|------------------:|
|  0 |          0.809177 |                 1 |           0.987934 |        0.00260428 |

!!!!!!!!!!!СДЕЛАТЬ BASELINE!!!!!!!!!!!!!!!!!!!!

#### Попробуем через RandomSearchGridCV поискать гиперпараметры,  которые помогут улучшить модель
2) 
```python
    {
        'randomforestclassifier__n_estimators': [33, 55, 100, 150],
        'randomforestclassifier__max_features': ['sqrt', 'log2', None, 3, 5, 10, 8, 14],
        'randomforestclassifier__criterion': ['gini', 'entropy', 'log_loss'],
        'randomforestclassifier__min_samples_leaf': [1, 2, 4, 8, 16],
        'randomforestclassifier__max_depth': [None, 3, 6, 12],
        'randomforestclassifier__max_leaf_nodes': [None, 2, 4, 8, 16, 32, ]
    }
```

|     |   n_estimators |   min_samples_leaf |   max_leaf_nodes |   max_features |   max_depth | criterion   |   mean_test_score |   rank_test_score |   mean_train_score |   std_train_score |
|----:|---------------:|-------------------:|-----------------:|---------------:|------------:|:------------|------------------:|------------------:|-------------------:|------------------:|
| 284 |            100 |                  8 |               16 |                |           6 | log_loss    |          0.834995 |                 1 |           0.855499 |        0.00539623 |
| 249 |            150 |                  1 |               32 |              8 |          12 | gini        |          0.834988 |                 2 |           0.89899  |        0.00266171 |
| 231 |             55 |                  2 |                  |             14 |             | log_loss    |          0.834982 |                 3 |           0.933781 |        0.00801647 |
|  77 |             55 |                  1 |               16 |              5 |           6 | entropy     |          0.83389  |                 4 |           0.854656 |        0.00838126 |
| 185 |             55 |                  1 |               32 |              5 |          12 | entropy     |          0.833871 |                 5 |           0.884959 |        0.00648743 |
| 161 |             33 |                  8 |                  |                |          12 | log_loss    |          0.833865 |                 6 |           0.867285 |        0.00336581 |
| 220 |             33 |                  2 |               32 |                |             | log_loss    |          0.833865 |                 6 |           0.897026 |        0.00473235 |
| 289 |             55 |                  1 |                  |                |             | entropy     |          0.833859 |                 8 |           0.987934 |        0.00260428 |
|  72 |            150 |                  2 |               16 |              5 |          12 | gini        |          0.832766 |                 9 |           0.861954 |        0.00705645 |
| 101 |            150 |                  1 |               16 |              8 |             | entropy     |          0.83276  |                10 |           0.861109 |        0.00876267 |

Просмотрев первые 10 лучших результатов, могу только сказать что: 
* возможно min_samples_leaf лежит в диапазоне 1-8, поэтому попробуем при следующем подборе смотреть параметры там
* n_estimators среди первых 10 моделей больше склонение идет в сторону >55  попробуем искаь там
* max_leaf_nodes  тоже стремится на увеличение, попробуем увеличить > 16 и  None
* max Features > 5
* глубина > 6

Это все пока гипотезы, попробуем начать с них

3) 
```python
    {
        'randomforestclassifier__n_estimators': [100, 120, 150],
        'randomforestclassifier__max_features': [None, 5, 10, 8, 14],
        'randomforestclassifier__criterion': ['gini', 'entropy', 'log_loss'],
        'randomforestclassifier__min_samples_leaf': [1, 2, 4, 8],
        'randomforestclassifier__max_depth': [None, 6, 9, 12, 14],
        'randomforestclassifier__max_leaf_nodes': [None, 16, 32, ]
    }
```

|     |   n_estimators |   min_samples_leaf |   max_leaf_nodes |   max_features |   max_depth | criterion   |   mean_test_score |   rank_test_score |   mean_train_score |   std_train_score |
|----:|---------------:|-------------------:|-----------------:|---------------:|------------:|:------------|------------------:|------------------:|-------------------:|------------------:|
| 150 |            120 |                  4 |              nan |             14 |          14 | entropy     |          0.84173  |                 1 |           0.899831 |        0.00305667 |
| 129 |            120 |                  4 |              nan |            nan |         nan | entropy     |          0.8406   |                 2 |           0.90432  |        0.00229315 |
|  20 |            120 |                  4 |              nan |            nan |          12 | log_loss    |          0.8406   |                 2 |           0.903479 |        0.00166466 |
|   7 |            150 |                  4 |               32 |             10 |         nan | entropy     |          0.839489 |                 4 |           0.881314 |        0.00471931 |
|  70 |            150 |                  2 |              nan |             10 |          12 | gini        |          0.839489 |                 4 |           0.918631 |        0.00319857 |
| 176 |            150 |                  4 |               32 |             10 |         nan | log_loss    |          0.839489 |                 4 |           0.881314 |        0.00471931 |
|  30 |            150 |                  4 |              nan |             14 |          14 | log_loss    |          0.839483 |                 7 |           0.901514 |        0.00350195 |
| 257 |            150 |                  1 |              nan |             14 |           9 | gini        |          0.839476 |                 8 |           0.947531 |        0.00190932 |
|  19 |            150 |                  2 |              nan |             14 |          14 | gini        |          0.839476 |                 9 |           0.929572 |        0.00457581 |
|  71 |            150 |                  4 |               32 |            nan |         nan | gini        |          0.838365 |                10 |           0.89422  |        0.00521485 |

* Модель стала лучше и уже видны некие зависимости. МОжно сделать более осмысленные гипотезы

    - n_estimators: 120, 150, 180
    - min_samples_leaf: 1, 2, 4
    - max_leaf_nodes: None, 32
    - max_features: None, 10, 14 (добавлю 8)
    - max_depth: 12, 14, None


None уберем

4) 
Как ни странно модель стала хуже. Вот десять лучших результатов. Остальные 300 результатов я созранил в  results_random_forest_3.csv

    ```python
        {
            'randomforestclassifier__n_estimators': [120, 150, 180],
            'randomforestclassifier__max_features': [8, 10, 14],
            'randomforestclassifier__criterion': ['gini', 'entropy', 'log_loss'],
            'randomforestclassifier__min_samples_leaf': [1, 2, 4],
            'randomforestclassifier__max_depth': [12, 14],
            'randomforestclassifier__max_leaf_nodes': [25, 32]
        }
    ```


|     |   n_estimators |   min_samples_leaf |   max_leaf_nodes |   max_features |   max_depth | criterion   |   mean_test_score |   rank_test_score |   mean_train_score |   std_train_score |
|----:|---------------:|-------------------:|-----------------:|---------------:|------------:|:------------|------------------:|------------------:|-------------------:|------------------:|
|  42 |            150 |                  4 |               32 |             10 |          14 | log_loss    |          0.839489 |                 1 |           0.881314 |        0.00471931 |
|   7 |            150 |                  4 |               32 |             10 |          14 | entropy     |          0.839489 |                 1 |           0.881314 |        0.00471931 |
| 194 |            120 |                  4 |               32 |             14 |          12 | gini        |          0.838365 |                 3 |           0.890011 |        0.00624468 |
| 272 |            120 |                  4 |               32 |             14 |          14 | gini        |          0.838365 |                 3 |           0.890011 |        0.00624468 |
| 179 |            150 |                  4 |               32 |             10 |          12 | log_loss    |          0.838365 |                 3 |           0.881034 |        0.00486519 |
| 190 |            150 |                  4 |               32 |             10 |          12 | entropy     |          0.838365 |                 3 |           0.881034 |        0.00486519 |
| 263 |            150 |                  4 |               25 |             10 |          14 | log_loss    |          0.838359 |                 7 |           0.876825 |        0.005169   |
| 177 |            150 |                  4 |               25 |             10 |          12 | entropy     |          0.838359 |                 7 |           0.877106 |        0.00510957 |
| 283 |            150 |                  4 |               25 |             10 |          12 | log_loss    |          0.838359 |                 7 |           0.877106 |        0.00510957 |
| 297 |            150 |                  4 |               25 |             10 |          14 | entropy     |          0.838359 |                 7 |           0.876825 |        0.005169   |


Остановимся на этих результатах

#### Результаты

| Этап | Лучшая CV accuracy |
|---|---:|
| Baseline | 0.809177 |
| Первый поиск | 0.834995 |
| Второй поиск | 0.84173  |
| Третий поиск | 0.839489 |

 По итогам подбора лучшей оказалась вторая модель

|     |   n_estimators |   min_samples_leaf |   max_leaf_nodes |   max_features |   max_depth | criterion   |   mean_test_score |   rank_test_score |   mean_train_score |   std_train_score |
|----:|---------------:|-------------------:|-----------------:|---------------:|------------:|:------------|------------------:|------------------:|-------------------:|------------------:|
| 150 |            120 |                  4 |              nan |             14 |          14 | entropy     |          0.84173  |                 1 |           0.899831 |        0.00305667 |

* KFold
```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.860335 |  0.859551 |  0.814607 |  0.837079 |  0.837079 |      0.84173 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

* Kaggle 0.76076