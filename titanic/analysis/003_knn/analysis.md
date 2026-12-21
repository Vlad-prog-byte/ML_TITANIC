### Цель
    Найти наилучшие параметры для KNN

### Подготовка данных
1) Подготовка данных:
* Общая предобработка данных
* StandartScale для ['Age', 'Fare', 'FamilySize']
* OneHotEncoding для ['Pclass', 'Cabin', 'Embarked', 'Sex']
2) Обучение на сетке из пяти фолдов (n_splits=5, random_state=42, shuffle=True)

### Результаты


```python
    params_grid = [
        {
            'kneighborsclassifier__n_neighbors': [1, 10, 20],
            'kneighborsclassifier__weights': ['uniform', 'distance'],
            'kneighborsclassifier__algorithm': ['ball_tree', 'kd_tree', 'brute', 'auto'],
            'kneighborsclassifier__p': [1, 10, 15],
        }
    ]
```

* Проанализировав 72 варианта моделей, видно, что самые лучшие результаты имеют модели с наибольшим параметром n_neighbors.


```python
    params_grid = [
        {
            'kneighborsclassifier__n_neighbors': [20, 30, 40 ,50],
            'kneighborsclassifier__weights': ['uniform', 'distance'],
            'kneighborsclassifier__algorithm': ['ball_tree', 'kd_tree', 'brute', 'auto'],
            'kneighborsclassifier__p': [1, 10, 15],
        }
    ]
```

Увеличим количество соседей (теперь рассмотрим 20, 30, 40, 50). Таблица лучших результатов имеет такое распределение 40, 30, 20, 50. Получается наш лучший сосед находится в диапозоне 40, 30. К тому же эти лучшие результаты имеют p=1.

```python
    params_grid = [
        {
            'kneighborsclassifier__n_neighbors': [35, 36, 37, 38, 39, 40],
            'kneighborsclassifier__weights': ['uniform', 'distance'],
            'kneighborsclassifier__algorithm': ['ball_tree', 'kd_tree', 'brute', 'auto'],
            'kneighborsclassifier__p': [1],
        }
    ]
```

Лучшими параметрами для n_neighbors=36 и p=1. Среди первых 4 моделей weights=distance, а если говорить про algorithm, то тут уже не видна зависимость (самые первые две лучшие модели имеют  brute или  force), возьмем  brute.


* Теперь попробуем заиспользовать PCA.
Параметров стало очень много, поэтому теперь используем RandomizedSearchCV

```python
    params_grid = [
        {
            'kneighborsclassifier__n_neighbors': [1, 3, 5, 7, 9, 11, 15, 20],
            'kneighborsclassifier__weights': ['uniform', 'distance'],
            'kneighborsclassifier__p': [1, 2, 3, 5, 10, 12],
            'kneighborsclassifier__algorithm': ['ball_tree', 'kd_tree', 'brute', 'auto'],
            'pca__n_components': [1, 2, 3, 5, 'mle']

        }
    ]
```

| param_pca__n_components   | param_kneighborsclassifier__weights   |   param_kneighborsclassifier__p |   param_kneighborsclassifier__n_neighbors | param_kneighborsclassifier__algorithm   |   mean_test_score |   rank_test_score |
|:--------------------------|:--------------------------------------|--------------------------------:|------------------------------------------:|:----------------------------------------|------------------:|------------------:|
| mle                       | uniform                               |                              12 |                                         9 | ball_tree                               |          0.823759 |                 1 |
| mle                       | uniform                               |                              10 |                                         7 | auto                                    |          0.817030 |                 2 |
| 5                         | uniform                               |                               5 |                                        11 | kd_tree                                 |          0.815931 |                 3 |
| mle                       | uniform                               |                               2 |                                         3 | ball_tree                               |          0.814820 |                 4 |
| 5                         | uniform                               |                               3 |                                        20 | kd_tree                                 |          0.814795 |                 5 |


Видно, что лучше среди 5 лучших результатов weights=uniform, n_components>=5. Изменить параметры и попробуем исследовать дальще

```python
    param_distributions = [
        {
            'kneighborsclassifier__n_neighbors': [1, 3, 5, 7, 9, 11, 15, 20],
            'kneighborsclassifier__weights': ['uniform'],
            'kneighborsclassifier__p': [1, 2, 3, 5, 10, 12],
            'kneighborsclassifier__algorithm': ['ball_tree', 'kd_tree', 'brute', 'auto'],
            'pca__n_components': [5, 10, 13, 15]

        }
    ]
```

Лучшие результаты среди  n_components=[13, 15], поэтому добавим 14 в наш анализ, а 5 и 10 удалим

|   param_pca__n_components | param_kneighborsclassifier__weights   |   param_kneighborsclassifier__p |   param_kneighborsclassifier__n_neighbors | param_kneighborsclassifier__algorithm   |   mean_test_score |   rank_test_score |
|--------------------------:|:--------------------------------------|--------------------------------:|------------------------------------------:|:----------------------------------------|------------------:|------------------:|
|                        14 | uniform                               |                              10 |                                         9 | brute                                   |          0.823765 |                 1 |
|                        14 | uniform                               |                              10 |                                         9 | kd_tree                                 |          0.823765 |                 1 |
|                        14 | uniform                               |                              12 |                                         9 | auto                                    |          0.823759 |                 3 |
|                        15 | uniform                               |                              12 |                                         9 | kd_tree                                 |          0.823759 |                 3 |
|                        13 | uniform                               |                               5 |                                         7 | ball_tree                               |          0.821524 |                 5 |


Уже видим, что количество соседей равно 9 и идет вниз, оставим n_components=14 weights=uniform и будем увеличивать p и уменьшим отрезок для n_neighbors


```python
    param_distributions = [
        {
            'kneighborsclassifier__n_neighbors': [1, 3, 5, 7, 8, 9],
            'kneighborsclassifier__weights': ['uniform'],
            'kneighborsclassifier__p': [10, 12, 15, 20, 25],
            'kneighborsclassifier__algorithm': ['ball_tree', 'kd_tree', 'brute', 'auto'],
            'pca__n_components': [14]

        }
    ]
```

|   param_pca__n_components | param_kneighborsclassifier__weights   |   param_kneighborsclassifier__p |   param_kneighborsclassifier__n_neighbors | param_kneighborsclassifier__algorithm   |   mean_test_score |   rank_test_score |
|--------------------------:|:--------------------------------------|--------------------------------:|------------------------------------------:|:----------------------------------------|------------------:|------------------:|
|                        14 | uniform                               |                              12 |                                         8 | ball_tree                               |          0.829383 |                 1 |
|                        14 | uniform                               |                              10 |                                         8 | auto                                    |          0.828266 |                 2 |
|                        14 | uniform                               |                              10 |                                         8 | ball_tree                               |          0.828266 |                 2 |
|                        14 | uniform                               |                              15 |                                         8 | auto                                    |          0.827142 |                 4 |
|                        14 | uniform                               |                              15 |                                         8 | kd_tree                                 |          0.827142 |                 4 |


По текущей таблицы видно, что данные стали постоянными
### Результат

* Проведя анализ были получены лучшие параметры для KNN

```python
    {
        'kneighborsclassifier__algorithm': 'brute',
        'kneighborsclassifier__n_neighbors': 36,
        'kneighborsclassifier__p': 1,
        'kneighborsclassifier__weights': 'distance'
    }
```

KFold
```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.798883 |  0.814607 |  0.764045 |  0.792135 |  0.825843 |     0.799102 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```
Kaggle 0.72966

* Для KNN с PCA лучший средний результат равен 0.8293829640323898

```python
    {
        'pca__n_components': 14,
        'kneighborsclassifier__weights': 'uniform',
        'kneighborsclassifier__p': 12,
        'kneighborsclassifier__n_neighbors': 8,
        'kneighborsclassifier__algorithm': 'ball_tree'
    }
```

KFold
```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.849162 |  0.831461 |  0.797753 |  0.842697 |  0.825843 |     0.829383 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

Kaggle 0.75598