### Цель

Найти наилучшую комбинацию параметров среди возможных для логистической регрессии

### Подготовка данных

1) Подготовка данных:
* Общая предобработка данных
* StandartScale для ['Age', 'Fare', 'FamilySize']
* OneHotEncoding для ['Pclass', 'Cabin', 'Embarked', 'Sex']
2) Обучение на сетке из пяти фолдов (n_splits=5, random_state=42, shuffle=True)

### Объяснения

* C=1/lambda
* l1_ratio use for elastic net and it will be : l1_ratio * lamda * L1 + (1 - l1_ratio)/2 * lambda * L2
### Параметры обучения:

```
    params_grid = [
        {
            'logisticregression__C': [0.01, 0.1, 10, 100],
            'logisticregression__l1_ratio': [0.1, 0.4, 0.8],
            'logisticregression__penalty': ['elasticnet'],
            'logisticregression__solver': ['saga']
        },
        {
            'logisticregression__C': [0.01, 0.1, 10, 100, ],
            'logisticregression__penalty': ['l2', 'l1', ],
            'logisticregression__solver': ['liblinear']
        },
        {
            'logisticregression__C': [0.01, 0.1, 10, 100, ],
            'logisticregression__penalty': [None],
            'logisticregression__solver': ['lbfgs']
        }
    ]
```

### Результат
* Нет регуляризации

| param_logisticregression__penalty   | param_logisticregression__solver   | params                                                                       |   mean_test_score |   std_test_score |
|:------------------------------------|:-----------------------------------|:-----------------------------------------------------------------------------|------------------:|-----------------:|
|                                     | lbfgs                              | {'logisticregression__penalty': None, 'logisticregression__solver': 'lbfgs'} |            0.8126 |           0.0238 |


* elasticnet

По таблице видно если указан большой C, то l1_ratio не показывает влияние. l1_ration не влияет с 10 на  test_score

|   param_logisticregression__C |   param_logisticregression__l1_ratio | param_logisticregression__solver   |   mean_test_score |   std_test_score |   rank_test_score |
|------------------------------:|-------------------------------------:|:-----------------------------------|------------------:|-----------------:|------------------:|
|                      100.0000 |                               0.4000 | saga                               |            0.8126 |           0.0238 |                 1 |
|                      100.0000 |                               0.8000 | saga                               |            0.8126 |           0.0238 |                 1 |
|                      100.0000 |                               0.1000 | saga                               |            0.8126 |           0.0238 |                 1 |
|                       10.0000 |                               0.1000 | saga                               |            0.8114 |           0.0248 |                10 |
|                       10.0000 |                               0.8000 | saga                               |            0.8114 |           0.0248 |                10 |
|                       10.0000 |                               0.4000 | saga                               |            0.8114 |           0.0248 |                10 |
|                        0.1000 |                               0.1000 | saga                               |            0.8036 |           0.0185 |                15 |
|                        0.1000 |                               0.4000 | saga                               |            0.8025 |           0.0208 |                16 |
|                        0.1000 |                               0.8000 | saga                               |            0.7969 |           0.0208 |                19 |
|                        0.0100 |                               0.1000 | saga                               |            0.7632 |           0.0156 |                21 |
|                        0.0100 |                               0.4000 | saga                               |            0.7161 |           0.0149 |                22 |
|                        0.0100 |                               0.8000 | saga                               |            0.6173 |           0.0014 |                23 |

* l1

По результатам видно, что если С увеличивать результат становится лучше, думаю это связано, с тем, что мы уменьшаем зануление не сильно коррелированных признаков с результатом. (При увеличении C штраф ослабевает. Сильная L1-регуляризация может занулять коэффициенты». Отдельную корреляцию признаков алгоритм здесь напрямую не проверяет.)

|   param_logisticregression__C |   param_logisticregression__l1_ratio | param_logisticregression__solver   |   mean_test_score |   std_test_score |   rank_test_score |
|------------------------------:|-------------------------------------:|:-----------------------------------|------------------:|-----------------:|------------------:|
|                        100    |                                  nan | liblinear                          |          0.812567 |       0.0237521  |                 1 |
|                         10    |                                  nan | liblinear                          |          0.811443 |       0.0248018  |                10 |
|                          0.1  |                                  nan | liblinear                          |          0.799109 |       0.0198368  |                18 |
|                          0.01 |                                  nan | liblinear                          |          0.616163 |       0.00232492 |                24 |

* l2

У l2 не вижу особой вообще важности увеличивая во много раз  C значение не сильно меняется

|   param_logisticregression__C |   param_logisticregression__l1_ratio | param_logisticregression__solver   |   mean_test_score |   std_test_score |   rank_test_score | param_logisticregression__penalty   |
|------------------------------:|-------------------------------------:|:-----------------------------------|------------------:|-----------------:|------------------:|:------------------------------------|
|                        100    |                                  nan | liblinear                          |          0.812567 |        0.0237521 |                 1 | l2                                  |
|                         10    |                                  nan | liblinear                          |          0.811443 |        0.0248018 |                10 | l2                                  |
|                          0.1  |                                  nan | liblinear                          |          0.802467 |        0.0186173 |                17 | l2                                  |
|                          0.01 |                                  nan | liblinear                          |          0.784464 |        0.0245894 |                20 | l2                                  |

* лучшая модель

|   mean_fit_time |   std_fit_time |   mean_score_time |   std_score_time |   param_logisticregression__C |   param_logisticregression__l1_ratio | param_logisticregression__penalty   | param_logisticregression__solver   | params                                                                                                                                                 |   split0_test_score |   split1_test_score |   split2_test_score |   split3_test_score |   split4_test_score |   mean_test_score |   std_test_score |   rank_test_score |
|----------------:|---------------:|------------------:|-----------------:|------------------------------:|-------------------------------------:|:------------------------------------|:-----------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------:|--------------------:|--------------------:|--------------------:|--------------------:|------------------:|-----------------:|------------------:|
|       0.0814439 |      0.0408548 |         0.0222014 |        0.0106987 |                           100 |                                  0.4 | elasticnet                          | saga                               | {'logisticregression__C': 100, 'logisticregression__l1_ratio': 0.4, 'logisticregression__penalty': 'elasticnet', 'logisticregression__solver': 'saga'} |            0.815642 |            0.814607 |            0.792135 |            0.786517 |            0.853933 |          0.812567 |        0.0237521 |                 1 |

### Вывод

Лчшей моделю оказался elastic net  при большом C, не важно какой l1_ratio (
Сильная регуляризация снижала accuracy. При слабой или отсутствующей регуляризации несколько конфигураций получили одинаковый лучший результат 0.812567. Улучшение относительно baseline небольшое. После проверки сходимости завершаю подбор регуляризации и перехожу к проверке новой гипотезы о признаках.
)
