###  Цель
    Получить первую логистическую модель

### Условия
1) Подготовка данных:
* Общая предобработка данных
* StandartScale для ['Age', 'Fare', 'FamilySize']
* OneHotEncoding для ['Pclass', 'Cabin', 'Embarked', 'Sex']
2) Обучение на сетке из пяти фолдов (n_splits=5, random_state=42, shuffle=True)

### Параметры обучения:
```
    params_grid = [
        {
            'logisticregression__C': [1],
            'logisticregression__penalty': ['l2']
        }
    ]
```

### Результат
* mean_test_score=0.811443
* std_test_score=0.025055


### Вывод
* это просто первый запуск Логистической регрессии.