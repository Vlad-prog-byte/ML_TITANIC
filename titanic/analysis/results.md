Модель | Accuracy | Вывод
|---|---|---|
LogReg base | 0.811443 | Начальный результат
LogReg elastic net | 0.8125666938673028 | Небольшое улучшение
KNN simple | 0.8204130311970372 | Небольшое улучшение
KNN with PCA | 0.8293829640323898 | Небольшое улучшение
Desicion Tree | 0.82379 | Модель ухудшилась
RandomForest | 0.84173 | Модель улучшилась
CatBoost | 0.852941 | Модель улучшилась
DNN | 0.8380 | Модель ухудшилась

Лучшей моделью оказалась  CatBoost

Попробуем объединить наши пять моделей (KNN with PCA, DNN, RandomForest, LogReg elasticNet) и сделать voting hard.
Модель получила Accuracy hard voting: 81.56%

