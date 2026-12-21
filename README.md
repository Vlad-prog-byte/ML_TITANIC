# Titanic — Machine Learning from Disaster

Цель проекта — предсказать, кто из пассажиров «Титаника» выжил. Работа выполнена в рамках соревнования Kaggle [Titanic — Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/overview).

В репозитории собраны исследовательский анализ данных (EDA), эксперименты по подбору гиперпараметров и пайплайн для обучения и оценки моделей машинного обучения.

## Поддерживаемые модели

- LogisticRegression
- KNeighborsClassifier (KNN)
- DecisionTreeClassifier
- RandomForestClassifier
- DNN
- CatBoostClassifier
- XGBClassifier
- LGBMClassifier
- Hard Voting

## Установка

Все команды выполняйте из корневой директории репозитория.

Создайте виртуальное окружение и установите зависимости из `titanic/requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r titanic/requirements.txt
```

Эти шаги также можно выполнить с помощью скрипта `setup.sh`. Если окружение уже существует, скрипт только активирует его.

```bash
source setup.sh
```

## Загрузка данных

Если директория `titanic/pipeline/data/` отсутствует или пуста, пайплайн автоматически загружает датасет с помощью `kagglehub`. Для этого авторизуйтесь в Kaggle и примите правила соревнования.

Также можно самостоятельно поместить файлы `train.csv` и `test.csv` в эту директорию.

## Запуск пайплайна

По умолчанию пайплайн загружает настройки из `config.json`. Ансамбль Hard Voting объединяет пять моделей и выбирает класс большинством голосов. В ансамбль входят логистическая регрессия, классификатор k ближайших соседей (KNN), случайный лес, CatBoost и DNN.

```bash
python titanic/pipeline/main.py
```

Чтобы запустить другую модель, передайте путь к её конфигурации через аргумент `--config`. Например, для KNN выполните следующую команду.

```bash
python titanic/pipeline/main.py \
    --config titanic/pipeline/examples_config/KNeighborsClassifier.json
```

Примеры конфигураций находятся в директории `titanic/pipeline/examples_config/`.

После обучения пайплайн сохраняет предсказания в файл `titanic/pipeline/result/submission.csv`.

## Исследовательский анализ данных (EDA)

Анализ данных представлен в ноутбуке [train.ipynb](./titanic/train.ipynb).

## Эксперименты

В директории `titanic/analysis/` собраны описания подбора гиперпараметров и результаты обучения каждой модели.

- [Logistic Regression (baseline)](./titanic/analysis/001_logreg_baseline/analysis.md)
- [Logistic Regression с регуляризацией Elastic Net (GridSearchCV)](./titanic/analysis/002_logreg_gridsearchcv/analysis.md)
- [KNN](./titanic/analysis/003_knn/analysis.md)
- [Decision Tree](./titanic/analysis/004_decision_tree/analysis.md)
- [Random Forest](./titanic/analysis/005_random_forest/analysis.md)
- [CatBoost](./titanic/analysis/006_catboost/analysis.md)
- [DNN](./titanic/analysis/007_simpleDNN/analysis.md)
- [Hard Voting](./titanic/analysis/008_hard_voting/analysis.md)

## Результаты моделей

Качество моделей оценивается по Accuracy. В столбце Mean K-Fold указано среднее значение метрики по фолдам кросс-валидации. В обоих столбцах большее значение означает лучший результат.

| Модель                       |   Kaggle Score |   Mean K-Fold |
|:-----------------------------|---------------:|--------------:|
| DNN                          |        0.77033 |      0.834995 |
| Hard Voting                  |        0.77033 |      0.842841 |
| Logistic Regression (baseline) |        0.76555 |      0.811443 |
| Logistic Regression (Elastic Net) |        0.76076 |      0.812567 |
| CatBoost                     |        0.76076 |      0.84173  |
| Random Forest                |        0.76076 |      0.84173  |
| KNN                          |        0.75598 |      0.829383 |
| Decision Tree                |        0.73444 |      0.82379  |

Лучший результат на Kaggle показали **DNN и Hard Voting** (0.77033). Среди конфигураций в таблице самая высокая средняя точность на кросс-валидации у **Hard Voting** (0.842841).
