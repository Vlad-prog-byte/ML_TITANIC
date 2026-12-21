* Будем пробовать  HardVoting


1) Для начала попробуем такую вариацию

Она состоит из Линейной регрессии, К ближайших соседей, Случайного леса, CatBoost и DNN

```json
{
  "model": {
    "name": "hard_voting",
    "models": [
      {
        "name": "LogisticRegression",
        "parameters": {
          "max_iter": 2000,
          "random_state": 42
        }
      },
      {
        "name": "KNeighborsClassifier",
        "parameters": {
          "n_neighbors": 8,
          "p": 12,
          "algorithm": "ball_tree",
          "weights": "uniform"
        },
        "pca": {
          "n_components": 14,
          "random_state": 42
        }
      },
      {
        "name": "RandomForestClassifier",
        "parameters": {
          "n_estimators": 120,
          "min_samples_leaf": 4,
          "max_features": 14,
          "max_depth": 14,
          "criterion": "entropy",
          "random_state": 42
        }
      },
      {
        "name": "CatBoostClassifier",
        "parameters": {
          "num_trees": 33,
          "max_depth": 8,
          "num_leaves": 25,
          "grow_policy": "Lossguide",
          "reg_lambda": 3,
          "eta": 0.8,
          "cat_features": ["Sex", "Cabin", "Embarked"],
          "verbose": false,
          "random_state": 42
        }
      },
      {
        "name": "dnn",
        "parameters": {
          "seed": 42,
          "epochs": 20,
          "hidden_layers": [
            {"units": 50, "dropout": 0.5, "batch_norm": true},
            {"units": 50, "dropout": 0.5, "batch_norm": true}
          ]
        },
        "optimizer": {
          "name": "SGD",
          "parameters": {
            "lr": 0.08,
            "momentum": 0.9,
            "nesterov": true
          }
        }
      }
    ]
  },
  "cv": {
    "name": "StratifiedKFold",
    "parameters": {
      "n_splits": 5,
      "random_state": 42,
      "shuffle": true
    }
  }
}
```

Получаем

* KFold

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.871508 |  0.848315 |  0.797753 |  0.842697 |  0.853933 |     0.842841 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

* Kaggle 0.77033

2) Оставим только DNN и  Logistic Regression baseline


* KFold

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.815642 |  0.814607 |  0.780899 |  0.792135 |  0.853933 |     0.811443 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

* Kaggle 0.76555

3) CatBoost and DNN

* KFold

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.882682 |  0.870787 |  0.820225 |  0.853933 |  0.837079 |     0.852941 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

* Kaggle 0.76794


# Вывод лучшей моделью оказалась первая: она состоит из Линейной регрессии, К ближайших соседей, Случайного леса, CatBoost и DNN

* KFold

```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.871508 |  0.848315 |  0.797753 |  0.842697 |  0.853933 |     0.842841 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

* Kaggle 0.77033