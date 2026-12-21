### Цель: Попробовать разные DNN Модели.
1. Начните с простой MLP из двух слоев и функции активации посредине
2. Попробуйте добавить больше слоев
3. Добавьте Batchnorm
4. Попробуйте добавить Dropout с разными значениями
5. Попробуйте разные размеры линейных слоев и разные функции активации
6. Попробуйте разные оптимизаторы
7. Попробуйте использовать scheduler (например, косинусовый)
8. Попробуйте разные параметры для обучения (LR, batchsize, n_epochs, loss_fn)
9. (Задание со звездочкой) попройте добавить Embedding слой для категориальных фичей

### Начало тренировки:

#### BaseLine
1) Начнем с Baseline. у нас будет двухслойная модель с функцией активацией relu. Ниже указан код с моделью, оптимизатором и функцией потерь
```python
    model = nn.Sequential(
        nn.Linear(17, 50),
        nn.ReLU(),
        nn.Linear(50, 1)
    )
    loss_fn = nn.BCEWithLogitsLoss()
    optim = torch.optim.SGD(params=model.parameters(), lr=1e-1)
```

В качестве гиперпараметров укажем: learning rate для  SGD, количество эпох 20
Ниже видим, графики наших результатов accuracy и loss за каждую эпоху на  train и  val выборке

<img src="accuracy_baseline_dnn.png" alt="Accuracy Plot" width="400"/>
<img src="./loss_baseline_dnn.png" alt="Accuracy Plot" width="400"/>

По графикам не вижу переобучение. Accuracy val  и  train стремятся вверх, расхождения нет. Loss в конце начинает подниматься, но возможно это небольшой скачок

Результирующие веса сохранил в checkpoint_baseline.pth
Текущий accuracy на последней выборке для  val равен '0.8101'

#### Меняем количество слоев
2) Попробуем поигратся со слоями
* 2.1 Первая модель будет трехслойная.Результаты хранятся в checkpoint_2_1_three_layers.pth

```python
model = nn.Sequential(
    nn.Linear(17, 50),
    nn.ReLU(),
    nn.Linear(50, 50),
    nn.ReLU(),
    nn.Linear(50, 50),
)
```

Ниже видим, графики наших результатов accuracy и loss за каждую эпоху на  train и  val выборке
<img src="2_1_accuracy_three_layers_dnn.png" alt="Accuracy Plot" width="400"/>
<img src="2_1_loss_three_layers_dnn.png" alt="Accuracy Plot" width="400"/>

Текущий accuracy  на последней выборке val равен '0.7821'
Ничего не могу сказать на данный момент относительно результатов. Кажется началось переобучение, тк  accuracy val начала расходиться с  accuracy train

* 3.1 Попробуем семислойную модель

```python
model = nn.Sequential(
    nn.Linear(17, 50),
    nn.ReLU(),
    nn.Linear(50, 50),
    nn.ReLU(),
    nn.Linear(50, 50),
    nn.ReLU(),
    nn.Linear(50, 50),
    nn.ReLU(),
    nn.Linear(50, 50),
    nn.ReLU(),
    nn.Linear(50, 50),
    nn.ReLU(),
    nn.Linear(50, 1),
)
```

Ниже видим, графики наших результатов accuracy и loss за каждую эпоху на  train и  val выборке
<img src="2_2_accuracy_seven_layers_dnn.png" alt="Accuracy Plot" width="400"/>
<img src="2_2_loss_seven_layers_dnn.png" alt="Accuracy Plot" width="400"/>

Текущий accuracy  на последней выборке val равен '0.6145'.  Если посмотреть соотношение погибших к общему числу пассажиров получим 0.6166. Наша модель не дообучилась и решила просто всем пассажирам предсказывать смерть.

3)  Попробуем использовать пять слоев

```python
model = nn.Sequential(
    nn.Linear(17, 50),
    nn.ReLU(),
    nn.Linear(50, 50),
    nn.ReLU(),
    nn.Linear(50, 50),
    nn.ReLU(),
    nn.Linear(50, 50),
    nn.ReLU(),
    nn.Linear(50, 1),
)
```
Веса модели сохранены в checkpoint_2_3_five_layers.pth
Ниже видим, графики наших результатов accuracy и loss за каждую эпоху на  train и  val выборке

<img src="2_3_accuracy_five_layers_dnn.png" alt="Accuracy Plot" width="400"/>
<img src="2_3_loss_five_layers_dnn.png" alt="Accuracy Plot" width="400"/>

Видно, что модель долгое время просто предсказывала всем смерть. Думаю, что тут влияют такие гиперпараметры, как lr и  epoch. В данном случае, если бы мы увеличили lr модель бы не была в таком застое, так же и со моделью из семи слоев. Наилучший результат на валидационной выборке равен 0.7542

#### Добавляем  BatchNorm
4) Добавим BatchNorm к нашей наилучшей модели

```python
model = nn.Sequential(
    nn.Linear(17, 50),
    nn.BatchNorm1d(50),
    nn.ReLU(),
    nn.Linear(50, 1)
)
```
Веса модели сохранены в checkpoint_batch_norm_two_layers.pth


Веса модели сохранены в checkpoint_2_3_five_layers.pth
Ниже видим, графики наших результатов accuracy и loss за каждую эпоху на  train и  val выборке

<img src="2_4_accuracy_batch_norm_2_layers.png" alt="Accuracy Plot" width="400"/>
<img src="2_4_loss_batch_norm_2_layers.png" alt="Accuracy Plot" width="400"/>


По графикам видно, что точность постепенно расходится, а loss держит постоянное расстояние
Наилучший результат на валидационной выборке равен '0.7877'

5) Пусть будет теперь три слоя
```python
model = nn.Sequential(
    nn.Linear(17, 50),
    nn.BatchNorm1d(50),
    nn.ReLU(),
    nn.Linear(50, 50),
    nn.BatchNorm1d(50),
    nn.ReLU(),
    nn.Linear(50, 1)
)
```

Результаты сохранил в  2_5_checkpoint_batch_norm.pth

Веса модели сохранены в checkpoint_2_3_five_layers.pth
Ниже видим, графики наших результатов accuracy и loss за каждую эпоху на  train и  val выборке

<img src="2_5_accuracy_batch_norm.png" alt="Accuracy Plot" width="400"/>
<img src="2_5_loss_batch_norm.png" alt="Accuracy Plot" width="400"/>

Модель быстро обучается в первые эпохи. Затем train accuracy продолжает расти, а validation accuracy колеблется без устойчивого улучшения. Train loss становится ниже, тогда как validation loss выходит на плато. Наблюдаются признаки переобучения. Улучшение относительно baseline этим экспериментом не подтверждено. Лучший результат равен 0.7765

#### Dropout
6) Пробуем  Dropout

```python
    model = nn.Sequential(
        nn.Linear(17, 50),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(50, 1)
    )
```

Веса модели сохранены в checkpoint_5.pth
Ниже видим, графики наших результатов accuracy и loss за каждую эпоху на  train и  val выборке

<img src="accuracy_5.png" alt="Accuracy Plot" width="400"/>
<img src="5_loss.png" alt="Accuracy Plot" width="400"/>

Лучший результат '0.8045'. Мы видим очень хороший графики, видно что модель обучается loss  падает accuracy  растет. Расхождений нет. Попробуем теперь увеличить количество слоев и тем самым добавить еще  dropout

7) Один скрытый слой с двумя dropout

```python
    model = nn.Sequential(
        nn.Linear(17, 50),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(50, 50),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(50, 1)
    )
```
Веса модели сохранены в checkpoint_6.pth
Ниже видим, графики наших результатов accuracy и loss за каждую эпоху на  train и  val выборке

<img src="accuracy_6.png" alt="Accuracy Plot" width="400"/>
<img src="loss_6.png" alt="Accuracy Plot" width="400"/>

Лучший результат '0.7877'. Рассхождения в графиках между val и  accuracy наблюдаются. Хочу попробовать увеличить количество эпох с 20 до 100 Веса модели сохранены в checkpoint_6_1.pth. Лучший результат равен '0.8156'

<img src="accuracy_6_1.png" alt="Accuracy Plot" width="400"/>
<img src="loss_6_1.png" alt="Accuracy Plot" width="400"/>



Графики уже не такие гладкие. Идут постоянные скачки. по графику предполагаю, что модель начинет переобучаться на 60 эпохе. Результат оказался тот же '0.8156'.

#### Разные функции активации

8) Теперь я хочу попробовать разные функции активации
- Sigmoid. Лучший результат '0.8101'
- tanh. Лучший результат '0.8045'
- leaky relu. Лучший результат при negative_slope=0.01 равен '0.7933'.

количество эпох 100 lr=0.2

####  Разные оптимизаторы

9) Попробуем разные оптимизаторы

- momentum
- nesterov
- adagrad
- rmsprop
- adam
- adamW

Хочу взять модель из пункта 7 с двумя dropout
```python
    model = nn.Sequential(
        nn.Linear(17, 50),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(50, 50),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(50, 1)
    )
```
sgd я уже пробовал в пункте 7, поэтому 0.8156 оставим за  baseline


**Momentum**
    Испробовал много разных эпох, lr, momentum получил тот же результат **0.8156**. На данный момент
    **epoch = 120, lr=0.05, momentum=0.3**

    Попробовав разные варианты вот, что я получил

    epoch = 200, lr=0.05, momentum=0.9. Результат='0.8268'
    epoch = 200, lr=0.7, momentum=0.3. Результат '0.8324'

**Nesterow**

    epoch=85, lr=0.5, momentum=0.4. Результат  '0.8156'
    epoch = 190, lr=0.003, momentum=0.9. Результат '0.8101'
    Попробуем увеличить  lr
    epoch = 200, lr=0.08, momentum=0.9. Результат '0.8380'

**Adagrad**

    epoch = 100, lr=0.3. Текущая ошибка: 0.8268
Это наилучший результат, пытаясь подобрать другие параметры, график  val accuracy стремился вверх. не удалось получить более высокие результаты

**rmsprop**
    epoch=100, lr=0.01, alpha=0.3. Текущая ошибка: 0.7989
    epoch=100, lr=0.01, alpha=0.5. Текущая ошибка: 0.8156
    epoch=100, lr=0.01, alpha=0.7. Текущая ошибка: 0.8212
Тут тоже не получается увидеть зависимость, почти всегла графики непостоянны или начинается подъем val loss

**adam**
    epoch=100, lr=0.01, betas=(0.4, 0.1). Текущая ошибка: 0.8212

**adamW**
    Не хватило сил на это. попробовать потом

10) sheduler
Пробовать я их не буду. Нет времени. Займусь этим в следующем проекте. Также, как и  Embeding


### Результаты

| Этап | Лучшая CV accuracy |
|---|---:|
| Baseline | 0.8101 |
| Меняем количество слоев | 0.7821 |
| Добавляем  BatchNorm | 0.7877  |
| Dropout | 0.8156 |
| Разные функции активации (Лучший  Sigmoid) | 0.8101 |
| Разные оптимизаторы (Лучший Nesterov)| 0.834995 |

Лучшая модель оказалась **Nesterow** epoch = 200, lr=0.08, momentum=0.9. Результат '0.834995'

```json
{
    "model": {
        "name": "dnn",
        "parameters": {
            "seed": 42,
            "epochs": 20,
            "hidden_layers": [
                {"units": 50, "dropout": 0.5},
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

* KFold
```
+-----------+-----------+-----------+-----------+-----------+--------------+
|   0 Kfold |   1 Kfold |   2 Kfold |   3 Kfold |   4 Kfold |   Mean KFold |
+===========+===========+===========+===========+===========+==============+
|  0.854749 |  0.853933 |  0.808989 |  0.831461 |  0.825843 |     0.834995 |
+-----------+-----------+-----------+-----------+-----------+--------------+
```

* Kaggle 0.77033