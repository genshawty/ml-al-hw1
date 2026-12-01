# ДЗ 1. Предсказание цены автомобиля

Цель - предсказать `selling_price` по характеристикам автомобиля. Все эксперименты и результаты ячеек сохранены в [ноутбуке](HW1_Regression_with_inference_base.ipynb).

## Что сделал

- Посмотрел пропуски, дубли и распределения. В трейне осталось 5840 строк после удаления дублей по признакам. В тесте 1000 строк.
- Привёл числовые поля к нужным типам, заполнил пропуски медианами из трейна. На графиках видна связь цены с годом выпуска, мощностью и типом коробки.
- Сравнил линейную регрессию, Lasso и ElasticNet на числовых признаках. Для Ridge добавил категориальные признаки и `seats` через OneHotEncoder. Параметры подбирал по R2 на 10 фолдах.

## Результаты на тесте

| Модель | R2 | MSE | Прогнозы в пределах 10% |
| --- | ---: | ---: | ---: |
| Линейная регрессия | 0.594 | 2.33e11 | 22.7% |
| Линейная регрессия со стандартизацией | 0.594 | 2.33e11 | 22.7% |
| Lasso по умолчанию | 0.594 | 2.33e11 | 22.7% |
| Lasso после подбора | 0.559 | 2.54e11 | 22.6% |
| ElasticNet после подбора | 0.560 | 2.53e11 | 24.5% |
| Ridge с категориальными признаками | **0.645** | **2.04e11** | **24.8%** |

Лучший результат дала Ridge с `alpha=10`. На трейне у неё R2 = 0.654 и MSE = 9.92e10. На тесте 248 из 1000 прогнозов попали в допуск 10% от реальной цены.

Одна стандартизация не улучшила линейную модель, потому что она меняет масштаб коэффициентов без изменения прогнозов. Lasso и ElasticNet, выбранные по среднему R2 на фолдах, дали на отдельном тесте R2 около 0.56 против 0.594 у обычной линейной регрессии.

## Модель

[ridge_model.pickle](ridge_model.pickle) хранит обученный Ridge, StandardScaler, OneHotEncoder, список входных столбцов и медианы из трейна. Файл проверен на Python 3.12 со scikit-learn 1.9.1.

Пример прогноза по CSV с признаками машины.

```python
import pickle

import pandas as pd

with open("ridge_model.pickle", "rb") as file:
    artifact = pickle.load(file)

cars = pd.read_csv("cars.csv")
features = cars[artifact["feature_columns"]].copy()
for column in ("mileage", "engine", "max_power"):
    values = features[column].astype("string").str.split().str[0]
    features[column] = pd.to_numeric(values, errors="coerce").astype(float)
features = features.fillna(artifact["train_medians"]).astype({"engine": "int64", "seats": "int64"})
predictions = artifact["pipeline"].predict(features)
```
