# Регрессия · как предсказать число

**[Открыть готовый ноутбук](Regression.ipynb)** · [Скачать .ipynb](https://raw.githubusercontent.com/terracodum/ml-demo-cheatsheet/main/Regression.ipynb) · [Приложение](app.py) · [Классификация](README.md) · [Общие ошибки](README.md#ошибки)

| Что нужно сделать | Раздел |
|---|---|
| Понять, что перед тобой регрессия, настроить файлы | [А1. Данные и настройки](#input) |
| Проверить y, нули, хвосты, пропуски, дубли и утечки | [А2. Аудит](#audit) · [Проблемные значения](#target) |
| Выбрать train/test и CV по строкам, людям или времени | [А3. Разбиение](#split) |
| Исследовать связи и показать графики | [В1. Анализ](#eda) |
| Собрать Pipeline, логарифмировать X или y | [В2. Предобработка](#pipeline) · [Как выбрать преобразование](#log) |
| Выбрать MAE, RMSE, R², MAPE или RMSLE | [Метрики с примерами](#metrics) |
| Объяснить выбор модели и настроить параметры | [Справочник регрессоров](#models) |
| Сравнить с константой, обучить три модели и настроить их | [В3. Baseline, GridSearchCV и Optuna](#search) |
| Проверить результат, найти систематические ошибки | [В4. Отложенная выборка](#test) · [В5. Остатки](#residuals) |
| Объяснить важность, переобучение, ошибки на дорогих объектах | [В6. Важность](#importance) · [Что менять](#diagnosis) |
| Выгрузить число, передать модель в Streamlit | [С1. Инференс](#predict) · [С2. Дашборд](#app) |
| Дали фиксированное разбиение, интервалы или другой формат ответа | [Другие условия](#extra) · [Текст для отчёта](#report) |

**Если надо быстро начать.** Запускай ячейки А1–С1 сверху вниз. Пример генерирует учебные заказы доставки прямо в памяти. В приложении получится прогноз стоимости в рублях. Для своего файла поменяй настройки А1. В конце появятся `regression.joblib`, `regression_input.csv` и `regression_predictions.csv` в рабочей папке. Повторный запуск обновляет эти файлы.

## Основной маршрут

<a name="input"></a>

### А1. Что дано и что предсказать

Спроси, имеет ли смысл величина промаха. У двух заказов с ценой 450 и 500 ₽ разница 50 ₽. Её можно оценить через MAE. Если 450 и 500 — коды двух товаров, важен сам факт правильного выбора класса. Для количества продаж с допустимыми значениями 0, 1, 2, … часто подходит регрессия для счётных данных.

| Настройка | Как менять под условие |
|---|---|
| `FILE` | `None` запускает пример. Для своего CSV укажи имя, например `"train.csv"` |
| `ROOT, SEP, DECIMAL` | Папка, разделитель столбцов, десятичный знак. Например `Path(".")`, `";"`, `","` |
| `TARGET, LABELS` | Имя числовой цели и необязательный файл с ответами в том же порядке. Если цель уже внутри FILE, оставь `LABELS = None` |
| `ID` | Уникальный ключ строки для выгрузки. При отсутствии поставь `None` |
| `GROUP` | Сущность, которая повторяется, например магазин или клиент. Для независимых объектов без групп укажи `None` |
| `TIME` | Дата события. При отсутствии укажи `None`. Ячейка А3 исключает её из признаков |
| `DROP` | Служебные поля и признаки, которые станут известны позже. Например `["actual_finish", "paid_total"]` |
| `SPLIT` | `"random"`, `"group"` или `"time"` по сценарию прогноза |
| `METRIC` | `"mae"`, `"rmse"` или `"r2"`. В таблице будет положительная величина ошибки или обычный R² |
| `LOG_Y` | `True` для проверки логарифма неотрицательной цели. Метрики и прогноз останутся в исходных единицах |
| `SEARCH, TRIALS` | `"grid"` для сетки или `"optuna"` для поиска по диапазонам. Попытки считаются отдельно для каждой модели |

```python
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

ROOT = Path(".")
FILE, LABELS = None, None
SEP, DECIMAL = ",", "."
TARGET, ID = "price", "order_id"
GROUP, TIME = "shop_id", "order_day"
DROP = []
SPLIT, GAP = "group", 0
SEED, N_FOLDS = 42, 3
SEARCH, TRIALS = "grid", 5
METRIC, LOG_Y = "mae", False

if FILE is None:
    rng = np.random.default_rng(SEED)
    n = 720
    distance = rng.gamma(2.5, 3, n)
    weight = rng.lognormal(0.5, 0.8, n)
    express = rng.choice(["обычная", "экспресс"], n, p=[0.7, 0.3])
    shops = rng.integers(0, 36, n)
    price = (85 + 18 * distance + 9 * weight + 95 * (express == "экспресс")
             + 25 * (distance > 10) + rng.normal(0, 12 + distance, n))
    data = pd.DataFrame({
        "order_id": [f"{i:05d}" for i in range(n)],
        "shop_id": shops,
        "order_day": pd.date_range("2025-01-01", periods=n, freq="4h").normalize(),
        "distance_km": distance, "weight_kg": weight, "service": express,
        "price": np.maximum(price, 0).round(2),
    })
    data.loc[::19, "weight_kg"] = np.nan
    data.loc[::37, "service"] = np.nan
else:
    text_ids = {col: "string" for col in (ID, GROUP) if col}
    data = pd.read_csv(ROOT / FILE, sep=SEP, decimal=DECIMAL, dtype=text_ids)
    if LABELS is not None:
        labels = pd.read_csv(ROOT / LABELS, sep=SEP, decimal=DECIMAL)
        assert len(data) == len(labels) and TARGET not in data
        data[TARGET] = labels[TARGET].to_numpy()

print("Размер", data.shape)
display(data.head(), data.dtypes)
```

Если для меток другой разделитель, поменяй `sep` во втором чтении. При наличии ключа наблюдения используй [объединение с проверкой кратности](README.md#чтение). Если есть отдельный test без цели, отложи его до С1.

<a name="audit"></a>

### А2. Проверить цель, пропуски и утечки

```python
assert TARGET in data, f"Проверь TARGET и разделитель. Поля: {data.columns.tolist()}"
target_values = pd.to_numeric(data[TARGET], errors="coerce")
invalid = data[TARGET].notna() & target_values.isna()
if invalid.any():
    display(data.loc[invalid, TARGET].value_counts().head())
    raise ValueError("Разбери неверный формат цели. Проверь валюту и десятичный знак.")
if np.isinf(target_values.dropna()).any():
    raise ValueError("В цели есть бесконечность, проверь источник")

unlabeled = data.loc[target_values.isna()].drop(columns=TARGET).copy()
clean = data.loc[target_values.notna()].copy()
clean[TARGET] = target_values.loc[clean.index]
print("С ответом / без ответа", len(clean), len(unlabeled))
print("Полных копий", clean.duplicated().sum())
display(clean.isna().sum().sort_values(ascending=False), clean[TARGET].describe())
assert clean[TARGET].nunique() > 1, "Цель постоянна, проверь постановку"
if ID is not None:
    print("Повторов ID", clean[ID].duplicated().sum())

excluded = list(dict.fromkeys([col for col in [TARGET, ID, GROUP, TIME, *DROP] if col]))
X = clean.drop(columns=excluded)
y = clean[TARGET]
assert len(X.columns) > 0
print("Вход модели", X.columns.tolist())
```

**Что исключить.** Если прогнозируем стоимость при оформлении, итог платежа, фактическое время доставки и рассчитанная после поездки скидка раскрывают будущее. В `DROP` перечисли такие поля. Технические копии удали перед созданием X и y, если установлено их происхождение. При нескольких заказах одного магазина сохрани разные заказы. Для объектов без разметки y не заполняют медианой. [Больше случаев](#target)

<a name="split"></a>

### А3. Как делить регрессию без утечек

| Что нужно предсказывать | Внешняя проверка | Фолды внутри train |
|---|---|---|
| Новые независимые заказы из той же совокупности | Случайные 20 % строк | KFold с перемешиванием |
| Заказы из магазинов, которых модель ещё не видела | Целые магазины | GroupKFold по магазину |
| Заказы следующего месяца | Последние даты, одна дата целиком на одной стороне | TimeSeriesSplit по упорядоченным датам |
| Будущее новых магазинов | Новые даты и только ранее не встречавшиеся магазины | Повтори оба ограничения в каждой валидации. [Схема](DECISIONS.md#time) |

В обычной регрессии почти каждое y может быть уникальным. Для `train_test_split` достаточно случайного разбиения независимых строк. `stratify=y` ожидает повторяющиеся классы. Для групп доля 0.2 относится к группам, для времени — к уникальным датам.

```python
from sklearn.model_selection import (
    train_test_split, KFold, GroupKFold, GroupShuffleSplit, TimeSeriesSplit,
)

if SPLIT == "random":
    tr, te = train_test_split(np.arange(len(X)), test_size=0.2, random_state=SEED)
    cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(cv.split(X.iloc[tr]))
elif SPLIT == "group":
    assert GROUP and clean[GROUP].notna().all()
    groups = clean[GROUP]
    holdout = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(holdout.split(X, y, groups))
    g_train = groups.iloc[tr]
    assert set(g_train).isdisjoint(groups.iloc[te])
    assert g_train.nunique() >= N_FOLDS, "Сократи число фолдов"
    cv = GroupKFold(n_splits=N_FOLDS)
    folds = list(cv.split(X.iloc[tr], y.iloc[tr], groups=g_train))
elif SPLIT == "time":
    assert TIME and GAP >= 0
    day = pd.to_datetime(clean[TIME], errors="raise").dt.normalize()
    assert day.notna().all()
    dates = np.sort(day.unique())
    cut = int(len(dates) * 0.8)
    train_dates = dates[:cut - GAP]
    assert cut - GAP > N_FOLDS, "Мало дат для такого GAP и числа фолдов"
    tr = np.flatnonzero(day.isin(train_dates))
    te = np.flatnonzero(day.isin(dates[cut:]))
    assert day.iloc[tr].max() < day.iloc[te].min()
    train_time = day.iloc[tr]
    cv = TimeSeriesSplit(n_splits=N_FOLDS, gap=GAP)
    folds = []
    for past, future in cv.split(train_dates):
        fit = np.flatnonzero(train_time.isin(train_dates[past]))
        val = np.flatnonzero(train_time.isin(train_dates[future]))
        folds.append((fit, val))
else:
    raise ValueError("Выбери random, group или time")

X_train, X_test = X.iloc[tr], X.iloc[te]
y_train, y_test = y.iloc[tr], y.iloc[te]
print("Размеры train и test", X_train.shape, X_test.shape)
for number, (fit, val) in enumerate(folds, 1):
    assert not np.intersect1d(fit, val).size
    if SPLIT == "group":
        assert set(g_train.iloc[fit]).isdisjoint(g_train.iloc[val])
    if SPLIT == "time":
        assert train_time.iloc[fit].max() < train_time.iloc[val].min()
    if METRIC == "r2":
        assert y_train.iloc[val].nunique() > 1, "Для R² нужен разброс на валидации"
    print("Фолд", number, "обучение / валидация", len(fit), len(val))
```

Индексы в `folds` относятся к позициям внутри `X_train`. Данные test не участвуют в выборе модели. `GAP` пропускает наблюдаемые дни между обучением и прогнозом. Если метка появляется через семь календарных дней, проверь доступность ответов по реальным датам, особенно при пропущенных днях. Для почасового прогноза измени гранулярность `normalize()` на `dt.floor("h")`.

<a name="eda"></a>

### В1. Связи между признаками и с числовой целью

Построй гистограмму y только на train. Пирсон показывает линейную зависимость, Спирмен — монотонную, Кендалл — согласованность рангов. Для связи с числовой целью сопоставь корреляции, F-статистику линейной регрессии и взаимную информацию. MI может обнаружить зависимость с изгибом, при которой линейная корреляция около нуля.

```python
from sklearn.feature_selection import f_regression, mutual_info_regression

print("Нули и отрицательные значения", y_train.eq(0).sum(), y_train.lt(0).sum())
display(y_train.quantile([0, .01, .25, .5, .75, .95, .99, 1]))
y_train.hist(bins=30)
plt.xlabel(TARGET)
plt.ylabel("Число наблюдений")
plt.show()

num = X_train.select_dtypes(include="number")
num = num.loc[:, num.nunique() > 1]
if num.shape[1] >= 2:
    for method in ("pearson", "spearman", "kendall"):
        corr = num.corr(method=method)
        upper = np.triu(np.ones(corr.shape, dtype=bool), k=1)
        pairs = corr.where(upper).stack().dropna()
        print(method)
        display(pairs.sort_values(key=abs, ascending=False).head(5))
        view = corr.iloc[:12, :12]
        fig, ax = plt.subplots(figsize=(6, 4))
        image = ax.imshow(view, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(view)), view.columns, rotation=90)
        ax.set_yticks(range(len(view)), view.index)
        ax.set_title(method)
        fig.colorbar(image, ax=ax)
        plt.tight_layout()
        plt.show()

if num.shape[1]:
    filled = num.fillna(num.median())
    f_stat, p_value = f_regression(filled, y_train)
    associations = pd.DataFrame({
        "Pearson": filled.corrwith(y_train),
        "Spearman": filled.corrwith(y_train, method="spearman"),
        "F": f_stat, "p": p_value,
        "MI": mutual_info_regression(filled, y_train, random_state=SEED),
    }, index=filled.columns)
    display(associations.sort_values("MI", ascending=False).head(10))
    leader = associations["MI"].idxmax()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    associations["MI"].nlargest(8).sort_values().plot.barh(ax=axes[0], title="MI с целью")
    axes[1].scatter(num[leader], y_train, alpha=0.4)
    axes[1].set(xlabel=leader, ylabel=TARGET)
    plt.tight_layout()
    plt.show()

for col in X_train.select_dtypes(exclude="number").columns[:3]:
    table = y_train.groupby(X_train[col], dropna=False).agg(["count", "mean", "median", "std"])
    print(col)
    display(table.sort_values("count", ascending=False).head(10))
```

Медианы здесь заполняют пропуски для описательной таблицы. В модели они будут вычисляться заново на каждом фолде. Для категорий сравни размер групп, медиану и разброс y. Для связи двух категорий пригодится [V Крамера](README.md#категории). Если одна категория встречается единожды, её среднее ненадёжно. При зависимых измерениях обычные p-значения требуют осторожности.

<a name="pipeline"></a>

### В2. Собрать обработку и регрессор

`Pipeline` получает сырой DataFrame. Числа получают медиану и масштабирование, категории — самое частое значение и One-Hot. Разбиение по типам происходит после добавления новых полей. `TransformedTargetRegressor` оборачивает только последний шаг, поэтому входные имена по-прежнему доступны через `best.feature_names_in_`.

```python
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

feature_step = None
# Для логарифма входного поля положи features.py рядом и раскомментируй строки ниже.
# from features import AddFeatures
# feature_step = AddFeatures(log_cols=("distance_km",))

prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
     make_column_selector(dtype_include="number")),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
     make_column_selector(dtype_exclude="number")),
])

if LOG_Y:
    assert y_train.ge(0).all(), "В этом примере логарифм применяем к неотрицательной цели"
PREFIX = "model__regressor__" if LOG_Y else "model__"

def make_regressor(estimator):
    """Собрать новый пайплайн для одной конфигурации."""
    regressor = clone(estimator)
    if LOG_Y:
        regressor = TransformedTargetRegressor(
            regressor=regressor, func=np.log1p, inverse_func=np.expm1
        )
    steps = []
    if feature_step is not None:
        steps.append(("features", clone(feature_step)))
    steps.extend([("prep", clone(prep)), ("model", regressor)])
    return Pipeline(steps)
```

Для логарифма X указывай исходные столбцы в `AddFeatures`. Для логарифма y переключай `LOG_Y` в А1 и перезапускай В2 и подбор. Прогноз `predict` уже в исходной шкале. [Когда это оправдано](#log)

<a name="search"></a>

### В3. Сравнить с константой и настроить три модели

Сначала проверь, сколько теряет прогноз одной константой. Медиана минимизирует абсолютную ошибку, среднее — сумму квадратов. Для RMSE и R² берём среднее. У sklearn оценка выше считается лучше, поэтому MAE и RMSE представлены с минусом. В таблице ниже знак возвращается один раз.

```python
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, cross_val_score, cross_validate

scoring = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}[METRIC]
sign = 1 if METRIC == "r2" else -1
strategy = "median" if METRIC == "mae" else "mean"
dummy = DummyRegressor(strategy=strategy)
dummy_cv = cross_val_score(dummy, X_train, y_train, scoring=scoring, cv=folds, error_score="raise")
print("Ориентир", strategy, METRIC, sign * dummy_cv.mean())

candidates = {
    "Ridge": (Ridge(), {"alpha": [0.1, 1.0, 10.0]}),
    "Forest": (RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=1),
               {"max_depth": [8, None], "min_samples_leaf": [1, 5]}),
    "Boosting": (HistGradientBoostingRegressor(random_state=SEED, early_stopping=False),
                 {"max_leaf_nodes": [15, 31], "learning_rate": [0.05, 0.1]}),
}
```

**Optuna.** Ячейку с определением функции можно выполнять при любом режиме. При `SEARCH = "optuna"` каждая модель получает собственное исследование с одинаковым числом попыток. Оцениваем на тех же фолдах и в тех же единицах, что и у сетки. Для `neg_mean_absolute_error` максимизируем отрицательный MAE.

```python
def tune_regression(name, estimator):
    """Найти параметры одной модели в заданных диапазонах."""
    import optuna

    def objective(trial):
        if name == "Ridge":
            trial.suggest_float("alpha", 1e-3, 100.0, log=True)
        elif name == "Forest":
            trial.suggest_int("max_depth", 4, 20)
            trial.suggest_int("min_samples_leaf", 1, 10)
        elif name == "Boosting":
            trial.suggest_int("max_leaf_nodes", 7, 31)
            trial.suggest_float("learning_rate", 0.03, 0.2, log=True)
        else:
            raise ValueError("Задай диапазоны для новой модели")
        candidate = clone(estimator).set_params(**trial.params)
        scores = cross_validate(make_regressor(candidate), X_train, y_train,
                                cv=folds, scoring=scoring, return_train_score=True,
                                error_score="raise")
        trial.set_user_attr("train", float(scores["train_score"].mean()))
        trial.set_user_attr("std", float(scores["test_score"].std()))
        return float(scores["test_score"].mean())

    sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=3)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=TRIALS)
    trial = study.best_trial
    return trial.params, trial.user_attrs["train"], trial.value, trial.user_attrs["std"]
```

**Общий запуск.** Для каждой модели выбираем параметры по CV и собираем таблицу по её лучшей конфигурации. Оценки train и разброс по фолдам берём из результатов поиска. При ограниченном времени можно уменьшить сетки. В конце обучаем победителя на полном train.

```python
assert SEARCH in {"grid", "optuna"}
rows, selected = [], {}
for name, (estimator, params) in candidates.items():
    if SEARCH == "grid":
        grid = {PREFIX + key: values for key, values in params.items()}
        search = GridSearchCV(make_regressor(estimator), grid, scoring=scoring,
                              cv=folds, refit=False, return_train_score=True, n_jobs=1, error_score="raise")
        search.fit(X_train, y_train)
        chosen = {key.removeprefix(PREFIX): value for key, value in search.best_params_.items()}
        idx = search.best_index_
        train_score = search.cv_results_["mean_train_score"][idx]
        cv_score = search.best_score_
        spread = search.cv_results_["std_test_score"][idx]
    else:
        chosen, train_score, cv_score, spread = tune_regression(name, estimator)

    selected[name] = make_regressor(clone(estimator).set_params(**chosen))
    rows.append({"модель": name, "параметры": chosen,
                 "train": sign * train_score, "CV": sign * cv_score, "std CV": spread})
    print(name, METRIC, rows[-1]["CV"], chosen)

results = pd.DataFrame(rows).sort_values("CV", ascending=METRIC != "r2")
display(results)
winner = results.iloc[0]["модель"]
best = selected[winner].fit(X_train, y_train)
print("Победитель", winner, "ориентир CV", sign * dummy_cv.mean())
```

Если все три варианта проигрывают константе, укажи это в выводе. Проверь соответствие X и y, доступность признаков и сдвиг между периодами. Усложнение модели само по себе не гарантирует улучшения. [Параметры и варианты](#models)

<a name="test"></a>

### В4. Посчитать ошибки на отложенной выборке

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score

def regression_metrics(actual, predicted):
    """Вернуть метрики в исходной шкале и среднее смещение."""
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MedAE": median_absolute_error(actual, predicted),
        "R²": r2_score(actual, predicted) if actual.nunique() > 1 else np.nan,
        "среднее факт − прогноз": np.mean(actual.to_numpy() - predicted),
    }

dummy.fit(X_train, y_train)
pred = best.predict(X_test)
assert np.isfinite(pred).all()
test_scores = pd.DataFrame({
    "Константа": regression_metrics(y_test, dummy.predict(X_test)),
    winner: regression_metrics(y_test, pred),
}).T
display(test_scores)
```

Положительное среднее `факт − прогноз` означает, что модель в среднем недооценивает величину. Взаимная компенсация ошибок может дать смещение около нуля при большом MAE. Если в условии требуется test для всех кандидатов, см. [дополнительные блоки](#extra).

<a name="residuals"></a>

### В5. Посмотреть остатки и самые крупные промахи

```python
errors = pd.DataFrame({"факт": y_test, "прогноз": pred}, index=y_test.index)
errors["остаток"] = errors["факт"] - errors["прогноз"]
errors["модуль"] = errors["остаток"].abs()
if ID:
    errors.insert(0, ID, clean.loc[errors.index, ID])
display(errors.nlargest(10, "модуль"))
print("90-й процентиль абсолютной ошибки", errors["модуль"].quantile(0.90))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
edges = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
axes[0].scatter(y_test, pred, alpha=0.45)
axes[0].plot(edges, edges, "--", color="black")
axes[0].set(xlabel="Факт", ylabel="Прогноз", title="Идеал на диагонали")
axes[1].scatter(pred, errors["остаток"], alpha=0.45)
axes[1].axhline(0, color="black")
axes[1].set(xlabel="Прогноз", ylabel="Факт − прогноз", title="Остатки")
axes[2].hist(errors["остаток"], bins=25)
axes[2].set(xlabel="Факт − прогноз", ylabel="Частота", title="Распределение ошибок")
plt.tight_layout()
plt.show()

if errors["факт"].nunique() >= 4:
    segments = pd.qcut(errors["факт"], q=4, duplicates="drop")
    display(errors.groupby(segments, observed=True).agg(
        объектов=("модуль", "size"), MAE=("модуль", "mean"), смещение=("остаток", "mean")
    ))
```

Веер на графике остатков означает, что разброс ошибки меняется с величиной прогноза. Устойчивая дуга может указывать на пропущенную нелинейность. Разбиение по фактической цели годится для диагностики, но на новых объектах фактическое значение ещё неизвестно. Для решения о следующем эксперименте используй валидацию и сохрани независимую проверку.

<a name="importance"></a>

### В6. Показать важность исходных полей

```python
from sklearn.inspection import permutation_importance

importance = permutation_importance(best, X_test, y_test, scoring="neg_mean_absolute_error",
                                    n_repeats=5, random_state=SEED)
ranking = pd.DataFrame({
    "рост MAE": importance.importances_mean,
    "разброс": importance.importances_std,
}, index=X_test.columns).sort_values("рост MAE", ascending=False)
display(ranking.head(10))
ranking.head(10).iloc[::-1].plot.barh(y="рост MAE", xerr="разброс", legend=False)
plt.xlabel("На сколько вырос MAE после перемешивания")
plt.tight_layout()
plt.show()
```

Здесь единицы важности совпадают с единицами цели. Например, рост MAE на 12 ₽ означает, что после перемешивания столбца средняя абсолютная ошибка стала на 12 ₽ больше. Взаимозаменяемые поля могут скрывать важность друг друга. Для автоматического отбора признаков перенеси эксперимент внутрь train.

<a name="predict"></a>

### С1. Сохранить пайплайн и получить число из сырого CSV

```python
joblib.dump(best, "regression.joblib")
restored = joblib.load("regression.joblib")
np.testing.assert_allclose(restored.predict(X_test), pred)
print("Первая строка", restored.predict(X_test.iloc[[0]])[0])

example = X_test.head(10).copy()
output_id = ID or "order_id"
if ID:
    example.insert(0, ID, clean.loc[example.index, ID])
else:
    example.insert(0, output_id, example.index.astype(str))
example.to_csv("regression_input.csv", index=False)

incoming = pd.read_csv("regression_input.csv", dtype={output_id: "string"})
fields = restored.feature_names_in_.tolist()
output = incoming[[output_id]].copy()
output["predict"] = restored.predict(incoming[fields])
assert np.isfinite(output["predict"]).all()
output.to_csv("regression_predictions.csv", index=False)
display(output.head())
print("Рабочая папка", Path.cwd())
```

Если категориальные коды содержат ведущие нули, задай строковый тип при чтении в А1, С1 и приложении. Пример использует десятичную точку и запятую как разделитель. Округление применяй к финальной выгрузке, когда его требует формат.

<a name="app"></a>

### С2. Запустить Streamlit

Сохрани [app.py](app.py) рядом с `regression.joblib`. Если включал `AddFeatures`, положи рядом и [features.py](features.py). В терминале из этой папки выполни `python -m streamlit run app.py`. Если рядом есть и модель классификации, выбери «Регрессия». На экране прогноза укажи имя ID, загрузи `regression_input.csv` и скачай `predict.csv`. Сравни с `regression_predictions.csv` по ID и числам с учётом точности CSV. Для своего варианта замени в приложении подпись цели и единицы измерения.

## Справочник решений

<a name="target"></a>

### Что делать с числовой целью

| Что обнаружил | Как решить | Что показать в отчёте |
|---|---|---|
| y пропущена у части строк | Проверь, выделены ли они под прогноз. Обучайся на размеченных, сохрани остальные в `unlabeled` | Число размеченных и неразмеченных записей |
| Цена указана как `1 200,50 ₽` | Сначала выясни валюту и единицы. Убери обозначения, пробелы, замени десятичную запятую, проверь результат на нескольких строках | Примеры исходных и преобразованных значений |
| Повторяются объекты с одинаковым X и разным y | Это может быть шум, время, разница между магазинами. Изучи источник и группировку | Число повторов, разброс y и правило обращения с группой |
| Большинство цен малые, есть очень дорогие заказы | Оставь правдоподобные значения. Сравни MAE, RMSE и `LOG_Y` на одних фолдах | Ошибки по диапазонам стоимости и на верхнем хвосте |
| Много настоящих нулей | Проверь, означает ли ноль отсутствие события. Возьми MAE или RMSE. Для неотрицательного счётчика попробуй пуассоновскую модель | Долю нулей, ошибки отдельно для нулей и положительных объектов |
| y бывает отрицательной | Например, прибыль или чистый поток. Оставь размерность цели, проверь MAE, RMSE, R² | Знак, диапазон и примеры ошибок по обе стороны нуля |
| Известны физические границы | Прогноз допускает только значения 0–100 или от нуля. Сравни ограничение результата и исходную модель на валидации | Сколько выходов за границы и как меняется ошибка |
| Число округлено до целого | Оцени, требует ли проверяющий целые ответы. Для ожидаемого количества допустим дробный прогноз | Формат выгрузки и на каком шаге округлял |
| В одной таблице разные валюты или разные масштабы | Сначала приведи к одинаковой единице, используй курс, известный на момент прогноза | Единицу цели и происхождение коэффициента пересчёта |

**Проверка текстовой цены.** Выполняй перед А2, только если строка в таком формате. Числа с другим разделителем тысяч требуют отдельного правила.

```python
def parse_rubles(series):
    text = series.astype("string").str.replace(r"[\s₽]", "", regex=True)
    parsed = pd.to_numeric(text.str.replace(",", ".", regex=False), errors="coerce")
    failed = series.notna() & parsed.isna()
    if failed.any():
        raise ValueError(f"Разбери эти значения: {series[failed].head().tolist()}")
    return parsed

# data[TARGET] = parse_rubles(data[TARGET])
```

<a name="metrics"></a>

### Чем отличаются MAE, RMSE, R², MAPE и RMSLE

Пусть факт равен `[100, 100, 100]`, а прогноз — `[100, 100, 130]`. Абсолютные ошибки равны `[0, 0, 30]`. Тогда MAE = 10, RMSE = √300 ≈ 17.32, медианная ошибка равна 0. Одно крупное расхождение заметнее в RMSE. R² для постоянного факта математически не определён.

| Что важно | Выбор | Как объяснить |
|---|---|---|
| Ошибка на один рубль всегда стоит одинаково | **MAE ↓** | Среднее абсолютное отклонение. MAE = 40 ₽ означает среднюю по модулю ошибку в 40 ₽ |
| Особенно дороги крупные промахи | **RMSE ↓** | Корень среднего квадрата ошибки в тех же единицах. Крупные промахи влияют сильнее |
| Нужна типичная ошибка при тяжёлом хвосте | **MedAE ↓** | У половины объектов абсолютная ошибка не превышает медиану. Покажи также 90-й процентиль |
| Нужно оценить долю объяснённого разброса | **R² ↑** | 1 − сумма квадратов ошибок / сумма квадратов отклонений факта от его среднего. 1 идеально, 0 соответствует константе на уровне среднего этой выборки, отрицательное значение возможно |
| Просят среднюю процентную ошибку, y далеко от нуля | **MAPE ↓** | Среднее от абсолютной ошибки, делённой на модуль факта. В sklearn значение 0.12 означает 12 %. Около нуля результат нестабилен |
| Факт и прогноз неотрицательны, важны пропорции | **RMSLE ↓** | RMSE между log1p факта и log1p прогноза. У больших величин одинаковая кратность промаха даёт близкую ошибку |
| Важна сумма промахов относительно объёма | **WAPE ↓** | Сумма абсолютных ошибок / сумма модулей факта. При нулевом общем объёме не определена |
| Недооценка дороже переоценки | **Pinball loss ↓** | Квантильная модель с q выше 0.5 сдвигает прогноз вверх. Укажи, откуда взялось отношение цен ошибок |

```python
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_log_error

if y_test.abs().min() > 0:
    print("MAPE, %", 100 * mean_absolute_percentage_error(y_test, pred))
if y_test.abs().sum() > 0:
    print("WAPE, %", 100 * np.abs(y_test - pred).sum() / y_test.abs().sum())
if y_test.min() >= 0 and np.min(pred) >= 0:
    print("RMSLE", np.sqrt(mean_squared_log_error(y_test, pred)))
```

**Что передать в поиск.** В А1–В3 доступны три основные метрики. Для другой метрики добавь новую строку в словарь `scoring` и задай её ключ в `METRIC`. Для MAPE используй `"neg_mean_absolute_percentage_error"`, для медианы `"neg_median_absolute_error"`. В В4 выведи и ту метрику, по которой выбирал. У ошибок в sklearn знак отрицательный, при печати В3 его меняет `sign`. Сравнивая средний CV RMSE с общей ошибкой по всем отложенным строкам, помни, что среднее корней и корень из среднего могут отличаться.

**MAE против средней ошибки.** Если два остатка равны +100 ₽ и −100 ₽, среднее смещение равно нулю, но MAE равен 100 ₽. При R² = 0.8 фраза «угадали 80 % объектов» неверна. Эта оценка описывает изменение суммы квадратов ошибок относительно среднего факта.

<a name="log"></a>

### Логарифм признака или цели

| Случай | Что делать | Что будет на входе Streamlit |
|---|---|---|
| Сильно скошено расстояние X | Подключи `AddFeatures(log_cols=("distance_km",))` в В2. К исходному числу добавится логарифм | Исходное расстояние в километрах |
| Сильно скошена стоимость y | Проверь `LOG_Y = True`. Внутри регрессора обучается `log1p(y)`, при прогнозе выполняется `expm1` | Те же входные поля без y. Вернётся стоимость в рублях |
| Логарифмируются и X, и y | Включи оба варианта, оцени на одинаковых фолдах | Исходные столбцы, без ручного логарифма и обратного преобразования |
| Есть отрицательный баланс или прибыль | Оставь `LOG_Y = False`. Если нужна трансформация, отдельно проверь Yeo–Johnson внутри CV | Исходные данные |

Преобразование y меняет задачу оптимизации. Экспонента среднего логарифма обычно отличается от среднего исходных значений. На больших объектах после обратного преобразования возможна систематическая недооценка.

**Сравнить обе шкалы на train.** После В2 и первой ячейки В3 запускай на неотрицательной цели. Меняется только преобразование цели. Оба варианта возвращают прогноз в исходном масштабе.

```python
assert y_train.ge(0).all()
for use_log in (False, True):
    pipe = make_regressor(Ridge(alpha=1.0))
    model = Ridge(alpha=1.0)
    if use_log:
        model = TransformedTargetRegressor(
            regressor=model, func=np.log1p, inverse_func=np.expm1
        )
    pipe.set_params(model=model)
    values = cross_val_score(pipe, X_train, y_train, cv=folds, scoring=scoring, error_score="raise")
    print("Логарифм цели", use_log, METRIC, sign * values.mean(), "std", values.std())
```

Выбери вариант по заданной метрике, затем установи `LOG_Y` и перезапусти В2–В3. Если считаешь MAE, выбирай меньшее значение в рублях. Для R² большее значение лучше.

<a name="models"></a>

### Справочник регрессоров и гиперпараметров

| Модель | Когда выбрать | Что настраивать и почему |
|---|---|---|
| `DummyRegressor` | Понять качество без признаков | `strategy="median"` минимизирует абсолютную ошибку на train, `"mean"` — квадрат ошибки |
| `LinearRegression` | Базовая линейная зависимость и понятные коэффициенты | `fit_intercept=True` добавляет свободный член. При сильной связи признаков проверь Ridge |
| `Ridge` | Много связанных признаков, нужен устойчивый линейный прогноз | `alpha` от 0.001 до 100 для первого поиска. Больше alpha сильнее сжимает веса. Числа масштабируй |
| `Lasso` | Ожидается небольшой набор полезных полей | L1-штраф может занулить коэффициенты. Подбирай `alpha` по логарифмической шкале, проверяй `max_iter` |
| `ElasticNet` | Хочется совместить отбор Lasso и устойчивость Ridge | `alpha` задаёт общую силу, `l1_ratio` — долю L1. Попробуй 0.1, 0.5, 0.9 |
| `HuberRegressor` | Линейная связь и редкие большие остатки | `epsilon` задаёт переход от квадратичного штрафа к линейному. Меньшее значение снижает влияние крупных остатков |
| `DecisionTreeRegressor` | Нужны понятные пороговые правила | `max_depth`, `min_samples_leaf`. Большой лист сглаживает прогноз. `criterion="absolute_error"` использует медиану в листе |
| `RandomForestRegressor` | Нелинейности и взаимодействия на обычных таблицах | `n_estimators` — число деревьев, `max_depth` — глубина, `min_samples_leaf` — размер листа. Сначала проверь глубину и лист |
| `HistGradientBoostingRegressor` | Нелинейная таблица, нужна последовательная коррекция ошибок | `max_iter` — число итераций, `learning_rate` — вклад нового дерева, `max_leaf_nodes` — сложность. При малых выборках снижай `min_samples_leaf` |
| `KNeighborsRegressor` | Близкие точки имеют похожие ответы | `n_neighbors` регулирует локальность. `weights="distance"` усиливает ближних соседей. Обязателен разумный масштаб |
| `SVR` | Небольшая выборка, нужна гладкая нелинейная зависимость | `C` — штраф за ошибки, `epsilon` — допустимое отклонение в шкале цели, `gamma` — локальность RBF. Проверь масштаб X и y |
| `PoissonRegressor` | Количество заказов, звонков, событий при сопоставимой экспозиции | Требует y ≥ 0 и ненулевой суммы. `alpha` — L2-штраф. Логарифмическая связь уже внутри модели, оставь `LOG_Y = False` |
| `CatBoostRegressor` | Много полезных категорий или нужен ещё один бустинг | `depth`, `iterations`, `learning_rate`, `l2_leaf_reg`. Для собственных категорий CatBoost передай сырые категории через `cat_features`. В стандартной В2 уже применяется One-Hot |

**Почему основная тройка.** Ridge проверяет аддитивную зависимость и работает с коррелирующими полями. Лес усредняет деревья и находит пороговые взаимодействия. Бустинг строит следующие деревья по ошибкам предыдущего ансамбля. При прогнозе выше исторического диапазона проверь линейную модель отдельно — среднее значений в листьях случайного леса ограничено диапазоном обучающей цели.

**Добавить альтернативы к сетке.** После определения `candidates`, до общего цикла В3. Ключи словаря параметров здесь совпадают с именами аргументов модели. Код добавит префикс сам. Для Optuna потребуется описать параметры каждой дополнительной модели в `objective`.

```python
from sklearn.linear_model import ElasticNet, HuberRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

alternatives = {
    "ElasticNet": (ElasticNet(max_iter=5000), {"alpha": [0.01, 0.1], "l1_ratio": [0.2, 0.8]}),
    "Huber": (HuberRegressor(max_iter=1000), {"epsilon": [1.35, 2.0]}),
    "Tree": (DecisionTreeRegressor(random_state=SEED),
             {"max_depth": [4, 8], "min_samples_leaf": [2, 10]}),
    "KNN": (KNeighborsRegressor(), {"n_neighbors": [3, 7], "weights": ["uniform", "distance"]}),
    "SVR": (SVR(), {"C": [1, 10, 100], "epsilon": [0.1, 1.0]}),
}
# Например, для проверки дерева вместе с основной тройкой:
# candidates["Tree"] = alternatives["Tree"]
```

**Как читать вложенные параметры.** В В2 регрессор называется `model`. У Ridge без логарифма ключ `model__alpha`. С логарифмом под `model` находится обёртка, поэтому ключ становится `model__regressor__alpha`. Проверь доступные имена через `sorted(make_regressor(Ridge()).get_params())`. При подборе скейлера путь будет `prep__num__standardscaler`, так как числовая ветка собрана через `make_pipeline`.

<a name="diagnosis"></a>

### Если модель ведёт себя странно

| Симптом | Что проверить первым | Что попробовать на CV |
|---|---|---|
| R² < 0 | Метки могли сдвинуться, признаки почти бесполезны или test сильно отличается | Сравнить с Dummy, проверить границы групп и времени, найти доступные на момент прогноза признаки |
| R² близок к 1 у всех | Итоговая сумма в X, точная копия y, информация из будущего, соседние окна | Повторить с честным набором полей и независимыми группами |
| Маленькая ошибка train, большая CV | Слишком сложная модель, много редких категорий, повторяющиеся группы | Ridge с большим штрафом, у дерева меньше глубина и больше лист |
| RMSE намного больше MAE | Несколько крупных промахов | Посмотреть верхний хвост, единицы и опечатки, сравнить устойчивую функцию потерь |
| Дорогие объекты постоянно недооцениваются | Мало дорогих примеров, модель плохо экстраполирует, логарифм сместил прогноз | Сравнить обучение без логарифма, метрику и ошибки по диапазонам |
| Предсказания отрицательные при y ≥ 0 | Линейный регрессор допускает любой результат | Сравнить подходящую модель с положительной связью и правило `clip` внутри валидации |
| Почти одна константа | Подавлены коэффициенты, в дереве слишком большой лист, потерялись признаки | Сравнить с Dummy, проверить `best[:-1].transform(X_train.head()).shape` и выбранные параметры |
| MAPE огромный | Значения около нуля или реальные нули | Если метрика свободна, выбрать MAE или WAPE. Если задана, явно описать обработку нулей по условию |
| Ошибка `Unknown label type: continuous` | В цепочке есть классификатор, стратификация или классификационная метрика | Взять регрессор, KFold и `neg_mean_absolute_error` |
| `Input contains NaN` из y | Неверный формат числа или отдельные строки без разметки | Проверить А2 и отложить неразмеченную часть для прогноза |
| `Invalid parameter alpha` | У модели включён `LOG_Y` или лишний префикс в `candidates` | Проверить `PREFIX` и имена через `get_params()` |
| В приложении другая шкала | Дважды выполнен `expm1`, другая модель или единицы | Сравнить один исходный заказ в С1 и Streamlit, загружать весь пайплайн |

<a name="extra"></a>

### Другие условия задания

**Уже выдали train и test с метками.** Загрузи оба файла, сделай одинаковую проверку типов и передай в А2 объединённый `data` с сохранённой границей. Этот фрагмент заменяет А3 для независимых строк. Он предполагает, что ни одна строка не была удалена между объединением и разделением. При группах и временном порядке используй те же принципы, что в А3.

```python
# В А1 вместо генерации данных:
# train_df = pd.read_csv("train.csv")
# test_df = pd.read_csv("test.csv")
# data = pd.concat([train_df, test_df], ignore_index=True)
# После А2:
from sklearn.model_selection import KFold
assert len(clean) == len(train_df) + len(test_df)
assert set(train_df.columns) == set(test_df.columns)
boundary = len(train_df)
X_train, X_test = X.iloc[:boundary], X.iloc[boundary:]
y_train, y_test = y.iloc[:boundary], y.iloc[boundary:]
folds = list(KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(X_train))
```

**Выдали внешний файл без y.** Размеченную часть проверяй по А1–В5. Ниже код для независимой выгрузки после выбора метода. Сохрани ключи, порядок строк и требуемое имя выходного столбца. Если разрешено обучиться на всех известных ответах перед закрытой проверкой, создай `final = clone(best).fit(X, y)` и явно используй его вместо `best` для внешней выгрузки. Метрики В4 относятся к проверенному варианту до переобучения.

```python
external = pd.read_csv(ROOT / "test.csv", sep=SEP, decimal=DECIMAL,
                       dtype={ID: "string"} if ID else None)
required = best.feature_names_in_.tolist()
missing = set(required) - set(external.columns)
assert not missing, f"Не хватает исходных столбцов {missing}"
submission = pd.DataFrame({"predict": best.predict(external[required])})
if ID:
    submission.insert(0, ID, external[ID].to_numpy())
assert np.isfinite(submission["predict"]).all()
submission.to_csv("submission.csv", index=False)
```

**Просят показать все три модели на test.** После фиксации победителя в В3 и определения `regression_metrics` в В4 запусти следующий блок.

```python
comparison = {}
for name, pipe in selected.items():
    fitted = clone(pipe).fit(X_train, y_train)
    comparison[name] = regression_metrics(y_test, fitted.predict(X_test))
display(pd.DataFrame(comparison).T)
```

**Просят интервал прогноза.** Нижний и верхний условные квантили 0.1 и 0.9 задают номинальный 80-процентный интервал. Проверь долю фактических попаданий и ширину на отложенных данных. Пример для исходной шкалы y с `LOG_Y = False`.

```python
assert not LOG_Y
limits = []
for q in (0.1, 0.9):
    pipe = make_regressor(HistGradientBoostingRegressor(
        loss="quantile", quantile=q, random_state=SEED, early_stopping=False
    ))
    limits.append(pipe.fit(X_train, y_train).predict(X_test))
lower, upper = limits
print("Пересечений квантилей", np.sum(lower > upper))
print("Покрытие", ((y_test >= lower) & (y_test <= upper)).mean())
print("Средняя ширина по корректным границам", np.mean((upper - lower)[upper >= lower]))
```

Пересечение квантилей означает, что нижняя оценка оказалась выше верхней. Перед применением такого интервала выясни, на каких объектах это произошло. Независимое обучение двух моделей само по себе не гарантирует нужное покрытие.

<a name="report"></a>

### Что написать в отчёте

- **Постановка.** «Прогнозируем ___ в единицах ___ на момент ___. Одна строка соответствует ___. Из входа исключены ___, поскольку они становятся известны после ___.»
- **Разбиение.** «Нас интересуют новые ___. Поэтому отложили ___, а внутри train использовали ___. Для всех моделей зафиксировали одинаковые фолды.»
- **Метрика.** «Основной критерий — ___, потому что ___. Для контроля больших ошибок дополнительно рассчитали ___.»
- **Сравнение.** «Постоянный прогноз даёт ___ на CV. Для Ridge, леса и бустинга получили ___, ___, ___. По ___ выбрали ___ с параметрами ___.»
- **Проверка.** «На отложенной выборке из ___ объектов MAE составил ___, RMSE ___, R² ___. В 90 % случаев абсолютная ошибка не превышала ___.»
- **Анализ.** «Наибольший модуль ошибки наблюдается в сегменте ___. Средний остаток равен ___, что указывает на ___. При перемешивании поля ___ MAE увеличился на ___.»
- **Приложение.** «Пайплайн принимает поля ___ и возвращает прогноз в ___. После загрузки модели проверили совпадение прогнозов на ___ строках.»

[Вернуться к настройкам А1](#input) · [Общий чек-лист архива](README.md#что-сдавать) · [Запуск окружения](README.md#окружение)
