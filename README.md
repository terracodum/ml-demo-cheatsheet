# Шпаргалка по ML · от CSV до Streamlit

| Что предсказываешь | Шпаргалка | Готовый ноутбук |
|---|---|---|
| Класс или вероятность | [Классификация](#а-загрузка-чистка-и-разбиение) · [Модели](MODELS.md) | [Cheatsheet.ipynb](Cheatsheet.ipynb) |
| Стоимость, время, спрос или другую величину | [Регрессия](REGRESSION.md) · [Параметры](REGRESSION.md#models) | [Regression.ipynb](Regression.ipynb) |

**[Что выбрать в моей задаче? Открыть карту решений](DECISIONS.md)**

[Нет меток в test](DECISIONS.md#external) · [Как делить данные](DECISIONS.md#split) · [Где утечка](DECISIONS.md#leak) · [Редкий класс](DECISIONS.md#imbalance) · [Optuna](#optuna) · [Что делать с результатом](DECISIONS.md#results)

**[Открыть готовые ячейки Jupyter](Cheatsheet.ipynb)** · [Скачать .ipynb](https://raw.githubusercontent.com/terracodum/ml-demo-cheatsheet/main/Cheatsheet.ipynb) · [Модели и гиперпараметры](MODELS.md) · [Код приложения](app.py) · [Найти ошибку](#ошибки)

| Что нужно прямо сейчас | Куда нажать |
|---|---|
| Открыть CSV, соединить с метками, убрать класс | [Загрузка](#загрузка) · [Другие форматы и merge](#чтение) |
| Проверить NaN, дубли, типы, выбросы | [Аудит](#аудит) · [IQR и графики](#выбросы) |
| Сделать train/test и CV | [Группы или независимые строки](#разбиение) · [Время](#время) |
| Показать 3 связи между X и 2 связи с y | [Корреляции, ANOVA, MI](#связи) · [Категории](#категории) |
| Собрать Pipeline и понять, куда что передавать | [Код](#пайплайн) · [Разбор по шагам](#внутри) |
| Добавить логарифм, отношение, длину вектора | [Формулы на обучении и инференсе](#генерация-признаков) |
| Выбрать алгоритм, параметры, написать обоснование | [Памятка по моделям](MODELS.md) · [GridSearchCV](#обучение-и-подбор) |
| Получить метрики, матрицу ошибок, ROC | [Код оценки](#метрики-на-test) · [Как читать](#интерпретация) · [Порог](#порог) |
| Понять, на какие признаки опирается модель | [Permutation importance](#важность) |
| Сохранить пайплайн и прогнать один новый объект | [Проверка инференса](#инференс) |
| Собрать дашборд, выгрузить CSV и ZIP | [Streamlit целиком](#с-дашборд-и-сдача) · [Отчёт и архив](#что-сдавать) |
| Вместо класса дали число | [Разбиение, обучение и прогноз](REGRESSION.md) · [MAE, RMSE, R², MAPE](REGRESSION.md#metrics) |
| Зависло, нет библиотеки, упал predict | [Ошибки и быстрые проверки](#ошибки) · [Окружение](#окружение) |

**Как пользоваться.** Для первого запуска пройди ячейки **А1–А3 → В1–В5 → С1**. В А1 выбери `SEARCH` и подставь папку, разделитель, ID, цель, класс для исключения и способ разделения. Для новых данных проверь флаг удаления копий. В В2 можно включить свои формулы. Остальные разделы открывай по необходимости. Через Ctrl+F или ⌘F ищи имя функции или текст ошибки.

**Что хранить рядом.** [app.py](app.py) открывает `model.joblib` для классификации и `regression.joblib` для регрессии. Если есть обе модели, выбери задачу в боковом меню. Если включил свои формулы, добавь [features.py](features.py). Для тренировки есть [задание и данные](practice/README.md). Пустой [Report.ipynb](practice/work/Report.ipynb) предназначен для своего решения.

## А. Загрузка, чистка и разбиение

<a name="загрузка"></a>

### А1. Загрузить таблицу и метки

По умолчанию используются CSV из `practice/data`. Если файлы рядом с ноутбуком, укажи `ROOT = Path(".")`. Если таргет уже внутри таблицы, поставь `LABELS = None`. Если сомневаешься в постановке, открой [примеры входных данных](DECISIONS.md#input). Для независимых объектов поставь `GROUPED = False`. При отсутствии идентификатора задай `ID = None`.

```python
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

ROOT = Path("practice/data")
FILE, LABELS = "data.csv", "labels.csv"
SEP, LABEL_SEP = "$", ","
ID, TARGET = "subj_id", "activity"
EXCLUDE = "WALKING_UPSTAIRS"  # None, если все классы нужны
GROUPED = True
DROP_COPIES = True  # В тренировочные данные специально добавили копии.
SEED, N_FOLDS = 42, 3
SEARCH = "grid"  # "grid" или "optuna"
TRIALS = 5  # Попыток Optuna на каждую из трёх моделей

raw = pd.read_csv(ROOT / FILE, sep=SEP, dtype={ID: "string"} if ID else None)
data = raw.copy()
if LABELS is not None:
    labels = pd.read_csv(ROOT / LABELS, sep=LABEL_SEP)
    assert len(raw) == len(labels), "Разные длины таблиц"
    assert TARGET not in raw, "Проверь, откуда брать таргет"
    data[TARGET] = labels[TARGET].to_numpy()

print("Размер и поля", data.shape, data.columns.tolist())
display(data.head(3), data[TARGET].value_counts(dropna=False))
```

Соединять по позиции можно, когда источник гарантирует общий порядок. Одинаковая длина сама по себе этого не доказывает. При наличии ключа см. [объединение по ID](#чтение).

<a name="аудит"></a>

### А2. Найти пропуски, дубли, константы и конфликты

```python
audit = pd.DataFrame({
    "тип": data.dtypes,
    "пропусков": data.isna().sum(),
    "% пропусков": data.isna().mean().mul(100).round(2),
    "уникальных": data.nunique(),
})
display(audit.sort_values("% пропусков", ascending=False))
display(data.describe(include="all").T)
print("Точные дубли", data.duplicated().sum())
print("Константы или пустые поля", audit.index[audit["уникальных"] <= 1].tolist())

clean = data.copy()
if EXCLUDE is not None:
    assert EXCLUDE in clean[TARGET].values, "Проверь точное написание исключаемого класса"
    clean = clean.loc[clean[TARGET] != EXCLUDE].copy()
if DROP_COPIES:
    clean = clean.drop_duplicates()
assert clean[TARGET].notna().all(), "Разберись с объектами без метки"
assert clean[TARGET].nunique() >= 2, "Для классификации нужны разные классы"
print("Строк до и после", len(data), len(clean))
display(clean[TARGET].value_counts())

X = clean.drop(columns=[TARGET] + ([ID] if ID else []))
y = clean[TARGET]
repeated = X.duplicated(keep=False)
if repeated.any():
    display(clean.loc[repeated].head(10))
    counts = clean.loc[repeated].groupby(list(X.columns), dropna=False)[TARGET].nunique()
    print("Одинаковых наборов признаков с разными метками", counts.gt(1).sum())
```

**Что писать в отчёт.** Укажи единицу наблюдения, исходный размер, названия полей и единицы измерения, число строк после каждого фильтра. Повторные измерения одного человека могут быть самостоятельными наблюдениями. Решение об удалении точных копий обоснуй происхождением данных. Таргет исключается из X до всех преобразований.

<a name="разбиение"></a>

### А3. Отложить test и подготовить одинаковые фолды для моделей

Для независимых строк выбери `GROUPED = False`, для новых участников — `True`. Для [временных меток и будущего](DECISIONS.md#time), [фиксированной выборки](DECISIONS.md#fixed) и [test без ответов](DECISIONS.md#external) следуй отдельным веткам.

```python
from sklearn.model_selection import (
    GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, train_test_split,
)

if GROUPED:
    assert ID is not None and clean[ID].notna().all(), "Нужны группы без пропусков"
    groups = clean[ID]
    holdout = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    train_idx, test_idx = next(holdout.split(X, y, groups))
    g_train, g_test = groups.iloc[train_idx], groups.iloc[test_idx]
    assert set(g_train).isdisjoint(g_test)
    print("Групп train/test", g_train.nunique(), g_test.nunique())
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
else:
    train_idx, test_idx = train_test_split(
        np.arange(len(X)), test_size=0.25, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
display(pd.concat({"train": y_train.value_counts(), "test": y_test.value_counts()}, axis=1))
assert set(y_train) == set(y_test), "Для ROC по всем классам проверь покрытие test и train"
folds = list(cv.split(X_train, y_train, g_train if GROUPED else None))
for number, (fit_idx, val_idx) in enumerate(folds, 1):
    if GROUPED:
        assert set(g_train.iloc[fit_idx]).isdisjoint(g_train.iloc[val_idx])
    assert set(y_train.iloc[fit_idx]) == set(y_train), f"В обучении фолда {number} пропал класс"
    print("Фолд", number, "обучение / валидация", len(fit_idx), len(val_idx),
          "отсутствуют на валидации", set(y_train) - set(y_train.iloc[val_idx]))
```

- **Один человек встречается много раз.** Разделение по ID проверяет перенос на новых людей. Доля 0.25 здесь относится к группам. Строк может получиться чуть больше или меньше четверти.
- **Независимые объекты.** Стратификация приблизительно сохраняет доли классов. Перед выбором числа фолдов проверь размер редкого класса.
- **Редкий класс и группы.** Проверь `pd.crosstab(groups, y).gt(0).sum()`. Если у класса две группы, разнести его по пяти валидационным частям нельзя. Уменьши число фолдов, проверь покрытие и зафиксируй ограничение в отчёте.
- **Индексы.** Splitter возвращает позиции. `.iloc` работает с позициями, `.loc` с метками индекса. После фильтрации они часто расходятся.

## В. Связи, модели и метрики

<a name="связи"></a>

### В1. Три метода между признаками и два с классом

Для числовых пар Пирсон показывает линейную связь, Спирмен — монотонную, Кендалл — согласованность порядка пар наблюдений. Ниже графики ограничены 15 полями для читаемости, таблицы сильнейших пар строятся по всем числовым полям. Для категориальных столбцов есть [отдельный блок](#категории).

```python
from sklearn.feature_selection import f_classif, mutual_info_classif

numeric = X_train.select_dtypes(include="number")
usable = numeric.loc[:, numeric.nunique() > 1]
if usable.shape[1] >= 2:
    for method in ("pearson", "spearman", "kendall"):
        corr = usable.corr(method=method)
        upper = np.triu(np.ones(corr.shape, dtype=bool), k=1)
        pairs = corr.where(upper).stack().dropna()
        print(method)
        display(pairs.sort_values(key=abs, ascending=False).head(5))
        view = corr.iloc[:15, :15]
        fig, ax = plt.subplots(figsize=(8, 6))
        image = ax.imshow(view, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(view)), view.columns, rotation=90)
        ax.set_yticks(range(len(view)), view.index)
        ax.set_title(method)
        fig.colorbar(image, ax=ax)
        plt.tight_layout()
        plt.show()

if usable.shape[1]:
    filled = usable.fillna(usable.median())
    f_stat, p_value = f_classif(filled, y_train)
    mi = mutual_info_classif(filled, y_train, random_state=SEED)
    scores = pd.DataFrame({"F": f_stat, "p": p_value, "MI": mi}, index=filled.columns)
    display(scores.sort_values("MI", ascending=False).head(10))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["F", "MI"]):
        scores[metric].nlargest(8).sort_values().plot.barh(ax=ax, title=metric)
    plt.tight_layout()
    plt.show()
    top = scores["MI"].idxmax()
    filled.assign(**{TARGET: y_train}).boxplot(column=top, by=TARGET, rot=45)
    plt.suptitle("")
    plt.tight_layout()
    plt.show()
```

**Как объяснить результат.** Назови пару полей, коэффициент, знак и форму связи. Если абсолютная корреляция Спирмена заметно выше Пирсона, посмотри на scatter plot и выбросы. ANOVA сравнивает межклассовый разброс со внутриклассовым, MI улавливает и нелинейные зависимости. Сопоставь лидеров по двум рейтингам и покажи распределение лидера по классам. Для повторных измерений одного человека наблюдения зависимы, поэтому обычные p-значения ANOVA трактуй осторожно. Здесь медиана нужна для описания train. Для отбора признаков внутри CV см. [пример с SelectKBest](#отбор).

<a name="пайплайн"></a>

### В2. Собрать Pipeline

[Как распределить числа, категории, даты и текст по веткам](DECISIONS.md#types) · [Что можно делать до разбиения](DECISIONS.md#leak)

```python
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

feature_step = None
# Для своих формул раскомментируй и подставь существующие названия полей.
# from features import AddFeatures
# feature_step = AddFeatures(axes=("ax", "ay", "az"), log_cols=("distance",))

numbers = Pipeline([
    ("fill", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
categories = Pipeline([
    ("fill", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])
prep = ColumnTransformer([
    ("num", numbers, make_column_selector(dtype_include="number")),
    ("cat", categories, make_column_selector(dtype_exclude="number")),
])

def make_model(classifier):
    """Собрать все шаги от сырых данных до класса."""
    from sklearn.base import clone
    steps = []
    if feature_step is not None:
        steps.append(("features", clone(feature_step)))
    steps.extend([("prep", clone(prep)), ("model", classifier)])
    return Pipeline(steps)
```

`None` оставляет первым шагом препроцессор, который запоминает имена исходных полей. Если включить `AddFeatures`, селекторы увидят новые столбцы. `make_model` даёт каждой модели отдельную копию обработки. [Разбор шагов и параметров](#внутри) · [Примеры своих формул](#генерация-признаков)

<a name="обучение-и-подбор"></a>

### В3. Быстрый первый прогноз и подбор трёх моделей

Сначала проверь одну модель на первом фолде. Так ошибки в типах или признаках всплывут за один запуск. Затем запускай подбор. [Выбор модели, устройство и сетки](MODELS.md)

```python
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score

fit_idx, val_idx = folds[0]
baseline = make_model(LogisticRegression(max_iter=2000))
baseline.fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])
val_pred = baseline.predict(X_train.iloc[val_idx])
print("Проверка на первом фолде", f1_score(y_train.iloc[val_idx], val_pred, average="macro"))
```

<a name="optuna"></a>

**Как выбрать подбор.** В А1 оставь `SEARCH = "grid"` для короткой сетки. Если требуют Optuna или хочешь искать по диапазонам, поставь `SEARCH = "optuna"` и выбери число попыток `TRIALS` на каждую модель. Установить пакет можно через `%pip install optuna` в отдельной ячейке, если окружение позволяет. [Решения по времени, метрике и CV](DECISIONS.md#tuning)

```python
from sklearn.base import clone
from sklearn.model_selection import cross_validate

def optuna_search(estimator):
    """Подобрать параметры одной модели на тех же фолдах, что и у конкурентов."""
    import optuna

    def objective(trial):
        if isinstance(estimator, LogisticRegression):
            key = "alpha" if "alpha" in estimator.get_params() else "C"
            trial.suggest_float("model__" + key, 0.01, 10.0, log=True)
            trial.suggest_categorical("model__class_weight", [None, "balanced"])
        elif isinstance(estimator, RandomForestClassifier):
            trial.suggest_int("model__max_depth", 4, 20)
            trial.suggest_int("model__min_samples_leaf", 1, 10)
        elif isinstance(estimator, HistGradientBoostingClassifier):
            trial.suggest_float("model__learning_rate", 0.03, 0.2, log=True)
            trial.suggest_int("model__max_leaf_nodes", 7, 31)
        else:
            raise ValueError("Добавь диапазоны для этой модели в objective")

        pipe = make_model(clone(estimator)).set_params(**trial.params)
        scores = cross_validate(
            pipe, X_train, y_train, cv=folds, scoring=SCORING,
            return_train_score=True, error_score="raise", n_jobs=1,
        )
        trial.set_user_attr("train", float(scores["train_score"].mean()))
        trial.set_user_attr("std", float(scores["test_score"].std()))
        return float(scores["test_score"].mean())

    sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=3)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=TRIALS)
    trial = study.best_trial
    fitted = make_model(clone(estimator)).set_params(**trial.params)
    fitted.fit(X_train, y_train)
    return fitted, {
        "train": trial.user_attrs["train"], "CV": trial.value,
        "std CV": trial.user_attrs["std"], "параметры": trial.params,
    }
```

**Общий запуск.** Основная метрика задаётся в `SCORING`. Словарь `fitted_models` хранит уже обученные пайплайны. Обе ветки создают одинаковую таблицу и переменную `best` для В4–С1.

```python
SCORING = "f1_macro"
candidates = [
    (LogisticRegression(max_iter=2000), {"model__class_weight": [None, "balanced"]}),
    (RandomForestClassifier(n_estimators=100, random_state=SEED),
     {"model__max_depth": [8, None]}),
    (HistGradientBoostingClassifier(random_state=SEED, early_stopping=False),
     {"model__max_leaf_nodes": [15, 31]}),
]
assert SEARCH in {"grid", "optuna"}
fitted_models, rows = {}, []
for estimator, grid in candidates:
    name = type(estimator).__name__
    if SEARCH == "optuna":
        fitted, summary = optuna_search(estimator)
    else:
        search = GridSearchCV(
            make_model(estimator), grid, scoring=SCORING, cv=folds,
            refit=True, return_train_score=True, n_jobs=1, error_score="raise",
        )
        search.fit(X_train, y_train)
        idx = search.best_index_
        fitted = search.best_estimator_
        summary = {
            "train": search.cv_results_["mean_train_score"][idx],
            "CV": search.best_score_,
            "std CV": search.cv_results_["std_test_score"][idx],
            "параметры": search.best_params_,
        }
    fitted_models[name] = fitted
    rows.append({"модель": name, **summary})
    print(name, round(summary["CV"], 4), summary["параметры"])

results = pd.DataFrame(rows).sort_values("CV", ascending=False)
display(results)
winner = results.iloc[0]["модель"]
best = fitted_models[winner]
print("Выбрана по CV", winner)
```

В режиме `grid` два варианта × три модели × три фолда дают 18 обучений. В режиме `optuna` при пяти попытках будет 45 обучений. В обоих случаях добавляются ещё три обучения лучших конфигураций на всём train. У GridSearchCV это делает `refit=True`, у Optuna — вызов `fitted.fit` после поиска. Внутренний `test_score` из `cross_validate` относится к валидационной части train. Отложенный test используется в В4.

Сильный разрыв между train и CV указывает на возможное переобучение. Большой разброс CV — повод посмотреть размеры и состав фолдов. [Как интерпретировать результаты и что менять](DECISIONS.md#results)

<a name="метрики-на-test"></a>

### В4. Оценить отложенную выборку

[Как выбрать метрику и положительный класс](DECISIONS.md#metric) · [Если нужно подбирать порог](DECISIONS.md#threshold)

Если по заданию нужна таблица тестовых оценок всех моделей, оставь цикл. Победитель зафиксирован в В3 до просмотра test.

```python
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
    balanced_accuracy_score, classification_report, roc_auc_score,
)

test_rows = []
for name, fitted in fitted_models.items():
    predicted = fitted.predict(X_test)
    test_rows.append({
        "модель": name,
        "accuracy": accuracy_score(y_test, predicted),
        "balanced accuracy": balanced_accuracy_score(y_test, predicted),
        "macro F1": f1_score(y_test, predicted, average="macro"),
        "weighted F1": f1_score(y_test, predicted, average="weighted"),
    })
display(pd.DataFrame(test_rows))

pred = best.predict(X_test)
print(classification_report(y_test, pred, zero_division=0))
ConfusionMatrixDisplay.from_predictions(y_test, pred, xticks_rotation=45, cmap="Blues")
plt.tight_layout()
plt.show()
mistakes = pd.DataFrame({"факт": y_test, "прогноз": pred}, index=y_test.index)
display(mistakes.loc[mistakes["факт"] != mistakes["прогноз"]].value_counts().head(10))
```

### В5. Построить ROC и посчитать AUC

Та же ячейка работает для двух и более классов. Каждая кривая сравнивает один класс со всеми остальными. В бинарной задаче можно оставить только кривую нужного положительного класса.

```python
proba = best.predict_proba(X_test)
fig, ax = plt.subplots(figsize=(8, 6))
auc_by_class = {}
for position, label in enumerate(best.classes_):
    truth = (y_test == label).astype(int)
    scores_for_label = proba[:, position]
    auc_by_class[label] = roc_auc_score(truth, scores_for_label)
    RocCurveDisplay.from_predictions(truth, scores_for_label, name=str(label), ax=ax)
ax.plot([0, 1], [0, 1], "--", color="gray")
ax.set_title("ROC One-vs-Rest")
plt.tight_layout()
plt.show()
display(pd.Series(auc_by_class, name="ROC AUC"))
print("Macro ROC AUC OvR", np.mean(list(auc_by_class.values())))
```

<a name="инференс"></a>

### С1. Сохранить пайплайн, проверить на одной строке и сделать CSV для дашборда

[Класс, вероятность или один ответ на пользователя](DECISIONS.md#output) · [Когда переобучать на всех данных](DECISIONS.md#refit)

```python
joblib.dump(best, "model.joblib")
restored = joblib.load("model.joblib")
one = X_test.iloc[[0]]
print("Исходные поля", restored.feature_names_in_.tolist())
print("Один прогноз", restored.predict(one))
np.testing.assert_array_equal(restored.predict(X_test), pred)

sample = X_test.head(10).copy()
if ID:
    sample.insert(0, ID, clean.loc[sample.index, ID])
else:
    sample.insert(0, "subj_id", sample.index.astype(str))
sample.to_csv("example_input.csv", index=False)
print("Папка с моделью и примером", Path.cwd())
```

Укажи название ID из задачи в приложении. Если в условии нет ID, в этом примере для демонстрации берётся индекс. Двойные скобки в `iloc[[0]]` оставляют таблицу размером 1 × p. В `predict` передаются исходные поля в том же формате, что и при `fit`.

## С. Дашборд и сдача

**Для регрессии** открой [отдельный пример с числовым прогнозом](REGRESSION.md#app). Ниже приведён короткий вариант для классификации.

**Самый короткий путь.** Сохрани [app.py](app.py) рядом с `model.joblib`, запусти команду ниже из этой папки и загрузи `example_input.csv`. Должно получиться столько же строк в том же порядке и два поля `subj_id,predict`. При своих формулах нужен и [features.py](features.py).

```bash
python -m streamlit run app.py
```

**Готовый код для копирования в файл `app.py`.** В ноутбуке можно создать файл, поставив `%%writefile app.py` первой строкой отдельной ячейки. Команда перезапишет одноимённый файл, поэтому используй её для новой заготовки.

```python
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ID = "subj_id"
path = Path(__file__).with_name("model.joblib")
st.set_page_config(page_title="Профиль активности")
st.title("Профиль активности")
page = st.sidebar.radio("Раздел", ["О модели", "Прогноз"])
if not path.is_file():
    st.error("Положи model.joblib рядом с app.py")
    st.stop()
model = joblib.load(path)
if page == "О модели":
    st.write("Вход — показатели датчиков за одно окно. Результат — тип активности.")
    st.write("Классификатор", type(model.steps[-1][1]).__name__)
    st.write("Классы", list(map(str, model.classes_)))
    st.write("Пропуски заполняются по train, затем модель получает числовые признаки.")
    st.stop()

file = st.file_uploader("Загрузи CSV с исходными измерениями", type="csv")
sep = st.selectbox("Разделитель", [",", "$", ";"])
if file is None:
    st.stop()
columns = model.feature_names_in_.tolist()
try:
    df = pd.read_csv(file, sep=sep, dtype={ID: "string"})
    missing = set([ID, *columns]) - set(df.columns)
    if missing:
        raise ValueError(f"Нет столбцов {sorted(missing)}. Проверь разделитель.")
    if df.empty or df[ID].isna().any():
        raise ValueError(f"Нужны строки с заполненным {ID}")
    predictions = model.predict(df[columns])
except (ValueError, TypeError) as error:
    st.error(str(error))
    st.stop()

out = pd.DataFrame({ID: df[ID], "predict": predictions})
st.dataframe(out.head(20))
st.download_button("Скачать CSV", out.to_csv(index=False), "predict.csv", "text/csv")
```

| Функция | Что возвращает или делает |
|---|---|
| `st.sidebar.radio("Раздел", варианты)` | Значение выбранного пункта. По нему выбираем экран через `if` |
| `st.file_uploader(..., type="csv")` | Сначала `None`, после выбора файла объект для `pd.read_csv` |
| `st.selectbox` | Один выбранный элемент, например разделитель |
| `st.error` и `st.stop()` | Первое показывает ошибку, второе прекращает текущий запуск страницы |
| `st.dataframe(df)` | Интерактивная таблица. Для графика Matplotlib используй `st.pyplot(fig)` |
| `st.download_button` | Принимает надпись, содержимое, имя файла и MIME-тип |
| `st.cache_resource` | Кеширует загруженную модель. При замене файла добавь время изменения в аргументы, как в [app.py](app.py) |

Смена виджета перезапускает скрипт сверху вниз. Обучай модель в ноутбуке. В приложении достаточно загрузки обученного объекта, проверки входа и `predict`. На странице описания укажи свой механизм классификации по [памятке](MODELS.md).

## Как адаптировать код под другое задание

<a name="внутри"></a>

### Pipeline по шагам

**Мысленный пример.** У объекта есть `age=NaN`, `city="Омск"` и измерения `ax=3, ay=4, az=0`. В train медиана возраста 25, среднее после заполнения 30, стандартное отклонение 5. Вот что происходит при одном вызове `best.predict(one)`.

| Шаг | Что получает | Что возвращает |
|---|---|---|
| Проверка в приложении | CSV с лишними полями, ID, исходными признаками | `df[columns]` в нужном порядке. ID остаётся для ответа |
| `features` | Три оси | Таблицу с исходными полями и `vector_norm = 5` |
| `prep → num → fill` | Пропуск возраста | Медиану train, в примере 25 |
| `prep → num → scale` | 25 | (25 − 30) / 5 = −1 |
| `prep → cat → fill → encode` | Город | Индикаторы категорий. Неизвестный город при `handle_unknown="ignore"` даёт нули в блоке города |
| `model` | Единую числовую матрицу | `predict` даёт класс, `predict_proba` даёт вероятности по `classes_` |

`Pipeline` выполняет шаги подряд. `ColumnTransformer` отправляет разные колонки в разные ветки и склеивает результат по столбцам. На обучении каждый промежуточный шаг получает `fit_transform`, последний классификатор получает `fit`. На инференсе промежуточные шаги выполняют `transform` с уже выученными параметрами, затем работает классификатор.

| Что хочется сделать | Как вызвать |
|---|---|
| Обучить с нуля | `pipe.fit(X_train, y_train)` |
| Проверить фактические имена шагов | `list(best.named_steps)` |
| Достать классификатор | `best.named_steps["model"]` или `best[-1]` |
| Достать препроцессор | `best.named_steps["prep"]` |
| Применить всё до модели | `best[:-1].transform(X_test.iloc[:3])` |
| Посмотреть сырые поля | `best.feature_names_in_` |
| Посмотреть поля после One-Hot | `best.named_steps["prep"].get_feature_names_out()` |
| Посмотреть выученные медианы | `best.named_steps["prep"].named_transformers_["num"].named_steps["fill"].statistics_` при наличии чисел |
| Получить доступные параметры сетки | `[k for k in best.get_params() if "__" in k]` |
| Изменить способ импутации для следующего fit | `pipe.set_params(prep__num__fill__strategy="mean")` |
| Посмотреть вероятности с названиями классов | `pd.DataFrame(best.predict_proba(one), columns=best.classes_)` |

**Посмотреть глазами, что ушло в модель.** Для схемы В2, где последний трансформер — `prep`.

```python
preview = X_test.iloc[:3]
transformed = best[:-1].transform(preview)
names = best.named_steps["prep"].get_feature_names_out()
display(preview, pd.DataFrame(transformed, columns=names, index=preview.index))
```

**Как читать двойные подчёркивания.** В `prep__num__fill__strategy` каждое имя до последнего обозначает следующий вложенный объект. Последнее — параметр конструктора. При `make_pipeline` имена создаются автоматически, например `randomforestclassifier__max_depth`. В В2 имена заданы руками, поэтому для леса используется `model__max_depth`.

### Генерация признаков

**Куда вставлять.** В В2 сразу после `feature_step = None` поставь подходящий вариант. Затем перезапусти В2–С1. В [features.py](features.py) уже есть импортируемый класс с тремя независимыми параметрами. Можно включить любую комбинацию.

```python
from features import AddFeatures

# Пример для осей из тренировочного CSV.
feature_step = AddFeatures(axes=("tBodyAcc-mean()-X", "tBodyAcc-mean()-Y", "tBodyAcc-mean()-Z"))
display(feature_step.fit_transform(X_train.head(3)).filter(like="vector_norm"))
```

Другие варианты для своих столбцов, выбирай нужное выражение.

| Что нужно | Значение `feature_step` |
|---|---|
| Оставить исходные поля | `None` |
| Норма ускорения | `AddFeatures(axes=("ax", "ay", "az"))` |
| Сжать длинный правый хвост | `AddFeatures(log_cols=("distance",))` для неотрицательного расстояния |
| Цена единицы | `AddFeatures(ratios=(("cost", "count"),))` |
| Несколько формул сразу | `AddFeatures(axes=("x", "y", "z"), log_cols=("cost",), ratios=(("cost", "count"),))` |

- Запятая в `("cost",)` создаёт кортеж из одного элемента. `np.log1p(x)` считает ln(1 + x), поэтому ноль остаётся нулём. Для данных обоих знаков возможна формула `np.sign(x) * np.log1p(np.abs(x))`, если предметный смысл это допускает.
- Нулевой знаменатель в `AddFeatures` даёт NaN. Если пропущена одна из осей, норма тоже NaN. Затем срабатывает импутер. Если нужна норма **после** заполнения осей, сначала обучи обработку осей внутри пайплайна и сохрани имена столбцов через `set_output(transform="pandas")`.
- Действия со строками, которые определяют состав выборки, выполняй синхронно с y. Внутри обычного sklearn-трансформера сохраняй порядок и количество строк.
- Формулы живут в импортируемом модуле. Локальный класс из ячейки может сохраниться как `__main__.AddFeatures`, и новый процесс Streamlit не найдёт его. Импортируй класс из файла перед обучением, затем сохраняй весь пайплайн.

### Как выбрать обработку

| Ситуация | Приём | Аргумент для отчёта |
|---|---|---|
| Скошенные числа, отдельные большие значения | `SimpleImputer(strategy="median")` | Медиана меньше сдвигается из-за крайних значений |
| Отсутствие измерения само информативно | `SimpleImputer(strategy="median", add_indicator=True)` | Модель видит, где потребовалось заполнение |
| Пропуск категории означает «неизвестно» | `SimpleImputer(strategy="constant", fill_value="unknown")` | Сохраняется отдельная группа |
| Столбец полностью пуст в train | Проверить смысл, убрать или задать явную константу и `keep_empty_features=True` | Распределение по пустому полю оценить нельзя |
| Категории без порядка | `OneHotEncoder(handle_unknown="ignore")` | Сохраняет разницу категорий без придуманного ранга |
| Уровни имеют порядок | `OrdinalEncoder(categories=[["low","medium","high"]], handle_unknown="use_encoded_value", unknown_value=-1)` | Порядок задан условиями задачи |
| Много редких уровней | `OneHotEncoder(min_frequency=5, handle_unknown="infrequent_if_exist")` | Снижает размерность, учитывает редкие уровни |
| Логрег, SVM, KNN | `StandardScaler()` | Приводит величины к сопоставимому масштабу |
| Экстремальные значения | `RobustScaler()` | Использует медиану и межквартильный размах |
| Лес и деревья | `"passthrough"` для шага `scale` | Пороговые разбиения опираются на порядок значений |

Числовой код города может быть категорией. Приведи его к строке одинаково на обучении и при загрузке CSV, например через `dtype={"city_code": "string"}`. Для большого числа категорий оцени размер плотной матрицы как число строк × число полей после кодирования × 8 байт для float64. Разреженный One-Hot экономит память, но HistGradientBoosting требует плотный вход.

<a name="чтение"></a>

### CSV, ключи и типы

| Затруднение | Код |
|---|---|
| Вся таблица в одной колонке | `print((ROOT / FILE).open(encoding="utf-8-sig").readline())` и указать `sep` |
| Разделитель заранее неизвестен | `pd.read_csv(path, sep=None, engine="python")`, проверить `shape` и заголовки |
| Русский текст, BOM или старая кодировка | `encoding="utf-8-sig"` или `encoding="cp1251"` по источнику |
| Десятичная запятая и точка с запятой | `pd.read_csv(path, sep=";", decimal=",")` |
| Пропуски записаны как символы | `pd.read_csv(path, na_values=["?", "нет данных", "-999"])`, если это коды пропусков |
| Пробелы в заголовках | `df.columns = df.columns.str.strip()` |
| Один столбец меток без заголовка | `pd.read_csv(path, header=None, names=[TARGET])` |
| Остался индекс из экспорта | `df.drop(columns=["Unnamed: 0"], errors="ignore")` после проверки |
| Сколько каких значений | `df[col].value_counts(dropna=False, normalize=True).mul(100)` |
| Сделать дамп преобразованных типов | `df.dtypes.astype(str).to_csv("types.csv")` |

**Метки по уникальному ключу.** При таком формате замени в А1 присоединение по позиции на этот блок. Выбери ключ наблюдения, например `record_id`. ID человека может встречаться многократно.

```python
key = "record_id"
left = pd.read_csv(ROOT / FILE, sep=SEP, dtype={key: "string"})
right = pd.read_csv(ROOT / LABELS, sep=LABEL_SEP, dtype={key: "string"})
assert left[key].notna().all() and right[key].notna().all()
data = left.merge(right[[key, TARGET]], on=key, how="outer", validate="one_to_one", indicator=True)
print(data["_merge"].value_counts())
assert data["_merge"].eq("both").all(), "Есть строки без пары"
data = data.drop(columns=["_merge", key])  # Если ключ больше не нужен, а ID группы хранится отдельно.
```

**Число пришло текстом.** Посмотри, что именно стало NaN, прежде чем заменять столбец. Повтори детерминированное преобразование на входе приложения.

```python
def parse_number(series):
    text = series.astype("string").str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce")

# col = "weight"
# parsed = parse_number(data[col])
# display(data.loc[data[col].notna() & parsed.isna(), col].value_counts().head())
# data[col] = parsed
```

<a name="выбросы"></a>

### Выбросы и быстрые графики

```python
num = X_train.select_dtypes(include="number")
q1, q3 = num.quantile(0.25), num.quantile(0.75)
iqr = q3 - q1
low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
flags = num.lt(low) | num.gt(high)
display(flags.sum().sort_values(ascending=False).head(10))
print("Строк хотя бы с одним выходом за IQR", flags.any(axis=1).sum())
if not num.empty:
    col = flags.sum().idxmax()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    num[col].plot.hist(bins=30, ax=axes[0], title=col)
    num[col].plot.box(ax=axes[1])
    plt.tight_layout()
    plt.show()
```

IQR отмечает кандидатов для анализа. Проверь единицы измерения, физическую правдоподобность, квартильный размах и принадлежность к редкому классу. Если сравниваешь ограничение крайних значений по CV, вычисляй границы в `fit` каждого фолда. Для быстрой устойчивой альтернативы сравни `StandardScaler` и `RobustScaler` внутри поиска.

<a name="время"></a>

### Если нужен прогноз на будущее

Блок заменяет А3. Для временных рядов проверь, что признаки известны на момент прогноза. У одинаковых временных меток должна быть общая сторона границы. Пример рассчитан на последовательность с уникальными временными точками.

```python
from sklearn.model_selection import TimeSeriesSplit

time_col = "timestamp"
ordered = clean.copy()
ordered[time_col] = pd.to_datetime(ordered[time_col], errors="raise")
ordered = ordered.sort_values(time_col)
assert ordered[time_col].notna().all() and ordered[time_col].is_unique
cut = int(len(ordered) * 0.8)
y = ordered[TARGET]
X = ordered.drop(columns=[time_col, TARGET] + ([ID] if ID else []))
X_train, X_test = X.iloc[:cut], X.iloc[cut:]
y_train, y_test = y.iloc[:cut], y.iloc[cut:]
folds = list(TimeSeriesSplit(n_splits=3, gap=0).split(X_train))
```

`gap` исключает последние наблюдения перед валидацией. Подбери его по горизонту и пересечению окон. Для классификации проверь, какие классы доступны на каждом этапе. У временных фолдов первые строки могут ни разу не попасть в валидацию, поэтому блок с `cross_val_predict` ниже подходит для разбиений, покрывающих каждый объект ровно один раз.

<a name="категории"></a>

### Категориальные связи

```python
from scipy.stats.contingency import association

def cramers_v(a, b):
    table = pd.crosstab(a.astype("string").fillna("пропуск"),
                        b.astype("string").fillna("пропуск"))
    if min(table.shape) < 2:
        return np.nan
    return association(table.to_numpy(), method="cramer")

cat_cols = X_train.select_dtypes(exclude="number").columns
if len(cat_cols) >= 2:
    a, b = cat_cols[:2]
    print(a, b, cramers_v(X_train[a], X_train[b]))
    display(pd.crosstab(X_train[a], X_train[b], normalize="index"))
if len(cat_cols):
    by_target = pd.Series({col: cramers_v(X_train[col], y_train) for col in cat_cols})
    display(by_target.sort_values(ascending=False))
    pd.crosstab(X_train[cat_cols[0]], y_train, normalize="index").plot.bar(stacked=True)
    plt.tight_layout()
    plt.show()
```

V Крамера лежит от 0 до 1 и характеризует силу связи. Направление различий смотри в долях классов по категориям. Для признаков с очень большим числом уникальных значений проверь редкие уровни и утечки идентификаторов.

<a name="отбор"></a>

### Отбор признаков внутри CV

Вставь `select` после обработки перед моделью. В примере сравниваются 10 лучших и все поля. Для меньшей размерности снизь `k`. Если One-Hot создаёт разное число полей по фолдам, удобнее `SelectPercentile` с долей полей.

```python
from sklearn.feature_selection import SelectKBest, f_classif

selection_pipe = make_model(LogisticRegression(max_iter=2000))
selection_pipe.steps.insert(-1, ("select", SelectKBest(score_func=f_classif)))
selection_search = GridSearchCV(
    selection_pipe, {"select__k": [10, "all"]}, cv=folds, scoring="f1_macro",
)
selection_search.fit(X_train, y_train)
selected_pipe = selection_search.best_estimator_
names = selected_pipe.named_steps["prep"].get_feature_names_out()
print(selection_search.best_params_)
print(names[selected_pipe.named_steps["select"].get_support()])
```

<a name="интерпретация"></a>

### Что означают метрики

| Метрика | Как объяснить | Когда смотреть |
|---|---|---|
| Accuracy | Доля правильных ответов | Общая картина при сопоставимых классах |
| Precision | Из всех предсказанных положительных какая доля верна, TP / (TP + FP) | Дороги ложные тревоги |
| Recall | Из всех реальных положительных какую долю нашли, TP / (TP + FN) | Дорого пропустить опасный объект |
| F1 | 2 × Precision × Recall / (Precision + Recall) | Важны обе ошибки положительного класса |
| Macro F1 | Обычное среднее F1 по классам | Редкие классы так же важны, как частые |
| Weighted F1 | Среднее F1 с весами по размерам классов | Нужен вклад классов по распространённости |
| Balanced accuracy | Среднее полнот классов | Дисбаланс и важность каждого класса |
| ROC AUC | Как часто случайный положительный объект выше отрицательного по оценке модели, с половиной веса для равенства | Сравнить ранжирование по всем порогам |
| Average precision | Сумма значений precision с весами по приросту recall | Положительный класс редкий |

**Пример чтения матрицы.** Строки показывают факт, столбцы — прогноз. Для порядка классов `[0, 1]` матрица `[[90, 10], [4, 16]]` даёт 4 пропуска и 10 ложных тревог. Для класса 1 полнота = 16/20 = 0.80, точность положительных прогнозов = 16/26 ≈ 0.615. Для нескольких классов читай строку нужного класса и смотри самый большой элемент вне диагонали.

**Weighted accuracy.** Если условие задаёт веса строк, передай их в `sample_weight`. При весах классов сначала сопоставь вес каждой строке по фактической метке. При обратной частоте классов получится balanced accuracy. Если формулу не дали, укажи явно, какой способ взвешивания применил.

```python
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score

weights = compute_sample_weight("balanced", y_test)
print("Accuracy с обратными частотами", accuracy_score(y_test, pred, sample_weight=weights))
# Для весов из условия, например {"e": 1, "p": 5}, вместо "balanced" передай этот словарь.
```

<a name="порог"></a>

### Бинарная задача и порог по вероятности

Применяй после В3, если есть два класса и у одного особая цена пропуска. Выбери `POS` по точному значению из `best.classes_`. В примере подбирается максимум F1 на прогнозах, сделанных для каждой строки вне её обучающего фолда. Для итоговой проверки оставь test до фиксации порога.

```python
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve, average_precision_score, classification_report

assert len(best.classes_) == 2, "Этот пример для двух классов"
POS = best.classes_[1]  # Например, поменяй на "p", если это опасный класс.
pos_idx = list(best.classes_).index(POS)
NEG = best.classes_[1 - pos_idx]
oof = cross_val_predict(best, X_train, y_train, cv=folds, method="predict_proba")[:, pos_idx]
precision, recall, thresholds = precision_recall_curve(y_train == POS, oof)
p, r = precision[:-1], recall[:-1]
f1_values = 2 * p * r / np.maximum(p + r, 1e-12)
idx = f1_values.argmax()
threshold = float(thresholds[idx])
print("Порог, precision, recall", threshold, p[idx], r[idx])
test_probability = best.predict_proba(X_test)[:, pos_idx]
custom_pred = np.where(test_probability >= threshold, POS, NEG)
print(classification_report(y_test, custom_pred, zero_division=0))
print("AP", average_precision_score(y_test == POS, test_probability))
joblib.dump((POS, threshold), "threshold.joblib")
```

Если нужно «максимум recall при precision ≥ 0.8», замени строку выбора индекса на блок ниже. Последняя точка precision-recall не имеет порога, поэтому выше у обеих метрик убран последний элемент.

```python
eligible = np.flatnonzero(p >= 0.8)
if not len(eligible):
    raise ValueError("На валидации ни один порог не даёт precision ≥ 0.8")
idx = eligible[r[eligible].argmax()]
```

**Перенос порога в приложение.** Положи `threshold.joblib` рядом с моделью. В короткой версии приложения выше замени строку `predictions = model.predict(df[columns])` следующими строками с таким же отступом. Обычный `predict` не знает о выбранном пороге.

```python
import numpy as np
positive, threshold = joblib.load(path.with_name("threshold.joblib"))
position = list(model.classes_).index(positive)
probability = model.predict_proba(df[columns])[:, position]
predictions = np.where(probability >= threshold, positive, model.classes_[1 - position])
```

<a name="важность"></a>

### Как объяснить, что важно модели

```python
from sklearn.inspection import permutation_importance

importance = permutation_importance(
    best, X_test, y_test, scoring="f1_macro", n_repeats=5, random_state=SEED,
)
ranking = pd.DataFrame({
    "снижение F1": importance.importances_mean,
    "разброс": importance.importances_std,
}, index=X_test.columns).sort_values("снижение F1", ascending=False)
display(ranking.head(10))
ranking.head(10).iloc[::-1].plot.barh(y="снижение F1", xerr="разброс", legend=False)
plt.tight_layout()
plt.show()
```

Это финальная интерпретация. Чем сильнее упала оценка после перемешивания столбца, тем больше модель на него опиралась. У коррелирующих полей важность может делиться. Для отбора признаков перенеси анализ на валидацию внутри train. Вызов на полном пайплайне показывает важности исходных полей, включая эффект зависящих от них формул.

### Что сдавать

Для [тренировки на UCI HAR](practice/README.md) сохрани ноутбук с выводами, обработанные CSV, обученную модель, исходники приложения и презентацию. Если сдача раздельная, собирай архивы по модулям. Имена файлов, содержимое архива и формат результата сверь с условиями своего задания.

**Заготовки Markdown для отчёта.** Подставляй цифры из соседних ячеек.

| Пункт | Пример формулировки |
|---|---|
| Данные | Одна строка соответствует ___. Получено ___ строк и ___ признаков. После исключения класса ___ осталось ___ наблюдений. |
| Разбиение | Цель — прогноз для новых ___. Отложили ___ групп из ___. Пересечение групп равно ___. |
| Пропуски | В поле ___ пропущено ___ %. Из-за ___ применили ___. Параметры вычисляли внутри обучающей части каждого фолда. |
| Связи | У ___ и ___ коэффициент Спирмена равен ___. На графике видно ___. По ANOVA и MI в первую группу попали ___. |
| Модели | При одинаковых ___ фолдах модель ___ дала ___ ± ___ по macro F1. Ближайшая альтернатива дала ___. Выбор объясняем ___. |
| Ошибки | На test получили ___. Модель чаще всего принимала ___ за ___, всего ___ случаев. Для задачи это означает ___. |
| Приложение | На вход подаётся ___. Используется сохранённый ___. Для ___ входных строк получили ___ прогнозов в формате ___. |

**Сохранить CSV.** Если нужны очищенные выборки в исходных полях, сохрани `clean.iloc[train_idx]` и `clean.iloc[test_idx]` отдельно. Если требуют именно числовую матрицу после обработки, используй блок ниже после В3. Он применяет уже выученные преобразования. В варианте с отбором добавь фильтр имён, показанный в [SelectKBest](#отбор).

```python
columns = best.named_steps["prep"].get_feature_names_out()
if "select" in best.named_steps:
    columns = columns[best.named_steps["select"].get_support()]
for name, frame, target in [("train", X_train, y_train), ("test", X_test, y_test)]:
    matrix = best[:-1].transform(frame)
    export = pd.DataFrame(matrix, columns=columns, index=frame.index)
    if ID:
        export.insert(0, ID, clean.loc[frame.index, ID])
    export[TARGET] = target
    export.to_csv(f"{name}_processed.csv", index=False)
```

**Архив из явного списка.** Впиши файлы своего модуля. Для примера В ниже используется `mode="x"`, чтобы случайно не затереть прошлый архив.

```python
from zipfile import ZipFile, ZIP_DEFLATED

files = [Path(name) for name in ("train_processed.csv", "test_processed.csv", "model.joblib")]
if "features" in best.named_steps:
    files.append(Path("features.py"))
assert all(file.is_file() for file in files), [str(file) for file in files if not file.is_file()]
with ZipFile("data.zip", mode="x", compression=ZIP_DEFLATED) as archive:
    for file in files:
        archive.write(file, arcname=file.name)
with ZipFile("data.zip") as archive:
    print(archive.namelist())
    assert archive.testzip() is None
```

**Финальная проверка.** Перезапусти ядро и выполни все ячейки отчёта до конца. Проверь сохранённые выводы, заголовки и числа в выводах. Для демонстрации приложения подойдут четыре кадра — описание данных и модели, страница прогноза, загруженный файл, открытый итоговый CSV. Если условие допускает константную заглушку, см. [DummyClassifier](MODELS.md#dummy).

<a name="ошибки"></a>

## Если что-то упало

| Сообщение или симптом | Что проверить первым |
|---|---|
| `FileNotFoundError` | `print(Path.cwd(), list(Path.cwd().glob("*")))`. Относительные пути считаются от рабочей папки |
| `KeyError: activity` или всё в одной колонке | `print(df.columns.tolist())`, разделитель, `header` и BOM. Очисти пробелы заголовков |
| `Found input variables with inconsistent numbers of samples` | Сверь длины X и y. Фильтруй объединённую таблицу одной маской |
| `Unalignable boolean Series`, неожиданные NaN | `X.index.equals(y.index)`. При позиционном соответствии приведи обе таблицы к одинаковому порядку до фильтрации |
| `could not convert string to float` | `df.dtypes`, десятичная запятая, коды пропусков. Строки отправляй в категориальную ветку |
| `Input X contains NaN` или `infinity` | `X.isna().sum()` и `np.isinf(X.select_dtypes("number")).sum()`. Проверь нули в знаменателях и логарифмы до импутации |
| `Found unknown categories` | One-Hot с `handle_unknown="ignore"`. На инференсе используй сохранённый кодировщик |
| `unexpected keyword argument 'sparse_output'` | Для sklearn до 1.2 используй `sparse=False`. В современных версиях — `sparse_output=False` |
| `sparse data was passed for X` | Градиентный бустинг из В3 ждёт плотную матрицу. Проверь размерность и `sparse_output=False` |
| `Invalid parameter ... for estimator Pipeline` | `print(sorted(pipe.get_params()))`. В В2 имена начинаются с `model__` или `prep__` |
| `All the fits failed` или только NaN в CV | `error_score="raise"`, `n_jobs=1` и один явный `fit` как в В3. Смотри последнюю строку traceback |
| `least populated class` или `n_splits` | Проверь `y_train.value_counts()` и число групп на класс. Уменьши число фолдов и пересоздай `folds` |
| `Only one class present` при ROC | Проверь покрытие test и порядок `classes_`. Для отсутствующего класса AUC на этой выборке не определён |
| `Target is multiclass but average='binary'` | Укажи `average="macro"` либо `"weighted"`. Для двух строковых классов укажи `pos_label` |
| `Expected 2D array` | Одна строка — `X.iloc[[0]]`, один столбец — `X[["age"]]` |
| `feature names should match` | Сравни `set(model.feature_names_in_) - set(df)`. Передай `df[model.feature_names_in_]` с сырыми полями |
| `'str' object has no attribute 'feature_names_in_'` | Если первым шагом оказался `"passthrough"`, убери его по примеру В2 и переобучи. Первым должен быть объект, запоминающий схему |
| `Can't get attribute AddFeatures`, `No module named features` | Положи `features.py` рядом, импортируй класс из файла, заново обучи и сохрани пайплайн |
| `NotFittedError` | Для поиска используй `search.best_estimator_` после `fit`. GridSearchCV обучает клоны |
| `ConvergenceWarning` | Проверь масштаб чисел, редкие категории и `max_iter`. Изучи предупреждение до увеличения лимита |
| Слишком долго считается | Посчитай число комбинаций × фолды. Начни с 2 значений одного параметра, убери параллелизм внутри моделей |
| Терминал не находит `streamlit` | Запусти `python -m streamlit run app.py` из того же окружения, в котором обучал |
| На новом CSV вылет или странный ответ | Сравни разделители, единицы, типы ID, порядок классов и признаки. Повтори прогноз на `example_input.csv` |

<a name="окружение"></a>

## Запуск и версии

Из корня репозитория в терминале macOS или Linux. В Windows PowerShell активация выполняется через `.venv\Scripts\Activate.ps1`. Если окружение уже подготовлено, сразу выбери соответствующее ядро Jupyter.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install ipykernel
```

```python
import sys
import sklearn
import streamlit
print(sys.executable)
print("pandas", pd.__version__, "sklearn", sklearn.__version__, "streamlit", streamlit.__version__)
```

Для отдельного запуска [train.py](train.py) ждёт один CSV с `subj_id`, `activity` и признаками. Из А2 можно сделать `clean.to_csv("prepared.csv", index=False)`, затем в терминале выполнить `python train.py prepared.csv`. Скрипт использует базовую предобработку. Формулы из В2 сохраняются при обучении через ноутбук.

### Запросы для нейропоиска

- «sklearn, группировка по ID, многоклассовая классификация. Покажи group holdout, групповой CV и Pipeline, который сохраняется через joblib».
- «Три строковых класса в model.classes_. Как построить ROC OvR по каждому столбцу predict_proba?»
- «Streamlit, CSV с ID и исходными фичами. Как загрузить сохранённый sklearn Pipeline, вызвать predict и скачать CSV subj_id,predict без индекса?»
