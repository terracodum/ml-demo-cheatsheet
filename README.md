# Шпаргалка к демоэкзамену по ML

[CSV и split](#а-загрузка-чистка-и-разбиение) · [Связи](#в-связи-модели-и-метрики) · [Генерация фич](#генерация-признаков) · [Обучение](#обучение-и-подбор) · [Метрики](#метрики-на-test) · [Инференс и Streamlit](#с-дашборд-и-сдача) · [Что сдавать](#что-сдавать)

**Смысл всего пайплайна:** сырой CSV → фичи и предобработка → модель → прогноз. Код для ноутбука копируй блоками сверху вниз. Подставь свои имена файлов, разделитель, ID и таргет.

## А. Загрузка, чистка и разбиение

```python
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

SEED, SEP = 42, "$"
ID, TARGET = "subj_id", "activity"

raw = pd.read_csv("data.csv", sep=SEP, dtype={ID: "string"})
labels = pd.read_csv("labels.csv")[TARGET]
assert len(raw) == len(labels)
data = raw.assign(**{TARGET: labels.to_numpy()})  # Если метки идут в том же порядке.

display(data.dtypes, data.isna().sum(), data[TARGET].value_counts())
display(data.describe(include="all").T)
print("Полных дублей:", data.duplicated().sum())

# Если по условию надо убрать класс, подставь точную строку из value_counts().
# data = data.loc[data[TARGET] != "ascending stairs"]
data = data.drop_duplicates()
assert data[[ID, TARGET]].notna().all().all()

X = data.drop(columns=[ID, TARGET])
y, groups = data[TARGET], data[ID]

split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
i, j = next(split.split(X, y, groups))
X_train, X_test = X.iloc[i], X.iloc[j]
y_train, y_test = y.iloc[i], y.iloc[j]
g_train, g_test = groups.iloc[i], groups.iloc[j]
assert set(g_train).isdisjoint(g_test)
assert set(y_train) == set(y_test), "Проверь, что все нужные классы попали в обе части"
print("Участников train/test:", g_train.nunique(), g_test.nunique())
display(pd.concat({"train": y_train.value_counts(), "test": y_test.value_counts()}, axis=1))

cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
folds = list(cv.split(X_train, y_train, groups=g_train))
assert all(set(y_train.iloc[k]) == set(y_train) for k, _ in folds)
assert all(set(y_train.iloc[v]) == set(y_train) for _, v in folds)
```

- **Метки по ключу:** `raw.merge(labels_table, on="id", validate="one_to_one")` для уникального ключа в обеих таблицах. Проверь потерянные строки после объединения.
- **Независимые строки:** `train_test_split(X, y, stratify=y, test_size=.25, random_state=SEED)`, для подбора `StratifiedKFold`. Если строки от одних людей, бери разбиение по группам из блока выше. Если прогнозируешь будущее, дели по времени.
- **Дубли:** `data[data.duplicated(subset=X.columns.tolist(), keep=False)]` показывает одинаковые входы. Проверь, совпадают ли метки и откуда взялись повторы. Политика удаления зависит от задания.

## В. Связи, модели и метрики

**Связи между числовыми признаками** — Pearson (линейная), Spearman (монотонная), Kendall (согласованность рангов). Для двух категориальных пригодится V Крамера.

```python
import matplotlib.pyplot as plt

numeric = X_train.select_dtypes(include="number")
for method in ("pearson", "spearman", "kendall"):
    corr = numeric.corr(method=method)
    fig, ax = plt.subplots(figsize=(8, 6))
    heatmap = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.set_title(method)
    fig.colorbar(heatmap, ax=ax)
    plt.tight_layout()
    plt.show()

# Две категории. Подставь существующие признаки с несколькими уровнями.
# from scipy.stats.contingency import association
# table = pd.crosstab(X_train["cat_a"], X_train["cat_b"])
# print(association(table.to_numpy(), method="cramer"))
```

**Связи с таргетом** — ANOVA сравнивает средние по классам, mutual information выявляет и нелинейную связь.

```python
from sklearn.feature_selection import f_classif, mutual_info_classif

usable = numeric.loc[:, numeric.nunique() > 1]
filled = usable.fillna(usable.median())
anova, _ = f_classif(filled, y_train)
scores = pd.DataFrame({
    "ANOVA F": anova,
    "MI": mutual_info_classif(filled, y_train, random_state=SEED),
}, index=filled.columns)
display(scores.sort_values("MI", ascending=False))
scores.nlargest(10, "MI")["MI"].sort_values().plot.barh(title="Взаимная информация")
plt.show()
```

### Генерация признаков

**Если нужна формула из сырых столбцов**, положи трансформер в `features.py` рядом с приложением. В примере `ax, ay, az` — три оси, `distance` — неотрицательное число. Подставь столбцы из своей задачи или оставь в следующем блоке `"passthrough"`. Загружай в приложение сырой CSV.

```python
# features.py
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class AddFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.feature_names_in_ = X.columns.to_numpy()
        return self

    def transform(self, X):
        return X.assign(
            acc_norm=np.sqrt(X["ax"] ** 2 + X["ay"] ** 2 + X["az"] ** 2),
            distance_log=np.log1p(X["distance"]),
        )
```

Формулы вызываются и на train, и на новом CSV автоматически. Для логарифма масштаба со знаком, если смысл признака оправдывает преобразование, можно взять `np.sign(x) * np.log1p(np.abs(x))`. При сохранении модели переноси `features.py` вместе с приложением. Для преобразований, которые учат параметры по данным, держи `fit` внутри пайплайна.

### Обучение и подбор

**Копируй в ноутбук после разбиения.** Числа получают медиану и масштабирование, категории — моду и One-Hot. Селекторы увидят и новые признаки, которые добавил первый шаг.

```python
import joblib
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

feature_step = "passthrough"
# Если используешь features.py:
# from features import AddFeatures
# feature_step = AddFeatures()

prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
     make_column_selector(dtype_include="number")),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
     make_column_selector(dtype_exclude="number")),
])

candidates = [
    (LogisticRegression(max_iter=2_000), {"model__class_weight": [None, "balanced"]}),
    (RandomForestClassifier(n_estimators=100, random_state=SEED), {"model__max_depth": [8, None]}),
    (HistGradientBoostingClassifier(random_state=SEED), {"model__max_leaf_nodes": [15, 31]}),
]
searches = []
for model, params in candidates:
    pipe = Pipeline([("features", feature_step), ("prep", prep), ("model", model)])
    search = GridSearchCV(pipe, params, cv=folds, scoring="f1_macro", error_score="raise")
    search.fit(X_train, y_train)
    print(type(model).__name__, round(search.best_score_, 3), search.best_params_)
    searches.append(search)

best = max(searches, key=lambda search: search.best_score_).best_estimator_
joblib.dump(best, "model.joblib")
```

Сетки подбираются на train. Если нужно быстро запустить готовый скрипт, [train.py](train.py) ждёт один CSV с признаками, `subj_id` и `activity`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py prepared.csv
```

### Метрики на test

```python
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, balanced_accuracy_score,
    classification_report, f1_score,
)

pred = best.predict(X_test)
print("Balanced accuracy:", balanced_accuracy_score(y_test, pred))
print("Macro F1:", f1_score(y_test, pred, average="macro"))
print("Weighted F1:", f1_score(y_test, pred, average="weighted"))
print(classification_report(y_test, pred, zero_division=0))
ConfusionMatrixDisplay.from_predictions(y_test, pred, xticks_rotation=45)
plt.show()

proba = best.predict_proba(X_test)
fig, ax = plt.subplots()
for column, label in enumerate(best.classes_):
    RocCurveDisplay.from_predictions(y_test == label, proba[:, column], name=str(label), ax=ax)
ax.plot([0, 1], [0, 1], "--", color="gray")
plt.show()
```

Macro F1 даёт классам одинаковый вес. Weighted F1 взвешивает по числу объектов класса. Balanced accuracy — средняя полнота по классам. Для weighted accuracy с весами из условия используй `accuracy_score(y_test, pred, sample_weight=y_test.map(weights))`, где `weights` — словарь «класс → вес».

## С. Дашборд и сдача

**Готовый шаблон:** [app.py](app.py). Запуск из папки с приложением и файлом модели: `python -m streamlit run app.py`. При генерации фич положи туда же `features.py`. Вот короткий вариант целиком, если нужен для копирования:

```python
# app.py
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.title("Профиль активности")
page = st.sidebar.radio("Раздел", ["О модели", "Прогноз"])
if page == "О модели":
    st.write("Добавь описание данных, модели и целевого признака.")
    st.stop()

file = st.file_uploader("Загрузи CSV с исходными признаками", type="csv")
sep = st.selectbox("Разделитель", [",", "$", ";"])
if file is None:
    st.stop()
if not Path("model.joblib").is_file():
    st.error("Положи model.joblib рядом с приложением.")
    st.stop()

model = joblib.load("model.joblib")
columns = model.feature_names_in_.tolist()
try:
    df = pd.read_csv(file, sep=sep, dtype={"subj_id": "string"})
    missing = set(["subj_id", *columns]) - set(df.columns)
    if missing:
        raise ValueError(f"Нет столбцов: {sorted(missing)}")
    if df.empty or df["subj_id"].isna().any():
        raise ValueError("Нужны строки с заполненным subj_id")
    pred = model.predict(df[columns])
except ValueError as error:
    st.error(str(error))
    st.stop()

out = pd.DataFrame({"subj_id": df["subj_id"], "predict": pred})
st.dataframe(out.head(20))
st.download_button("Скачать CSV", out.to_csv(index=False), "predict.csv", "text/csv")
```

**Для быстрого прогона без Streamlit** — `joblib.load("model.joblib").predict(X_test)` в новом процессе или после перезапуска ядра. Схема та же: прочитал сырой CSV, проверил столбцы, вызвал `predict`, сохранил нужный формат. `subj_id` идёт в результат.

### Что сдавать

По прошлогоднему формату — `Report_[N].ipynb` с Markdown и сохранёнными выводами, плюс `data.zip` с нужными CSV, моделью, кодом и презентацией. Для каждого пункта отчёта запиши **что сделал → сколько получилось → что решил**. Перед сдачей запусти ноутбук целиком.

Скриншоты для презентации: описание данных и модели, экран прогноза, загруженный файл, итоговый CSV. Если правила разрешают заглушку, можно собрать пайплайн с `DummyClassifier(strategy="most_frequent")` и показать выгрузку.

### Запросы для нейропоиска

- «sklearn, группировка по ID, многоклассовая классификация. Покажи group holdout, групповой CV и Pipeline, который сохраняется через joblib».
- «Три строковых класса в model.classes_. Как построить ROC OvR по каждому столбцу predict_proba?».
- «Streamlit, CSV с ID и исходными фичами. Как загрузить сохранённый Pipeline, вызвать predict и скачать CSV subj_id,predict без индекса?».

[Тренировочное задание и готовые CSV](practice/README.md)
