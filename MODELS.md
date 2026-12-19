# Модели и гиперпараметры

[Выбор по условию](DECISIONS.md#models) · [Optuna](README.md#optuna) · [Вернуться к коду обучения](README.md#обучение-и-подбор) · [Как собран пайплайн](README.md#внутри) · [Сетки и scoring](#поиск) · [Регрессоры и гиперпараметры](REGRESSION.md#models) · [Короткий вариант](#регрессия)

**Как пользоваться.** Для классификации сначала выполни А1–А3 и В2 из [ноутбука](Cheatsheet.ipynb). Блоки ниже создают пару `estimator, grid`. Выбери один и запусти [поиск](#поиск) или включи пару в список `candidates` из В3. Для произвольных строковых классов sklearn принимает y как есть.

| Когда брать | Алгоритм | Масштаб | С чего начать |
|---|---|---|---|
| Нужна нижняя граница качества | [Dummy](#dummy) | Любой | `strategy` |
| Нужна быстрая линейная модель | [Логистическая регрессия](#logreg) | Важен | Сила регуляризации, веса классов |
| Нужны понятные пороговые правила | [Дерево](#tree) | Обычно необязателен | Глубина, минимум объектов в листе |
| Взаимодействия признаков, мало времени на ручные формулы | [Случайный лес](#forest) | Обычно необязателен | Глубина, размер листа |
| Табличные данные, нелинейности | [Гистограммный бустинг](#hist) | Обычно необязателен | Скорость, число итераций, листья |
| Классы образуют локальные группы | [KNN](#knn) | Важен | Число соседей, веса |
| Небольшая выборка, сложная граница | [SVC](#svc) | Важен | `C` и `gamma` |
| Нужен очень быстрый вероятностный ориентир | [GaussianNB](#nb) | Обычно необязателен | `var_smoothing` |
| Есть CatBoost и важны категории | [CatBoost](#cat) | Обычно необязателен | Глубина, итерации и шаг |

**Если просят три разные модели.** Логистическая регрессия даёт линейный ориентир. Лес усредняет деревья, которые находят пороговые взаимодействия. Бустинг строит деревья последовательно и исправляет ошибки ансамбля. Сравнение на одинаковых фолдах показывает пользу усложнения. Dummy используй как дополнительный ориентир.

<a name="dummy"></a>

## DummyClassifier

Игнорирует признаки. `most_frequent` всегда возвращает самый частый класс train, `prior` даёт такой же прогноз класса и эмпирические доли в вероятностях, `stratified` делает случайные прогнозы по частотам. Используй как точку отсчёта или как явно обозначенную заглушку, когда её разрешает условие.

```python
from sklearn.dummy import DummyClassifier

dummy = make_model(DummyClassifier(strategy="most_frequent"))
dummy.fit(X_train, y_train)
print(dummy.predict(X_train.iloc[:3]))
```

Если захочешь сравнить с моделями по CV, используй `cross_val_score(dummy, X_train, y_train, cv=folds, scoring="f1_macro").mean()` из `sklearn.model_selection`.

<a name="logreg"></a>

## LogisticRegression

Для каждого класса модель считает линейную комбинацию признаков. В бинарной задаче логистическая функция переводит её в вероятность. Для нескольких классов при `lbfgs` используется совместная многоклассовая модель. Хорошо подходит как быстрый ориентир после масштабирования и One-Hot. Нелинейные взаимодействия нужно задавать признаками.

```python
from sklearn.linear_model import LogisticRegression

estimator = LogisticRegression(max_iter=2000, solver="lbfgs")
if "alpha" in estimator.get_params():
    strength = {"model__alpha": [0.1, 1.0, 10.0]}
else:
    strength = {"model__C": [0.1, 1.0, 10.0]}
grid = {**strength, "model__class_weight": [None, "balanced"]}
```

| Параметр | Как влияет |
|---|---|
| `C` | Обратная сила регуляризации. Меньше C — сильнее штраф за большие коэффициенты |
| `alpha` | В новых версиях sklearn прямой коэффициент регуляризации. Больше alpha — сильнее штраф. Для этой модели `alpha = 1 / C` |
| `solver` | `lbfgs` подходит для обычной L2 и нескольких классов. Для разреживающей L1 проверь `saga` и параметры своей версии |
| `max_iter` | Лимит шагов оптимизатора. При предупреждении о сходимости проверь масштаб, затем увеличь лимит |
| `class_weight="balanced"` | Редкие классы получают больший вес при обучении. Сверь изменения precision и recall каждого класса |

**Как читать коэффициенты.** У бинарной модели положительный коэффициент увеличивает логарифм отношения шансов класса `classes_[1]` при прочих равных. После StandardScaler единица изменения числового поля соответствует одному стандартному отклонению train. Для нескольких классов сравнивай коэффициенты между строками классов.

```python
linear = make_model(LogisticRegression(max_iter=2000)).fit(X_train, y_train)
clf = linear.named_steps["model"]
fields = linear.named_steps["prep"].get_feature_names_out()
row_labels = clf.classes_[1:] if len(clf.classes_) == 2 else clf.classes_
coefficients = pd.DataFrame(clf.coef_, columns=fields, index=row_labels)
display(coefficients.T.sort_values(row_labels[0], key=abs, ascending=False).head(10))
```

<a name="tree"></a>

## DecisionTreeClassifier

В каждом узле выбирает признак и порог, которые уменьшают неоднородность классов. Легко показать правило решения. Глубокое дерево способно выучить шум и небольшие группы.

```python
from sklearn.tree import DecisionTreeClassifier

estimator = DecisionTreeClassifier(random_state=SEED)
grid = {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [1, 5]}
```

- `max_depth` — максимальная глубина. Ограничь её при высоком train и слабом CV.
- `min_samples_split` — сколько объектов должно быть в узле, чтобы рассматривать разделение. `min_samples_leaf` — сколько обязано остаться в каждом дочернем листе.
- `criterion="gini"` или `"entropy"` — способ измерить неоднородность. `ccp_alpha` задаёт силу обрезки дерева.

```python
from sklearn.tree import plot_tree

tree = make_model(DecisionTreeClassifier(max_depth=3, random_state=SEED)).fit(X_train, y_train)
plt.figure(figsize=(16, 6))
plot_tree(tree[-1], feature_names=tree["prep"].get_feature_names_out().tolist(),
          class_names=list(map(str, tree.classes_)), filled=True, max_depth=2)
plt.show()
```

<a name="forest"></a>

## RandomForestClassifier

Строит много деревьев на случайных выборках объектов и пробует разные подмножества признаков в узлах. В sklearn итоговый класс выбирается по усреднённым вероятностям деревьев. Лес умеет учитывать взаимодействия и обычно устойчивее одиночного дерева.

```python
from sklearn.ensemble import RandomForestClassifier

estimator = RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=1)
grid = {"model__max_depth": [8, None], "model__min_samples_leaf": [1, 5]}
```

| Параметр | Как менять |
|---|---|
| `n_estimators` | Больше деревьев обычно стабилизирует оценку, но дольше обучается. Для пробы 50–100, потом увеличь, если есть время |
| `max_depth` | Снижает сложность каждого дерева. `None` разрешает рост до других ограничений |
| `max_features` | `"sqrt"` пробует примерно корень числа признаков на разбиении, `0.5` — половину |
| `min_samples_leaf` | При шуме и переобучении попробуй 3, 5 или 10 вместо 1 |
| `bootstrap` | При `True` каждое дерево получает выборку с возвращением |
| `class_weight` | `"balanced_subsample"` пересчитывает веса классов на каждой bootstrap-выборке |
| `n_jobs` | Параллельное обучение деревьев. При параллельном поиске лучше оставить 1 внутри леса |

`feature_importances_` у леса относится к столбцам **после** преобразования. Для важности исходного поля целиком удобнее [перемешивание признака](README.md#важность).

<a name="hist"></a>

## HistGradientBoostingClassifier

Разбивает числовые значения на интервалы и последовательно добавляет деревья по градиентам функции потерь. Обычно удобен для табличных данных. При большом числе классов и большом числе комбинаций сетка заметно замедляется.

```python
from sklearn.ensemble import HistGradientBoostingClassifier

estimator = HistGradientBoostingClassifier(random_state=SEED, early_stopping=False)
grid = [
    {"model__learning_rate": [0.1], "model__max_iter": [80], "model__max_leaf_nodes": [15, 31]},
    {"model__learning_rate": [0.05], "model__max_iter": [160], "model__max_leaf_nodes": [15, 31]},
]
```

- `learning_rate` масштабирует вклад очередного дерева. Меньший шаг обычно требует большего `max_iter`.
- `max_leaf_nodes` ограничивает число листьев, `max_depth` — глубину. `min_samples_leaf` ограничивает размер листа. Для очень маленьких выборок значение 20 может сделать модель слишком простой.
- `l2_regularization` штрафует сложность оценок листьев. Начни с 0 и 1.
- `early_stopping` останавливает обучение при отсутствии улучшений. Внутреннее случайное разделение не учитывает группы, поэтому при групповом CV в примере оно отключено.
- Для этой модели параметр числа итераций называется `max_iter`. Классическому `GradientBoostingClassifier` нужен `n_estimators`.

<a name="knn"></a>

## KNeighborsClassifier

Находит ближайшие обучающие объекты и голосует по их меткам. Обучение быстрое, прогноз на большой выборке может быть медленным. Без масштабирования поле с большим числовым диапазоном способно доминировать в расстоянии.

```python
from sklearn.neighbors import KNeighborsClassifier

estimator = KNeighborsClassifier()
grid = {"model__n_neighbors": [3, 7, 15], "model__weights": ["uniform", "distance"]}
```

`n_neighbors` задаёт число соседей и должно помещаться в самый маленький обучающий фолд. Малое k чувствительнее к шуму. `uniform` даёт соседям одинаковый голос, `distance` усиливает ближайших. При `metric="minkowski"` значение `p=1` соответствует манхэттенскому расстоянию, `p=2` — евклидову. В пространстве из тысяч One-Hot колонок расстояния могут стать малоинформативными.

<a name="svc"></a>

## SVC

Ищет границу с широким зазором между классами. Ядро RBF даёт нелинейную границу. Полезно на небольшой выборке после масштабирования. Для большого числа строк начни с линейного ориентира.

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

estimator = CalibratedClassifierCV(SVC(kernel="rbf"), cv=3, ensemble=False)
grid = {"model__estimator__C": [0.5, 2.0], "model__estimator__gamma": ["scale", 0.1]}
```

Большое `C` сильнее штрафует ошибки train. Большое `gamma` сужает область влияния каждой точки и повышает гибкость. Обёртка `CalibratedClassifierCV` даёт `predict_proba` для В5. Из-за вложенности у параметров появился дополнительный уровень `estimator__`. Калибровка требует дополнительных обучений и достаточного числа примеров в каждом классе.

Этот вариант калибровки рассчитан на независимые строки. Для строгого разделения по участникам используй основной набор моделей из В3 либо выдели независимые группы для калибровки. Если нужны только метки и F1, достаточно `SVC(kernel="rbf")` и сетки с ключами `model__C`, `model__gamma`. Для такого SVC используй `decision_function` как оценку для ROC, В5 рассчитана на вероятности.

<a name="nb"></a>

## GaussianNB

Оценивает распределение каждого числового признака отдельно внутри классов и предполагает условную независимость признаков при известном классе. Очень быстрый ориентир. При сильных корреляциях модель может переоценивать уверенность прогноза.

```python
from sklearn.naive_bayes import GaussianNB

estimator = GaussianNB()
grid = {"model__var_smoothing": [1e-11, 1e-9, 1e-7]}
```

`var_smoothing` добавляет малую величину к дисперсиям для численной устойчивости. Для бинарных индикаторов отдельной альтернативой служит `BernoulliNB`, для неотрицательных счётчиков — `MultinomialNB`.

<a name="cat"></a>

## CatBoostClassifier

Дополнительный вариант, если в окружении есть `catboost`. Бустинг умеет работать с категориальными признаками. Проще всего начать с той же числовой матрицы В2 и сравнить с остальными на тех же фолдах. Ниже выбран именно этот режим. Категории в нём уже закодированы One-Hot.

```python
from catboost import CatBoostClassifier

estimator = CatBoostClassifier(
    iterations=150, learning_rate=0.1, random_seed=SEED,
    verbose=False, allow_writing_files=False, thread_count=2,
)
grid = {"model__depth": [4, 6], "model__l2_leaf_reg": [3, 8]}
```

`iterations` — число итераций, `depth` — глубина, `l2_leaf_reg` — штраф на значения в листьях. `auto_class_weights="Balanced"` усиливает редкие классы. Для встроенной обработки категорий передавай исходный DataFrame с именами `cat_features`, заполни пропущенные категории строкой и убери ветку One-Hot. При смене режима точно так же обработай вход приложения. Базовый ноутбук работает на sklearn.

<a name="поиск"></a>

## Как запустить одну из сеток

```python
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(
    make_model(estimator), grid, scoring="f1_macro", cv=folds,
    refit=True, return_train_score=True, n_jobs=1, error_score="raise",
)
search.fit(X_train, y_train)
print(search.best_score_, search.best_params_)
chosen = search.best_estimator_
table = pd.DataFrame(search.cv_results_)
display(table.sort_values("rank_test_score")[
    ["params", "mean_train_score", "mean_test_score", "std_test_score", "mean_fit_time"]
])
```

`mean_test_score` в `cv_results_` — средняя оценка **на валидационных частях train**. Отложенный test в этот объект не передавался. В основном ноутбуке В3 делает такой поиск для каждого кандидата сразу.

| Нужно | Что поставить в `scoring` |
|---|---|
| Одинаковая важность классов | `"f1_macro"` |
| Взвесить F1 по числу объектов | `"f1_weighted"` |
| Средняя полнота по классам | `"balanced_accuracy"` |
| ROC AUC, бинарный таргет с положительным вторым классом | `"roc_auc"` |
| Многоклассовый AUC | `"roc_auc_ovr"`, если каждый класс есть в каждом фолде |
| Максимизировать recall для строкового класса p | `make_scorer(recall_score, pos_label="p", zero_division=0)` из `sklearn.metrics` |
| Считать несколько метрик | `scoring={"f1": "f1_macro", "bal": "balanced_accuracy"}, refit="f1"`. В таблице появятся `mean_test_f1` и `mean_test_bal` |
| Минимизировать MAE | `"neg_mean_absolute_error"`, вернуть обычный знак через `-search.best_score_` |

**Настроить обработку вместе с классификатором.** В этом блоке одновременно проверяются способ заполнения и веса классов. Обработка каждого фолда обучается заново.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

joint_grid = {
    "prep__num__fill__strategy": ["median", "mean"],
    "model__class_weight": [None, "balanced"],
}
joint = GridSearchCV(make_model(LogisticRegression(max_iter=2000)), joint_grid,
                     scoring="f1_macro", cv=folds, error_score="raise")
joint.fit(X_train, y_train)
print(joint.best_params_, joint.best_score_)
```

**Ограничить время поиска.** Словарь сетки задаёт все сочетания значений. Список словарей перебирает каждый словарь отдельно. `RandomizedSearchCV` позволяет задать бюджет комбинаций и воспроизводимый выбор.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV

space = {
    "model__max_depth": [5, 10, 15, None],
    "model__min_samples_leaf": [1, 3, 5, 10],
    "model__max_features": ["sqrt", 0.5],
}
random_search = RandomizedSearchCV(
    make_model(RandomForestClassifier(n_estimators=80, random_state=SEED)),
    space, n_iter=5, scoring="f1_macro", cv=folds, random_state=SEED,
    n_jobs=1, error_score="raise",
)
random_search.fit(X_train, y_train)
print(random_search.best_params_)
```

**Как понять, что крутить дальше.**

| Наблюдение | Следующий эксперимент |
|---|---|
| У дерева train близко к 1, CV сильно ниже | Уменьшить глубину или увеличить `min_samples_leaf` |
| И train, и CV низкие | Проверить соответствие X и y, качество данных и наличие сигнала. Затем попробовать нелинейную модель или осмысленные признаки |
| Общая accuracy высокая, редкий класс теряется | Проверить recall по классам, macro F1, веса и порог по валидации |
| Результат сильно скачет между фолдами | Посмотреть число групп и баланс классов в каждом фолде |
| Почти идеальная оценка у всех моделей | Проверить копии строк, пересечение групп, производные цели, признаки из будущего |
| Памяти мало или машина зависает | Убрать вложенный параллелизм, уменьшить сетку и размер плотного One-Hot |

## Регрессия

**[Полный маршрут от данных до Streamlit](REGRESSION.md)** · [Готовый ноутбук](Regression.ipynb) · [Выбор метрики](REGRESSION.md#metrics) · [Модели и сетки](REGRESSION.md#models) · [Оптимизация через Optuna](REGRESSION.md#search) · [Ошибки и остатки](REGRESSION.md#diagnosis)

Короткий вариант ниже подходит, если уже есть X, y и функция обработки из классификационного ноутбука. Для запуска с нуля открой Regression.ipynb.

Если предсказываешь цену, время или другое непрерывное число, используй следующий вариант **после А2 и В2 вместо классификационного разбиения и В3–В5**. В А1 убери исключение класса, в А2 проверь, что числовая цель осмыслена. Пример для независимых строк или групп. Для времени используй [временное разбиение](README.md#время).

```python
from sklearn.model_selection import (
    GridSearchCV, GroupKFold, GroupShuffleSplit, KFold, train_test_split,
)
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

y = pd.to_numeric(y, errors="raise")
if GROUPED:
    groups = clean[ID]
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    i, j = next(split.split(X, y, groups))
    cv_reg = GroupKFold(n_splits=N_FOLDS)
    reg_folds = list(cv_reg.split(X.iloc[i], y.iloc[i], groups.iloc[i]))
else:
    i, j = train_test_split(np.arange(len(X)), test_size=0.25, random_state=SEED)
    cv_reg = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    reg_folds = list(cv_reg.split(X.iloc[i]))

X_train, X_test = X.iloc[i], X.iloc[j]
y_train, y_test = y.iloc[i], y.iloc[j]
models = [
    (Ridge(), {"model__alpha": [0.1, 1.0, 10.0]}),
    (RandomForestRegressor(n_estimators=100, random_state=SEED), {"model__max_depth": [8, None]}),
    (HistGradientBoostingRegressor(random_state=SEED), {"model__max_leaf_nodes": [15, 31]}),
]
runs = []
for estimator, grid in models:
    run = GridSearchCV(make_model(estimator), grid, cv=reg_folds,
                       scoring="neg_mean_absolute_error", error_score="raise")
    run.fit(X_train, y_train)
    print(type(estimator).__name__, "CV MAE", -run.best_score_, run.best_params_)
    runs.append(run)

best = max(runs, key=lambda run: run.best_score_).best_estimator_
pred = best.predict(X_test)
print("MAE", mean_absolute_error(y_test, pred))
print("RMSE", np.sqrt(mean_squared_error(y_test, pred)))
print("R²", r2_score(y_test, pred))
plt.scatter(pred, y_test - pred, alpha=0.4)
plt.axhline(0, color="black")
plt.xlabel("Прогноз")
plt.ylabel("Факт минус прогноз")
plt.show()
joblib.dump(best, "regression.joblib")
```

MAE показывает средний модуль ошибки в единицах цели. RMSE сильнее реагирует на крупные промахи. R² может быть отрицательным, когда предсказания хуже постоянного среднего на этой выборке по сумме квадратов ошибок. На графике остатков ищи систематическое смещение и рост разброса.

Если целевая величина неотрицательна и имеет длинный правый хвост, можно проверить `TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)` из `sklearn.compose`. Он возвращает прогноз в исходных единицах. Параметры вложенной модели тогда начинаются с `regressor__model__`. [app.py](app.py) открывает `regression.joblib` в режиме числового прогноза. Укажи единицы цели в `REGRESSION_TARGET`.
