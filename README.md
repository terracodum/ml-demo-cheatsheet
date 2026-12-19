# Шпора к демоэкзамену по ML

Короткие заготовки для задачи с табличными данными и классическими моделями.

- [А. Загрузка, чистка и разбиение](#а-загрузка-чистка-и-разбиение)
- [В. Связи, модели и метрики](#в-связи-модели-и-метрики)
- [С. Дашборд и сдача](#с-дашборд-и-сдача)
- [Запросы для нейропоиска](#запросы-для-нейропоиска)
- [Самостоятельный тренировочный вариант](practice/README.md)

## А. Загрузка, чистка и разбиение

**Признаки и метки раздельно.** Сначала проверь заголовок и разделитель. Если у меток есть ключ, объединяй по нему с `merge(..., validate="one_to_one")` или другой кратностью из условия. Если по условию метки идут в порядке признаков, присоединяй их до сортировки, фильтрации и удаления дублей.

```python
import pandas as pd

X = pd.read_csv("data.csv", sep="$")
y = pd.read_csv("labels.csv")["activity"]
assert len(X) == len(y), "Количество признаков и меток различается"
data = X.assign(activity=y.to_numpy())

display(data.dtypes, data.isna().sum(), data["activity"].value_counts())
display(data.describe(include="all").T)
print("Полных дублей:", data.duplicated().sum())
```

Фильтр класса ставь по его **фактическому** значению из `value_counts()`. До удаления дублей проверь, нет ли одинаковых признаков с разными метками. Запиши, сколько строк было до и после каждого изменения. В отчёт добавь словарь полей и статистики.

**Выбор разбиения.** Для независимых объектов подойдёт `train_test_split(..., stratify=y, random_state=42)`. Если на одного человека или устройство приходится много строк, выдели test через `GroupShuffleSplit`, а внутри train используй `StratifiedGroupKFold`. Проверь покрытие классов и отсутствие пересечения групп. Для прогноза будущих значений дели по времени. Импутер, скейлер и кодировщик обучай в `Pipeline` внутри каждого фолда.

## В. Связи, модели и метрики

**Между признаками.** Пирсон показывает линейную связь числовых признаков, Спирмен — монотонную, V Крамера — связь двух категориальных. Если категорий в данных нет, третий метод можно взять для числовых признаков, например Kendall.

```python
import matplotlib.pyplot as plt
from scipy.stats.contingency import association

# X_train содержит признаки, y_train содержит метки.
numeric = X_train.select_dtypes(include="number")
for method in ("pearson", "spearman"):
    corr = numeric.corr(method=method)
    fig, ax = plt.subplots(figsize=(8, 7))
    heatmap = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.set_title(method)
    fig.colorbar(heatmap, ax=ax)
    plt.show()

# Для двух существующих категориальных столбцов с несколькими уровнями.
table = pd.crosstab(X_train["cat_a"], X_train["cat_b"])
print(association(table.to_numpy(), method="cramer"))
```

**Связь с таргетом.** Для числовых признаков сравни ANOVA и mutual information. ANOVA показывает, насколько различаются средние по классам относительно внутриклассового разброса. MI также выявляет нелинейную связь. Покажи лидирующие признаки графиком и проиллюстрируй 1–2 результата распределениями по классам. Для расчёта на подвыборке без пропусков укажи её размер и проверь покрытие классов. Если оценки влияют на отбор признаков, отбор включается в CV.

```python
from sklearn.feature_selection import f_classif, mutual_info_classif

usable = numeric.loc[:, numeric.nunique() > 1]
filled = usable.fillna(usable.median())
anova, _ = f_classif(filled, y_train)
scores = pd.DataFrame(
    {"ANOVA F": anova, "MI": mutual_info_classif(filled, y_train, random_state=42)},
    index=filled.columns,
)
scores["MI"].nlargest(10).sort_values().plot.barh(title="Взаимная информация с классом")
```

**Обучение.** В [train.py](train.py) есть три семейства моделей, подбор параметров по CV, выбор по macro F1 и проверка победителя на test. Внутри каждый классификатор получает такой же препроцессинг. Используй файл как заготовку и укажи в своём отчёте, почему выбрал конкретные модели и сетки.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py prepared.csv
```

Файл `prepared.csv` должен содержать `subj_id`, `activity` и признаки. Для другого разделителя передай `--sep '$'`. Результат — `model.joblib` с пайплайном и `roc.png`.

**Метрики.** Macro F1 даёт классам одинаковый вес, weighted F1 взвешивает по числу объектов класса, balanced accuracy усредняет полноту по классам. Если просят weighted accuracy, используй веса из условия и запиши формулу. ROC OvR строится по вероятностям каждого класса в порядке `model.classes_`. Для объяснения ошибок смотри `classification_report` и матрицу ошибок.

## С. Дашборд и сдача

[app.py](app.py) открывает две страницы, принимает CSV с `subj_id` и признаками, применяет сохранённый пайплайн и отдаёт `predict.csv` с колонками `subj_id,predict`. Запускай из каталога, где лежат скрипт и твой `model.joblib`.

```bash
python -m streamlit run app.py
```

Подставь на страницу «О данных и модели» описание своего датасета. Прогони маленький CSV до конца и проверь столбцы, число и порядок строк на выгрузке. Если в условии нужны скриншоты, подготовь экран описания, экран прогноза, состояние с загруженным файлом и открытый CSV с результатом.

В ноутбуке на каждый пункт задания оставь **что проверил → какое число или график получил → какой вывод сделал**. Перед сдачей сверь состав ZIP, имя ноутбука и формат результата с заданием.

## Запросы для нейропоиска

Каждый запрос должен быть самостоятельным. Укажи библиотеку, входные данные, задачу, ограничение и нужный формат ответа.

- «pandas, признаки в CSV с разделителем доллар, метки в отдельном CSV без ID. Покажи, как проверить длины, присоединить метки по позициям и после этого убрать один класс целиком».
- «scikit-learn, многоклассовая классификация, один участник встречается в нескольких строках. Покажи GroupShuffleSplit для holdout и StratifiedGroupKFold внутри train с Pipeline и GridSearchCV».
- «scikit-learn, четыре строковых класса в model.classes_. Покажи ROC OvR по каждому столбцу predict_proba и weighted F1 на test».
- «Streamlit, загруженный CSV содержит subj_id и признаки. Покажи file_uploader, прогноз сохранённого sklearn Pipeline и скачивание CSV с колонками subj_id,predict без индекса».
