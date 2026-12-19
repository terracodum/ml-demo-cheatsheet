from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.compose import TransformedTargetRegressor

FOLDER = Path(__file__).parent
CLASSIFIER = FOLDER / "model.joblib"
REGRESSOR = FOLDER / "regression.joblib"
ID = "subj_id"
REGRESSION_ID = "order_id"
REGRESSION_TARGET = "Стоимость доставки, ₽"


@st.cache_resource
def load_model(path, modified_at):
    """Загрузить свою модель и сбросить кеш при замене файла."""
    return joblib.load(path)


st.set_page_config(page_title="Прогноз по CSV")
regression = REGRESSOR.is_file()
if regression and CLASSIFIER.is_file():
    task = st.sidebar.selectbox("Задача", ["Классификация", "Регрессия"])
    regression = task == "Регрессия"

model_path = REGRESSOR if regression else CLASSIFIER
st.title(REGRESSION_TARGET if regression else "Профиль активности")
page = st.sidebar.radio("Раздел", ["О данных и модели", "Прогноз"])
if page == "О данных и модели":
    if regression:
        st.write("Каждая строка описывает заказ. Модель оценивает стоимость по данным на момент оформления.")
        st.write("Преобразования обучены на train. Прогноз возвращается в исходных единицах цели.")
    else:
        st.write("Каждая строка CSV описывает одно наблюдение. Модель предсказывает тип активности.")
        st.write(
            "Числовые признаки заполняются медианой и масштабируются, "
            "категориальные заполняются модой и кодируются One-Hot. "
            "Классификатор выбирается по macro F1 на кросс-валидации по участникам."
        )
    if model_path.is_file():
        model = load_model(model_path, model_path.stat().st_mtime_ns)
        estimator = model.steps[-1][1]
        if isinstance(estimator, TransformedTargetRegressor):
            estimator = estimator.regressor_
            st.write("Модель обучалась на log1p цели и применяет обратное преобразование expm1.")
        label = "Регрессор" if regression else "Классификатор"
        st.write(f"{label}: {type(estimator).__name__}")
        if not regression:
            st.write("Классы: " + ", ".join(map(str, model.classes_)))
        st.write("Поля для прогноза", model.feature_names_in_.tolist())
    st.stop()

id_col = st.text_input("Имя столбца ID", REGRESSION_ID).strip() if regression else ID
if not id_col or id_col == "predict":
    st.error("Укажи имя столбца ID, отличное от predict.")
    st.stop()
uploaded = st.file_uploader(f"CSV с {id_col} и признаками", type=["csv"])
separator = st.selectbox("Разделитель", [",", "$", ";"])
if not model_path.is_file():
    st.info("Сначала обучи модель в Cheatsheet.ipynb или Regression.ipynb.")
    st.stop()
if uploaded is None:
    st.stop()

model = load_model(model_path, model_path.stat().st_mtime_ns)
try:
    data = pd.read_csv(uploaded, sep=separator, dtype={id_col: "string"})
except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
    st.error(f"Не удалось прочитать CSV: {error}")
    st.stop()

features = model.feature_names_in_.tolist()
missing = [column for column in [id_col, *features] if column not in data.columns]
if missing:
    st.error("Отсутствуют столбцы: " + ", ".join(missing))
    st.stop()
if data.empty or data[id_col].isna().any():
    st.error(f"Нужна хотя бы одна строка, и в каждой строке должен быть {id_col}.")
    st.stop()

try:
    predictions = model.predict(data[features])
except (ValueError, TypeError) as error:
    st.error(f"Проверь данные в CSV: {error}")
    st.stop()

result = pd.DataFrame({id_col: data[id_col], "predict": predictions})
st.dataframe(result.head(20))
st.download_button(
    "Скачать прогноз",
    result.to_csv(index=False).encode("utf-8"),
    file_name="predict.csv",
    mime="text/csv",
)
