from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).with_name("model.joblib")
ID = "subj_id"


@st.cache_resource
def load_model(path, modified_at):
    """Загрузить свою модель и сбросить кеш при замене файла."""
    return joblib.load(path)


st.set_page_config(page_title="Профиль активности")
st.title("Профиль активности")

page = st.sidebar.radio("Раздел", ["О данных и модели", "Прогноз"])
if page == "О данных и модели":
    st.write("Каждая строка CSV описывает одно наблюдение. Модель предсказывает тип активности.")
    st.write(
        "Числовые признаки заполняются медианой и масштабируются, "
        "категориальные заполняются модой и кодируются One-Hot. "
        "Классификатор выбирается по macro F1 на кросс-валидации по участникам."
    )
    if MODEL_PATH.is_file():
        model = load_model(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)
        st.write(f"Классификатор: {type(model.steps[-1][1]).__name__}")
        st.write("Классы: " + ", ".join(map(str, model.classes_)))
    st.stop()

uploaded = st.file_uploader(f"CSV с {ID} и признаками", type=["csv"])
separator = st.selectbox("Разделитель", [",", "$", ";"])
if not MODEL_PATH.is_file():
    st.info("Сначала обучи модель командой python train.py <CSV>.")
    st.stop()
if uploaded is None:
    st.stop()

model = load_model(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)
try:
    data = pd.read_csv(uploaded, sep=separator, dtype={ID: "string"})
except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
    st.error(f"Не удалось прочитать CSV: {error}")
    st.stop()

features = model.feature_names_in_.tolist()
missing = [column for column in [ID, *features] if column not in data.columns]
if missing:
    st.error("Отсутствуют столбцы: " + ", ".join(missing))
    st.stop()
if data.empty or data[ID].isna().any():
    st.error(f"Нужна хотя бы одна строка, и в каждой строке должен быть {ID}.")
    st.stop()

try:
    predictions = model.predict(data[features])
except (ValueError, TypeError) as error:
    st.error(f"Проверь данные в CSV: {error}")
    st.stop()

result = pd.DataFrame({ID: data[ID], "predict": predictions})
st.dataframe(result.head(20))
st.download_button(
    "Скачать прогноз",
    result.to_csv(index=False).encode("utf-8"),
    file_name="predict.csv",
    mime="text/csv",
)
