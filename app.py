import pickle
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "app_assets"


@st.cache_resource
def load_model():
    with (ROOT / "ridge_model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_eda():
    return pd.read_csv(ASSETS / "eda.csv")


def prepare_features(cars, artifact):
    columns = artifact["feature_columns"]
    missing_columns = [column for column in columns if column not in cars]
    if missing_columns:
        raise ValueError(f"В CSV не хватает столбцов {', '.join(missing_columns)}.")
    if cars.empty:
        raise ValueError("В CSV нет строк с данными.")

    features = cars[columns].copy()
    for column in ("mileage", "engine", "max_power"):
        values = features[column].astype("string").str.split().str[0]
        features[column] = pd.to_numeric(values, errors="coerce").astype(float)
    for column in ("year", "km_driven", "seats"):
        features[column] = pd.to_numeric(features[column], errors="coerce")

    features = features.fillna(artifact["train_medians"])
    incomplete = features.columns[features.isna().any()]
    if len(incomplete):
        raise ValueError(f"Проверьте значения в столбцах {', '.join(incomplete)}.")
    return features.astype({"engine": "int64", "seats": "int64"})


def main():
    st.set_page_config(page_title="Прогноз цены автомобиля", layout="wide")
    st.title("Прогноз цены автомобиля")
    artifact = load_model()
    forecast, charts, coefficients = st.tabs(["Прогноз", "Графики", "Коэффициенты"])

    with forecast:
        uploaded = st.file_uploader("Загрузите CSV с характеристиками машин", type="csv")
        st.caption(f"В CSV нужны столбцы {', '.join(artifact['feature_columns'])}.")
        if uploaded is not None:
            try:
                cars = pd.read_csv(uploaded)
                features = prepare_features(cars, artifact)
                prices = artifact["pipeline"].predict(features)
            except (ValueError, OverflowError) as error:
                st.error(str(error))
            else:
                st.dataframe(cars.assign(predicted_price=prices.round(2)), hide_index=True)

    with charts:
        left, right = st.columns(2)
        left.image(ASSETS / "price_distribution.png", caption="Распределение цен в трейне", width="stretch")
        right.image(ASSETS / "price_by_transmission.png", caption="Цены по типу коробки", width="stretch")
        summary = load_eda().groupby("transmission")["selling_price"].agg(["size", "median"])
        st.dataframe(summary.rename(columns={"size": "Число машин", "median": "Медианная цена"}))

    with coefficients:
        st.image(ASSETS / "ridge_coefficients.png", caption="Веса обученной модели Ridge")


if __name__ == "__main__":
    main()
