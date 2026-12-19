import argparse

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "activity"
GROUP = "subj_id"


def main():
    """Сравнить три модели по CV и проверить победителя на новых участниках."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("csv", help="CSV с признаками, subj_id и activity")
    parser.add_argument("--sep", default=",", help="Разделитель столбцов")
    args = parser.parse_args()

    data = pd.read_csv(args.csv, sep=args.sep)
    if not {GROUP, TARGET}.issubset(data.columns):
        parser.error(f"Ожидаются столбцы {GROUP} и {TARGET}. Проверь разделитель.")
    if data[[GROUP, TARGET]].isna().any().any():
        parser.error(f"Заполни или обработай пропуски в {GROUP} и {TARGET}.")

    X = data.drop(columns=[GROUP, TARGET])
    y = data[TARGET]
    groups = data[GROUP]
    numerical = X.select_dtypes(include="number").columns
    categorical = X.columns.difference(numerical)
    preprocess = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numerical),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                categorical,
            ),
        ]
    )

    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    train_idx, test_idx = next(split.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    train_groups = groups.iloc[train_idx]
    if y.nunique() < 2 or set(y_train) != set(y_test):
        parser.error("Нужны минимум два класса, представленные и в train, и в test. Проверь разбиение.")
    if train_groups.nunique() < 3:
        parser.error("Для 3 фолдов нужно минимум три участника в train.")
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = list(cv.split(X_train, y_train, train_groups))
    if any(set(y_train.iloc[fit]) != set(y_train.iloc[val]) for fit, val in folds):
        parser.error("Не все классы представлены в каждом фолде. Проверь число групп на класс.")

    candidates = [
        (
            LogisticRegression(max_iter=2_000),
            {"logisticregression__class_weight": [None, "balanced"]},
        ),
        (
            RandomForestClassifier(n_estimators=100, random_state=SEED),
            {"randomforestclassifier__max_depth": [8, None]},
        ),
        (
            HistGradientBoostingClassifier(random_state=SEED),
            {"histgradientboostingclassifier__max_leaf_nodes": [15, 31]},
        ),
    ]
    searches = []
    for estimator, params in candidates:
        search = GridSearchCV(
            make_pipeline(preprocess, estimator), params, cv=folds, scoring="f1_macro", error_score="raise"
        )
        search.fit(X_train, y_train)
        searches.append(search)
        print(f"{type(estimator).__name__}: CV macro F1 = {search.best_score_:.3f}; {search.best_params_}")

    best = max(searches, key=lambda search: search.best_score_).best_estimator_
    predictions = best.predict(X_test)
    print(f"Групп train/test: {train_groups.nunique()}/{groups.iloc[test_idx].nunique()}")
    print(f"Test balanced accuracy: {balanced_accuracy_score(y_test, predictions):.3f}")
    print(f"Test weighted F1: {f1_score(y_test, predictions, average='weighted'):.3f}")
    print(classification_report(y_test, predictions, zero_division=0))

    probabilities = best.predict_proba(X_test)
    fig, ax = plt.subplots(figsize=(7, 5))
    for column, label in enumerate(best.classes_):
        RocCurveDisplay.from_predictions(
            y_test == label, probabilities[:, column], name=str(label), ax=ax
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_title("ROC One-vs-Rest — test")
    fig.savefig("roc.png", bbox_inches="tight")
    plt.close(fig)
    joblib.dump(best, "model.joblib")


if __name__ == "__main__":
    main()
