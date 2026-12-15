"""Train and compare churn classifiers using the project's PostgreSQL tables."""
from getpass import getpass

import numpy as np
import pandas as pd
import psycopg
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


BASE_NUM = ["tenure", "monthly_charges"]
BASE_CAT = ["contract", "internet_service", "payment_method"]
BILLING = ["total_charges", "log_tenure", "log_total_charges"]
SERVICES = [
    "phone_service", "multiple_lines", "online_security", "online_backup",
    "device_protection", "tech_support", "streaming_tv", "streaming_movies",
    "paperless_billing",
]
BASELINE = "Original logistic regression"


def prepare(customers):
    # Keep the original study population, even when the extra fields are missing.
    data = customers.dropna(subset=BASE_NUM + BASE_CAT + ["churn"]).copy()
    data["total_charges"] = pd.to_numeric(data["total_charges"], errors="coerce")
    data["log_tenure"] = np.log1p(data["tenure"].clip(lower=0))
    data["log_total_charges"] = np.log1p(data["total_charges"].clip(lower=0))
    data[SERVICES] = data[SERVICES].fillna("Unknown")
    return data


def build_model(numeric, categorical, classifier):
    transforms = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    return make_pipeline(transforms, classifier)


def compare(customers):
    data = prepare(customers)
    train, test = train_test_split(
        data, test_size=0.20, random_state=42, stratify=data["churn"],
    )
    numeric = BASE_NUM + BILLING
    categorical = BASE_CAT + SERVICES
    candidates = {
        BASELINE: build_model(BASE_NUM, BASE_CAT, LogisticRegression(max_iter=1000)),
        "Expanded logistic regression": build_model(numeric, categorical, LogisticRegression(max_iter=1000)),
        "Gradient boosting": build_model(numeric, categorical, HistGradientBoostingClassifier(
            max_leaf_nodes=9, max_iter=150, learning_rate=0.05,
            min_samples_leaf=35, l2_regularization=2, early_stopping=False, random_state=42,
        )),
    }
    columns = numeric + categorical
    X, y = train[columns], train["churn"]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    validation = {}
    for name, model in candidates.items():
        scores = cross_val_score(model, X, y, cv=folds, scoring="accuracy")
        validation[name] = scores.mean()
        print(f"Training CV accuracy | {name}: {scores.mean():.2%}")

    winner = max(validation, key=validation.get)
    predictions = {}
    # Only the original model and the preselected winner see the common test set.
    for name in dict.fromkeys([BASELINE, winner]):
        model = candidates[name].fit(X, y)
        predicted = model.predict(test[columns])
        predictions[name] = predicted
        print(f"\n{name} | Test accuracy: {accuracy_score(test['churn'], predicted):.2%}")
        print(classification_report(test["churn"], predicted, digits=3, zero_division=0))
        print("Confusion matrix (rows=actual, columns=predicted, order: No, Yes)")
        print(confusion_matrix(test["churn"], predicted, labels=["No", "Yes"]))
    print(f"Selected by training CV: {winner}")
    return test, predictions[winner]


def main():
    password = getpass("PostgreSQL password: ")
    with psycopg.connect(host="localhost", port=5432, dbname="churn_project",
                         user="postgres", password=password) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT customer_id, tenure, monthly_charges::double precision,
                       contract, internet_service, payment_method, total_charges,
                       phone_service, multiple_lines, online_security, online_backup,
                       device_protection, tech_support, streaming_tv, streaming_movies,
                       paperless_billing, churn
                FROM public.customers ORDER BY customer_id
            """)
            customers = pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])

        with threadpool_limits(limits=1):
            test, predictions = compare(customers)

        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS public.predictions (
                    customer_id text PRIMARY KEY REFERENCES public.customers(customer_id),
                    actual_churn text NOT NULL,
                    predicted_churn text NOT NULL
                )
            """)
            cur.executemany("""
                INSERT INTO public.predictions (customer_id, actual_churn, predicted_churn)
                VALUES (%s, %s, %s)
                ON CONFLICT (customer_id) DO UPDATE SET
                    actual_churn = EXCLUDED.actual_churn,
                    predicted_churn = EXCLUDED.predicted_churn
            """, [(cid, actual, str(pred)) for cid, actual, pred in
                  zip(test["customer_id"], test["churn"], predictions)])
    print(f"Saved {len(test)} predictions to PostgreSQL.")


if __name__ == "__main__":
    main()
