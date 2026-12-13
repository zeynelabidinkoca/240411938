from getpass import getpass

import pandas as pd
import psycopg
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

password = getpass("PostgreSQL password: ")

with psycopg.connect(
    host="localhost", port=5432, dbname="churn_project",
    user="postgres", password=password,
) as conn:
    with conn.cursor() as cur:
        cur.execute("""
            SELECT customer_id, tenure, monthly_charges::double precision,
                   contract, internet_service, payment_method, churn
            FROM public.customers
            ORDER BY customer_id
        """)
        customers = pd.DataFrame(
            cur.fetchall(), columns=[column.name for column in cur.description]
        )

    numeric = ["tenure", "monthly_charges"]
    categorical = ["contract", "internet_service", "payment_method"]
    features = numeric + categorical
    customers = customers.dropna(subset=features + ["churn"])

    train, test = train_test_split(
        customers, test_size=0.20, random_state=42, stratify=customers["churn"]
    )

    preprocessing = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
    model.fit(train[features], train["churn"])
    predictions = model.predict(test[features])

    with conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS public.predictions (
                customer_id text PRIMARY KEY REFERENCES public.customers(customer_id),
                actual_churn text NOT NULL,
                predicted_churn text NOT NULL
            )
        """)
        cur.executemany("""
            INSERT INTO public.predictions
                (customer_id, actual_churn, predicted_churn)
            VALUES (%s, %s, %s)
            ON CONFLICT (customer_id) DO UPDATE SET
                actual_churn = EXCLUDED.actual_churn,
                predicted_churn = EXCLUDED.predicted_churn
        """, [
            (customer_id, actual, str(predicted))
            for customer_id, actual, predicted in zip(
                test["customer_id"], test["churn"], predictions
            )
        ])

print(classification_report(test["churn"], predictions, zero_division=0))
print(f"Saved {len(test)} predictions to PostgreSQL.")
