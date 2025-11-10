import pandas as pd
import numpy as np

def generate_data(n_rows=10000, random_state=42):
    np.random.seed(random_state)

    # 10 regressori numerici
    X_numeric = np.random.randn(n_rows, 10)

    # 2 variabili alfanumeriche (es. categorie A/B/C)
    categories = np.random.choice(["A", "B", "C"], size=(n_rows, 2))

    # Target binario (0/1)
    y = np.random.choice([0, 1], size=n_rows)

    # Costruzione dataframe
    columns_num = [f"num_{i}" for i in range(10)]
    columns_cat = [f"cat_{i}" for i in range(2)]

    df = pd.DataFrame(np.hstack([X_numeric, categories]), columns=columns_num + columns_cat)
    df[columns_num] = df[columns_num].astype(float)  # assicura numerico
    df["target"] = y

    # Aggiungo un po' di missing per vedere l'imputazione
    for col in columns_num:
        df.loc[df.sample(frac=0.05).index, col] = np.nan

    return df
