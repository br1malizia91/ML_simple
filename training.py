from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

def train_best_model(preprocessor, X_train, y_train):
    models = [
        ("logreg", LogisticRegression(max_iter=1000), {"model__C": [0.1, 1, 10]}),
        ("rf", RandomForestClassifier(), {"model__n_estimators": [50, 100], "model__max_depth": [5, 10]})
    ]

    best_model = None
    best_auc = 0

    for name, model, params in models:
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        grid = GridSearchCV(pipe, params, cv=3, scoring="roc_auc", n_jobs=-1)
        grid.fit(X_train, y_train)

        if grid.best_score_ > best_auc:
            best_auc = grid.best_score_
            best_model = grid.best_estimator_

    return best_model
