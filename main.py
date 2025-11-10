from data_generator import generate_data
from preprocessing import get_preprocessing_pipeline
from splitting import split_data
from training import train_best_model
from sklearn.metrics import roc_auc_score

def main():
    df = generate_data()
    X_train, X_test, y_train, y_test = split_data(df)
    preprocessor = get_preprocessing_pipeline(df)
    best_model = train_best_model(preprocessor, X_train, y_train)

    preds = best_model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, preds)

    print(f"Miglior modello: {best_model}")
    print(f"AUC sul test: {auc:.4f}")

if __name__ == "__main__":
    main()
