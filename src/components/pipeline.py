from components.data_ingestion import data_ingestion
from components.data_preprocessing import data_preprocessing
from components.feature_engineering import feature_engineering
from components.model_training import model_training
from components.model_evaluation import model_evaluation


def main():

    data_path = "data/raw/house.csv"

    df = data_ingestion(data_path)

    processed_df = data_preprocessing(df)

    X, y = feature_engineering(processed_df)

    model, X_test, y_test = model_training(X, y)

    model_evaluation(model, X_test, y_test)


if __name__ == "__main__":
    main()