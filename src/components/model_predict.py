import joblib


def load_model(model_path):
    """
    Loads the trained model.
    """

    model = joblib.load(model_path)

    return model


def model_predict(model, X):
    """
    Makes prediction.
    """

    prediction = model.predict(X)

    return prediction