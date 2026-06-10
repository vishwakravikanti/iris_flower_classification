import joblib
import pandas as pd


def test_predictions():

    # Load trained model
    model = joblib.load("outputs/model.pkl")

    print("Model Loaded Successfully!\n")

    # Use SAME feature names used during training
    columns = [
        'sepal_length',
        'sepal_width',
        'petal_length',
        'petal_width'
    ]

    # Sample Test Cases
    test_cases = [
        [5.1, 3.5, 1.4, 0.2],
        [6.2, 2.9, 4.3, 1.3],
        [6.5, 3.0, 5.8, 2.2]
    ]

    species_names = {
        0: "Setosa",
        1: "Versicolor",
        2: "Virginica"
    }

    for i, case in enumerate(test_cases):

        sample_df = pd.DataFrame(
            [case],
            columns=columns
        )

        prediction = model.predict(sample_df)[0]

        species = species_names[prediction]

        print(
            f"Flower {i+1} Predicted Species: "
            f"{species}"
        )