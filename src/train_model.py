import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.preprocess import preprocess_data


def train_model():

    # Load Dataset
    df = pd.read_csv("data/Iris.csv")

    print("Dataset Loaded Successfully!\n")

    # Preprocess Data
    df = preprocess_data(df)

    # Features and Target
    X = df.drop('Species', axis=1)

    y = df['Species']

    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Create Model
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    # Train Model
    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, predictions)

    print(f"Model Accuracy: {accuracy * 100:.2f}%\n")

    # Classification Report
    print("Classification Report:\n")

    print(classification_report(y_test, predictions))

    # Save Model
    joblib.dump(model, "outputs/model.pkl")

    print("Model Saved Successfully!\n")

    # Species Distribution Plot
    plt.figure(figsize=(6, 5))

    sns.countplot(x='Species', data=df)

    plt.title("Iris Species Distribution")

    plt.savefig(
        "outputs/species_distribution.png"
    )

    plt.close()

    print("Species Distribution Plot Saved!\n")

    # Confusion Matrix
    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues'
    )

    plt.title("Confusion Matrix")

    plt.xlabel("Predicted")

    plt.ylabel("Actual")

    plt.savefig(
        "outputs/confusion_matrix.png"
    )

    plt.close()

    print("Confusion Matrix Saved!\n")

    # Feature Plot
    plt.figure(figsize=(8, 5))

    sns.boxplot(data=X)

    plt.title("Feature Distribution")

    plt.savefig(
        "outputs/feature_plot.png"
    )

    plt.close()

    print("Feature Plot Saved!")