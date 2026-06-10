from src.train_model import train_model
from src.predict import test_predictions

print("=" * 60)
print(" IRIS FLOWER CLASSIFICATION PROJECT ")
print("=" * 60)

print("\nTraining Iris Classification Model...\n")

train_model()

print("\nRunning Sample Predictions...\n")

test_predictions()

print("\nProject Completed Successfully!")