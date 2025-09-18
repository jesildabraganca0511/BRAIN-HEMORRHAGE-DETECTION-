from tensorflow.keras.models import load_model

model_path = 'D:/brain_hemorrhage_app/models/brain_hemorrhage_model_v1.h5'

try:
    model = load_model(model_path, compile=False)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
