import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Class names based on your CSV columns
# Note: 'any' is a special class that represents any subclass being present
CLASS_NAMES = ['any', 'epidural', 'intraparenchymal', 'intraventricular', 'subarachnoid', 'subdural']
SUBCLASS_NAMES = ['epidural', 'intraparenchymal', 'intraventricular', 'subarachnoid', 'subdural']

# Pre-calculated optimal thresholds from your evaluation
OPTIMAL_THRESHOLDS = {
    'any': 0.554,            # F1: 0.600
    'epidural': 0.245,       # F1: 0.036  
    'intraparenchymal': 0.613, # F1: 0.503
    'intraventricular': 0.513, # F1: 0.553
    'subarachnoid': 0.555,   # F1: 0.347
    'subdural': 0.430        # F1: 0.424
}

class HemorrhagePrediction:
    def __init__(self, model_path):
        """Initialize the prediction model."""
        self.model_path = model_path
        self.model = None
        
    def load(self):
        """Load the TensorFlow model."""
        if self.model is None:
            print(f"Loading model from {self.model_path}")
            self.model = load_model(self.model_path, compile=False)
            print("Model loaded successfully.")
        
    def predict(self, preprocessed_image):
        """
        Predict hemorrhage classes for a preprocessed image.
        
        Args:
            preprocessed_image: Numpy array of preprocessed image
            
        Returns:
            dict: Dictionary containing prediction results
        """
        # Ensure model is loaded
        if self.model is None:
            self.load()
        
        # Expand dimensions to create batch of size 1
        img_batch = np.expand_dims(preprocessed_image, axis=0)
        
        # Make prediction
        predicted_probs = self.model.predict(img_batch)[0]  # Get first (only) element from batch
        
        # Apply optimal thresholds to get binary predictions
        predicted_classes = {}
        for i, class_name in enumerate(CLASS_NAMES):
            threshold = OPTIMAL_THRESHOLDS[class_name]
            predicted_classes[class_name] = 1 if predicted_probs[i] >= threshold else 0
        
        # Create human-readable prediction
        predicted_subclasses = [class_name for class_name in SUBCLASS_NAMES 
                               if predicted_classes[class_name] == 1]
        
        if not predicted_subclasses and predicted_classes['any'] == 0:
            hemorrhage_types = "none"
            has_hemorrhage = False
        else:
            has_hemorrhage = True
            if not predicted_subclasses:
                hemorrhage_types = "unspecified"  # Any is true but no specific type detected
            else:
                hemorrhage_types = ", ".join(predicted_subclasses)
        
        # Format results
        results = {
            "has_hemorrhage": has_hemorrhage,
            "hemorrhage_types": hemorrhage_types,
            "class_probabilities": {class_name: float(predicted_probs[i]) for i, class_name in enumerate(CLASS_NAMES)},
            "class_predictions": {class_name: int(predicted_classes[class_name]) for class_name in CLASS_NAMES},
            "thresholds": OPTIMAL_THRESHOLDS
        }
        
        return results
    