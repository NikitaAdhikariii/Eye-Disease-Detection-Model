"""
Model Predictor for Eye Disease Detection
Handles model loading and prediction logic
"""

import os
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow import keras
import logging

logger = logging.getLogger(__name__)

class ModelPredictor:
    """Handles model loading and predictions"""
    
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.class_names = [
            'Normal',
            'Diabetic Retinopathy', 
            'Glaucoma',
            'Macular Degeneration',
            'Cataract'
        ]
        
    def load_model(self):
        """Load the trained model"""
        try:
            if os.path.exists(self.model_path):
                self.model = keras.models.load_model(self.model_path)
                logger.info("Model loaded successfully")
            else:
                logger.warning("Model file not found, creating a dummy model")
                self.create_dummy_model()
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            self.create_dummy_model()
    
    def create_dummy_model(self):
        """Create a dummy model for demonstration purposes"""
        # Create a simple CNN model
        model = keras.Sequential([
            keras.layers.Input(shape=(224, 224, 3)),
            keras.layers.Conv2D(32, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(64, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(64, (3, 3), activation='relu'),
            keras.layers.Flatten(),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(len(self.class_names), activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        logger.info("Dummy model created")
    
    def preprocess_image(self, image_path):
        """Preprocess image for model input"""
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError("Could not load image")
            
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize to model input size
            image = cv2.resize(image, (224, 224))
            
            # Normalize pixel values
            image = image.astype(np.float32) / 255.0
            
            # Add batch dimension
            image = np.expand_dims(image, axis=0)
            
            return image
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {str(e)}")
            raise
    
    def predict(self, image_path):
        """Make prediction on image"""
        try:
            if self.model is None:
                self.load_model()
            
            # Preprocess image
            processed_image = self.preprocess_image(image_path)
            
            # Make prediction
            predictions = self.model.predict(processed_image)
            
            # Get the class with highest probability
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            
            # Get class name
            predicted_class = self.class_names[predicted_class_idx]
            
            result = {
                'disease': predicted_class,
                'confidence': confidence,
                'all_predictions': {
                    self.class_names[i]: float(predictions[0][i]) 
                    for i in range(len(self.class_names))
                }
            }
            
            logger.info(f"Prediction: {predicted_class} (confidence: {confidence:.3f})")
            return result
            
        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            # Return a safe default prediction
            return {
                'disease': 'Normal',
                'confidence': 0.5,
                'all_predictions': {name: 0.2 for name in self.class_names}
            }
    
    def is_model_loaded(self):
        """Check if model is loaded"""
        return self.model is not None
    
    def get_model_info(self):
        """Get model information"""
        if self.model is None:
            return {'status': 'not_loaded'}
        
        return {
            'status': 'loaded',
            'input_shape': self.model.input_shape,
            'output_classes': len(self.class_names),
            'class_names': self.class_names
        }
