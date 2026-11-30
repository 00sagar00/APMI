import numpy as np
import tensorflow as tf
# from tensorflow.keras.models import load_model
from keras.models import load_model
import os
import json
import time

class ConfidenceModel:
    """
    MobileNetV2 based confidence classifier for audio spectrograms
    Outputs: confident, non_confident, neutral
    """
    
    def __init__(self, model_path='models/mobilenetv2_confidence.h5'):
        self.model_path = model_path
        self.model = None
        self.classes = ['confident', 'non_confident', 'neutral']
        self.load_time = 0
        self.prediction_time = 0
        self.load_model()
    
    def load_model(self):
        """Load the trained MobileNetV2 model"""
        try:
            if os.path.exists(self.model_path):
                start = time.time()
                print(f"📦 Loading MobileNetV2 model from {self.model_path}...")
                
                # Load with optimizations
                self.model = load_model(self.model_path, compile=False)
                
                # Warm up the model (optional - speeds up first prediction)
                dummy_input = np.random.rand(1, 224, 224, 3).astype(np.float32)
                _ = self.model.predict(dummy_input, verbose=0)
                
                self.load_time = time.time() - start
                print(f"✅ Model loaded in {self.load_time:.2f}s")
                print(f"   Input shape: {self.model.input_shape}")
                print(f"   Output shape: {self.model.output_shape}")
                print(f"   Classes: {self.classes}")
            else:
                print(f"⚠️ Model not found at {self.model_path}")
                self.model = None
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            self.model = None
    
    def predict(self, spectrogram):
        """
        Predict confidence from spectrogram image
        
        Args:
            spectrogram: numpy array of shape (1, 224, 224, 3)
            
        Returns:
            tuple: (label, confidence_score)
        """
        if self.model is None:
            return "neutral", 0.5
        
        try:
            start = time.time()
            
            # Ensure correct shape
            if len(spectrogram.shape) == 3:
                spectrogram = np.expand_dims(spectrogram, axis=0)
            
            # Run prediction
            prediction = self.model.predict(spectrogram, verbose=0)
            
            self.prediction_time = time.time() - start
            
            # Get prediction class
            idx = np.argmax(prediction[0])
            label = self.classes[idx]
            score = float(prediction[0][idx])
            
            return label, score
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return "neutral", 0.5
    
    def predict_batch(self, spectrograms):
        """
        Predict confidence for multiple spectrograms (faster for batch)
        
        Args:
            spectrograms: list of numpy arrays
            
        Returns:
            list of (label, score) tuples
        """
        if self.model is None:
            return [("neutral", 0.5) for _ in spectrograms]
        
        try:
            # Stack all spectrograms
            batch = np.vstack(spectrograms)
            
            # Run batch prediction
            predictions = self.model.predict(batch, verbose=0)
            
            results = []
            for pred in predictions:
                idx = np.argmax(pred)
                label = self.classes[idx]
                score = float(pred[idx])
                results.append((label, score))
            
            return results
            
        except Exception as e:
            print(f"Batch prediction error: {e}")
            return [("neutral", 0.5) for _ in spectrograms]
    
    def get_model_info(self):
        """Get model information"""
        if self.model:
            return {
                'loaded': True,
                'input_shape': self.model.input_shape,
                'output_shape': self.model.output_shape,
                'classes': self.classes,
                'load_time': self.load_time,
                'prediction_time': self.prediction_time
            }
        return {'loaded': False}