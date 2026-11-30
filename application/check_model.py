# check_model.py
import os
import numpy as np
from tensorflow.keras.models import load_model

print("Checking MobileNetV2 model...")
model_path = 'models/mobilenetv2_confidence.h5'

if os.path.exists(model_path):
    try:
        model = load_model(model_path)
        print(f"✅ Model loaded successfully!")
        print(f"Model input shape: {model.input_shape}")
        print(f"Model output shape: {model.output_shape}")
        print(f"Model summary:")
        model.summary()
    except Exception as e:
        print(f"❌ Error loading model: {e}")
else:
    print(f"❌ Model not found at: {model_path}")
    print("Please place your mobilenetv2_confidence.h5 in the 'models' folder")