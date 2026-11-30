import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf

# Load the model while ignoring the fancy new Keras 3 metadata
model_path = 'models/mobilenetv2_confidence.h5'
print("Attempting to re-save model in legacy format...")

try:
    # We load it using the generic Keras loader
    model = tf.keras.models.load_model(model_path, compile=False)
    # Save it back out - this forces it into the 2.15 format
    model.save(model_path)
    print("✅ Model converted and saved successfully!")
except Exception as e:
    print(f"❌ Conversion failed: {e}")