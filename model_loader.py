# model_loader.py
import tensorflow as tf
import os

# Optional but recommended to reduce re-registration issues
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.keras.backend.clear_session()

# Global variable so it's loaded only once
_model = None

def get_model():
    global _model
    if _model is None:
        _model = tf.keras.models.load_model("plant_disease_cnn_final.h5")
    return _model
