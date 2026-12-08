
# -----------------------------------
# 0. Imports and resource limits
# -----------------------------------

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import pickle
from pathlib import Path

import numpy as np
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# -----------------------------------
# 1. Project settings
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent

MAX_LENGTH = 41

MODEL_PATH = BASE_DIR / "models" / "emotion_model.keras"
TOKENIZER_PATH = BASE_DIR / "data" / "processed" / "tokenizer.pkl"

LABELS = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

NUM_CLASSES = len(LABELS)


# -----------------------------------
# 2. TensorFlow configuration
# -----------------------------------

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


# -----------------------------------
# 3. Validate required files
# -----------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

if not TOKENIZER_PATH.exists():
    raise FileNotFoundError(
        f"Tokenizer file not found: {TOKENIZER_PATH}"
    )


# -----------------------------------
# 4. Load model and tokenizer
# -----------------------------------

model = load_model(MODEL_PATH)

with open(TOKENIZER_PATH, "rb") as file:
    tokenizer = pickle.load(file)


# -----------------------------------
# 5. Validate model and tokenizer
# -----------------------------------

if model.input_shape[-1] != MAX_LENGTH:
    raise ValueError("Model input length does not match MAX_LENGTH.")

if model.output_shape[-1] != NUM_CLASSES:
    raise ValueError("Model output does not match the number of labels.")

if not tokenizer.word_index:
    raise ValueError("Tokenizer vocabulary is empty.")


# -----------------------------------
# 6. Prediction function
# -----------------------------------

def predict_emotion(text):

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    if not text.strip():
        raise ValueError("Input text cannot be empty.")

    sequence = tokenizer.texts_to_sequences([text])

    padded_sequence = pad_sequences(
        sequence,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    probabilities = model.predict(
        padded_sequence,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(probabilities))

    predicted_emotion = LABELS[predicted_index]

    confidence = float(probabilities[predicted_index]) * 100

    return predicted_emotion, confidence, probabilities
