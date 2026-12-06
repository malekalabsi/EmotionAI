# -----------------------------------
# 0. Limit resource usage
# -----------------------------------

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


# -----------------------------------
# 1. Imports
# -----------------------------------

import pickle
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# -----------------------------------
# 2. Project settings
# -----------------------------------

MAX_LENGTH = 41

MODEL_PATH = "models/emotion_model.keras"
TOKENIZER_PATH = "data/processed/tokenizer.pkl"

LABELS = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


# -----------------------------------
# 3. Load model and tokenizer
# -----------------------------------

model = load_model(MODEL_PATH)

with open(TOKENIZER_PATH, "rb") as file:
    tokenizer = pickle.load(file)


# -----------------------------------
# 4. Prediction function
# -----------------------------------

def predict_emotion(text):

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
