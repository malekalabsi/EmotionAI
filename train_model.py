# -----------------------------------
# 1. Limit CPU and memory-related threads
# -----------------------------------

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


# -----------------------------------
# 2. Import libraries
# -----------------------------------

from pathlib import Path
import pickle

import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Project paths
BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "emotion_model.keras"

# Limit TensorFlow CPU threads
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)



# -----------------------------------
# 3. Load prepared data and tokenizer
# -----------------------------------

required_files = [
    "X_train.npy",
    "X_val.npy",
    "y_train.npy",
    "y_val.npy",
    "tokenizer.pkl"
]

for file_name in required_files:
    file_path = PROCESSED_DIR / file_name

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}. "
            "Run prepare_data.py first."
        )


X_train = np.load(PROCESSED_DIR / "X_train.npy")
X_val = np.load(PROCESSED_DIR / "X_val.npy")

y_train = np.load(PROCESSED_DIR / "y_train.npy")
y_val = np.load(PROCESSED_DIR / "y_val.npy")

with open(PROCESSED_DIR / "tokenizer.pkl", "rb") as file:
    tokenizer = pickle.load(file)

print("Training data loaded:", X_train.shape)
print("Validation data loaded:", X_val.shape)


# -----------------------------------
# 4. Model settings
# -----------------------------------

# Derive vocabulary size from the same tokenizer used for preprocessing.
# +1 reserves index 0 for padding.
VOCAB_SIZE = len(tokenizer.word_index) + 1

MAX_LENGTH = 41

EMBEDDING_DIM = 64
LSTM_UNITS = 64
DENSE_UNITS = 32
NUM_CLASSES = 6

if not np.isin(y_train, range(NUM_CLASSES)).all():
    raise ValueError("Training labels contain invalid class values.")

if not np.isin(y_val, range(NUM_CLASSES)).all():
    raise ValueError("Validation labels contain invalid class values.")


# Check that prepared data matches the model settings.
if X_train.ndim != 2 or X_val.ndim != 2:
    raise ValueError("Input arrays must be two-dimensional.")

if X_train.shape[1] != MAX_LENGTH or X_val.shape[1] != MAX_LENGTH:
    raise ValueError(
        f"Expected input sequences of length {MAX_LENGTH}, "
        "but the prepared data has a different length. "
        "Run prepare_data.py before training."
    )

if len(X_train) != len(y_train) or len(X_val) != len(y_val):
    raise ValueError("Input data and labels have different sample counts.")

if int(max(X_train.max(), X_val.max())) >= VOCAB_SIZE:
    raise ValueError(
        "A token index is outside the tokenizer vocabulary. "
        "Run prepare_data.py before training."
    )


# -----------------------------------
# 5. Build the model
# -----------------------------------

model = Sequential([

    Input(shape=(MAX_LENGTH,)),

    Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=EMBEDDING_DIM
    ),

    LSTM(LSTM_UNITS),

    Dropout(0.3),

    Dense(DENSE_UNITS, activation="relu"),

    Dense(NUM_CLASSES, activation="softmax")

])


# -----------------------------------
# 6. Compile the model
# -----------------------------------

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# -----------------------------------
# 7. Early Stopping
# -----------------------------------

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)


# -----------------------------------
# 8. Train the model
# -----------------------------------

print("\nStarting model training...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=16,
    callbacks=[early_stopping],
    verbose=1
)


# -----------------------------------
# 9. Save the trained model
# -----------------------------------

MODEL_DIR.mkdir(parents=True, exist_ok=True)

model.save(MODEL_PATH)

print("\nModel saved successfully!")
