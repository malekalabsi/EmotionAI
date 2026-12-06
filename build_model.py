import pickle

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout


# -----------------------------------
# 1. Load Tokenizer
# -----------------------------------

with open("data/processed/tokenizer.pkl", "rb") as file:
    tokenizer = pickle.load(file)


# -----------------------------------
# 2. Model settings
# -----------------------------------

VOCAB_SIZE = len(tokenizer.word_index) + 1

MAX_LENGTH = 41

EMBEDDING_DIM = 64

LSTM_UNITS = 64

DENSE_UNITS = 32

NUM_CLASSES = 6


# -----------------------------------
# 3. Build the model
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
# 4. Compile the model
# -----------------------------------

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# -----------------------------------
# 5. Display model summary
# -----------------------------------

print("\nModel Architecture:")
model.summary()
