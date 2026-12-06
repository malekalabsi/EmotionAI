import pandas as pd
import numpy as np
import pickle
import os

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# -----------------------------------
# 1. Project settings
# -----------------------------------

MAX_LENGTH = 41

os.makedirs("data/processed", exist_ok=True)


# -----------------------------------
# 2. Load datasets
# -----------------------------------

train_df = pd.read_csv("data/training_clean.csv")
val_df = pd.read_csv("data/validation_clean.csv")
test_df = pd.read_csv("data/test_clean.csv")


# Extract texts and labels

train_texts = train_df["text"].astype(str).tolist()
val_texts = val_df["text"].astype(str).tolist()
test_texts = test_df["text"].astype(str).tolist()

y_train = train_df["label"].to_numpy()
y_val = val_df["label"].to_numpy()
y_test = test_df["label"].to_numpy()


# -----------------------------------
# 3. Create and train Tokenizer
# -----------------------------------

tokenizer = Tokenizer(oov_token="<OOV>")

tokenizer.fit_on_texts(train_texts)


# -----------------------------------
# 4. Convert texts into sequences
# -----------------------------------

train_sequences = tokenizer.texts_to_sequences(train_texts)
val_sequences = tokenizer.texts_to_sequences(val_texts)
test_sequences = tokenizer.texts_to_sequences(test_texts)


# -----------------------------------
# 5. Apply Padding
# -----------------------------------

X_train = pad_sequences(
    train_sequences,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post"
)

X_val = pad_sequences(
    val_sequences,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post"
)

X_test = pad_sequences(
    test_sequences,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post"
)


# -----------------------------------
# 6. Save prepared data
# -----------------------------------

np.save("data/processed/X_train.npy", X_train)
np.save("data/processed/X_val.npy", X_val)
np.save("data/processed/X_test.npy", X_test)

np.save("data/processed/y_train.npy", y_train)
np.save("data/processed/y_val.npy", y_val)
np.save("data/processed/y_test.npy", y_test)


# Save Tokenizer

with open("data/processed/tokenizer.pkl", "wb") as file:
    pickle.dump(tokenizer, file)


# -----------------------------------
# 7. Display results
# -----------------------------------

print("=" * 45)
print("DATA PREPARATION COMPLETED")
print("=" * 45)

print("\nDataset Shapes:")

print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("X_test:", X_test.shape)

print("\nLabel Shapes:")

print("y_train:", y_train.shape)
print("y_val:", y_val.shape)
print("y_test:", y_test.shape)

print("\nVocabulary Size:", len(tokenizer.word_index))

print("\nMaximum Sequence Length:", MAX_LENGTH)

print("\nSample Numerical Sequence:")
print(X_train[0])

print("\nFiles saved successfully in data/processed/")
