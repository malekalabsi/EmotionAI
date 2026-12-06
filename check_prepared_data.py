# Limit numerical-library threads before importing NumPy.
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import pickle
import numpy as np


# -----------------------------------
# 1. Load prepared datasets
# -----------------------------------

DATA_DIR = "data/processed"
TOKENIZER_PATH = os.path.join(DATA_DIR, "tokenizer.pkl")

X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
X_val = np.load(os.path.join(DATA_DIR, "X_val.npy"))
X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))

y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
y_val = np.load(os.path.join(DATA_DIR, "y_val.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

with open(TOKENIZER_PATH, "rb") as file:
    tokenizer = pickle.load(file)


# -----------------------------------
# 2. Check dataset dimensions
# -----------------------------------

datasets = {
    "Training": (X_train, y_train),
    "Validation": (X_val, y_val),
    "Test": (X_test, y_test)
}

print("=" * 45)
print("PREPARED DATA VERIFICATION")
print("=" * 45)

for name, (features, labels) in datasets.items():
    print(f"\n{name}")
    print("X shape:", features.shape)
    print("y shape:", labels.shape)

    if features.ndim != 2:
        raise ValueError(f"{name}: X must be a 2D array.")

    if labels.ndim != 1:
        raise ValueError(f"{name}: y must be a 1D array.")

    if len(features) != len(labels):
        raise ValueError(f"{name}: X and y sample counts do not match.")

    if features.shape[1] != 41:
        raise ValueError(f"{name}: expected sequence length 41.")

    if not np.isin(labels, [0, 1, 2, 3, 4, 5]).all():
        raise ValueError(f"{name}: found an invalid emotion label.")

    print("Sample counts match: Yes")
    print("Sequence length is 41: Yes")
    print("Labels are valid: Yes")


# -----------------------------------
# 3. Check tokenizer compatibility
# -----------------------------------

vocab_size = len(tokenizer.word_index) + 1

print("\nTokenizer vocabulary size:", len(tokenizer.word_index))
print("Model embedding input size should be:", vocab_size)

for name, (features, _) in datasets.items():
    if features.size and (features.min() < 0 or features.max() >= vocab_size):
        raise ValueError(
            f"{name}: token index is outside the tokenizer vocabulary."
        )

print("\nAll prepared-data checks passed.")
