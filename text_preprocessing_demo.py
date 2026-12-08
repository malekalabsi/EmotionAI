
# =====================================
# 1. Original Sentences
# =====================================

sentences = [
    "I feel happy",
    "I feel sad",
    "I love today"
]


# =====================================
# 2. Tokenization
# =====================================

all_words = []

for sentence in sentences:

    words = sentence.lower().split()

    all_words.extend(words)

print("All words:")
print(all_words)


# =====================================
# 3. Create Vocabulary
# =====================================

vocabulary = {}

for word in all_words:

    if word not in vocabulary:

        vocabulary[word] = len(vocabulary) + 1

print("\nVocabulary:")
print(vocabulary)


# =====================================
# 4. Convert Sentence into Numbers
# =====================================

sentence = "I feel happy"

words = sentence.lower().split()

sequence = []

for word in words:

    if word in vocabulary:

        sequence.append(vocabulary[word])

    else:

        sequence.append(0)

print("\nOriginal sentence:")
print(sentence)

print("Numerical sequence:")
print(sequence)


# =====================================
# 5. Apply Padding
# =====================================

MAX_LENGTH = 5

padded_sequence = sequence.copy()

while len(padded_sequence) < MAX_LENGTH:

    padded_sequence.append(0)

print("\nPadded sequence:")
print(padded_sequence)


# =====================================
# 6. Verify Results
# =====================================

print("\nOriginal sequence length:", len(sequence))

print("Padded sequence length:", len(padded_sequence))

print(
    "Correct padding:",
    len(padded_sequence) == MAX_LENGTH
)
