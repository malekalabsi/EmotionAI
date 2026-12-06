sentences = [
    "I feel happy",
    "I feel sad",
    "I love today"
]

# Step 1: Tokenization
all_words = []

for sentence in sentences:
    words = sentence.lower().split()
    all_words.extend(words)

print("All words:", all_words)


# Step 2: Create Vocabulary
vocabulary = {}

for word in all_words:
    if word not in vocabulary:
        vocabulary[word] = len(vocabulary) + 1

print("Vocabulary:", vocabulary)


# Step 3: Convert a sentence into numbers
sentence = "I feel happy"

words = sentence.lower().split()

sequence = []

for word in words:
    sequence.append(vocabulary[word])

print("Original sentence:", sentence)

print("Numerical sequence:", sequence)
