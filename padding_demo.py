
# =====================================
# 1. Original Sequences
# =====================================

sequences = [
    [1, 2, 3],
    [1, 2, 4, 6],
    [1, 5]
]


# =====================================
# 2. Find the Longest Sequence
# =====================================

max_length = max(
    len(sequence) for sequence in sequences
)

print("Maximum length:", max_length)


# =====================================
# 3. Apply Padding
# =====================================

padded_sequences = []

for sequence in sequences:

    # Create a new list without modifying the original
    padded_sequence = sequence.copy()

    # Add zeros until reaching max_length
    while len(padded_sequence) < max_length:

        padded_sequence.append(0)

    padded_sequences.append(padded_sequence)


# =====================================
# 4. Display Results
# =====================================

print("\nOriginal sequences:")

for sequence in sequences:
    print(sequence)


print("\nPadded sequences:")

for sequence in padded_sequences:
    print(sequence)


# =====================================
# 5. Verify Sequence Lengths
# =====================================

print("\nSequence Length Verification:")

for index, sequence in enumerate(padded_sequences):

    print(
        f"Sequence {index + 1}: "
        f"Length = {len(sequence)}"
    )

    if len(sequence) != max_length:
        raise ValueError(
            "Padding failed: sequence length mismatch."
        )

print("\nAll sequences have the same length!")
