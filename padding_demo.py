sequences = [
    [1, 2, 3],
    [1, 2, 4, 6],
    [1, 5]
]

# Find the longest sequence
max_length = max(len(sequence) for sequence in sequences)

print("Maximum length:", max_length)


# Apply Padding
padded_sequences = []

for sequence in sequences:
    while len(sequence) < max_length:
        sequence.append(0)

    padded_sequences.append(sequence)


print("\nOriginal sequences:")
print([
    [1, 2, 3],
    [1, 2, 4, 6],
    [1, 5]
])

print("\nPadded sequences:")
for sequence in padded_sequences:
    print(sequence)
