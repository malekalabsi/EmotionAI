import pandas as pd

# Selected maximum sequence length
MAX_LENGTH = 41


def analyze_dataset(file_path, dataset_name):

    # Load dataset
    df = pd.read_csv(file_path)

    # Calculate the number of words in each text
    df["text_length"] = df["text"].apply(
        lambda text: len(str(text).split())
    )

    # Count texts longer than MAX_LENGTH
    long_texts = df[df["text_length"] > MAX_LENGTH]

    # Calculate percentage
    affected_count = len(long_texts)
    total_count = len(df)

    affected_percentage = (affected_count / total_count) * 100

    # Display results
    print("\n" + "=" * 40)
    print(dataset_name)
    print("=" * 40)

    print("Total texts:", total_count)
    print("Minimum length:", df["text_length"].min())
    print("Maximum length:", df["text_length"].max())
    print("Average length:", round(df["text_length"].mean(), 2))
    print("Median length:", df["text_length"].median())
    print("95th percentile:", df["text_length"].quantile(0.95))

    print("\nTruncation Analysis")
    print("Texts longer than 41:", affected_count)
    print("Percentage affected:", round(affected_percentage, 2), "%")


# Analyze the three datasets
analyze_dataset("data/training_clean.csv", "TRAINING")
analyze_dataset("data/validation_clean.csv", "VALIDATION")
analyze_dataset("data/test_clean.csv", "TEST")
