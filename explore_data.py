import pandas as pd

# Load the three datasets
train_df = pd.read_csv("data/training.csv")
validation_df = pd.read_csv("data/validation.csv")
test_df = pd.read_csv("data/test.csv")


# Function to inspect duplicate texts inside one dataset
def inspect_duplicates(name, df):

    print("\n" + "=" * 50)
    print(f"Duplicate Text Analysis: {name}")
    print("=" * 50)

    # Count repeated text occurrences
    print("Repeated Text Rows:")
    print(df["text"].duplicated().sum())

    # Find texts that have more than one label
    label_counts = df.groupby("text")["label"].nunique()

    conflicting_texts = label_counts[label_counts > 1].index

    print("\nTexts With Different Labels:")
    print(len(conflicting_texts))

    if len(conflicting_texts) > 0:

        print(
            df[df["text"].isin(conflicting_texts)]
            .sort_values("text")
            .to_string(index=False)
        )


# Function to inspect overlap between two datasets
def inspect_overlap(df_a, df_b, name_a, name_b):

    print("\n" + "=" * 50)
    print(f"{name_a} vs {name_b}")
    print("=" * 50)

    # Find shared texts
    overlap_texts = set(df_a["text"]) & set(df_b["text"])

    print("Number of Shared Texts:")
    print(len(overlap_texts))

    if len(overlap_texts) > 0:

        # Get the matching rows from both datasets
        rows_a = df_a[df_a["text"].isin(overlap_texts)][
            ["text", "label"]
        ].drop_duplicates()

        rows_b = df_b[df_b["text"].isin(overlap_texts)][
            ["text", "label"]
        ].drop_duplicates()

        # Compare labels for the same text
        comparison = rows_a.merge(
            rows_b,
            on="text",
            suffixes=(f"_{name_a}", f"_{name_b}")
        )

        comparison["Same Label"] = (
            comparison[f"label_{name_a}"]
            == comparison[f"label_{name_b}"]
        )

        print("\nShared Texts and Their Labels:")
        print(comparison.to_string(index=False))


# Inspect duplicates inside each dataset
inspect_duplicates("Training", train_df)
inspect_duplicates("Validation", validation_df)
inspect_duplicates("Test", test_df)


# Inspect overlap between datasets
inspect_overlap(
    train_df, validation_df,
    "Training", "Validation"
)

inspect_overlap(
    train_df, test_df,
    "Training", "Test"
)

inspect_overlap(
    validation_df, test_df,
    "Validation", "Test"
)
