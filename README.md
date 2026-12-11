# EmotionAI — Text Emotion Classification

A text-classification project that predicts one of six emotions from an English sentence using a TensorFlow/Keras LSTM model.

## Predicted Emotion Classes

| Label | Emotion |
|-------|---------|
| 0 | Sadness |
| 1 | Joy |
| 2 | Love |
| 3 | Anger |
| 4 | Fear |
| 5 | Surprise |

## Project Workflow

1. Explore the original training, validation, and test CSV files.
2. Clean duplicate and conflicting text records while keeping the test split independent.
3. Convert text into integer sequences using a Keras Tokenizer fitted on the training text only.
4. Pad or truncate sequences to 41 tokens.
5. Train an Embedding + LSTM neural network.
6. Evaluate the baseline model and review its classification errors and confidence behavior.
7. Run the Streamlit application to test new English sentences.

## Dataset

This project uses the [Emotion Dataset by DAIR.AI](https://huggingface.co/datasets/dair-ai/emotion).

The dataset contains English text samples labeled with six emotions:

- Sadness
- Joy
- Love
- Anger
- Fear
- Surprise

The original dataset contains the following splits:

| Split | Original Samples |
|---|---:|
| Training | 16,000 |
| Validation | 2,000 |
| Test | 2,000 |
| **Total** | **20,000** |

### Dataset Usage and Attribution

The dataset source specifies educational and research use. Users should review the original dataset terms before downloading, using, or redistributing the data.

The original dataset files are not included in this repository.

To reproduce the project, download the three Parquet files (`train`, `validation`, and `test`) from the [official Hugging Face dataset page](https://huggingface.co/datasets/dair-ai/emotion).

Place the downloaded files inside the `data/` directory (it already exists in the cloned repository because it contains the included tokenizer file):

```text
data/
├── train-00000-of-00001.parquet
├── validation-00000-of-00001.parquet
└── test-00000-of-00001.parquet
```

Make sure the project dependencies have been installed as described in the Requirements section.

Convert the Parquet files into the CSV format expected by the project:

```python
import pandas as pd
from pathlib import Path

data_dir = Path("data")

files = {
    "train-00000-of-00001.parquet": "training.csv",
    "validation-00000-of-00001.parquet": "validation.csv",
    "test-00000-of-00001.parquet": "test.csv",
}

for source, destination in files.items():
    df = pd.read_parquet(data_dir / source)
    df.to_csv(data_dir / destination, index=False)

print("Dataset conversion completed successfully.")
```

After conversion, the `data/` directory should contain `training.csv`, `validation.csv`, and `test.csv`, which are used by the project's data preparation scripts.

The dataset must be obtained and used in accordance with its original terms. This project does not claim ownership of the dataset.

### Dataset Reference

Saravia et al. (2018).

"CARER: Contextualized Affect Representations for Emotion Recognition."

[https://doi.org/10.18653/v1/D18-1404](https://doi.org/10.18653/v1/D18-1404)

## Application Screenshots

### Main Application

![EmotionAI application demo](https://i.ibb.co/JF7FzmbX/emotionai-demo.png)

### Emotion Probability Distribution

![EmotionAI emotion probabilities](https://i.ibb.co/393T2XFS/emotionai-probabilities.png)

## Model Architecture

- **Input sequence length:** 41
- **Embedding dimension:** 64
- **LSTM units:** 64
- **Dropout:** 0.30
- **Dense hidden layer:** 32 units with ReLU
- **Output layer:** 6 units with Softmax
- **Optimizer:** Adam
- **Loss:** Sparse Categorical Crossentropy
- **Early stopping:** Validation loss, patience 2, restore best weights

The baseline model is `models/emotion_model.keras`. The class-weight experiment is saved separately as `models/emotion_model_weighted.keras`; the baseline model is the one used by the application.

## Current Baseline Test Results

The saved evaluation report records:

- **Test accuracy:** 90.70%
- **Macro F1-score:** 0.86
- **Weighted F1-score:** 0.91

Performance differs by class. In the saved report, Love has an F1-score of 0.77 and Surprise has an F1-score of 0.75. Do not interpret the overall accuracy as equally strong performance for every emotion.

The confidence shown by the app is the highest Softmax output. It should not automatically be interpreted as a calibrated real-world probability.

## Limitations

### Love vs Joy Confusion

Love (F1-score = 0.77, 159 test samples) is frequently confused with Joy. The model misclassified 33 Love samples as Joy (about 21% of Love samples) and 26 Joy samples as Love (about 4% of Joy samples). Together, these account for 59 of the 186 test errors.

A manual review of 25 errors sampled at random (15 Love→Joy and 10 Joy→Love) from these 59 cases resulted in the following observations:

- 10 sentences were ambiguous, as both Love and Joy were reasonable interpretations.
- 6 sentences had original labels that did not clearly match the sentence meaning, based on the manual review.
- 4 sentences did not express a clear emotion from the six available classes.
- 5 sentences appeared to be clear model errors.

This review is small and subjective. It does not establish that the dataset contains incorrect labels, but it suggests that semantic overlap between Love and Joy contributes to some classification errors.

### Possible Contributing Factors (Not Independently Verified)

- **Class imbalance:** Joy has approximately four times as many training samples as Love (5,340 vs. 1,283).
- **Overlapping vocabulary:** Words such as "passionate", "blessed", and "accepted" appear in both classes and may not reliably distinguish them.
- **Context-dependent words:** In the training data, "tender" appeared in 43 of 45 Love samples. Two test sentences used "tender" to describe physical pain rather than affection.

### Other Behaviors Observed During Manual Testing

- **Negation:** In a small manual test, both "i feel accepted" and "i just can t feel accepted" were predicted as Joy, suggesting a limitation in handling negation and sentence context.
- **Spelling sensitivity:** The correctly spelled word "remorseful" resulted in a Sadness prediction (99.51%), while the misspelled "remourseful" resulted in Joy (73.66%). The misspelled word does not appear in the training data and is likely to be mapped to the out-of-vocabulary (OOV) token.
- **High confidence:** Some ambiguous sentences received very high confidence (97–99%), and at least one clear error was predicted with 99% confidence.
- **Context-dependent expressions:** The sentence "I love you so much, you make my life beautiful." was predicted as Joy (76.30%) rather than Love.

### General Limitations

- The model supports English text only.
- There is no neutral or out-of-scope class, so the model always predicts one of the six available emotions.
- The displayed confidence is the highest Softmax output and should not be interpreted as a guaranteed probability of correctness.
- The effect of additional training data or alternative model architectures has not been evaluated.
- A class-weight experiment reduced validation accuracy compared with the baseline, so the baseline model was retained.

## Project Structure

```text
project_EmotionAI/
├── data/                         # Local data; not tracked by Git (except tokenizer.pkl)
│   ├── training.csv
│   ├── validation.csv
│   ├── test.csv
│   ├── *_clean.csv
│   └── processed/
│       ├── X_*.npy
│       ├── y_*.npy
│       └── tokenizer.pkl         # Included in the repository for the deployed app
├── models/
│   ├── emotion_model.keras
│   └── emotion_model_weighted.keras
├── images/
│   ├── emotionai-demo.png
│   └── emotionai-probabilities.png
├── reports/                      # Evaluation and analysis outputs
├── app.py                        # Streamlit user interface
├── predict.py                    # Text preprocessing and prediction
├── explore_data.py               # Dataset exploration
├── clean_data.py                 # Data cleaning
├── prepare_data.py               # Text preprocessing and data preparation
├── build_model.py                # Model architecture
├── train_model.py                # Baseline model training
├── train_weighted_model.py       # Class-weighted model experiment
├── evaluate_model.py             # Model evaluation
├── analyze_errors.py             # Prediction error analysis
├── confidence_analysis.py        # Prediction confidence analysis
├── calibration_analysis.py       # Probability calibration analysis
├── analyze_all_text_lengths.py   # Text length analysis
├── check_prepared_data.py        # Prepared data validation
├── verify_prepared_data.py       # Label distribution verification
├── padding_demo.py               # Padding demonstration
├── text_preprocessing_demo.py    # Tokenization demonstration
├── requirements.txt              # Project dependencies
├── .gitignore                    # Git ignore rules
└── README.md                     # Project documentation
```

**Note:** The `data/` directory (except `data/processed/tokenizer.pkl`, which is included so the deployed application can run) and generated files containing original dataset text (such as `incorrect_predictions.csv` and `incorrect_predictions_with_confidence.csv`) are kept locally and are not included in the repository. Selected model evaluation and analysis reports are included in the repository.

## Requirements

- Python 3.13.17
- Dependencies listed in `requirements.txt`

### Windows PowerShell Setup

Open PowerShell in the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the virtual environment already exists, activate it instead of creating it again:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Prepare the Data and Tokenizer

The saved models and the fitted tokenizer are included in the repository, so the application can run without the dataset (see "Run the Application"). The steps below are only needed to rebuild the prepared data or retrain the model. Before running them, complete the dataset download and conversion steps described in the Dataset section, and make sure the generated CSV files are available inside `data/`.

Run the following commands from the project root:

```powershell
python clean_data.py
python prepare_data.py
```

These steps generate the cleaned datasets, processed NumPy arrays, and the fitted Tokenizer used by the training scripts.

The fitted Tokenizer (`data/processed/tokenizer.pkl`) is included in the repository so the deployed application can run without the dataset. Running `prepare_data.py` regenerates it from the cleaned training data. To stay compatible with the saved model, it must be generated using the same cleaned training dataset, preprocessing steps, and tokenizer settings used during training.

## Run the Application

Run:

```powershell
streamlit run app.py
```

The application uses the baseline model at `models/emotion_model.keras`.

Do not launch `app.py` with the VS Code "Run Python File" button; Streamlit apps should be started with `streamlit run`.

## Reproduce the Data Preparation and Training Steps

Run these commands from the project root, in order, only when you intentionally want to rebuild the prepared data or retrain the model:

```powershell
python explore_data.py
python clean_data.py
python prepare_data.py
python check_prepared_data.py
python train_model.py
python evaluate_model.py
```

`build_model.py` displays the model architecture; `train_model.py` builds, trains, and saves the model itself.

The saved models and the fitted tokenizer are included, so the application can run without retraining. The dataset files are not included (see the Dataset section). Retraining overwrites `models/emotion_model.keras`, so keep a backup if you want to preserve the current baseline.

These commands also overwrite generated data files, processed arrays, the tokenizer, and evaluation reports.

## Notes

- The tokenizer is fitted on training text only to avoid fitting vocabulary on validation or test text.
- Keep the original CSV files, cleaned CSV files, processed arrays, tokenizer, and model together. They must correspond to the same preprocessing run.
- The test set is used for final evaluation and error analysis. Do not use it to tune model decisions repeatedly.
- The project currently targets English text. It is not a multilingual emotion classifier.