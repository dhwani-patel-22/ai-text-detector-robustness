
import argparse
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "TrustSafeAI/RADAR-Vicuna-7B"
INPUT_FILE = Path("data/processed/raid_sample_clean.csv")
OUTPUT_DIR = Path("data/processed")


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit records for a test run")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    # --------------------------------------------------
    # 1. ENVIRONMENT CHECK
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("RADAR INFERENCE")
    print("=" * 55)

    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    # --------------------------------------------------
    # 2. LOAD DATASET
    # --------------------------------------------------

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    if args.limit:
        df = df.head(args.limit).copy()

    print("\nRecords to process:", len(df))
    print("Text categories:")
    print(df["text_type"].value_counts())

    if df["text"].isna().any():
        raise ValueError("Dataset contains missing text.")

    # --------------------------------------------------
    # 3. LOAD RADAR MODEL
    # --------------------------------------------------

    print("\nLoading RADAR model...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME
    )

    model.to(device)
    model.eval()

    print("RADAR loaded successfully.")

    # --------------------------------------------------
    # 4. RUN INFERENCE
    # --------------------------------------------------

    results = []

    texts = df["text"].astype(str).tolist()

    for start in tqdm(
        range(0, len(texts), args.batch_size),
        desc="RADAR inference"
    ):

        batch_texts = texts[start:start + args.batch_size]

        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            logits = model(**inputs).logits

            # Official RADAR implementation:
            # Class 0 = AI-generated probability
            probabilities = torch.softmax(logits, dim=-1)

            ai_probabilities = probabilities[:, 0].cpu().tolist()

            predictions = [
                int(prob >= 0.5)
                for prob in ai_probabilities
            ]

        for probability, prediction in zip(
            ai_probabilities, predictions
        ):
            results.append({
                "radar_ai_probability": probability,
                "radar_prediction": prediction
            })

    # --------------------------------------------------
    # 5. COMBINE RESULTS
    # --------------------------------------------------

    result_df = df.reset_index(drop=True).copy()

    predictions_df = pd.DataFrame(results)

    result_df = pd.concat(
        [result_df, predictions_df],
        axis=1
    )

    result_df["true_label"] = (
        result_df["text_type"] != "human"
    ).astype(int)

    # --------------------------------------------------
    # 6. EXPORT RESULTS
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_name = (
        "radar_test_predictions.csv"
        if args.limit
        else "radar_predictions.csv"
    )

    output_path = OUTPUT_DIR / output_name

    result_df.to_csv(output_path, index=False)

    # --------------------------------------------------
    # 7. SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("RADAR INFERENCE COMPLETE")
    print("=" * 55)

    print("Records processed:", len(result_df))
    print("\nPredictions:")
    print(result_df["radar_prediction"].value_counts())

    print("\nResults by text category:")
    print(
        result_df.groupby("text_type")[
            "radar_ai_probability"
        ].agg(["mean", "median", "std"])
    )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()