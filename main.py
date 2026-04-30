"""CLI entry point for the crop recommendation system."""

import argparse
import sys

from crop_ai import config as Config  # noqa: F401 — triggers logging setup
from crop_ai.data_download import DataDownloader
from crop_ai.data_loader import DataLoader
from crop_ai.data_cleaning import DataCleaner
from crop_ai.feature_engineering import FeatureEngineer
from crop_ai.merge_pipeline import MergePipeline
from crop_ai.train import Trainer
from crop_ai.inference import InferenceEngine


def _run_train() -> None:
    import logging
    import pandas as pd
    log = logging.getLogger(__name__)

    downloader = DataDownloader()
    paths = downloader.download_all()

    loader = DataLoader()
    raw = loader.load_all(paths)

    # ── Dataset 1: karimipavan — N,P,K,temperature,humidity,ph,rainfall,label ──
    smart_slug = "karimipavan/smart-crop-recommendation"
    fao_slug   = "sujaldhanwani/fao-crop-dataset"

    frames = []

    if smart_slug in raw:
        df = raw[smart_slug].copy()
        df.columns = [c.lower().strip() for c in df.columns]
        df = df.rename(columns={"n": "nitrogen", "p": "phosphorus", "k": "potassium", "label": "crop"})
        required = ["nitrogen", "phosphorus", "potassium", "temperature", "humidity", "rainfall", "ph", "crop"]
        if all(c in df.columns for c in required):
            df = df[required].dropna()
            log.info("smart_crop dataset: %d rows", len(df))
            frames.append(df)

    if not frames:
        raise RuntimeError("No usable datasets found for training.")

    final_df = pd.concat(frames, ignore_index=True)
    log.info("Combined dataset: %d rows", len(final_df))

    # Add derived features
    final_df["npk_sum"] = final_df["nitrogen"] + final_df["phosphorus"] + final_df["potassium"]
    final_df["n_to_p"]  = final_df["nitrogen"] / final_df["phosphorus"].replace(0, float("nan"))
    final_df["p_to_k"]  = final_df["phosphorus"] / final_df["potassium"].replace(0, float("nan"))
    final_df = final_df.fillna(0)

    # Save processed dataset
    pipeline = MergePipeline()
    pipeline.save(final_df)

    trainer = Trainer()
    result = trainer.train(final_df)
    print(f"Training complete. Accuracy: {result.accuracy:.4f}")


def _run_predict(kv_args: list[str]) -> None:

    input_dict: dict[str, float] = {}
    for token in kv_args:
        if "=" not in token:
            print(f"Invalid argument '{token}'. Expected key=value format.", file=sys.stderr)
            sys.exit(1)
        key, _, value = token.partition("=")
        try:
            input_dict[key.strip()] = float(value.strip())
        except ValueError:
            print(f"Cannot parse value for '{key}': '{value}'", file=sys.stderr)
            sys.exit(1)

    engine = InferenceEngine()
    recommendations = engine.predict(input_dict)

    print("Top 3 crop recommendations:")
    for rank, rec in enumerate(recommendations, start=1):
        print(f"  {rank}. {rec['crop']} (confidence: {rec['confidence']:.4f})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="crop_ai",
        description="Crop recommendation system CLI",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--train", action="store_true", help="Run the full training pipeline")
    group.add_argument(
        "--predict",
        nargs="+",
        metavar="KEY=VALUE",
        help="Predict top-3 crops. Pass feature values as key=value pairs.",
    )

    args, unknown = parser.parse_known_args(argv)

    if unknown:
        parser.print_usage(sys.stderr)
        print(f"Unrecognized arguments: {unknown}", file=sys.stderr)
        sys.exit(1)

    if args.train:
        _run_train()
    elif args.predict:
        _run_predict(args.predict)


if __name__ == "__main__":
    main()
