from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from src.sentiment_pipeline import (
    LABEL_ORDER,
    build_business_insights,
    build_insights_markdown,
    compare_models,
    clean_dataset,
    ensure_dataset,
    load_dataset,
    plot_confusion_matrix,
    plot_sentiment_distribution,
    save_json,
    save_metrics_table,
    save_model_artifact,
    save_word_cloud,
    split_data,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train restaurant sentiment models.")
    parser.add_argument("--data", default="data/restaurant_reviews.csv", help="CSV or JSON dataset path.")
    parser.add_argument("--text-col", default="review", help="Text column name in the dataset.")
    parser.add_argument("--label-col", default="sentiment", help="Label column name in the dataset.")
    parser.add_argument("--output-dir", default="artifacts", help="Directory for model and reports.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = ensure_dataset(args.data)
    output_dir = Path(args.output_dir)
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset(data_path)
    df = clean_dataset(raw_df, text_col=args.text_col, label_col=args.label_col)
    if df.empty:
        raise ValueError("The cleaned dataset is empty. Check your input file and column names.")

    print("Dataset summary:")
    print(df["sentiment"].value_counts().reindex(LABEL_ORDER, fill_value=0))
    print()

    plot_sentiment_distribution(df, figures_dir / "sentiment_distribution.png")
    save_word_cloud(
        df.loc[df["sentiment"] == "positive", "review"],
        figures_dir / "positive_wordcloud.png",
        "Positive Review Word Cloud",
        palette=["#065f46", "#059669", "#10b981", "#047857"],
    )
    save_word_cloud(
        df.loc[df["sentiment"] == "negative", "review"],
        figures_dir / "negative_wordcloud.png",
        "Negative Review Word Cloud",
        palette=["#7f1d1d", "#b91c1c", "#dc2626", "#ef4444"],
    )

    X_train, X_test, y_train, y_test = split_data(df, test_size=0.25, random_state=42)
    comparison, fitted_models, diagnostics = compare_models(X_train, X_test, y_train, y_test, random_state=42)
    save_metrics_table(comparison, output_dir / "model_metrics.csv")

    best_model_name = comparison.iloc[0]["model"]
    best_pipeline = fitted_models[best_model_name]
    best_metrics = comparison.iloc[0].to_dict()
    cm = diagnostics[best_model_name]["confusion_matrix"]

    save_model_artifact(best_pipeline, best_model_name, best_metrics, output_dir / "best_model.joblib")
    plot_confusion_matrix(cm, figures_dir / "confusion_matrix.png")

    insights = build_business_insights(df)
    save_json(insights, output_dir / "insights.json")
    (output_dir / "insights.md").write_text(build_insights_markdown(insights, comparison), encoding="utf-8")

    report = pd.DataFrame(diagnostics[best_model_name]["report"]).T
    report.to_csv(output_dir / "best_model_classification_report.csv")

    print("Model comparison:")
    print(comparison.to_string(index=False))
    print()
    print(f"Best model: {best_model_name}")
    print()
    print("Per-class report for the best model:")
    print(report.to_string())
    print()
    print("Business insights saved to:", output_dir / "insights.json")
    print("Model artifact saved to:", output_dir / "best_model.joblib")
    print("Figures saved to:", figures_dir)


if __name__ == "__main__":
    main()

