# Restaurant Review Sentiment Analysis

An end-to-end NLP and machine learning project that classifies restaurant reviews into `positive`, `negative`, and `neutral`, compares multiple models, generates visualizations, and turns sentiment patterns into business insights.

## Features

- CSV or JSON dataset support
- Data cleaning and preprocessing
- Lowercasing, punctuation removal, stopword removal, tokenization, and stemming
- TF-IDF feature engineering
- Model comparison across:
  - Logistic Regression
  - Naive Bayes
  - Linear SVM
- Evaluation with:
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - Confusion matrix
- Sentiment distribution chart
- Positive and negative word clouds
- Business insight extraction
- Streamlit app for live review prediction

## Project Structure

```text
.
|-- app.py
|-- train.py
|-- requirements.txt
|-- data/
|-- artifacts/
`-- src/
    `-- sentiment_pipeline.py
```

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the models and generate the artifacts:

```bash
python train.py
```

Run the Streamlit app:

```bash
streamlit run app.py
```

## Using Your Own Dataset

If you have your own restaurant review dataset, pass it to `train.py`:

```bash
python train.py --data "C:\path\to\your_dataset.csv"
```

If your column names are different, specify them too:

```bash
python train.py --data "C:\path\to\your_dataset.csv" --text-col review_text --label-col sentiment_label
```

Supported file formats:

- `.csv`
- `.json`
- `.jsonl`

Expected columns:

- Text column: `review`
- Label column: `sentiment`

Supported labels:

- `positive`
- `negative`
- `neutral`

## Output Files

After training, the following files are saved in `artifacts/`:

- `best_model.joblib`
- `model_metrics.csv`
- `best_model_classification_report.csv`
- `insights.json`
- `insights.md`
- `figures/sentiment_distribution.png`
- `figures/positive_wordcloud.png`
- `figures/negative_wordcloud.png`
- `figures/confusion_matrix.png`

## Business Insights

The project extracts themes from review language and converts them into actions such as:

- Improve food temperature and freshness
- Train staff on service quality and attentiveness
- Review pricing and portion value
- Promote strengths like flavor, cleanliness, and fast service

## Notes

- If no dataset is provided, the training script creates a demo dataset automatically at `data/restaurant_reviews.csv`.
- The demo dataset is balanced for a full offline run, so it is useful for testing the pipeline and app.
- For a real project submission, use your own restaurant review dataset to get more realistic metrics.
