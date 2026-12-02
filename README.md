# Sentiment analysis of Amazon reviews

ISY503 Intelligent Systems, Assessment 3 (NLP project).

A neural network that reads a product review and answers **"Positive review"** or **"Negative review"**.

## Results

| Model | Validation accuracy | Test accuracy |
|---|---|---|
| TF-IDF + logistic regression (baseline) | 85.5% | 86.0% |
| ELECTRA-small + our classifier | 94.0% | 93.1% |

The test set has 786 reviews, so one run can differ from another by about 2 points.

On 20 short phrases we wrote ourselves, the network is right on 16 and the baseline on 14.
Negation: 6 of 6 against 2 of 6. Sarcasm is the weak spot: 1 of 4.

## Presentation

https://laustu-my.sharepoint.com/:p:/g/personal/irina_pugaeva_student_torrens_edu_au/cQq5vn1-mXsVSJEjDzDB2GpREgUDYMd6HPhrzZUKWjdQ_RO6mQ

## Individual report

https://laustu-my.sharepoint.com/:w:/g/personal/irina_pugaeva_student_torrens_edu_au/cQqMWe1uEMBzQ7VsqmiuRTp2EgUD0-l0cywxNS9VFKAlFfQ2WQ

## What is in the repository

| File | What it is |
|---|---|
| `sentiment_analysis.ipynb` | The whole project: data, baseline, training, testing, fairness checks |
| `artifacts/sentiment_analysis_notebook.pdf` | The same notebook as a PDF, with all code and outputs |
| `model/` | The trained model (`sentiment_classifier.pt`) and its tokenizer |
| `main.py` | The server: loads the model and answers the web page |
| `web/` | The web page |
| `EXECUTION_INSTRUCTION.md` | Run instructions |
| `requirements.txt` | Python packages |

## How to run

```bash
pip install -r requirements.txt
```

**Web page.**

```bash
python main.py
```

The page opens at http://127.0.0.1:8000. The first run needs internet.

**Notebook.** Upload `sentiment_analysis.ipynb` to Google Colab, choose a GPU runtime and run all cells (training takes about 7 minutes), or open it in Jupyter or VS Code.

## How it works

1. **Data.** 8,000 labelled reviews from four categories (books, DVDs, electronics, kitchen). After removing duplicates and very short reviews: 7,851, split 80 / 10 / 10 into train, validation and test.
2. **Baseline.** TF-IDF + logistic regression, trained on the train part.
3. **More training data.** 8,000 extra reviews from the `unlabeled.review` files (labelled by their star rating) and 10,354 review titles as short examples. Validation and test sets are not touched.
4. **Model.** The pre-trained [`google/electra-small-discriminator`](https://huggingface.co/google/electra-small-discriminator) encoder with our own classification layer on top (class `SentimentClassifier`).
5. **Training.** 4 epochs with AdamW; the epoch with the best validation accuracy is saved.
6. **Checks.** Error analysis, our own short phrases, fairness tests (names, brands, typos) and word highlighting.

## Limitations

- The model has only two answers, so a neutral sentence still gets a confident "positive" or "negative".
- Labels come from star ratings, not from reading the text.
- In our fairness test the score of a neutral sentence changed with a person's name and with a brand.

## Data

Multi-Domain Sentiment Dataset (Blitzer, Dredze & Pereira, 2007):
http://www.cs.jhu.edu/~mdredze/datasets/sentiment/index2.html

## Team

- Irina Pugaeva
- Sovannara Hourn
- Aidana Makash
