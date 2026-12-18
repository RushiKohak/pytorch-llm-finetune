# PyTorch Text Classifier

A lightweight PyTorch spam/ham text classifier served behind a FastAPI `/predict` endpoint. Runs on CPU with low memory use and no large model downloads.

## Project structure

```
.
├── src/
│   ├── create_dataset.py        # Builds the synthetic spam/ham dataset and vocab
│   ├── train_text_classifier.py # Trains the small classifier and saves the model
│   └── serve_text_classifier.py # FastAPI app with GET /health and POST /predict
├── data/                        # Generated dataset (gitignored)
├── models/                      # Trained model + vocab (gitignored)
└── requirements.txt
```

## How it works

- **Dataset**: `create_dataset.py` builds 400 synthetic spam/ham samples and a small vocabulary, saved to `data/text_classifier_data.pt`.
- **Model**: `train_text_classifier.py` trains a small classifier (embedding + average pooling + MLP, about 27,650 parameters) and saves `models/text_classifier/model.pt` and `vocab.json`.
- **Serving**: `serve_text_classifier.py` exposes `GET /health` and `POST /predict`. Send `{"text": "..."}` and get `{"label": "spam" | "ham", "confidence": float}`.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# 1. Build the dataset
python src/create_dataset.py

# 2. Train the classifier
python src/train_text_classifier.py --epochs 3

# 3. Start the API server
uvicorn src.serve_text_classifier:app --reload

# 4. Test the endpoint
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"WINNER free prize claim now"}'
# -> {"label":"spam","confidence":0.62...}
```

## Tech stack

PyTorch, scikit-learn, numpy, FastAPI, uvicorn, pydantic.

## Notes

- The dataset is small and synthetic. It shows the full pipeline; it is not a production-quality model.
- `data/text_classifier_data.pt` and `models/` are gitignored. Regenerate them with the commands above.
