# 📰 TruthLens AI

## Multilingual Fake News Detection System

TruthLens AI is an AI-based web application that analyzes news text and predicts whether the news is **Fake or Real**.

## Features

- 🌐 Multilingual language detection
- 🔤 Translation into English for analysis
- 🤖 Machine Learning based prediction
- 📊 Fake and Real probability
- 📈 Prediction probability graph
- 🖥️ Streamlit web interface

## Technologies Used

- Python
- Streamlit
- Pandas
- Scikit-learn
- TF-IDF
- Logistic Regression
- LangDetect
- Deep Translator

## Machine Learning Model

The system uses:

**TF-IDF Vectorization + Logistic Regression**

The trained model is stored in:

- `fake_news_model.pkl`
- `tfidf_vectorizer.pkl`

## Project Files

- `app.py` — Streamlit web application
- `FAKE_NEWS.py` — Model training code
- `fake_news_model.pkl` — Trained ML model
- `tfidf_vectorizer.pkl` — TF-IDF vectorizer
- `.gitignore` — Files excluded from GitHub

## Dataset

The original datasets are not included in the repository because of their large size.

- `Fake.csv`
- `True.csv`

## How to Run

Install the required libraries:

```bash
pip install streamlit pandas scikit-learn langdetect deep-translator