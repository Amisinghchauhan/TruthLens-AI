import pandas as pd
import re
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# =========================================================
# 1. LOAD DATASET
# =========================================================

print("\n======================================")
print("      FAKE NEWS DETECTION MODEL")
print("======================================")

print("\nLoading datasets...")

fake_df = pd.read_csv("Fake.csv")
true_df = pd.read_csv("True.csv")

print("Fake dataset:", fake_df.shape)
print("Real dataset:", true_df.shape)


# =========================================================
# 2. ADD LABELS
# =========================================================

# 0 = Fake
# 1 = Real

fake_df["label"] = 0
true_df["label"] = 1


# =========================================================
# 3. COMBINE DATA
# =========================================================

df = pd.concat(
    [fake_df, true_df],
    ignore_index=True
)

print("\nDataset combined successfully!")


# =========================================================
# 4. HANDLE MISSING VALUES
# =========================================================

for column in ["title", "subject", "text"]:

    if column in df.columns:
        df[column] = df[column].fillna("")


# =========================================================
# 5. CREATE COMPLETE NEWS TEXT
# =========================================================

df["news"] = (
    df["title"].astype(str)
    + " "
    + df["subject"].astype(str)
    + " "
    + df["text"].astype(str)
)


# =========================================================
# 6. REMOVE DUPLICATES
# =========================================================

before = len(df)

df = df.drop_duplicates()

after = len(df)

print(
    "\nDuplicates removed:",
    before - after
)


# =========================================================
# 7. TEXT CLEANING
# =========================================================

def clean_text(text):

    text = str(text)

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+|https\S+",
        " ",
        text
    )

    # Remove HTML
    text = re.sub(
        r"<.*?>",
        " ",
        text
    )

    # Remove email addresses
    text = re.sub(
        r"\S+@\S+",
        " ",
        text
    )

    # Keep Unicode letters/numbers
    # This is better for multilingual text
    text = re.sub(
        r"[^\w\s]",
        " ",
        text,
        flags=re.UNICODE
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


print("\nCleaning text...")

df["clean_news"] = df["news"].apply(
    clean_text
)


# =========================================================
# 8. REMOVE EMPTY TEXT
# =========================================================

df = df[
    df["clean_news"].str.strip() != ""
].copy()


print(
    "Final dataset size:",
    len(df)
)


# =========================================================
# 9. FEATURES AND TARGET
# =========================================================

X = df["clean_news"]
y = df["label"]


# =========================================================
# 10. TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# =========================================================
# 11. TF-IDF VECTORIZATION
# =========================================================

print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=100000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)


X_train_tfidf = vectorizer.fit_transform(
    X_train
)

X_test_tfidf = vectorizer.transform(
    X_test
)


print(
    "TF-IDF training shape:",
    X_train_tfidf.shape
)


# =========================================================
# 12. TRAIN LOGISTIC REGRESSION
# =========================================================

print("\nTraining Logistic Regression model...")

model = LogisticRegression(
    max_iter=2000,
    C=2.0,
    class_weight="balanced"
)


model.fit(
    X_train_tfidf,
    y_train
)


# =========================================================
# 13. PREDICTION
# =========================================================

y_pred = model.predict(
    X_test_tfidf
)


# =========================================================
# 14. ACCURACY
# =========================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)


print("\n======================================")
print("          MODEL RESULTS")
print("======================================")

print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)


# =========================================================
# 15. CLASSIFICATION REPORT
# =========================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Fake",
            "Real"
        ]
    )
)


# =========================================================
# 16. CONFUSION MATRIX
# =========================================================

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)


# =========================================================
# 17. SAVE MODEL
# =========================================================

with open(
    "fake_news_model.pkl",
    "wb"
) as file:

    pickle.dump(
        model,
        file
    )


# =========================================================
# 18. SAVE TF-IDF VECTORIZER
# =========================================================

with open(
    "tfidf_vectorizer.pkl",
    "wb"
) as file:

    pickle.dump(
        vectorizer,
        file
    )


# =========================================================
# 19. SUCCESS MESSAGE
# =========================================================

print("\n======================================")
print("       TRAINING COMPLETED!")
print("======================================")

print("\nFiles created/updated:")

print("✅ fake_news_model.pkl")
print("✅ tfidf_vectorizer.pkl")

print("\nNow run your Streamlit app again.")