
# AI-assisted (ChatGPT), checked by me

import sys
import re

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


# --------------------------------------------------
# 1. TICKET CATEGORIES
# --------------------------------------------------

CATEGORIES = [
    "billing",
    "installation",
    "no_connection",
    "slow_speed"
]


# --------------------------------------------------
# 2. CLEAN TEXT
# --------------------------------------------------

def clean_text(text):
    """Convert text to lowercase and remove unwanted characters."""

    text = str(text).lower()

    # Keep only lowercase letters, digits and spaces.
    text = re.sub(r"[^a-z0-9 ]", " ", text)

    # Replace repeated spaces with a single space.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --------------------------------------------------
# 3. BUILD TEXT CLASSIFICATION MODEL
# --------------------------------------------------

def build_text_model():
    """Create the TF-IDF and Multinomial Naive Bayes pipeline."""

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                preprocessor=clean_text,
                ngram_range=(1, 2)
            )
        ),
        (
            "nb",
            MultinomialNB(alpha=0.1)
        )
    ])


# --------------------------------------------------
# 4. TRAIN AND EVALUATE
# --------------------------------------------------

def train_and_evaluate(df):
    """Train the classifier and evaluate its performance."""

    X = df["text"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )

    model = build_text_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(
            accuracy_score(y_test, predictions), 3
        ),
        "macro_f1": round(
            f1_score(y_test, predictions, average="macro"), 3
        )
    }

    return model, metrics, X_test, y_test


# --------------------------------------------------
# 5. FIND TOP WORDS FOR EACH CATEGORY
# --------------------------------------------------

def top_words(model, category, n=5):
    """Return the most important words for a category."""

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["nb"]

    feature_names = vectorizer.get_feature_names_out()

    category_index = list(classifier.classes_).index(category)

    word_scores = classifier.feature_log_prob_[category_index]

    word_data = list(zip(feature_names, word_scores))

    # Sort by highest score, then alphabetically for ties.
    word_data.sort(key=lambda item: (-item[1], item[0]))

    return [word for word, score in word_data[:n]]


# --------------------------------------------------
# 6. PREDICT A NEW SUPPORT TICKET
# --------------------------------------------------

def predict_ticket(model, text, min_confidence=0.5):
    """Predict category and send uncertain tickets to a human."""

    probabilities = model.predict_proba([text])[0]

    best_index = probabilities.argmax()

    category = str(model.classes_[best_index])

    probability = round(float(probabilities[best_index]), 2)

    if probability < min_confidence:
        category = "needs_human"

    return category, probability


# --------------------------------------------------
# 7. MAIN PROGRAM
# --------------------------------------------------

def main(argv=None):

    if argv is None:
        argv = sys.argv[1:]

    # Check whether ticket text was provided.
    if not argv:
        print(
            'Usage: python tickets.py "<ticket text>"',
            file=sys.stderr
        )
        return 1

    ticket_text = " ".join(argv)

    # Load all ticket data.
    df = pd.read_csv("data/tickets.csv")

    # Train the model using all available tickets.
    model = build_text_model()
    model.fit(df["text"], df["category"])

    # Predict the new ticket.
    category, probability = predict_ticket(
        model,
        ticket_text
    )

    if category == "needs_human":
        print(
            f"needs_human ({probability:.2f}) - "
            "send to a support agent"
        )
    else:
        print(f"{category} ({probability:.2f})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
