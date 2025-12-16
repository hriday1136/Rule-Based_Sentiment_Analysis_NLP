# ---------------------------------------------
# Rule-Based Sentiment Analysis on imdb_expanded.csv
# Using VADER, TextBlob, and SentiWordNet
# ---------------------------------------------

import re
import os
import pandas as pd
from tqdm import tqdm

# --- NLP imports ---
import nltk
from nltk import word_tokenize, pos_tag
from nltk.corpus import wordnet as wn, sentiwordnet as swn

from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ---------------------------------------------
# 0. One-time NLTK downloads (first run only)
# ---------------------------------------------
# If these are already downloaded on your machine, you can comment this out.
nltk.download('punkt', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
nltk.download('sentiwordnet', quiet=True)
print("Downloading required NLTK resources...")

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('wordnet')
nltk.download('sentiwordnet')

print("All downloads completed successfully!")

# ---------------------------------------------
# 1. Utility: text cleaning
# ---------------------------------------------
def clean_text(text: str) -> str:
    """Basic cleaning: remove HTML breaks, non-letters, extra spaces, lowercase."""
    text = str(text)

    # remove HTML <br> tags
    text = re.sub(r'<br\s*/?>', ' ', text)

    # remove other weird html-like leftovers
    text = re.sub(r'&nbsp;', ' ', text)

    # keep only letters and spaces
    text = re.sub(r'[^a-zA-Z ]', ' ', text)

    # collapse multiple spaces
    text = re.sub(r'\s+', ' ', text)

    return text.lower().strip()


# ---------------------------------------------
# 2. SentiWordNet helper functions
# ---------------------------------------------
def penn_to_wn(tag: str):
    """Map Penn Treebank POS tags to WordNet POS tags."""
    if tag.startswith('N'):
        return wn.NOUN
    if tag.startswith('V'):
        return wn.VERB
    if tag.startswith('J'):
        return wn.ADJ
    if tag.startswith('R'):
        return wn.ADV
    return None


def sentiwordnet_score(text: str) -> float:
    """
    Compute a simple SentiWordNet sentiment score.
    Returns a value roughly in [-1, 1].
    """
    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)

    pos_scores = []
    neg_scores = []

    for word, tag in tagged:
        wn_tag = penn_to_wn(tag)
        if wn_tag is None:
            continue

        lemma = wn.morphy(word, wn_tag)
        if lemma is None:
            continue

        synsets = list(swn.senti_synsets(lemma, wn_tag))
        if not synsets:
            continue

        s = synsets[0]  # first (most common) sense
        pos_scores.append(s.pos_score())
        neg_scores.append(s.neg_score())

    if not pos_scores and not neg_scores:
        return 0.0

    # simple average (positive - negative)
    score = (sum(pos_scores) - sum(neg_scores)) / (len(pos_scores) + len(neg_scores))
    return score


# ---------------------------------------------
# 3. Main pipeline
# ---------------------------------------------
def main():
    # ---- load data ----
    csv_path = "imdb_expanded.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Could not find {csv_path} in current folder.")

    df = pd.read_csv(csv_path)
    print("✅ Loaded imdb_expanded.csv")
    print(df.head())
    print("\nOriginal sentiment counts:")
    print(df["sentiment"].value_counts())

    # ---- we focus on labeled data (pos/neg) for evaluation ----
    labeled_df = df[df["sentiment"].isin(["pos", "neg"])].copy()

    # for speed: you can downsample here
    # set sample_size to e.g. 5000 or 10000
    sample_size = 10000
    if len(labeled_df) > sample_size:
        labeled_df = labeled_df.sample(sample_size, random_state=42).reset_index(drop=True)
        print(f"\nℹ️ Using a random sample of {sample_size} labeled reviews for analysis.")
    else:
        labeled_df = labeled_df.reset_index(drop=True)
        print("\nℹ️ Using all labeled reviews for analysis.")

    # ---- clean text ----
    print("\n🔧 Cleaning text ...")
    tqdm.pandas(desc="Cleaning")
    labeled_df["clean_review"] = labeled_df["review"].progress_apply(clean_text)

    # ---- VADER setup ----
    vader = SentimentIntensityAnalyzer()

    # ---- apply VADER, TextBlob, and SentiWordNet ----
    print("\n⚙️ Running VADER, TextBlob, and SentiWordNet ...")

    def vader_compound(text):
        return vader.polarity_scores(text)["compound"]

    tqdm.pandas(desc="VADER")
    labeled_df["vader_compound"] = labeled_df["clean_review"].progress_apply(vader_compound)

    def textblob_polarity(text):
        return TextBlob(text).sentiment.polarity

    def textblob_subjectivity(text):
        return TextBlob(text).sentiment.subjectivity

    tqdm.pandas(desc="TextBlob polarity")
    labeled_df["tb_polarity"] = labeled_df["clean_review"].progress_apply(textblob_polarity)

    tqdm.pandas(desc="TextBlob subjectivity")
    labeled_df["tb_subjectivity"] = labeled_df["clean_review"].progress_apply(textblob_subjectivity)

    tqdm.pandas(desc="SentiWordNet")
    labeled_df["swn_score"] = labeled_df["clean_review"].progress_apply(sentiwordnet_score)

    # ---- simple rule to convert scores into predicted labels ----
    # thresholds can be tuned; here 0 is the neutral cut
    labeled_df["vader_pred"] = labeled_df["vader_compound"].apply(
        lambda x: "pos" if x >= 0 else "neg"
    )
    labeled_df["tb_pred"] = labeled_df["tb_polarity"].apply(
        lambda x: "pos" if x >= 0 else "neg"
    )
    labeled_df["swn_pred"] = labeled_df["swn_score"].apply(
        lambda x: "pos" if x >= 0 else "neg"
    )

    # ---- basic accuracy for each tool ----
    def accuracy(col_pred):
        return (labeled_df[col_pred] == labeled_df["sentiment"]).mean()

    vader_acc = accuracy("vader_pred")
    tb_acc = accuracy("tb_pred")
    swn_acc = accuracy("swn_pred")

    print("\n📊 Accuracy on labeled sample:")
    print(f"VADER accuracy:       {vader_acc:.3f}")
    print(f"TextBlob accuracy:    {tb_acc:.3f}")
    print(f"SentiWordNet accuracy:{swn_acc:.3f}")

    # ---- save results ----
    out_path = "imdb_rule_based_results.csv"
    labeled_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\n💾 Saved detailed results to {out_path}")


    # ---------------------------------------------
    # 4. Embedding-Based Neural Sentiment Model
    # TF-IDF + Shallow Neural Network
    # ---------------------------------------------
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import classification_report, accuracy_score

    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.utils import to_categorical

    # -----------------------------------------------------
    # Create 3-class labels using VADER compound score
    # -----------------------------------------------------
    labeled_df["vader_compound"] = pd.to_numeric(
        labeled_df["vader_compound"], errors="coerce"
    )

    def vader_to_3class(score):
        score = float(score)
        if score >= 0.05:
            return "pos"
        elif score <= -0.05:
            return "neg"
        else:
            return "neutral"

    labeled_df["sentiment_3class"] = labeled_df["vader_compound"].apply(vader_to_3class)

    # -----------------------------------------------------
    # TF-IDF Embeddings
    # -----------------------------------------------------
    X_text = labeled_df["clean_review"]
    y_text = labeled_df["sentiment_3class"]

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english"
    )

    X = vectorizer.fit_transform(X_text)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_text)
    y_cat = to_categorical(y, num_classes=3)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cat,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # -----------------------------------------------------
    # Neural Network (1 hidden layer)
    # -----------------------------------------------------
    model = Sequential([
        Dense(128, activation="relu", input_shape=(X_train.shape[1],)),
        Dropout(0.3),
        Dense(3, activation="softmax")
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        X_train.toarray(),
        y_train,
        epochs=5,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )

    # -----------------------------------------------------
    # Evaluation
    # -----------------------------------------------------
    test_loss, test_accuracy = model.evaluate(
        X_test.toarray(), y_test, verbose=0
    )

    print(f"\nNeural Network Test Accuracy (3-class): {test_accuracy:.3f}")

    y_pred = np.argmax(model.predict(X_test.toarray()), axis=1)
    y_true = np.argmax(y_test, axis=1)

    print("\nClassification Report (Neural Model):")
    print(classification_report(y_true, y_pred, target_names=label_encoder.classes_))

    # ---------------------------------------------
    # 4.8 Predict on sample reviews (optional demo)
    # ---------------------------------------------

    


if __name__ == "__main__":
    main()
