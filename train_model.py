# ---------------------------------------------
# Train Neural Network Model and Save for API
# ---------------------------------------------

import re
import os
import pandas as pd
import numpy as np
import pickle
from tqdm import tqdm

import nltk
from nltk import word_tokenize, pos_tag
from nltk.corpus import wordnet as wn, sentiwordnet as swn
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

# Download NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('sentiwordnet', quiet=True)

# ---------------------------------------------
# Text cleaning function
# ---------------------------------------------
def clean_text(text: str) -> str:
    """Basic cleaning: remove HTML breaks, non-letters, extra spaces, lowercase."""
    text = str(text)
    text = re.sub(r'<br\s*/?>', ' ', text)
    text = re.sub(r'&nbsp;', ' ', text)
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.lower().strip()

def vader_to_3class(score):
    """Convert VADER score to 3-class label."""
    score = float(score)
    if score >= 0.05:
        return "pos"
    elif score <= -0.05:
        return "neg"
    else:
        return "neutral"

def main():
    print("=" * 60)
    print("Training Neural Network Sentiment Model")
    print("=" * 60)
    
    # Load data
    csv_path = "imdb_expanded.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Could not find {csv_path}")
    
    df = pd.read_csv(csv_path)
    print(f"✅ Loaded {len(df)} reviews from imdb_expanded.csv")
    
    # Filter labeled data
    labeled_df = df[df["sentiment"].isin(["pos", "neg"])].copy()
    
    # Sample for faster training (optional)
    sample_size = 10000
    if len(labeled_df) > sample_size:
        labeled_df = labeled_df.sample(sample_size, random_state=42).reset_index(drop=True)
        print(f"ℹ️ Using {sample_size} samples for training")
    
    # Clean text
    print("\n🔧 Cleaning text...")
    tqdm.pandas(desc="Cleaning")
    labeled_df["clean_review"] = labeled_df["review"].progress_apply(clean_text)
    
    # Get VADER scores for 3-class labels
    print("\n📊 Computing VADER scores for labels...")
    vader = SentimentIntensityAnalyzer()
    
    def vader_compound(text):
        return vader.polarity_scores(text)["compound"]
    
    tqdm.pandas(desc="VADER")
    labeled_df["vader_compound"] = labeled_df["clean_review"].progress_apply(vader_compound)
    labeled_df["sentiment_3class"] = labeled_df["vader_compound"].apply(vader_to_3class)
    
    print("\nClass distribution:")
    print(labeled_df["sentiment_3class"].value_counts())
    
    # Prepare data for neural network
    X_text = labeled_df["clean_review"]
    y_text = labeled_df["sentiment_3class"]
    
    # TF-IDF Vectorization
    print("\n🔤 Creating TF-IDF embeddings...")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english"
    )
    
    X = vectorizer.fit_transform(X_text)
    print(f"✅ TF-IDF shape: {X.shape}")
    
    # Encode labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_text)
    y_cat = to_categorical(y, num_classes=3)
    
    print(f"✅ Label classes: {label_encoder.classes_}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cat,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    
    print(f"\n📦 Train size: {X_train.shape[0]}")
    print(f"📦 Test size: {X_test.shape[0]}")
    
    # Build neural network
    print("\n🧠 Building neural network...")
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
    
    model.summary()
    
    # Train model
    print("\n🏋️ Training model...")
    history = model.fit(
        X_train.toarray(),
        y_train,
        epochs=5,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )
    
    # Evaluate
    print("\n📈 Evaluating model...")
    test_loss, test_accuracy = model.evaluate(
        X_test.toarray(), y_test, verbose=0
    )
    
    print(f"\n✅ Test Accuracy: {test_accuracy:.3f}")
    
    # Classification report
    y_pred = np.argmax(model.predict(X_test.toarray(), verbose=0), axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    print("\n📄 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=label_encoder.classes_))
    
    # Save model and artifacts
    print("\n💾 Saving model and artifacts...")
    model.save('sentiment_model.keras')
    
    with open('tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    
    with open('label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    
    print("\n✅ Saved:")
    print("  - sentiment_model.keras")
    print("  - tfidf_vectorizer.pkl")
    print("  - label_encoder.pkl")
    
    # Test prediction
    print("\n🔍 Testing sample predictions...")
    sample_reviews = [
        "This movie was absolutely fantastic with brilliant acting",
        "The film was boring, predictable, and a waste of time",
        "It was okay, nothing special but not terrible either"
    ]
    
    for review in sample_reviews:
        clean = clean_text(review)
        X_sample = vectorizer.transform([clean])
        pred = model.predict(X_sample.toarray(), verbose=0)
        label = label_encoder.classes_[np.argmax(pred)]
        probs = pred[0]
        
        print(f"\nReview: {review}")
        print(f"Predicted: {label} (confidence: {np.max(probs):.3f})")
        print(f"Probabilities: neg={probs[0]:.3f}, neutral={probs[1]:.3f}, pos={probs[2]:.3f}")
    
    print("\n" + "=" * 60)
    print("✅ Training complete! Model ready for API use.")
    print("=" * 60)

if __name__ == "__main__":
    main()