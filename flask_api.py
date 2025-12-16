# ---------------------------------------------
# Flask API for Sentiment Analysis
# Wraps VADER, TextBlob, SentiWordNet, and Neural Network
# ---------------------------------------------

from flask import Flask, request, jsonify
from flask_cors import CORS
import re
import numpy as np
import pickle
import os

# --- NLP imports ---
import nltk
from nltk import word_tokenize, pos_tag
from nltk.corpus import wordnet as wn, sentiwordnet as swn
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Download NLTK resources if needed
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('averaged_perceptron_tagger_eng', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('sentiwordnet', quiet=True)

app = Flask(__name__)
CORS(app)  # Enable CORS for browser access

# ---------------------------------------------
# Initialize models and tools
# ---------------------------------------------
vader = SentimentIntensityAnalyzer()

# Global variables for neural network model and vectorizer
model = None
vectorizer = None
label_encoder = None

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

# ---------------------------------------------
# SentiWordNet helper functions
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
    """Compute a simple SentiWordNet sentiment score."""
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

        s = synsets[0]
        pos_scores.append(s.pos_score())
        neg_scores.append(s.neg_score())

    if not pos_scores and not neg_scores:
        return 0.0

    score = (sum(pos_scores) - sum(neg_scores)) / (len(pos_scores) + len(neg_scores))
    return score

# ---------------------------------------------
# Load or train neural network model
# ---------------------------------------------
def load_or_train_model():
    """Load pre-trained model or indicate it needs training."""
    global model, vectorizer, label_encoder
    
    # Check if saved model exists
    if os.path.exists('sentiment_model.keras') and \
       os.path.exists('tfidf_vectorizer.pkl') and \
       os.path.exists('label_encoder.pkl'):
        
        from tensorflow import keras
        
        model = keras.models.load_model('sentiment_model.keras')
        
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        
        with open('label_encoder.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        
        print("✅ Loaded pre-trained neural network model")
        return True
    else:
        print("⚠️ Neural network model not found. Run training script first.")
        return False

# ---------------------------------------------
# Sentiment analysis functions
# ---------------------------------------------
def vader_to_3class(score):
    """Convert VADER score to 3-class label."""
    if score >= 0.05:
        return "pos"
    elif score <= -0.05:
        return "neg"
    else:
        return "neutral"

def analyze_text(text: str) -> dict:
    """Analyze sentiment using all four methods."""
    
    # Clean text
    clean = clean_text(text)
    
    # VADER
    vader_scores = vader.polarity_scores(clean)
    vader_compound = vader_scores['compound']
    vader_label = vader_to_3class(vader_compound)
    
    # TextBlob
    tb = TextBlob(clean)
    tb_polarity = tb.sentiment.polarity
    tb_subjectivity = tb.sentiment.subjectivity
    tb_label = vader_to_3class(tb_polarity)
    
    # SentiWordNet
    swn_score = sentiwordnet_score(clean)
    swn_label = vader_to_3class(swn_score)
    
    # Neural Network (if available)
    neural_result = {
        "probabilities": {"negative": 0.33, "neutral": 0.34, "positive": 0.33},
        "label": "neutral",
        "confidence": 0.34,
        "available": False
    }
    
    if model is not None and vectorizer is not None:
        try:
            X = vectorizer.transform([clean])
            predictions = model.predict(X.toarray(), verbose=0)
            pred_probs = predictions[0]
            pred_label_idx = np.argmax(pred_probs)
            pred_label = label_encoder.classes_[pred_label_idx]
            
            neural_result = {
                "probabilities": {
                    "negative": float(pred_probs[0]),
                    "neutral": float(pred_probs[1]),
                    "positive": float(pred_probs[2])
                },
                "label": pred_label,
                "confidence": float(np.max(pred_probs)),
                "available": True
            }
        except Exception as e:
            print(f"Neural network prediction error: {e}")
    
    # Determine overall consensus
    labels = [vader_label, tb_label, swn_label, neural_result["label"]]
    overall = max(set(labels), key=labels.count)
    consensus = labels.count(overall)
    
    return {
        "vader": {
            "compound": float(vader_compound),
            "label": vader_label
        },
        "textblob": {
            "polarity": float(tb_polarity),
            "subjectivity": float(tb_subjectivity),
            "label": tb_label
        },
        "sentiwordnet": {
            "score": float(swn_score),
            "label": swn_label
        },
        "neural": neural_result,
        "overall": overall,
        "consensus": consensus
    }

# ---------------------------------------------
# API Endpoints
# ---------------------------------------------
@app.route('/analyze', methods=['POST'])
def analyze():
    """API endpoint to analyze sentiment."""
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({"error": "No text provided"}), 400
        
        text = data['text']
        
        if not text.strip():
            return jsonify({"error": "Empty text provided"}), 400
        
        results = analyze_text(text)
        return jsonify(results)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "models": {
            "vader": True,
            "textblob": True,
            "sentiwordnet": True,
            "neural_network": model is not None
        }
    })

# ---------------------------------------------
# Main
# ---------------------------------------------
if __name__ == '__main__':
    print("🚀 Starting Sentiment Analysis API...")
    print("📊 Loading models...")
    
    load_or_train_model()
    
    print("\n✅ API is ready!")
    print("🌐 Access at: http://localhost:5000")
    print("\nEndpoints:")
    print("  POST /analyze - Analyze sentiment")
    print("  GET  /health  - Check API health")
    
    app.run(debug=True, host='0.0.0.0', port=5000)