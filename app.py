from flask import Flask, request, jsonify
from flask_cors import CORS

import joblib
import re
import nltk
import warnings

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

warnings.filterwarnings('ignore')

# =========================
# DOWNLOAD NLTK
# =========================

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# =========================
# LOAD FILES
# =========================

model = joblib.load("sentiment_model.pkl")

label_encoder = joblib.load("label_encoder.pkl")

# =========================
# FLASK APP
# =========================

app = Flask(__name__)

CORS(app)

# =========================
# STOPWORDS + LEMMATIZER
# =========================

STOPWORDS = set(stopwords.words('english'))

lemmatizer = WordNetLemmatizer()

# =========================
# CLEAN TEXT
# =========================

def clean_text(text):

    text = str(text)

    text = re.sub(r"http\S+|www\S+", "", text)

    text = re.sub(r"@\w+|#\w+", "", text)

    text = re.sub(r"<.*?>", "", text)

    text = re.sub(r"[^a-zA-Z!?']", " ", text)

    text = text.lower()

    tokens = text.split()

    tokens = [
        t for t in tokens
        if t not in STOPWORDS and len(t) > 2
    ]

    tokens = [
        lemmatizer.lemmatize(t)
        for t in tokens
    ]

    return " ".join(tokens)

# =========================
# HOME ROUTE
# =========================

@app.route('/')

def home():

    return "Backend Running Successfully"

# =========================
# PREDICT ROUTE
# =========================

@app.route('/predict', methods=['POST'])

def predict():

    try:

        data = request.get_json()

        text = data['text']

        cleaned = clean_text(text)

        # =========================
        # PREDICTION
        # =========================

        prediction = model.predict([cleaned])[0]

        sentiment = label_encoder.inverse_transform(
            [prediction]
        )[0]

        # =========================
        # CONFIDENCE SCORES
        # =========================

        decision_scores = model.decision_function(
            [cleaned]
        )[0]

        exp_scores = []

        for score in decision_scores:

            exp_scores.append(pow(2.718, score))

        total = sum(exp_scores)

        probabilities = []

        for score in exp_scores:

            probabilities.append(score / total)

        labels = label_encoder.classes_

        scores = {}

        for label, prob in zip(labels, probabilities):

            scores[label] = round(
                float(prob * 100),
                2
            )

        return jsonify({

            "sentiment": sentiment,

            "scores": scores
        })

    except Exception as e:

        return jsonify({

            "error": str(e)

        })

# =========================
# RUN APP
# =========================

if __name__ == '__main__':

    app.run(debug=True)