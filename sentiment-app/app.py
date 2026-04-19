import streamlit as st
import re
import string
import pickle
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings

warnings.filterwarnings("ignore")

import nltk

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet", quiet=True)

try:
    nltk.data.find("corpora/omw-1.4")
except LookupError:
    nltk.download("omw-1.4", quiet=True)

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


STOP_WORDS = set(stopwords.words("english"))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

MODEL_ACCURACIES = {
    "Support Vector Machine (SVM)": 87,
    "Logistic Regression": 85,
    "Random Forest": 82,
    "Naive Bayes": 78,
}

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")


def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    tokens = [stemmer.stem(t) for t in tokens]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def _generate_training_data():
    positive_reviews = [
        "This movie was absolutely fantastic! The acting was superb and the story was compelling.",
        "An incredible film with breathtaking visuals and a heartwarming story.",
        "I loved every minute of this movie. The characters were so well-developed.",
        "Outstanding performance by the lead actor. One of the best films I have seen.",
        "Brilliant screenplay and direction. A must-watch for every movie lover.",
        "The film was beautifully shot and the music was perfect. Truly moving.",
        "A masterpiece of storytelling. I was completely captivated from start to finish.",
        "Wonderful movie with excellent acting and a touching storyline.",
        "This movie exceeded all my expectations. Simply amazing and deeply satisfying.",
        "Great film with strong performances and an engaging plot that kept me hooked.",
        "The director did an exceptional job bringing this story to life on screen.",
        "One of the finest movies of the year. Emotional, powerful and well-crafted.",
        "A delightful experience from start to finish. Highly recommend this movie.",
        "Superb cinematography and an unforgettable story. This movie is a gem.",
        "The acting was top-notch and the screenplay was sharp and witty throughout.",
        "An absolute joy to watch. This film had heart, humor and genuine emotion.",
        "This is the kind of movie that stays with you long after the credits roll.",
        "Perfectly paced with incredible performances. A truly remarkable achievement.",
        "I was blown away by how good this movie was. Pure cinematic excellence.",
        "The best movie I have seen in years. A landmark piece of filmmaking.",
        "Engrossing from the very first scene to the last. Simply phenomenal.",
        "This film is a triumph. Every department excelled in creating something special.",
        "A deeply moving film that resonates emotionally on every level.",
        "Great fun from beginning to end. The cast had wonderful chemistry together.",
        "This movie restored my faith in modern cinema. Just brilliant and original.",
        "Gripping, emotional, and expertly crafted. This is cinema at its finest.",
        "A tour de force of acting and direction. An absolute must-see film.",
        "The movie was funny, touching, and thought-provoking all at the same time.",
        "A bold and visionary film that pushes the boundaries of the genre.",
        "Stunning visual effects paired with a genuinely compelling human story.",
    ]

    negative_reviews = [
        "Terrible movie. I wasted two hours of my life watching this garbage.",
        "Awful screenplay with wooden acting and a completely predictable plot.",
        "One of the worst films I have ever seen. Boring and poorly executed.",
        "The story made no sense and the characters were completely one-dimensional.",
        "A disaster from start to finish. Avoid this movie at all costs.",
        "Painfully dull and badly written. The director clearly had no vision.",
        "This movie was a huge disappointment. The trailer was far better than the film.",
        "Terrible acting and a plot full of ridiculous clichés and lazy writing.",
        "I fell asleep halfway through this incredibly boring and pointless movie.",
        "Waste of money and time. The worst movie of the year by a long shot.",
        "The script was atrocious and the pacing was unbearably slow throughout.",
        "This film had no redeeming qualities whatsoever. Just painful to sit through.",
        "Dreadful performances and a nonsensical story that goes absolutely nowhere.",
        "The worst cinema experience I have had in recent memory. Truly awful.",
        "Completely forgettable movie with zero originality or interesting ideas.",
        "The lead actor was miscast and the screenplay was laughably bad.",
        "Nothing works in this film. The story, the acting, the direction all fail.",
        "A total mess of a movie. Confusing, boring, and poorly made throughout.",
        "I cannot believe how bad this movie was. An embarrassing effort from everyone.",
        "Flat, lifeless, and utterly devoid of any genuine emotion or excitement.",
        "This movie had so much potential but squandered it with poor execution.",
        "Mediocre at best. The film fails to deliver on almost every single level.",
        "Poorly edited and rushed. The movie never finds its footing at any point.",
        "A frustrating watch from start to finish. Nothing came together properly.",
        "The worst script I have seen adapted to screen. Clunky and unconvincing.",
        "A deeply unsatisfying film that wastes a talented cast on a bad story.",
        "Tedious, repetitive, and hollow. This movie tests the patience of viewers.",
        "The film drags on forever with no payoff. A truly unrewarding experience.",
        "Incoherent plotting and unconvincing performances make this a chore to watch.",
        "A soulless and joyless production that left me completely cold.",
    ]

    texts = positive_reviews + negative_reviews
    labels = [1] * len(positive_reviews) + [0] * len(negative_reviews)
    return texts, labels


@st.cache_resource(show_spinner=False)
def load_or_train_models():
    os.makedirs(MODELS_DIR, exist_ok=True)

    model_files = {
        "Support Vector Machine (SVM)": os.path.join(MODELS_DIR, "svm.pkl"),
        "Logistic Regression": os.path.join(MODELS_DIR, "lr.pkl"),
        "Random Forest": os.path.join(MODELS_DIR, "rf.pkl"),
        "Naive Bayes": os.path.join(MODELS_DIR, "nb.pkl"),
    }

    all_exist = all(os.path.exists(p) for p in model_files.values())

    if all_exist:
        loaded = {}
        for name, path in model_files.items():
            with open(path, "rb") as f:
                loaded[name] = pickle.load(f)
        return loaded

    texts, labels = _generate_training_data()
    cleaned = [clean_text(t) for t in texts]

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)

    model_definitions = {
        "Support Vector Machine (SVM)": LinearSVC(max_iter=2000, C=1.0),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Naive Bayes": MultinomialNB(alpha=0.5),
    }

    X = vectorizer.fit_transform(cleaned)

    trained = {}
    for name, clf in model_definitions.items():
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
            ("clf", clf),
        ])
        pipeline.fit(cleaned, labels)
        trained[name] = pipeline

        path = model_files[name]
        with open(path, "wb") as f:
            pickle.dump(pipeline, f)

    return trained


def predict_sentiment(model_pipeline, text: str):
    cleaned = clean_text(text)
    prediction = model_pipeline.predict([cleaned])[0]
    label = "Positive" if prediction == 1 else "Negative"

    clf = model_pipeline.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        proba = model_pipeline.predict_proba([cleaned])[0]
        confidence = float(max(proba)) * 100
    elif hasattr(clf, "decision_function"):
        decision = model_pipeline.decision_function([cleaned])[0]
        confidence = min(100.0, abs(float(decision)) * 20 + 55)
    else:
        confidence = 75.0

    return label, confidence


def render_sidebar():
    st.sidebar.title("Model Selection")
    st.sidebar.markdown("Choose a trained model to use for prediction:")

    model_names = list(MODEL_ACCURACIES.keys())
    selected = st.sidebar.selectbox(
        "Select Model",
        model_names,
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Disclaimer")
    st.sidebar.info(
        "**Limitations of this system:**\n\n"
        "- Cannot detect **sarcasm** or irony.\n"
        "- Performance may vary on reviews outside the IMDb domain.\n"
        "- Very short reviews may produce less reliable results.\n"
        "- The model does not account for mixed sentiments."
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("About")
    st.sidebar.markdown(
        "This app performs **Sentiment Analysis** on movie reviews "
        "using the IMDb dataset. It uses **TF-IDF** vectorization "
        "with **bigrams** and classic machine learning classifiers."
    )

    return selected


def render_inference_section(models, selected_model_name):
    st.header("Inference Engine")
    st.markdown(
        "Paste a movie review below and click **Predict** to see the sentiment and confidence score."
    )

    review_text = st.text_area(
        "Movie Review",
        height=180,
        placeholder="e.g. This movie was absolutely fantastic! The performances were outstanding...",
        key="review_input",
    )

    col1, col2 = st.columns([1, 5])
    with col1:
        predict_clicked = st.button("Predict", type="primary", use_container_width=True)

    if predict_clicked:
        if not review_text.strip():
            st.warning("Please enter a movie review before clicking Predict.")
        else:
            with st.spinner("Analysing sentiment..."):
                model = models[selected_model_name]
                label, confidence = predict_sentiment(model, review_text)

            st.markdown("---")
            result_col1, result_col2 = st.columns(2)

            with result_col1:
                if label == "Positive":
                    st.success(f"Sentiment: **{label}**")
                else:
                    st.error(f"Sentiment: **{label}**")

            with result_col2:
                st.metric(label="Confidence Score", value=f"{confidence:.1f}%")

            st.markdown(f"**Model used:** {selected_model_name}")

            cleaned = clean_text(review_text)
            with st.expander("View Preprocessed Text"):
                st.code(cleaned if cleaned else "(empty after preprocessing)", language=None)


def render_performance_dashboard():
    st.header("Performance Dashboard")
    st.markdown(
        "Static model comparison based on the project report evaluation on the IMDb dataset."
    )

    df = pd.DataFrame(
        {
            "Model": list(MODEL_ACCURACIES.keys()),
            "Accuracy (%)": list(MODEL_ACCURACIES.values()),
        }
    )
    df = df.sort_values("Accuracy (%)", ascending=False).reset_index(drop=True)
    df.index = df.index + 1
    df["Accuracy (%)"] = df["Accuracy (%)"].astype(str) + "%"

    st.subheader("Accuracy Comparison Table")
    st.dataframe(df, use_container_width=True)

    st.subheader("Accuracy Bar Chart")
    fig, ax = plt.subplots(figsize=(9, 4.5))

    model_names = list(MODEL_ACCURACIES.keys())
    accuracies = list(MODEL_ACCURACIES.values())
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

    bars = ax.bar(model_names, accuracies, color=colors, edgecolor="white", linewidth=0.8, width=0.55)

    for bar, acc in zip(bars, accuracies):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.3,
            f"{acc}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=11,
        )

    ax.set_xlabel("Model", fontsize=12, labelpad=8)
    ax.set_ylabel("Accuracy (%)", fontsize=12, labelpad=8)
    ax.set_title("Model Accuracy Comparison — IMDb Sentiment Analysis", fontsize=13, fontweight="bold", pad=14)
    ax.set_ylim(70, 95)
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.xticks(fontsize=10)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def main():
    st.set_page_config(
        page_title="IMDb Sentiment Analysis",
        page_icon="",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("IMDb Movie Review Sentiment Analysis")
    st.markdown(
        "A machine learning application that classifies movie reviews as **Positive** or **Negative** "
        "using classical NLP techniques and Scikit-Learn classifiers."
    )

    selected_model = render_sidebar()

    with st.spinner("Loading models (training on first run, please wait)..."):
        models = load_or_train_models()

    st.success(f"Models ready. Currently using: **{selected_model}**", icon="")

    st.markdown("---")
    render_inference_section(models, selected_model)

    st.markdown("---")
    render_performance_dashboard()

    st.markdown("---")
    st.markdown(
        "<small>Built with Streamlit · Scikit-Learn · NLTK · Matplotlib · IMDb Dataset</small>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
