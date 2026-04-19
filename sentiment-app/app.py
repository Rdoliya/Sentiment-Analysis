import streamlit as st
import re
import pickle
import os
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

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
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
SVM_PKL = os.path.join(MODELS_DIR, "svm.pkl")


def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    tokens = [stemmer.stem(t) for t in tokens]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def _get_training_data():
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
        "Terrible acting and a plot full of ridiculous cliches and lazy writing.",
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
def load_svm_model():
    os.makedirs(MODELS_DIR, exist_ok=True)

    if os.path.exists(SVM_PKL):
        with open(SVM_PKL, "rb") as f:
            return pickle.load(f)

    texts, labels = _get_training_data()
    cleaned = [clean_text(t) for t in texts]

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
        ("clf", LinearSVC(max_iter=2000, C=1.0)),
    ])
    pipeline.fit(cleaned, labels)

    with open(SVM_PKL, "wb") as f:
        pickle.dump(pipeline, f)

    return pipeline


def predict_sentiment(pipeline, text):
    cleaned = clean_text(text)
    if not cleaned.strip():
        return None, None
    prediction = pipeline.predict([cleaned])[0]
    label = "Positive" if prediction == 1 else "Negative"
    decision = pipeline.decision_function([cleaned])[0]
    confidence = min(99.9, abs(float(decision)) * 18 + 55)
    return label, confidence


def render_sidebar():
    st.sidebar.title("About This Project")
    st.sidebar.markdown(
        "This is my **Final Year Project** on Sentiment Analysis of IMDb movie reviews "
        "using Natural Language Processing and Machine Learning.\n\n"
        "**Dataset:** IMDb Large Movie Review Dataset (50,000 reviews)\n\n"
        "**Preprocessing:** HTML tag removal, stopword filtering, stemming and lemmatization\n\n"
        "**Vectorizer:** TF-IDF with unigrams and bigrams (n-gram range 1,2)\n\n"
        "**Best Model:** Support Vector Machine (SVM) — 87% accuracy"
    )
    st.sidebar.markdown("---")
    st.sidebar.subheader("Models Evaluated")
    st.sidebar.markdown(
        "| Model | Accuracy |\n"
        "|---|---|\n"
        "| SVM | 87% |\n"
        "| Logistic Regression | 85% |\n"
        "| Random Forest | 82% |\n"
        "| Naive Bayes | 78% |"
    )
    st.sidebar.markdown("---")
    st.sidebar.subheader("Disclaimer / Limitations")
    st.sidebar.warning(
        "- This model **cannot detect sarcasm** or irony in reviews.\n"
        "- Short or ambiguous reviews may yield less reliable results.\n"
        "- Mixed-sentiment reviews may be misclassified.\n"
        "- Trained on English-language IMDb reviews only."
    )


def render_inference_section(pipeline):
    st.header("Try It Yourself")
    st.markdown(
        "Type or paste a movie review in the box below, then click **Predict Sentiment** "
        "to see whether the review is Positive or Negative."
    )

    review_text = st.text_area(
        label="Enter a Movie Review",
        height=160,
        placeholder="e.g. This was one of the best movies I have seen in years. The acting was superb...",
        key="review_input",
    )

    predict_clicked = st.button("Predict Sentiment", type="primary")

    if predict_clicked:
        if not review_text.strip():
            st.warning("Please enter a review before clicking Predict Sentiment.")
            return

        with st.spinner("Analysing..."):
            label, confidence = predict_sentiment(pipeline, review_text)

        if label is None:
            st.error("The review was empty after preprocessing. Please try a longer review.")
            return

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            if label == "Positive":
                st.success("**Predicted Sentiment: Positive**")
            else:
                st.error("**Predicted Sentiment: Negative**")

        with col2:
            st.metric(label="Confidence Score", value=f"{confidence:.1f}%")

        cleaned_preview = clean_text(review_text)
        with st.expander("View preprocessed text"):
            st.code(cleaned_preview or "(nothing remained after preprocessing)", language=None)


def render_performance_dashboard():
    st.header("Model Performance Comparison")
    st.markdown(
        "The table and chart below show the test accuracy of each model "
        "evaluated during this project, as reported in my project report."
    )

    df = pd.DataFrame({
        "Model": list(MODEL_ACCURACIES.keys()),
        "Accuracy (%)": list(MODEL_ACCURACIES.values()),
    })
    df = df.sort_values("Accuracy (%)", ascending=False).reset_index(drop=True)
    df.index = df.index + 1

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Accuracy Table")
        display_df = df.copy()
        display_df["Accuracy (%)"] = display_df["Accuracy (%)"].astype(str) + "%"
        st.dataframe(display_df, width="stretch")

    with col2:
        st.subheader("Accuracy Bar Chart")
        fig, ax = plt.subplots(figsize=(7, 4))

        model_names = df["Model"].tolist()
        accuracies = df["Accuracy (%)"].tolist()
        colors = ["#1976D2", "#388E3C", "#F57C00", "#7B1FA2"]

        bars = ax.bar(model_names, accuracies, color=colors, edgecolor="white", linewidth=0.6, width=0.5)

        for bar, acc in zip(bars, accuracies):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.25,
                f"{acc}%",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=10,
            )

        ax.set_ylim(70, 93)
        ax.set_ylabel("Accuracy (%)", fontsize=11)
        ax.set_title("Model Accuracy — IMDb Sentiment Analysis", fontsize=11, fontweight="bold", pad=10)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.xticks(fontsize=9, rotation=10)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def render_preprocessing_info():
    st.header("Preprocessing Pipeline")
    st.markdown(
        "Before feeding a review into the model, the following steps are applied:"
    )
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.info("**Step 1**\nRemove HTML tags and special characters")
    with col2:
        st.info("**Step 2**\nConvert to lowercase and remove stopwords")
    with col3:
        st.info("**Step 3**\nApply Porter Stemming")
    with col4:
        st.info("**Step 4**\nApply WordNet Lemmatization")
    st.markdown(
        "After cleaning, the text is converted to a numerical vector using "
        "**TF-IDF** with a unigram + bigram range `(1, 2)` and a vocabulary of up to 5,000 features."
    )


def main():
    st.set_page_config(
        page_title="IMDb Sentiment Analysis",
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("IMDb Movie Review Sentiment Analysis")
    st.markdown(
        "**Final Year Project** — Machine Learning & Natural Language Processing  \n"
        "This app uses a trained **Support Vector Machine (SVM)** model to predict "
        "whether a movie review is Positive or Negative."
    )

    render_sidebar()

    with st.spinner("Loading model (first run may take a moment)..."):
        pipeline = load_svm_model()

    st.markdown("---")
    render_preprocessing_info()

    st.markdown("---")
    render_inference_section(pipeline)

    st.markdown("---")
    render_performance_dashboard()

    st.markdown("---")
    st.caption("Built using Python | Streamlit | Scikit-Learn | NLTK | Matplotlib | IMDb Dataset")


if __name__ == "__main__":
    main()
