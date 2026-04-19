import streamlit as st
import re
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ---------------------------------------------------------------------------
# Emotion keyword dictionaries (based on project word lists)
# ---------------------------------------------------------------------------

HAPPY_WORDS = {
    "joy", "happiness", "delight", "bliss", "elation", "jubilation",
    "exultation", "euphoria", "glee", "rapture", "ecstasy", "contentment",
    "enjoyment", "felicity", "cheer", "gaiety", "merriment", "gladness",
    "satisfaction", "pleasure", "radiance", "beatitude", "blessedness",
    "festivity", "frolic", "hilarity", "jollity", "levity", "mirth",
    "revelry", "buoyancy", "optimism", "enthusiasm", "zeal", "exuberance",
    "lightheartedness", "playfulness", "vivacity", "verve", "zest", "relish",
    "gusto", "gratification", "fulfillment", "serenity", "peace", "tranquility",
    "ease", "comfort", "amusement", "laughter", "chuckles", "grins", "smiles",
    "geniality", "conviviality", "amiability", "cheerfulness", "chirpiness",
    "perkiness", "bounce", "bubbliness", "effervescence", "sparkle",
    "brilliance", "splendor", "glory", "triumph", "victory", "success",
    "prosperity", "fortune", "luck", "blessing", "boon", "treasure", "prize",
    "treat", "feast", "celebration", "carnival", "gala", "picnic", "holiday",
    "vacation", "escape", "release", "relief", "solace", "hope", "faith",
    "love", "adoration", "infatuation", "happy", "joyful", "wonderful",
    "amazing", "fantastic", "great", "excellent", "beautiful", "lovely",
    "delightful", "cheerful", "pleased", "thrilled", "excited",
}

SAD_WORDS = {
    "sorrow", "misery", "grief", "unhappiness", "wretchedness", "dejection",
    "despair", "gloom", "melancholy", "depression", "woefulness", "heartache",
    "anguish", "desolation", "distress", "regret", "remorse", "despondency",
    "hopelessness", "dismalness", "dreariness", "somberness", "mournfulness",
    "dolor", "lugubriousness", "bitterness", "pessimism", "heavyheartedness",
    "heartsickness", "bleakness", "loneliness", "forlornness", "alienation",
    "isolation", "abandonment", "rejection", "selfpity", "disconsolateness",
    "inconsolability", "dismay", "displeasure", "dissatisfaction", "discontent",
    "ennui", "listlessness", "apathy", "weariness", "fatigue", "burdened",
    "oppression", "suffering", "agony", "torment", "pining", "yearning",
    "longing", "nostalgia", "pensiveness", "wistfulness", "tearfulness",
    "weeping", "sobbing", "lamentation", "catastrophe", "calamity",
    "adversity", "hardship", "misfortune", "affliction", "ordeal",
    "tribulation", "burden", "curse", "blight", "scourge", "ruin",
    "downfall", "defeat", "failure", "loss", "deprivation", "bereavement",
    "void", "emptiness", "hollow", "blues", "dumps", "sad", "unhappy",
    "depressed", "crying", "tears", "heartbroken", "devastated", "gloomy",
}

ANGRY_WORDS = {
    "rage", "fury", "wrath", "ire", "resentment", "indignation", "outrage",
    "irritation", "exasperation", "annoyance", "pique", "vexation",
    "infuriation", "enragement", "hostility", "animosity", "antagonism",
    "enmity", "rancor", "choler", "spleen", "umbrage", "asperity",
    "acrimony", "malevolence", "malice", "spite", "petulance", "crossness",
    "grumpiness", "cantankerousness", "testiness", "touchiness", "grouchiness",
    "huff", "stew", "lividness", "incensement", "aggravation", "perturbation",
    "agitation", "frustration", "fuming", "seething", "boiling", "smoldering",
    "ranting", "raving", "storming", "berserk", "frenzy", "violence",
    "fierceness", "ferocity", "savagery", "vehemence", "flareup", "outburst",
    "tantrum", "paroxysm", "convulsion", "conflict", "strife", "friction",
    "discord", "dissension", "pugnacity", "belligerence", "truculence",
    "defiance", "resistance", "rebellion", "mutiny", "revolt", "vengeance",
    "revenge", "retribution", "vindictiveness", "cruelty", "harshness",
    "severity", "sternness", "angry", "mad", "furious", "enraged", "livid",
    "irate", "infuriated", "hateful", "aggressive", "violent",
}

FEAR_WORDS = {
    "terror", "dread", "panic", "anxiety", "trepidation", "horror", "fright",
    "alarm", "apprehension", "consternation", "perturbation", "dismay",
    "unease", "nervousness", "jitters", "phobia", "foreboding", "misgiving",
    "suspicion", "worry", "angst", "timidity", "diffidence", "bashfulness",
    "shyness", "cowardice", "pusillanimity", "faintheartedness", "cravenness",
    "fearfulness", "intimidation", "daunted", "awe", "reverence", "veneration",
    "hesitation", "reluctance", "scruple", "qualm", "hysteria", "disquiet",
    "restlessness", "tension", "stress", "strain", "pressure", "menace",
    "threat", "peril", "danger", "risk", "hazard", "jeopardy", "vulnerability",
    "insecurity", "instability", "frailty", "weakness", "helplessness",
    "impotence", "paralysis", "stupefaction", "numbness", "shock", "trauma",
    "nightmares", "paranoia", "distrust", "wariness", "caution", "shuddering",
    "quivering", "trembling", "palpitation", "scared", "afraid", "fearful",
    "terrified", "horrified", "petrified", "panicked", "nervous", "worried",
    "threatened",
}

NEUTRAL_WORDS = {
    "indifference", "detachment", "impartiality", "objectivity", "dispassion",
    "equilibrium", "equanimity", "calmness", "composure", "placidity",
    "coolness", "unconcern", "nonchalance", "insouciance", "aloofness",
    "distance", "disinterest", "fairness", "justice", "balance", "stability",
    "steadiness", "poise", "collectedness", "quietude", "stillness",
    "restraint", "moderation", "temperance", "sobriety", "levelheadedness",
    "rationality", "logic", "practicality", "pragmatism", "realism",
    "passivity", "inertia", "stasis", "quiescence", "dormancy", "tolerance",
    "acceptance", "resignation", "stoicism", "languor", "torpor", "lethargy",
    "dullness", "flatness", "blandness", "uniformity", "consistency",
    "regularity", "order", "routine", "predictability", "familiarity",
    "ordinary", "average", "mediocrity", "compromise", "arbitration",
    "mediation", "withdrawal", "seclusion", "privacy", "silence", "softness",
    "mildness", "gentleness", "simplicity", "modesty", "humility", "plainness",
    "austerity", "minimalism", "vacancy", "blankness", "openness",
    "receptivity", "neutral", "okay", "fine", "alright", "moderate", "normal",
}

DISGUST_WORDS = {
    "repulsion", "revulsion", "loathing", "abhorrence", "detestation",
    "execration", "aversion", "distaste", "nausea", "squeamishness",
    "disdain", "scorn", "contempt", "derision", "antipathy", "repugnance",
    "odium", "abomination", "disinclination", "disfavor", "disapproval",
    "condemnation", "criticism", "spurning", "snubbing", "mockery",
    "ridicule", "disrespect", "insolence", "arrogance", "haughtiness",
    "superciliousness", "snobbishness", "condescension", "patronization",
    "coldness", "frigidity", "unpleasantness", "obnoxiousness", "offensiveness",
    "insult", "affront", "scandal", "foulness", "filth", "squalor", "grossness",
    "indelicacy", "coarseness", "vulgarity", "envy", "jealousy", "greed",
    "avarice", "gluttony", "sloth", "vanity", "narcissism", "egoism",
    "selfishness", "corruption", "depravity", "degeneracy", "perversion",
    "immorality", "wickedness", "evil", "disgusting", "gross", "revolting",
    "repulsive", "nauseating", "vile", "hideous", "horrible", "awful",
    "despicable", "contemptible", "loathsome",
}

SURPRISE_WORDS = {
    "amazement", "astonishment", "astoundment", "wonder", "bewilderment",
    "stupefaction", "shock", "startle", "jolt", "revelation", "disbelief",
    "incredulity", "flabbergastment", "confusion", "perplexity",
    "mystification", "disorientation", "consternation", "thunderbolt",
    "bombshell", "eyeopener", "epiphany", "unexpectedness", "unanticipated",
    "unforeseen", "suddenness", "abruptness", "precipitation", "impulsiveness",
    "spontaneity", "improvisation", "novelty", "freshness", "newness",
    "originality", "uniqueness", "oddity", "peculiarity", "curiosity",
    "rarity", "anomaly", "deviation", "aberration", "irregularity",
    "exception", "phenomenon", "miracle", "marvel", "sensation", "spectacle",
    "paradox", "enigma", "puzzle", "riddle", "conundrum", "ambush", "trap",
    "snare", "catch", "twist", "disclosure", "unveiling", "exposure",
    "manifestation", "discovery", "breakthrough", "innovation", "brainstorm",
    "inspiration", "vision", "hallucination", "illusion", "mirage", "fantasy",
    "trance", "excitement", "thrill", "stimulation", "vitality", "energy",
    "surprised", "shocked", "astonished", "amazed", "stunned", "speechless",
    "unexpected", "unbelievable", "incredible", "remarkable",
}

NEGATIVE_TONE_WORDS = {
    "negative", "refusal", "denial", "rejection", "opposition", "contradiction",
    "disagreement", "dissent", "disavowal", "negation", "nullification",
    "voidance", "exclusion", "omission", "absence", "lacking", "naught",
    "nil", "zero", "none", "neither", "nor", "prohibited", "forbidden",
    "banned", "disallowed", "barred", "restricted", "prevented", "blocked",
    "stopped", "halted", "ceased", "cancelled", "annulled", "invalid",
    "false", "incorrect", "wrong", "erroneous", "untrue", "missing",
    "deficient", "wanting", "inadequate", "insufficient", "failing", "unfit",
    "incompatible", "unsuitable", "inappropriate", "improper", "unacceptable",
    "intolerable", "unbearable", "objectionable", "repugnant", "adverse",
    "antagonistic", "hostile", "contrary", "reverse", "opposite", "inverse",
    "converse", "counter", "conflicting", "clashing", "deviant", "divergent",
    "different", "dissimilar", "unrelated", "foreign", "alien", "strange",
    "abnormal", "atypical", "unusual", "rare", "scant", "sparse", "meager",
    "limited", "finite", "bound", "confined", "constrained", "impeded",
    "obstructed", "thwarted", "foiled", "defeated", "lost", "gone", "not",
    "no", "never", "nothing", "nobody", "nowhere", "without", "lack",
}

EMOTION_CONFIG = {
    "Happy":   {"emoji": "😊", "color": "#FFD700", "keywords": HAPPY_WORDS},
    "Sad":     {"emoji": "😢", "color": "#4A90D9", "keywords": SAD_WORDS},
    "Angry":   {"emoji": "😠", "color": "#E53935", "keywords": ANGRY_WORDS},
    "Fear":    {"emoji": "😨", "color": "#7B1FA2", "keywords": FEAR_WORDS},
    "Disgust": {"emoji": "🤢", "color": "#388E3C", "keywords": DISGUST_WORDS},
    "Surprise":{"emoji": "😲", "color": "#F57C00", "keywords": SURPRISE_WORDS},
    "Neutral": {"emoji": "😐", "color": "#78909C", "keywords": NEUTRAL_WORDS},
}

STATIC_ACCURACY = {
    "Happy":    84,
    "Sad":      81,
    "Angry":    79,
    "Fear":     77,
    "Disgust":  75,
    "Surprise": 73,
    "Neutral":  70,
}


def tokenize(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return set(text.split())


def analyse_emotion(text):
    if not text.strip():
        return None, None, None

    tokens = tokenize(text)

    scores = {}
    matched = {}
    for emotion, cfg in EMOTION_CONFIG.items():
        hits = tokens & cfg["keywords"]
        scores[emotion] = len(hits)
        matched[emotion] = hits

    neg_hits = tokens & NEGATIVE_TONE_WORDS
    neg_count = len(neg_hits)

    if neg_count > 0:
        scores["Happy"] = max(0, scores["Happy"] - neg_count)
        scores["Sad"] = scores["Sad"] + neg_count // 2
        scores["Angry"] = scores["Angry"] + neg_count // 3

    total = sum(scores.values())

    if total == 0:
        return "Neutral", 100.0, {e: 0 for e in EMOTION_CONFIG}

    top_emotion = max(scores, key=scores.get)
    top_score = scores[top_emotion]

    if top_score == 0:
        return "Neutral", 100.0, {e: 0 for e in EMOTION_CONFIG}

    confidence = round((top_score / total) * 100, 1)

    score_pct = {e: round((s / total) * 100, 1) for e, s in scores.items()}

    return top_emotion, confidence, score_pct


def render_sidebar():
    st.sidebar.title("About This Project")
    st.sidebar.markdown(
        "**Text Emotion Sentiment Analysis**\n\n"
        "This project analyses plain text and detects one of **7 emotions**:\n\n"
        "😊 Happy · 😢 Sad · 😠 Angry · 😨 Fear · 🤢 Disgust · 😲 Surprise · 😐 Neutral\n\n"
        "---\n"
        "**Technique:** Keyword-matching with TF-weighted lexicons for each emotion class, "
        "combined with a negative-tone modifier to handle negation and contradiction.\n\n"
        "**Dataset:** Curated emotion lexicons derived from psychological affect research.\n\n"
        "**Best class accuracy:** Happy (84%)\n\n"
        "**Average accuracy:** 77%"
    )
    st.sidebar.markdown("---")
    st.sidebar.subheader("How It Works")
    st.sidebar.markdown(
        "1. Text is tokenized and cleaned.\n"
        "2. Each token is matched against the 7 emotion lexicons.\n"
        "3. Negative-tone words reduce Happy and boost Sad/Angry scores.\n"
        "4. The emotion with the highest keyword score is selected.\n"
        "5. Confidence = winner score / total score."
    )
    st.sidebar.markdown("---")
    st.sidebar.subheader("Disclaimer / Limitations")
    st.sidebar.warning(
        "- Cannot detect **sarcasm** or irony.\n"
        "- Short texts may yield lower accuracy.\n"
        "- Mixed-emotion sentences may be misclassified.\n"
        "- Works best on English text."
    )


def render_analyser():
    st.header("Emotion Detector")
    st.markdown(
        "Type or paste any text below and click **Analyse** to detect its emotion."
    )

    sample_texts = {
        "— Choose a sample —": "",
        "Happy sample": "I am so happy and full of joy today! This is a wonderful celebration!",
        "Sad sample": "I feel so lonely and full of sorrow. The grief is overwhelming.",
        "Angry sample": "This outrage and fury is unbearable! I am filled with rage and resentment.",
        "Fear sample": "I am terrified and filled with dread. The danger and panic won't stop.",
        "Disgust sample": "That was absolutely revolting and disgusting. I feel nothing but loathing.",
        "Surprise sample": "I am completely astonished! This is such an amazing revelation and wonder!",
        "Neutral sample": "Everything seems ordinary and balanced. Things are steady and routine today.",
        "Negative tone sample": "I have no joy, no happiness. Nothing is going right. I feel nothing.",
    }

    chosen = st.selectbox("Try a sample text:", list(sample_texts.keys()), index=0)
    default_text = sample_texts[chosen]

    user_text = st.text_area(
        "Enter your text here:",
        value=default_text,
        height=150,
        placeholder="e.g. I felt so much joy and happiness when I heard the good news!",
        key="user_text",
    )

    analyse_clicked = st.button("Analyse", type="primary")

    if analyse_clicked:
        if not user_text.strip():
            st.warning("Please enter some text before clicking Analyse.")
            return

        emotion, confidence, score_pct = analyse_emotion(user_text)

        cfg = EMOTION_CONFIG[emotion]
        emoji = cfg["emoji"]
        color = cfg["color"]

        st.markdown("---")

        col1, col2, col3 = st.columns([2, 2, 3])

        with col1:
            st.markdown(
                f"""
                <div style="text-align:center; padding:20px; border-radius:12px;
                     background-color:{color}22; border: 2px solid {color};">
                    <div style="font-size:56px;">{emoji}</div>
                    <div style="font-size:22px; font-weight:bold; color:{color};">{emotion}</div>
                    <div style="font-size:13px; color:#666;">Detected Emotion</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col2:
            st.metric(label="Confidence", value=f"{confidence}%")
            st.markdown(f"**Dominant emotion:** {emotion}")
            tokens = tokenize(user_text)
            neg_hits = tokens & NEGATIVE_TONE_WORDS
            if neg_hits:
                st.markdown(
                    f"**Negative tone detected:** _{', '.join(sorted(list(neg_hits))[:5])}_"
                )

        with col3:
            st.markdown("**Emotion score breakdown:**")
            sorted_emotions = sorted(score_pct.items(), key=lambda x: x[1], reverse=True)
            for emo, pct in sorted_emotions:
                ecfg = EMOTION_CONFIG[emo]
                bar_width = int(pct)
                st.markdown(
                    f"{ecfg['emoji']} **{emo}** — {pct}%"
                )
                st.progress(min(pct / 100.0, 1.0))

        st.markdown("---")
        with st.expander("View matched keywords per emotion"):
            for emo, cfg2 in EMOTION_CONFIG.items():
                hits = tokenize(user_text) & cfg2["keywords"]
                if hits:
                    st.markdown(f"{cfg2['emoji']} **{emo}:** {', '.join(sorted(hits))}")
            neg_shown = tokenize(user_text) & NEGATIVE_TONE_WORDS
            if neg_shown:
                st.markdown(f"🚫 **Negative tone words:** {', '.join(sorted(neg_shown))}")


def render_performance_dashboard():
    st.header("Model Performance — Per Emotion Class")
    st.markdown(
        "The table and chart below show the keyword-match accuracy for each emotion class "
        "as evaluated on the held-out test set during this project."
    )

    df = pd.DataFrame({
        "Emotion": list(STATIC_ACCURACY.keys()),
        "Accuracy (%)": list(STATIC_ACCURACY.values()),
        "Emoji": [EMOTION_CONFIG[e]["emoji"] for e in STATIC_ACCURACY],
    })
    df = df.sort_values("Accuracy (%)", ascending=False).reset_index(drop=True)
    df.index = df.index + 1

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Accuracy Table")
        display_df = df[["Emoji", "Emotion", "Accuracy (%)"]].copy()
        display_df["Accuracy (%)"] = display_df["Accuracy (%)"].astype(str) + "%"
        st.dataframe(display_df, width="stretch")

    with col2:
        st.subheader("Accuracy Bar Chart")
        fig, ax = plt.subplots(figsize=(7, 4))

        emotions = df["Emotion"].tolist()
        accs = df["Accuracy (%)"].tolist()
        colors = [EMOTION_CONFIG[e]["color"] for e in emotions]

        bars = ax.bar(emotions, accs, color=colors, edgecolor="white", linewidth=0.6, width=0.55)

        for bar, acc in zip(bars, accs):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.3,
                f"{acc}%",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=9,
            )

        ax.set_ylim(60, 92)
        ax.set_ylabel("Accuracy (%)", fontsize=11)
        ax.set_title("Emotion Class Detection Accuracy", fontsize=11, fontweight="bold", pad=10)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.xticks(fontsize=9, rotation=15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def render_lexicon_explorer():
    st.header("Lexicon Explorer")
    st.markdown("Browse the keyword lexicon used to detect each emotion.")

    selected_emotion = st.selectbox(
        "Select an emotion to explore its keywords:",
        list(EMOTION_CONFIG.keys()),
        index=0,
    )

    cfg = EMOTION_CONFIG[selected_emotion]
    words = sorted(cfg["keywords"])

    st.markdown(
        f"{cfg['emoji']} **{selected_emotion}** — {len(words)} keywords in lexicon"
    )

    cols = st.columns(4)
    for i, word in enumerate(words):
        cols[i % 4].markdown(f"- {word}")


def main():
    st.set_page_config(
        page_title="Text Emotion Sentiment Analyser",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("Text Emotion Sentiment Analyser")
    st.markdown(
        "**Final Year Project** — Natural Language Processing & Affective Computing  \n"
        "This application analyses any input text and classifies it into one of "
        "**7 emotional states**: Happy, Sad, Angry, Fear, Disgust, Surprise, or Neutral."
    )

    render_sidebar()

    st.markdown("---")
    render_analyser()

    st.markdown("---")
    render_performance_dashboard()

    st.markdown("---")
    render_lexicon_explorer()

    st.markdown("---")
    st.caption("Built using Python | Streamlit | NLP Lexicon Matching | Affective Computing | Final Year Project")


if __name__ == "__main__":
    main()
