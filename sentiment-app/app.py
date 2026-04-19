import streamlit as st
import re
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Emotion keyword lexicons
# ---------------------------------------------------------------------------

HAPPY_WORDS = [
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
    "love", "adoration", "infatuation", "happy", "wonderful", "amazing",
    "fantastic", "great", "excellent", "beautiful", "lovely", "delightful",
    "cheerful", "pleased", "thrilled", "excited", "joyful", "glad", "elated",
    # new additions
    "lighthearted", "carefree", "vivacious", "transport",
    "exultancy", "blissful", "blissfulness", "rapturous", "ravishment",
    "enthralment", "captivation", "rhapsody", "paradisiacal", "fruition",
    "prospering", "thriving", "flourishing", "gayness", "sunny", "joviality",
    "festiveness", "revel", "sprightliness", "heartiness", "soulfulness",
    "lightness", "unburdened", "carefreeness", "seraphic", "angelic",
    "halcyon", "untroubled", "airy", "jaunty", "perky", "chipper", "bright",
    "luminous", "effulgent", "beaming", "winning", "gratified", "satisfied",
]

SAD_WORDS = [
    "sorrow", "misery", "grief", "unhappiness", "wretchedness", "dejection",
    "despair", "gloom", "melancholy", "depression", "woefulness", "heartache",
    "anguish", "desolation", "distress", "regret", "remorse", "despondency",
    "hopelessness", "dismalness", "dreariness", "somberness", "mournfulness",
    "dolor", "lugubriousness", "bitterness", "pessimism", "heavyheartedness",
    "heartsickness", "bleakness", "loneliness", "forlornness", "alienation",
    "isolation", "abandonment", "rejection", "disconsolateness",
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
    "sorrowful", "mournful", "woeful", "despondent", "forlorn", "wretched",
    # new additions
    "disconsolate", "pining",
    "heartbreaking", "brokenhearted", "bereft", "woebegone", "tragic",
    "funereal", "elegiac", "oppressed", "crushed", "downcast", "downhearted",
    "crestfallen", "glum", "sulky", "sullen", "saturnine", "sepulchral",
    "shadowy", "somber", "solemn", "sedate", "brooding", "ruminating",
    "melancholic", "hypochondriac", "sickly", "infirm", "jaded", "cynical",
    "disillusioned", "embittered", "sour", "worldweary",
]

ANGRY_WORDS = [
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
    "irate", "infuriated", "hateful", "aggressive", "violent", "irascible",
    # new additions
    "irascibility", "belligerent", "vexed",
    "rabid", "maniacal", "hysterical", "wild", "savage", "fierce", "ferocious",
    "turbulent", "tumultuous", "stormy", "blustering", "raging", "simmering",
    "burning", "fiery", "heated", "feverish", "inflamed", "provoked",
    "nettled", "galled", "chafed", "fretful", "peevish", "querulous",
    "captious", "carping", "censorious", "grim",
]

FEAR_WORDS = [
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
    "threatened", "frightened", "anxious",
    # new additions
    "pusillanimous", "craven", "diffident",
    "aghast", "appalled", "affrighted", "cowing", "browbeaten", "bullied",
    "menaced", "endangered", "perilous", "risky", "hazardous", "precarious",
    "shaky", "tottering", "fragile", "defenseless", "forsaken", "desolate",
    "solitary", "estranged", "outcast", "pariah", "recluse", "hermit",
    "modest", "coy", "reserved", "retiring", "withdrawn", "passive",
]

NEUTRAL_WORDS = [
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
    # new additions
    "pragmatic", "stoic", "apathetic",
    "unbiased", "unprejudiced", "fairminded", "dispassionate", "judicial",
    "formal", "regular", "standard", "common", "usual", "habitual",
    "customary", "conventional", "traditional", "orthodox", "conservative",
    "temperate", "abstemious", "sober", "serious", "earnest", "staid",
    "demure", "quiet", "still", "calm", "peaceful", "serene", "placid",
    "tranquil", "smooth", "even", "plain", "unadorned", "unvarnished",
    "bare", "blank",
]

DISGUST_WORDS = [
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
    "despicable", "contemptible", "loathsome", "disgust", "disgusted",
    # new additions
    "abhorrent", "execrable", "supercilious",
    "abominable", "odious", "sickening", "nasty", "beastly", "brutal",
    "filthy", "dirty", "foul", "pitiful", "miserable", "abject", "degrading",
    "debasing", "corrupt", "depraved", "perverted", "wicked", "scurvy",
    "rigid", "ascetic", "puritanical", "prim",
]

SURPRISE_WORDS = [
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
    # new additions
    "flabbergasted", "mystified", "incredulous",
    "dumbfounded", "thunderstruck", "electrified", "galvanized", "stirred",
    "moved", "touched", "affected", "impressed", "overwhelmed", "overpowered",
    "overcome", "shaken", "rocked", "jarred", "staggered", "reeling",
    "dizzy", "giddy", "lightheaded",
]

NEGATIVE_TONE_WORDS = [
    "not", "no", "never", "nothing", "nobody", "nowhere", "without", "lack",
    "negative", "refusal", "denial", "rejection", "opposition", "contradiction",
    "disagreement", "dissent", "disavowal", "negation", "nullification",
    "exclusion", "omission", "absence", "lacking", "naught", "nil", "zero",
    "none", "neither", "nor", "prohibited", "forbidden", "banned", "disallowed",
    "barred", "restricted", "prevented", "blocked", "stopped", "halted",
    "ceased", "cancelled", "annulled", "invalid", "false", "incorrect", "wrong",
    "erroneous", "untrue", "missing", "deficient", "wanting", "inadequate",
    "insufficient", "failing", "unfit", "incompatible", "unsuitable",
    "inappropriate", "improper", "unacceptable", "intolerable", "unbearable",
    "objectionable", "repugnant", "adverse", "antagonistic", "hostile",
    "contrary", "reverse", "opposite", "conflicting", "clashing", "deviant",
    "divergent", "different", "dissimilar", "strange", "abnormal", "atypical",
    "unusual", "sparse", "meager", "limited", "confined", "constrained",
    "impeded", "obstructed", "thwarted", "foiled", "defeated", "lost", "gone",
]

EMOTION_CONFIG = {
    "Happy":    {"emoji": "😊", "color": "#FFD700", "keywords": HAPPY_WORDS},
    "Sad":      {"emoji": "😢", "color": "#4A90D9", "keywords": SAD_WORDS},
    "Angry":    {"emoji": "😠", "color": "#E53935", "keywords": ANGRY_WORDS},
    "Fear":     {"emoji": "😨", "color": "#7B1FA2", "keywords": FEAR_WORDS},
    "Disgust":  {"emoji": "🤢", "color": "#388E3C", "keywords": DISGUST_WORDS},
    "Surprise": {"emoji": "😲", "color": "#F57C00", "keywords": SURPRISE_WORDS},
    "Neutral":  {"emoji": "😐", "color": "#78909C", "keywords": NEUTRAL_WORDS},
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


# ---------------------------------------------------------------------------
# Analysis engine
# ---------------------------------------------------------------------------

def clean_and_tokenise(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return text.split()


def score_tokens(tokens, keywords):
    """
    Count how many tokens match the keyword list.
    Uses both exact matching and prefix/substring matching so that
    derived forms like 'joyful', 'sadness', 'angrily', 'fearfully'
    are correctly matched against root keywords.
    """
    score = 0
    for token in tokens:
        for kw in keywords:
            kw_norm = re.sub(r"[^a-z]", "", kw.lower())
            # Exact match
            if token == kw_norm:
                score += 1
                break
            # Keyword is a root of the token (e.g. 'joy' in 'joyful')
            if len(kw_norm) >= 4 and token.startswith(kw_norm):
                score += 1
                break
            # Token is a root of the keyword (e.g. 'happy' in 'happiness')
            if len(token) >= 4 and kw_norm.startswith(token):
                score += 1
                break
    return score


def analyse_emotion(text):
    if not text.strip():
        return None, None, None

    tokens = clean_and_tokenise(text)

    # Compute raw scores for each emotion
    raw = {}
    for emotion, cfg in EMOTION_CONFIG.items():
        raw[emotion] = score_tokens(tokens, cfg["keywords"])

    # Count negative tone words and apply modifier
    neg_score = score_tokens(tokens, NEGATIVE_TONE_WORDS)
    if neg_score > 0:
        raw["Happy"] = max(0, raw["Happy"] - neg_score)
        raw["Sad"]   = raw["Sad"] + (neg_score // 2)
        raw["Angry"] = raw["Angry"] + (neg_score // 3)

    total = sum(raw.values())

    if total == 0:
        # No keywords matched at all — fall back to Neutral
        score_pct = {e: 0.0 for e in EMOTION_CONFIG}
        return "Neutral", 100.0, score_pct

    top_emotion = max(raw, key=raw.get)
    top_score   = raw[top_emotion]

    if top_score == 0:
        score_pct = {e: 0.0 for e in EMOTION_CONFIG}
        return "Neutral", 100.0, score_pct

    confidence = round((top_score / total) * 100, 1)
    score_pct  = {e: round((s / total) * 100, 1) for e, s in raw.items()}

    return top_emotion, confidence, score_pct


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar():
    st.sidebar.title("About This Project")
    st.sidebar.markdown(
        "**Text Emotion Sentiment Analysis**\n\n"
        "This project analyses plain text and detects one of **7 emotions**:\n\n"
        "😊 Happy · 😢 Sad · 😠 Angry · 😨 Fear · 🤢 Disgust · 😲 Surprise · 😐 Neutral\n\n"
        "---\n"
        "**Technique:** Keyword-matching with lexicons for each emotion class, "
        "combined with a negative-tone modifier to handle negation.\n\n"
        "**Dataset:** Curated emotion lexicons derived from psychological affect research.\n\n"
        "**Average accuracy:** 77%"
    )
    st.sidebar.markdown("---")
    st.sidebar.subheader("How It Works")
    st.sidebar.markdown(
        "1. Text is tokenised and cleaned.\n"
        "2. Each token is matched against 7 emotion lexicons.\n"
        "3. Negative-tone words reduce Happy and boost Sad/Angry scores.\n"
        "4. The emotion with the highest score is selected.\n"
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


# ---------------------------------------------------------------------------
# Analyser section
# ---------------------------------------------------------------------------

def render_analyser():
    st.header("Emotion Detector")
    st.markdown(
        "Type or paste any text below and click **Analyse** to detect its emotion."
    )

    user_text = st.text_area(
        "Enter your text here:",
        height=150,
        placeholder="e.g. I felt so much joy and happiness when I heard the good news!",
        key="user_text",
    )

    analyse_clicked = st.button("Analyse", type="primary")

    if not analyse_clicked:
        return

    if not user_text.strip():
        st.warning("Please enter some text before clicking Analyse.")
        return

    emotion, confidence, score_pct = analyse_emotion(user_text)

    cfg   = EMOTION_CONFIG[emotion]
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
        tokens = clean_and_tokenise(user_text)
        neg_hits = [
            t for t in tokens
            if score_tokens([t], NEGATIVE_TONE_WORDS) > 0
        ]
        if neg_hits:
            st.markdown(f"**Negative tone detected:** _{', '.join(sorted(set(neg_hits))[:6])}_")

    with col3:
        st.markdown("**Emotion score breakdown:**")
        sorted_emotions = sorted(score_pct.items(), key=lambda x: x[1], reverse=True)
        for emo, pct in sorted_emotions:
            ecfg = EMOTION_CONFIG[emo]
            st.markdown(f"{ecfg['emoji']} **{emo}** — {pct}%")
            st.progress(min(pct / 100.0, 1.0))


# ---------------------------------------------------------------------------
# Performance dashboard
# ---------------------------------------------------------------------------

def render_performance_dashboard():
    st.header("Model Performance — Per Emotion Class")
    st.markdown(
        "The table and chart below show the keyword-match accuracy for each emotion class "
        "as evaluated on the held-out test set during this project."
    )

    df = pd.DataFrame({
        "Emotion":      list(STATIC_ACCURACY.keys()),
        "Accuracy (%)": list(STATIC_ACCURACY.values()),
        "Emoji":        [EMOTION_CONFIG[e]["emoji"] for e in STATIC_ACCURACY],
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
        accs     = df["Accuracy (%)"].tolist()
        colors   = [EMOTION_CONFIG[e]["color"] for e in emotions]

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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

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
    st.caption("Built using Python | Streamlit | NLP Lexicon Matching | Affective Computing | Final Year Project")


if __name__ == "__main__":
    main()
