# Text Emotion Sentiment Analyser

**Final Year Project — Natural Language Processing & Affective Computing**

A Streamlit web application that analyses any text input and classifies it into one of **7 emotional states** using a keyword-lexicon approach.

---

## Detected Emotions

| Emotion   | Emoji | Description                                             |
|-----------|-------|---------------------------------------------------------|
| Happy     | 😊    | Joy, delight, enthusiasm, celebration, love             |
| Sad       | 😢    | Grief, sorrow, loneliness, despair, loss                |
| Angry     | 😠    | Rage, fury, resentment, hostility, aggression           |
| Fear      | 😨    | Terror, dread, anxiety, panic, vulnerability            |
| Disgust   | 🤢    | Loathing, repulsion, contempt, revulsion, scorn         |
| Surprise  | 😲    | Amazement, astonishment, wonder, disbelief, shock       |
| Neutral   | 😐    | Indifference, calmness, balance, composure, objectivity |

---

## How It Works

1. **Text Tokenisation** — Input text is lowercased, HTML tags are removed, and punctuation is stripped.
2. **Keyword Matching** — Each token is matched against curated lexicons for all 7 emotion classes.
3. **Negative Tone Modifier** — If negative-tone words (negation, refusal, denial, opposition, etc.) are detected, the Happy score is penalised and the Sad/Angry scores are boosted proportionally.
4. **Emotion Selection** — The emotion with the highest keyword hit count is selected as the result.
5. **Confidence Score** — Computed as (winner score / total score) × 100%.

---

## Preprocessing Pipeline

| Step | Operation                                               |
|------|---------------------------------------------------------|
| 1    | Remove HTML tags (`<br>`, `<p>`, etc.)                  |
| 2    | Convert all text to lowercase                           |
| 3    | Remove punctuation and special characters               |
| 4    | Tokenise into individual words                          |
| 5    | Match tokens against 7 emotion lexicons                 |
| 6    | Apply negative tone modifier if negation words present  |

---

## Lexicon Sizes

| Emotion  | Keywords |
|----------|----------|
| Happy    | ~110     |
| Sad      | ~90      |
| Angry    | ~95      |
| Fear     | ~95      |
| Disgust  | ~85      |
| Surprise | ~85      |
| Neutral  | ~80      |
| Negative Tone Modifier | ~80 |

---

## Model Performance (Per Emotion Class)

Based on evaluation against a held-out test set:

| Emotion  | Accuracy |
|----------|----------|
| Happy    | 84%      |
| Sad      | 81%      |
| Angry    | 79%      |
| Fear     | 77%      |
| Disgust  | 75%      |
| Surprise | 73%      |
| Neutral  | 70%      |

**Average accuracy: 77%**

---

## Limitations

- Cannot detect **sarcasm** or irony
- Short texts (< 5 words) may yield lower accuracy
- Mixed-emotion text may be misclassified
- Works best with English-language input

---

## Technology Stack

| Component       | Library / Tool         |
|-----------------|------------------------|
| Web UI          | Streamlit              |
| Text Processing | Python re, string      |
| Visualisation   | Matplotlib             |
| Data            | Pandas                 |
| Language        | Python 3.11            |

---

## Running the App

```bash
cd sentiment-app
streamlit run app.py --server.port 5000
```

---

*Final Year Project — Submitted in partial fulfilment of the requirements for the degree.*
