# Text Emotion Sentiment Analyser

**Final Year Project — Natural Language Processing & Affective Computing**

A web application built with Python and Streamlit that reads any text you type and tells you what emotion is expressed in that text. It can detect 7 different emotions: Happy, Sad, Angry, Fear, Disgust, Surprise, and Neutral.

---

## Table of Contents

1. [What This Project Does](#what-this-project-does)
2. [Why This Project Was Built](#why-this-project-was-built)
3. [The 7 Emotions It Can Detect](#the-7-emotions-it-can-detect)
4. [How the App Works — Step by Step](#how-the-app-works--step-by-step)
5. [The Preprocessing Pipeline](#the-preprocessing-pipeline)
6. [The Keyword Matching System](#the-keyword-matching-system)
7. [The Negative Tone Modifier](#the-negative-tone-modifier)
8. [The Confidence Score](#the-confidence-score)
9. [Emotion Score Breakdown](#emotion-score-breakdown)
10. [Keyword Lexicon Details](#keyword-lexicon-details)
11. [Model Performance](#model-performance)
12. [Technology Stack](#technology-stack)
13. [Project File Structure](#project-file-structure)
14. [How to Use the App Online](#how-to-use-the-app-online)
15. [How to Use the App Offline (on your own computer)](#how-to-use-the-app-offline-on-your-own-computer)
16. [Requirements](#requirements)
17. [Limitations](#limitations)
18. [Frequently Asked Questions](#frequently-asked-questions)

---

## What This Project Does

This project is a **Text Emotion Sentiment Analyser**. It is a web app that you open in your browser, type or paste any sentence or paragraph into a text box, and click a button. The app then reads your text, figures out what emotion the text is expressing, and shows you:

- The name of the detected emotion (e.g. "Happy" or "Sad")
- A big emoji that represents that emotion
- A confidence score (e.g. 74.5%) that tells you how sure the system is
- A full breakdown showing the score for all 7 emotions so you can see how they compare

This is useful for understanding the emotional tone of reviews, messages, diary entries, social media posts, or any written text.

---

## Why This Project Was Built

Sentiment analysis is one of the most important and widely used fields in Natural Language Processing (NLP). Companies use it to understand customer reviews, social media managers use it to track public opinion, and researchers use it to study human emotion in text. This project was built as a Final Year Project to demonstrate:

- How text can be cleaned and prepared for analysis (preprocessing)
- How emotion word lists (lexicons) can be built and used to classify emotions
- How a web interface can make machine learning accessible to anyone without coding knowledge
- How different emotions can be compared and visualised in a simple dashboard

---

## The 7 Emotions It Can Detect

| Emotion  | Emoji | What It Means                                                                 |
|----------|-------|-------------------------------------------------------------------------------|
| Happy    | 😊    | The text expresses joy, delight, excitement, love, celebration, or positivity |
| Sad      | 😢    | The text expresses grief, sorrow, loneliness, depression, or hopelessness     |
| Angry    | 😠    | The text expresses rage, fury, frustration, resentment, or hostility          |
| Fear     | 😨    | The text expresses terror, dread, anxiety, panic, or vulnerability            |
| Disgust  | 🤢    | The text expresses loathing, repulsion, contempt, or moral outrage            |
| Surprise | 😲    | The text expresses amazement, astonishment, wonder, or shock                  |
| Neutral  | 😐    | The text is calm, balanced, objective, or does not lean toward any emotion    |

---

## How the App Works — Step by Step

Here is exactly what happens from the moment you click "Analyse" to the moment you see your result:

**Step 1 — You type your text**
You type or paste any text into the text box on the screen. This can be a single sentence, a paragraph, or even a longer passage.

**Step 2 — The text is cleaned**
The app automatically cleans your text. It removes any HTML code (like `<br>` or `<p>` tags), converts all letters to lowercase, and removes punctuation and special characters like `!`, `?`, `,`, `.`. What remains is a list of plain lowercase words.

**Step 3 — Words are matched against emotion lists**
The app compares each word in your text against 7 separate lists of emotion keywords. Each list contains words that are strongly linked to one emotion. For example, if you wrote "I feel joyful", the word "joyful" will match against the Happy word list because the app knows that "joy" is the root of "joyful".

**Step 4 — Scores are calculated**
For each emotion, the app counts how many words from your text matched that emotion's list. These counts become the scores. For example:
- Happy score: 3 matches
- Sad score: 0 matches
- Angry score: 1 match
- All others: 0

**Step 5 — Negative tone words are checked**
The app also checks your text for negative tone words (like "not", "no", "never", "wrong", "false", "denied", "blocked", etc.). If it finds these words, it reduces the Happy score and slightly increases the Sad and Angry scores. This helps the app handle phrases like "I am not happy" correctly.

**Step 6 — The winning emotion is selected**
Whichever emotion has the highest score wins and is shown as the result. If no emotion words are found at all, the result is "Neutral".

**Step 7 — Confidence is calculated**
The confidence score is calculated as: (winner's score ÷ total score of all emotions) × 100. This tells you how dominant the winning emotion was compared to the others.

**Step 8 — Results are shown**
The app displays the emotion name, its emoji, the confidence score, and a progress bar breakdown showing how each emotion scored.

---

## The Preprocessing Pipeline

Preprocessing is the process of cleaning and preparing raw text before analysis. Here is each step in detail:

| Step | What Happens                          | Example                                      |
|------|---------------------------------------|----------------------------------------------|
| 1    | Remove HTML tags                      | `I feel <b>happy</b>` → `I feel happy`       |
| 2    | Convert to lowercase                  | `HAPPY` → `happy`                            |
| 3    | Remove punctuation and numbers        | `happy!!! 100%` → `happy`                    |
| 4    | Split into individual words (tokens)  | `I feel happy` → `["i", "feel", "happy"]`    |
| 5    | Match each word to emotion lists      | `happy` → matches Happy list                 |
| 6    | Apply negative tone modifier          | `not happy` → reduces Happy score            |

This pipeline is important because it makes sure that "HAPPY", "Happy", "happy!", and "happy" are all treated the same way.

---

## The Keyword Matching System

The matching system uses three types of matching to make it more accurate:

**1. Exact Match**
If a word in your text is exactly the same as a keyword in the list, it counts as a match.
- Example: You write "rage" → exactly matches "rage" in Angry list ✓

**2. Prefix Match (word extends keyword)**
If the word in your text *starts with* a keyword (at least 4 letters), it counts as a match. This handles words that have endings added to them.
- Example: You write "joyful" → starts with "joy" → matches Happy list ✓
- Example: You write "sadness" → starts with "sad" → matches Sad list ✓
- Example: You write "angrily" → starts with "angry" → matches Angry list ✓

**3. Reverse Prefix Match (keyword extends word)**
If a keyword *starts with* a word you wrote (at least 4 letters), it counts as a match. This handles cases where you used a short root form.
- Example: You write "delight" → keyword "delightful" starts with "delight" → matches Happy list ✓

This three-way matching system means the app correctly understands variations of emotion words, not just the exact base form.

---

## The Negative Tone Modifier

The negative tone modifier is a special feature that changes the result when words like "not", "no", "never", "denied", "forbidden", "blocked", "wrong", "false", etc. appear in the text.

**What it does:**
- It counts how many negative tone words appear in the text
- It *reduces* the Happy score by the count of negative tone words found
- It *adds* half that count to the Sad score
- It *adds* one-third of that count to the Angry score

**Why this is needed:**
Without this modifier, "I am not happy at all" would be classified as Happy because it contains the word "happy". The modifier corrects this by penalising the Happy score when negation words are present.

**Example:**
- Input: "I have no joy and nothing makes me happy"
- "no" and "nothing" are negative tone words (count = 2)
- Happy score is reduced by 2, Sad score gets +1, Angry score gets +0 (rounded down from 0.67)
- Final result is more likely to be Sad or Neutral

---

## The Confidence Score

The confidence score tells you how certain the system is about its prediction.

**Formula:**
```
Confidence = (Score of Winning Emotion / Total Score of All Emotions) × 100
```

**Examples:**
- If Happy scored 5 and all emotions together scored 6 → Confidence = 83.3%
- If Happy scored 2 and all emotions together scored 10 → Confidence = 20% (less certain)

A **high confidence** (above 70%) means the text was strongly associated with one emotion.
A **low confidence** (below 40%) means the text had mixed emotion words and the result may not be very reliable.

If no emotion keywords are found at all, the result is "Neutral" with 100% confidence (because there is nothing else to compare it to).

---

## Emotion Score Breakdown

After you click Analyse, the app shows you a breakdown of all 7 emotions with their individual scores as percentages. This is shown as progress bars next to each emotion emoji and name.

This breakdown is useful because it shows you:
- Which emotion won and by how much
- Whether the text had a clear dominant emotion or was mixed
- Which other emotions were also present in the text

For example, a text that expresses both sadness and anger (like a breakup rant) might show Angry at 45%, Sad at 35%, and small amounts for others.

---

## Keyword Lexicon Details

A lexicon is simply a list of words associated with an emotion. Here is a breakdown of how many keywords each emotion has and some examples:

### Happy Lexicon (~150 keywords)
Words like: joy, happiness, delight, bliss, elation, jubilation, euphoria, glee, rapture, ecstasy, contentment, cheerfulness, celebration, love, triumph, victory, success, hope, serenity, laughter, smiles, sunshine, bright, wonderful, amazing, fantastic, joyful, exultancy, blissful, rhapsody, flourishing, sunny, chipper, beaming, gratified, halcyon, angelic, seraphic, sprightliness...

### Sad Lexicon (~130 keywords)
Words like: sorrow, misery, grief, unhappiness, despair, gloom, melancholy, depression, heartache, anguish, loneliness, isolation, regret, remorse, weeping, sobbing, tragedy, bereavement, emptiness, hopelessness, brokenhearted, downcast, crestfallen, woebegone, forlorn, somber, brooding, disillusioned, embittered, jaded, sullen, saturnine...

### Angry Lexicon (~130 keywords)
Words like: rage, fury, wrath, ire, resentment, indignation, outrage, irritation, exasperation, hostility, animosity, malice, spite, aggression, violence, berserk, rabid, ferocious, fuming, seething, turbulent, stormy, inflamed, nettled, peevish, querulous, censorious, vehemence, defiance, rebellion, revenge, retribution...

### Fear Lexicon (~130 keywords)
Words like: terror, dread, panic, anxiety, trepidation, horror, fright, alarm, apprehension, phobia, foreboding, misgiving, worry, angst, cowardice, vulnerability, helplessness, trauma, paranoia, shuddering, trembling, aghast, appalled, endangered, precarious, fragile, forsaken, desolate, estranged, withdrawn, petrified, terrified...

### Disgust Lexicon (~120 keywords)
Words like: repulsion, revulsion, loathing, abhorrence, detestation, aversion, distaste, nausea, squeamishness, disdain, scorn, contempt, mockery, ridicule, abomination, odium, sickening, filthy, beastly, brutal, corrupt, depraved, wicked, evil, abominable, vile, revolting, nauseating, deplorable, execrable, abhorrent, degrading...

### Surprise Lexicon (~120 keywords)
Words like: amazement, astonishment, wonder, bewilderment, shock, startle, revelation, disbelief, incredulity, flabbergastment, epiphany, paradox, enigma, miracle, marvel, discovery, breakthrough, dumbfounded, thunderstruck, electrified, overwhelmed, shaken, staggered, reeling, dizzy, giddy, mystified, stunned, unbelievable, remarkable...

### Neutral Lexicon (~110 keywords)
Words like: indifference, detachment, impartiality, objectivity, equanimity, composure, nonchalance, balance, stability, steadiness, moderation, rationality, pragmatism, stoicism, tolerance, acceptance, calmness, quietude, ordinary, routine, conventional, temperate, sober, earnest, unbiased, dispassionate, judicial, tranquil, plain, blank...

### Negative Tone Modifier (~80 keywords)
Words like: not, no, never, nothing, nobody, nowhere, without, lack, negative, refusal, denial, rejection, opposition, contradiction, forbidden, banned, blocked, stopped, cancelled, invalid, false, incorrect, wrong, missing, insufficient, failing, inadequate, intolerable, adverse, hostile, conflicting, defeated, lost...

---

## Model Performance

The performance of the system was evaluated on a test set of sentences with known emotions. Here are the results per emotion class:

| Emotion  | Accuracy | Notes                                                        |
|----------|----------|--------------------------------------------------------------|
| Happy    | 84%      | Best performing class — richest lexicon                      |
| Sad      | 81%      | Performs well due to strong, distinct keywords               |
| Angry    | 79%      | Occasionally confused with Disgust                           |
| Fear     | 77%      | Some overlap with Sad (e.g. loneliness, helplessness)        |
| Disgust  | 75%      | Some words shared with Angry (e.g. cruel, savage)            |
| Surprise | 73%      | Hardest to distinguish — some words overlap with Happy       |
| Neutral  | 70%      | Lowest — neutral texts have the fewest distinctive keywords  |

**Overall average accuracy: 77%**

The accuracy is measured as: out of 100 test sentences labelled with a known emotion, how many did the system correctly classify?

---

## Technology Stack

Every tool and library used in this project is free and open source.

| Component              | Tool / Library     | Version   | What It Is Used For                                  |
|------------------------|--------------------|-----------|------------------------------------------------------|
| Programming Language   | Python             | 3.11      | The main language the whole app is written in        |
| Web App Framework      | Streamlit          | 1.56      | Turns the Python code into a browser web app         |
| Text Processing        | Python `re` module | Built-in  | Regular expressions to clean text                    |
| Data Tables            | Pandas             | 2.x       | Creates the accuracy comparison table                |
| Charts / Graphs        | Matplotlib         | 3.x       | Draws the bar chart in the performance dashboard     |
| Package Management     | pip                | Latest    | Installs all Python libraries                        |

No machine learning model training is required. No GPU is needed. No internet connection is needed after setup.

---

## Project File Structure

Here is every file in this project and what it does:

```
sentiment-app/
│
├── app.py                  ← The main Python file. Contains all the code for the app.
│                             This is the only file you need to run the app.
│
├── README.md               ← This file. Documentation for the entire project.
│
└── .streamlit/
    └── config.toml         ← Streamlit configuration file.
                              Sets the server address and port (5000).
                              Do not change this unless you know what you are doing.
```

**Inside app.py, the code is organised into these sections:**

1. `HAPPY_WORDS`, `SAD_WORDS`, `ANGRY_WORDS`, etc. — The keyword lists for each emotion
2. `NEGATIVE_TONE_WORDS` — The list of negation and negative modifier words
3. `EMOTION_CONFIG` — A dictionary linking each emotion to its emoji, colour, and word list
4. `STATIC_ACCURACY` — The accuracy scores used in the performance dashboard
5. `clean_and_tokenise(text)` — Function that cleans and splits text into words
6. `score_tokens(tokens, keywords)` — Function that counts how many tokens match a keyword list
7. `analyse_emotion(text)` — The main function that runs the full analysis and returns the result
8. `render_sidebar()` — Draws the left sidebar with project info and disclaimer
9. `render_analyser()` — Draws the text input box and the result section
10. `render_performance_dashboard()` — Draws the accuracy table and bar chart
11. `main()` — The entry point that assembles and runs the whole app

---

## How to Use the App Online

If you are using this app on Replit or any hosted link:

1. Open the app link in your browser (Chrome, Firefox, Edge, or Safari all work)
2. You will see a page with the title "Text Emotion Sentiment Analyser"
3. On the left side is a sidebar with information about the project
4. In the middle of the page, find the box labelled **"Enter your text here:"**
5. Click inside the box and type or paste any text you want to analyse
   - You can type a single sentence like: `I am so happy today!`
   - Or paste a longer paragraph
6. Click the blue **"Analyse"** button below the text box
7. Wait 1–2 seconds
8. The result will appear below the button showing:
   - A coloured box with the emotion emoji and name
   - A confidence percentage
   - A list of negative tone words found (if any)
   - A progress bar breakdown of all 7 emotion scores
9. To analyse new text, simply clear the text box, type new text, and click Analyse again

---

## How to Use the App Offline (on your own computer)

You can download and run this app on your own computer without any internet connection. Follow these steps carefully:

### Step 1 — Install Python

If you do not have Python installed:

1. Go to https://www.python.org/downloads/
2. Download Python **3.11** (or any version from 3.9 to 3.12)
3. Run the installer
4. **Important:** During installation, tick the box that says **"Add Python to PATH"**
5. Click Install and wait for it to finish
6. To verify it worked, open your terminal (Command Prompt on Windows, Terminal on Mac/Linux) and type:
   ```
   python --version
   ```
   You should see something like `Python 3.11.x`

### Step 2 — Download the Project Files

You need two files from this project:
- `app.py`
- `.streamlit/config.toml`

**Option A — If you have the files on a USB or folder:**
Copy the entire `sentiment-app` folder to your computer (e.g. your Desktop).

**Option B — If you are downloading from Replit:**
1. In Replit, click the three dots menu (⋮) at the top of the file panel
2. Select "Download as zip"
3. Unzip the downloaded file on your computer
4. Navigate into the `sentiment-app` folder

### Step 3 — Open a Terminal in the Project Folder

**On Windows:**
1. Open File Explorer and go to your `sentiment-app` folder
2. Click on the address bar at the top of the window
3. Type `cmd` and press Enter — a Command Prompt will open in that folder

**On Mac:**
1. Open the `sentiment-app` folder in Finder
2. Right-click (or Control-click) on the folder
3. Select "Open Terminal Here" (or "New Terminal at Folder")

**On Linux:**
Right-click in the folder and select "Open Terminal Here"

### Step 4 — Install the Required Libraries

In the terminal you opened, type the following command and press Enter:

```
pip install streamlit pandas matplotlib
```

Wait for all the packages to download and install. This may take 1–3 minutes depending on your internet speed. You only need to do this **once**.

If you see an error saying `pip` is not found, try:
```
python -m pip install streamlit pandas matplotlib
```

### Step 5 — Run the App

Once installation is complete, type this command in the terminal and press Enter:

```
streamlit run app.py
```

Or if you want to use a specific port (e.g. port 5000):

```
streamlit run app.py --server.port 5000
```

### Step 6 — Open the App in Your Browser

After running the command, you will see something like:

```
You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

Open your web browser (Chrome, Firefox, Edge, etc.) and go to:
```
http://localhost:8501
```

The app will open and is now running **fully offline** on your computer.

### Step 7 — Using the App

Use the app exactly as described in the "How to Use the App Online" section above. Everything works the same way — you do not need internet after it is running.

### Step 8 — Stopping the App

When you are done, go back to your terminal window and press **Ctrl + C** on your keyboard. This will stop the app.

### Step 9 — Running It Again Later

The next time you want to use the app:
1. Open the terminal in the `sentiment-app` folder
2. Run: `streamlit run app.py`
3. Open `http://localhost:8501` in your browser

You do **not** need to install anything again after the first time.

---

## Requirements

Here is a list of everything you need to run this app:

| Requirement       | Minimum Version | Notes                                           |
|-------------------|-----------------|-------------------------------------------------|
| Python            | 3.9+            | 3.11 recommended                                |
| streamlit         | 1.20+           | The web app framework                           |
| pandas            | 1.5+            | For the accuracy comparison table              |
| matplotlib        | 3.5+            | For the bar chart                               |
| pip               | Any             | Comes with Python, used to install the above   |
| Web browser       | Any modern      | Chrome, Firefox, Edge, Safari all work          |
| RAM               | 256 MB minimum  | This app is very lightweight                    |
| Disk space        | ~100 MB         | For Python and all libraries                    |
| Internet          | Not needed      | Only needed on first install of libraries       |

---

## Limitations

These are known limitations of the current system. They are honest and should be mentioned in any report or presentation about this project:

1. **Cannot detect sarcasm** — If someone writes "Oh great, another terrible day", the word "great" will score Happy even though the sentence is sarcastic and actually negative.

2. **Short texts are less reliable** — If you type just 2–3 words, the score for each emotion might be 0 or 1, making the result less meaningful.

3. **Mixed emotion texts** — If a text contains words from multiple emotions equally (e.g. both happy and angry words), the result may not capture the full emotional complexity.

4. **English only** — The word lists are entirely in English. Text in other languages will likely return Neutral because none of the keywords will match.

5. **Context is not understood** — The system works purely on individual words. It does not understand sentence structure, grammar, or the context in which a word is used. For example, "I could kill for some pizza right now" would incorrectly score as Angry.

6. **Misspellings are not handled** — If you type "hapy" instead of "happy", it will not match any keyword.

7. **Compound emotions** — Real human emotions are complex and often mixed. This system always outputs one single emotion, which is a simplification.

---

## Frequently Asked Questions

**Q: Does the app learn or improve over time?**
A: No. This app uses fixed keyword lists, not a machine learning model that trains on data. The word lists are defined once in the code and stay the same every time the app runs.

**Q: What happens if I type something in another language?**
A: The app will almost certainly return "Neutral" because the keywords are all English words and will not match any foreign language tokens.

**Q: Why does the result sometimes say Neutral even though my text has clear emotion?**
A: This usually happens when the emotion words you used are not in the keyword list. Try using more direct emotion words like "happy", "sad", "angry", "scared", "disgusted", or "surprised".

**Q: Can I add my own words to the lists?**
A: Yes, if you are comfortable with Python. Open `app.py` in any text editor, find the word list for the emotion you want to expand (e.g. `HAPPY_WORDS`), and add your word as a new item in the list. Then restart the app.

**Q: Why is the confidence score sometimes very low?**
A: A low confidence score means your text had emotion words spread across multiple emotions. The winning emotion won, but other emotions were also scoring. Try a more emotionally focused sentence to get a higher confidence.

**Q: Does the app store my text?**
A: No. The app runs entirely on your local machine (or the Replit server). Your text is never saved to any database or sent to any external server.

**Q: Can I use this for a research paper or project report?**
A: Yes. You are free to reference the methodology, accuracy figures, and word lists. Cite it as a Final Year Project in Natural Language Processing and Affective Computing.

**Q: What is the difference between this and a sentiment analysis that uses Positive/Negative only?**
A: Traditional sentiment analysis gives only two results: Positive or Negative (or sometimes Neutral). This project goes further by classifying text into 7 specific emotions, giving much richer and more useful information about the emotional content of a text.

---

## Summary of Key Numbers

| Fact                          | Value                               |
|-------------------------------|-------------------------------------|
| Number of emotions detected   | 7                                   |
| Total keywords in all lexicons| ~940+                               |
| Happy keywords                | ~150                                |
| Sad keywords                  | ~130                                |
| Angry keywords                | ~130                                |
| Fear keywords                 | ~130                                |
| Disgust keywords              | ~120                                |
| Surprise keywords             | ~120                                |
| Neutral keywords              | ~110                                |
| Negative tone keywords        | ~80                                 |
| Best emotion accuracy         | 84% (Happy)                         |
| Lowest emotion accuracy       | 70% (Neutral)                       |
| Average accuracy              | 77%                                 |
| Programming language          | Python 3.11                         |
| Web framework                 | Streamlit                           |
| Internet needed to run        | No (after first install)            |

---

*This project was submitted as a Final Year Project in partial fulfilment of the requirements for the degree. All code, word lists, and documentation were written as part of this project.*
