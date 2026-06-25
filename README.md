# 🎬 CineMatch – Movie Recommender System

I built this project to understand how recommendation engines actually work under the hood — not just call a library and move on, but really dig into the math and data pipeline behind it. The result is a content-based movie recommender that suggests 5 similar films for any movie you pick, complete with posters, ratings, and release years pulled live from the TMDB API.

---

## 💡 The Idea

Ever finished a great movie and had no idea what to watch next? That's exactly the problem this solves. You pick a movie you love, and the system finds 5 others that are similar — based on the story, genre, cast, director, and keywords — not just "people who watched X also watched Y."

No login. No watch history. Just content.

---

## 🧠 How I Built It

The core idea is pretty elegant once you understand it:

Every movie gets converted into a "bag of words" — a mix of its plot overview, genres, top cast members, director, and keywords. I then used **CountVectorizer** to turn those words into numbers, and **Cosine Similarity** to measure how close any two movies are in that vector space. The closer they are, the more similar they are.

Here's the full pipeline I built in the notebook:

1. **Loaded** the TMDB 5000 movie dataset from Kaggle (two CSVs — movies and credits)
2. **Explored the data** — checked missing values, visualized genre distributions, popularity, budget, ratings
3. **Extracted features** from messy JSON columns — genres, keywords, top 3 cast, director
4. **Built a `tags` field** per movie by combining all features into one string
5. **Applied stemming** using NLTK's Porter Stemmer so "running" and "run" don't count as different words
6. **Vectorized** with CountVectorizer (top 5000 words, English stop words removed)
7. **Computed a Cosine Similarity matrix** across all ~4800 movies
8. **Saved the model** — only `movie_list.pkl` (~5MB) with vectors embedded. No giant files.

---

## ⚡ Keeping It Lightweight

One thing I ran into early — the `similarity.pkl` file was **150–200MB**. Way too big for GitHub.

So I removed it entirely. Instead:

- The notebook saves only `movie_list.pkl` (~5MB) with the vectors already embedded inside
- `app.py` computes the similarity matrix **at startup** using Streamlit's `@st.cache_resource` — runs once per session, not on every click

This keeps the repo clean without sacrificing any performance.

---

## 🖥️ The App

The frontend is a Streamlit app styled with a dark cinema theme — black background, red accents, hover cards with a glow effect. It felt wrong to build a movie app that looked like a spreadsheet.

Pick a movie from the dropdown, hit the button, and you get 5 recommendations with:
- 🖼️ Movie poster (fetched live from TMDB)
- ⭐ TMDB rating
- 📅 Release year

---

## 🛠️ Tech Stack

| What | Why I used it |
|---|---|
| Python | Core language for the whole pipeline |
| Pandas & NumPy | Data loading, cleaning, transformation |
| NLTK | Stemming words to reduce vocabulary noise |
| Scikit-learn | CountVectorizer + Cosine Similarity |
| Matplotlib, Seaborn, WordCloud | EDA visualizations in the notebook |
| Streamlit | Fast way to turn the model into a real web app |
| TMDB API | Live movie posters, ratings, release dates |
| Pickle | Serialize the model so the app doesn't recompute on every run |

---

## 📁 Project Structure

```
movie-recommender/
│
├── model/                   # Auto-created when you run the notebook
│   ├── movie_list.pkl        # Processed movie data with vectors embedded (~5MB)
│   └── feature_names.pkl     # Vocabulary from CountVectorizer
│
├── movie_recommender.ipynb   # Data exploration + model building (run this first)
├── app.py                    # Streamlit web app
├── requirements.txt
└── README.md
```

---

## 🚀 Running It Yourself

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt --user
```

### Step 2 — Download the dataset

Grab the TMDB 5000 dataset from [Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) and drop both CSVs in the project root:
- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`

### Step 3 — Run the notebook

Open `movie_recommender.ipynb` and click **Run All**.

This does everything — explores the data, builds the model, and saves the files to the `model/` folder. Once it's done you can **delete the two CSV files** — they're not needed anymore.

### Step 4 — Launch the app

```bash
streamlit run app.py
```

Opens at **http://localhost:8501** automatically.

---

## 📦 Dependencies

```
streamlit
requests
pandas
numpy
scikit-learn
nltk
matplotlib
seaborn
wordcloud
jupyter
```

---

## 📊 Dataset

[TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) from Kaggle — about 4,800 movies after cleaning. I used the title, overview, genres, keywords, cast, and crew columns.

---

## 🔧 Things I Fixed Along the Way

A few things broke or needed improvement as I built this:

- `st.beta_columns()` was deprecated in newer Streamlit — switched to `st.columns()`
- The app would crash if TMDB didn't return a poster path — added proper error handling with a fallback placeholder
- API calls with no timeout would freeze the UI sometimes — added a 5 second timeout
- The original column rendering was copy-pasted 5 times — cleaned it up into a loop
- The similarity matrix was 150–200MB — removed it and compute it live using `@st.cache_resource` instead
- Streamlit's deploy button shows up by default — hidden it via `.streamlit/config.toml`
- The notebook had no structure or comments — added markdown sections, docstrings, and 8 visualizations

---

## 🙈 .gitignore

Make sure you don't accidentally push the CSVs to GitHub:

```
tmdb_5000_movies.csv
tmdb_5000_credits.csv
model/similarity.pkl
__pycache__/
*.pyc
```

---
