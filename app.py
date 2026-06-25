import pickle
import numpy as np
import streamlit as st
import requests
from sklearn.metrics.pairwise import cosine_similarity

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch – Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #0d0d0d;
        color: #f0f0f0;
    }
    .hero {
        text-align: center;
        padding: 2.5rem 1rem 1.5rem;
    }
    .hero h1 {
        font-family: 'Bebas Neue', sans-serif;
        font-size: 4rem;
        letter-spacing: 4px;
        color: #E50914;
        margin-bottom: 0.2rem;
    }
    .hero p {
        color: #aaa;
        font-size: 1rem;
        font-weight: 300;
        letter-spacing: 1px;
    }
    .movie-card {
        background: #1a1a1a;
        border-radius: 10px;
        padding: 0.6rem;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        border: 1px solid #2a2a2a;
    }
    .movie-card:hover {
        transform: translateY(-6px);
        box-shadow: 0 12px 30px rgba(229,9,20,0.25);
        border-color: #E50914;
    }
    .movie-card img { border-radius: 8px; width: 100%; }
    .movie-title {
        font-size: 0.82rem;
        font-weight: 500;
        color: #f0f0f0;
        margin-top: 0.5rem;
        line-height: 1.3;
    }
    div[data-testid="stSelectbox"] label {
        color: #aaa;
        font-size: 0.85rem;
        letter-spacing: 1px;
        text-transform: uppercase;
    }
    div[data-testid="stButton"] > button {
        background: #E50914;
        color: white;
        border: none;
        border-radius: 6px;
        padding: 0.55rem 2.2rem;
        font-weight: 600;
        font-size: 0.9rem;
        letter-spacing: 1px;
        width: 100%;
        transition: background 0.2s ease;
    }
    div[data-testid="stButton"] > button:hover { background: #b20710; }
    .section-label {
        font-family: 'Bebas Neue', sans-serif;
        font-size: 1.4rem;
        letter-spacing: 3px;
        color: #E50914;
        margin: 1.5rem 0 1rem;
        border-bottom: 1px solid #2a2a2a;
        padding-bottom: 0.4rem;
    }
    footer {visibility: hidden;}
    #MainMenu {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ─── Load Model ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    """
    Load movie data and compute similarity matrix at startup.
    Cached so it only runs once per session — not on every interaction.
    """
    movies = pickle.load(open('model/movie_list.pkl', 'rb'))
    vectors = np.array(movies['vector'].tolist())
    sim = cosine_similarity(vectors)
    return movies.reset_index(drop=True), sim

# ─── Helpers ────────────────────────────────────────────────────────────────
def fetch_poster(movie_id):
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key=8265bd1679663a7ea12ac168da84d2e8&language=en-US"
        data = requests.get(url, timeout=5).json()
        poster_path = data.get('poster_path')
        if poster_path:
            return "https://image.tmdb.org/t/p/w500/" + poster_path
    except Exception:
        pass
    return "https://via.placeholder.com/500x750/1a1a1a/E50914?text=No+Poster"

def fetch_details(movie_id):
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key=8265bd1679663a7ea12ac168da84d2e8&language=en-US"
        data = requests.get(url, timeout=5).json()
        return round(data.get('vote_average', 0), 1), data.get('release_date', '')[:4]
    except Exception:
        return None, None

def recommend(movie, movies, similarity):
    index = movies[movies['title'] == movie].index[0]
    distances = sorted(list(enumerate(similarity[index])), reverse=True, key=lambda x: x[1])
    names, posters, ids = [], [], []
    for i in distances[1:6]:
        movie_id = movies.iloc[i[0]].movie_id
        ids.append(movie_id)
        posters.append(fetch_poster(movie_id))
        names.append(movies.iloc[i[0]].title)
    return names, posters, ids

# ─── App ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🎬 CineMatch</h1>
    <p>AI-powered movie recommendations · Content-Based Filtering</p>
</div>
""", unsafe_allow_html=True)

with st.spinner("Loading model..."):
    movies, similarity = load_model()

movie_list = movies['title'].values

col_select, col_btn = st.columns([4, 1])
with col_select:
    selected_movie = st.selectbox("Pick a movie you love", movie_list)
with col_btn:
    st.markdown("<br>", unsafe_allow_html=True)
    search = st.button("Find Movies")

if search:
    with st.spinner("Finding the best matches..."):
        names, posters, ids = recommend(selected_movie, movies, similarity)

    st.markdown('<div class="section-label">RECOMMENDED FOR YOU</div>', unsafe_allow_html=True)

    cols = st.columns(5)
    for col, name, poster, movie_id in zip(cols, names, posters, ids):
        rating, year = fetch_details(movie_id)
        with col:
            badge = f"⭐ {rating}  ·  {year}" if rating and year else ""
            st.markdown(f"""
            <div class="movie-card">
                <img src="{poster}" alt="{name}"/>
                <div class="movie-title">{name}</div>
                <div style="color:#E50914; font-size:0.72rem; margin-top:4px;">{badge}</div>
            </div>
            """, unsafe_allow_html=True)
