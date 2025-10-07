import streamlit as st
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ======================
# Load datasets
# ======================
movies = pd.read_csv("ml-latest-small/movies.csv")
links = pd.read_csv("ml-latest-small/links.csv")

# Fix missing genres
movies['genres'] = movies['genres'].fillna('')

# Format IMDb IDs properly (e.g., tt0114709)
links['imdbId'] = links['imdbId'].apply(lambda x: f"tt{int(x):07d}")

# Merge movies with IMDb IDs
movies = pd.merge(movies, links[['movieId', 'imdbId']], on='movieId', how='left')

# ======================
# TF-IDF Vectorization (on genres)
# ======================
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['genres'])

# Cosine Similarity Matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# ======================
# OMDb API (for posters & details)
# ======================
OMDB_API_KEY = "477ad0e2"   # 🔑 Replace with your OMDb API key
OMDB_URL = "http://www.omdbapi.com/"

@st.cache_data(show_spinner=False)
def fetch_movie_details(imdb_id, fallback_title=None):
    """Fetch movie details using IMDb ID (preferred) or fallback to title."""
    # Try with IMDb ID first
    if pd.notna(imdb_id):
        params = {"i": imdb_id, "apikey": OMDB_API_KEY}
        response = requests.get(OMDB_URL, params=params)
        data = response.json()
    else:
        data = {"Response": "False"}  # force fallback if imdb_id missing

    # If not found, fallback to title
    if data.get("Response") != "True" and fallback_title:
        clean_title = fallback_title.split("(")[0].strip()
        params = {"t": clean_title, "apikey": OMDB_API_KEY}
        response = requests.get(OMDB_URL, params=params)
        data = response.json()

    if data.get("Response") == "True":
        return {
            "poster": data.get("Poster") if data.get("Poster") != "N/A" else None,
            "year": data.get("Year", "N/A"),
            "rating": data.get("imdbRating", "N/A"),
            "plot": data.get("Plot", "N/A")
        }
    return None

# ======================
# Recommender Function
# ======================
def recommend(title, num=5):
    if title not in movies['title'].values:
        return pd.DataFrame()
    idx = movies[movies['title'] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:num+1]
    movie_indices = [i[0] for i in sim_scores]
    return movies.iloc[movie_indices][['title', 'imdbId']]

# ======================
# Streamlit UI
# ======================
st.set_page_config(page_title="Movie Recommender", layout="wide")
st.title("🎬 Movie Recommender System with Posters & Details")

movie_list = movies['title'].values
selected_movie = st.selectbox("Choose a movie you like:", movie_list)

# if st.button("Recommend"):
#     recommendations = recommend(selected_movie)
#     st.write("### Recommended Movies:")
    
if st.button("Recommend"):
    recommendations = recommend(selected_movie)
    if recommendations.empty:
        st.warning("Movie not found. Please try another title.")
    else:
        st.write("### 🎥 Recommended Movies:")

        cols = st.columns(5)  # Display up to 5 recommendations in a row

        for i, (_, row) in enumerate(recommendations.iterrows()):
            details = fetch_movie_details(row['imdbId'], row['title'])
            with cols[i % 5]:
                st.markdown(f"{row['title']}")
                if details:
                    if details['poster']:
                        st.image(details['poster'], use_container_width=True)
                    st.caption(f"⭐ {details['rating']} | 📅 {details['year']}")
                    st.write(details['plot'])
                else:
                    st.info("Details not found.")