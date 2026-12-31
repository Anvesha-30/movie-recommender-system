import streamlit as st
import pandas as pd
import pickle
import requests

st.set_page_config(page_title="Movie Recommender", layout="wide")

API_KEY = "Replace with your TMDB v3 API Key"  # Replace with your TMDB v3 API Key

def fetch_poster(movie_id, movie_title):
    # 1. Try direct TMDB ID lookup (works for Hollywood/TMDB movies)
    if str(movie_id).isdigit():
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}&language=en-US"
        try:
            data = requests.get(url, timeout=5).json()
            poster_path = data.get('poster_path')
            if poster_path:
                return f"https://image.tmdb.org/t/p/w500/{poster_path}"
        except Exception:
            pass

    # 2. Fallback: Search TMDB by movie title (works for Bollywood/IMDb IDs)
    search_url = f"https://api.themoviedb.org/3/search/movie?api_key={API_KEY}&query={movie_title}"
    try:
        data = requests.get(search_url, timeout=5).json()
        results = data.get('results')
        if results and results[0].get('poster_path'):
            return f"https://image.tmdb.org/t/p/w500/{results[0]['poster_path']}"
    except Exception:
        pass

    return "https://via.placeholder.com/500x750?text=No+Poster+Available"

# Load models
movies_dict = pickle.load(open('movies_dict.pkl', 'rb'))
movies = pd.DataFrame(movies_dict)
similarity = pickle.load(open('similarity.pkl', 'rb'))

def recommend(movie_title):
    movie_index = movies[movies['title'] == movie_title].index[0]
    distances = similarity[movie_index]
    movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]

    recommended_movies = []
    recommended_posters = []

    for i in movies_list:
        row = movies.iloc[i[0]]
        recommended_movies.append(row.title)
        recommended_posters.append(fetch_poster(row.movie_id, row.title))

    return recommended_movies, recommended_posters

# UI
st.title("🎬 Movie Recommendation System")
st.write("Hollywood + Bollywood recommendations powered by Cosine Similarity.")

selected_movie_name = st.selectbox(
    "Search or select a movie:",
    movies['title'].values
)

if st.button('Show Recommendations'):
    names, posters = recommend(selected_movie_name)
    cols = st.columns(5)
    for idx, col in enumerate(cols):
        with col:
            st.text(names[idx])
            st.image(posters[idx])

