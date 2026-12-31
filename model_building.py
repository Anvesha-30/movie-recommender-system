import pandas as pd
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

# --- 1. LOAD & PROCESS TMDB (HOLLYWOOD) DATASET ---
movies = pd.read_csv('tmdb_5000_movies.csv')
credits = pd.read_csv('tmdb_5000_credits.csv')

movies = movies.merge(credits, on='title')
movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]
movies = movies.dropna()

def convert(text):
    return [i['name'] for i in ast.literal_eval(text)]

def convert_cast(text):
    return [i['name'] for i in ast.literal_eval(text)[:3]]

def fetch_director(text):
    for i in ast.literal_eval(text):
        if i['job'] == 'Director':
            return [i['name']]
    return []

movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)
movies['cast'] = movies['cast'].apply(convert_cast)
movies['crew'] = movies['crew'].apply(fetch_director)
movies['overview'] = movies['overview'].apply(lambda x: str(x).split())

# Remove spaces inside multi-word names/tags
for col in ['genres', 'keywords', 'cast', 'crew']:
    movies[col] = movies[col].apply(lambda x: [i.replace(" ", "") for i in x])

movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']
tmdb_df = movies[['movie_id', 'title', 'tags']].copy()
tmdb_df['tags'] = tmdb_df['tags'].apply(lambda x: " ".join(x).lower())

# --- 2. LOAD & PROCESS BOLLYWOOD DATASET ---
bollywood = pd.read_csv('IMDB-Movie-Dataset(2023-1951).csv')
bollywood = bollywood[['movie_id', 'movie_name', 'genre', 'overview', 'director', 'cast']].copy()
bollywood = bollywood.fillna('')

def clean_comma_list(text):
    return [item.strip().replace(" ", "") for item in str(text).split(',') if item.strip()]

bollywood['genres'] = bollywood['genre'].apply(clean_comma_list)
bollywood['cast_clean'] = bollywood['cast'].apply(lambda x: clean_comma_list(x)[:3])
bollywood['crew'] = bollywood['director'].apply(clean_comma_list)
bollywood['overview_list'] = bollywood['overview'].apply(lambda x: str(x).split())

bollywood['tags'] = (
    bollywood['overview_list'] +
    bollywood['genres'] +
    bollywood['cast_clean'] +
    bollywood['crew']
).apply(lambda x: " ".join(x).lower())

bollywood_df = bollywood[['movie_id', 'movie_name', 'tags']].rename(
    columns={'movie_name': 'title'}
)
# --- 3. MERGE BOTH DATASETS ---
new_df = pd.concat([tmdb_df, bollywood_df], ignore_index=True)
new_df = new_df.drop_duplicates(subset='title').reset_index(drop=True)

# --- 4. VECTORIZATION & COSINE SIMILARITY ---
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()

similarity = cosine_similarity(vectors)

# --- 5. EXPORT FILES ---
pickle.dump(new_df.to_dict(orient='records'), open('movies_dict.pkl', 'wb'))
pickle.dump(similarity, open('similarity.pkl', 'wb'))

print(f"Done! Combined {len(new_df)} movies (Hollywood + Bollywood) into movies_dict.pkl and similarity.pkl.")
