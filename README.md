# 🎬 Hollywood & Bollywood Movie Recommendation System

A content-based Movie Recommendation System built with **Python, Pandas, Scikit-learn, Streamlit, and the TMDB API**. It recommends similar Hollywood and Bollywood movies based on metadata (genres, plot overview, cast, and director) and dynamically fetches movie posters.

---

## ✨ Features
- **Combined Dataset:** Merges the **TMDB 5000 Movie Dataset** (Hollywood) with the **Bollywood Movie Dataset (1951–2023)** for unified recommendations.
- **Content-Based Filtering:** Uses `CountVectorizer` and **Cosine Similarity** across combined metadata tags (`overview`, `genres`, `keywords`, `cast`, `crew`).
- **Smart Poster Fetching:** Retrieves posters directly via TMDB numeric IDs for Hollywood films and falls back to title-based search for Bollywood films using IMDb IDs.
- **Interactive Web UI:** Clean 5-column recommendation layout built with Streamlit.

---

## 🛠️ Tech Stack
- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`CountVectorizer`, `cosine_similarity`)
- **Web Framework:** Streamlit
- **API Integration:** TMDB API (v3)

---

## 📂 Project Structure
```text
movie-recommender/
├── model_building.py      # Data preprocessing, merging & similarity matrix generation
├── app.py                 # Streamlit web application & TMDB API poster fetching
├── requirements.txt       # Python dependencies
├── .gitignore             # Excludes venv/, similarity.pkl, and sensitive files
└── README.md
