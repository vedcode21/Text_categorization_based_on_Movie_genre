import streamlit as st
import pandas as pd
import joblib
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
import csv
import urllib.parse
import altair as alt 

# -----------------------------
# CONFIG
# -----------------------------
TMDB_API_KEY = "5f822f415e6d8b9b3e83318b3f82fb78"
CSV_FILE = "data/IMDB_Bollywood_Movie_Reviews_100.csv"

# -----------------------------
# LOAD MODEL & VECTORIZER
# -----------------------------
model = joblib.load("genre_model.pkl")  # Your text categorization model
vectorizer = joblib.load("vectorizer.pkl")

# -----------------------------
# LOAD DATASET
# -----------------------------
try:
    df = pd.read_csv(CSV_FILE)
except FileNotFoundError:
    df = pd.DataFrame(columns=["movie_name", "review", "predicted_genre", "tmdb_genre"])

# -----------------------------
# SESSION STATE INITIALIZATION
# -----------------------------
for key in ['submitted_reviews', 'review_text', 'movie_name', 'movie_info']:
    if key not in st.session_state:
        st.session_state[key] = [] if key=='submitted_reviews' else ''

# -----------------------------
# DARK MODE CSS
# -----------------------------
st.markdown("""
<style>
body, .stApp { background-color: #0f111a; color: white; }
.stTextInput>div>input { background-color: #1c1f2a; color: white; }
.stTextArea>div>textarea { background-color: #1c1f2a; color: white; }
.card { background-color: #1c1f2a; border: 1px solid #ddd;
        border-radius: 10px; padding: 15px; margin: 10px 0;
        width: 350px; height: 220px; overflow: hidden;
        box-shadow: 2px 2px 6px rgba(0,0,0,0.1);}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# FETCH MOVIE INFO
# -----------------------------
@st.cache_data(show_spinner=False)
def get_poster_url(movie_name):
    if not movie_name or movie_name.strip() == "":
        return None
    try:
        url = f"https://api.themoviedb.org/3/search/movie?api_key={TMDB_API_KEY}&query={movie_name}"
        response = requests.get(url).json()
        if response.get("results"):
            poster_path = response["results"][0].get("poster_path")
            if poster_path:
                return f"https://image.tmdb.org/t/p/w500{poster_path}"
    except:
        return None
    return None

@st.cache_data(show_spinner=False)
def fetch_movie_info(movie_name):
    if not movie_name.strip():
        return None
    try:
        url = f"https://api.themoviedb.org/3/search/movie?api_key={TMDB_API_KEY}&query={urllib.parse.quote(movie_name)}"
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        data = response.json()
        if data.get("results"):
            movie = data["results"][0]
            genre_names = []
            if movie.get('genre_ids'):
                # Fetch TMDb genre names
                genre_map = requests.get(f"https://api.themoviedb.org/3/genre/movie/list?api_key={TMDB_API_KEY}&language=en-US").json()
                genre_dict = {g['id']: g['name'] for g in genre_map.get('genres', [])}
                genre_names = [genre_dict.get(gid, "Unknown") for gid in movie['genre_ids']]
            return {
                "title": movie.get("title", "N/A"),
                "overview": movie.get("overview", "N/A"),
                "release_date": movie.get("release_date", "N/A"),
                "poster_url": f"https://image.tmdb.org/t/p/w500{movie.get('poster_path')}" if movie.get('poster_path') else None,
                "genre": genre_names
            }
        return None
    except Exception as e:
        st.error(f"⚠️ Failed to fetch movie info: {e}")
        return None

# -----------------------------
# FETCH TMDB REVIEWS
# -----------------------------
@st.cache_data(show_spinner=False)
def fetch_tmdb_reviews(movie_name, max_reviews=5):
    try:
        search_url = f"https://api.themoviedb.org/3/search/movie?api_key={TMDB_API_KEY}&query={urllib.parse.quote(movie_name)}"
        search_resp = requests.get(search_url, timeout=5).json()
        if not search_resp.get("results"):
            return []
        movie_id = search_resp["results"][0]["id"]
        reviews_url = f"https://api.themoviedb.org/3/movie/{movie_id}/reviews?api_key={TMDB_API_KEY}&language=en-US&page=1"
        reviews_resp = requests.get(reviews_url, timeout=5).json()
        reviews_list = reviews_resp.get("results", [])
        output = []
        for r in reviews_list[:max_reviews]:
            content = r.get("content", "")
            if content.strip():
                tfidf_input = vectorizer.transform([content])
                predicted_genre = model.predict(tfidf_input)[0]
                output.append({
                    "movie_name": movie_name,
                    "review": content,
                    "predicted_genre": predicted_genre
                })
        return output
    except:
        return []

# -----------------------------
# SIDEBAR NAVIGATION
# -----------------------------
st.sidebar.header("🔎 Navigation")
choice = st.sidebar.radio("Go to:", ["🏠 Dashboard", "📝 Review Submission", "📂 Categorised Movies"])

# -----------------------------
# DASHBOARD
# -----------------------------
if choice == "🏠 Dashboard":
    st.title("🎬 Movie Categorization Dashboard")

    # Combine CSV + session state
    all_reviews = pd.concat(
        [df, pd.DataFrame(st.session_state['submitted_reviews'])], ignore_index=True
    ) if st.session_state['submitted_reviews'] else df.copy()

    if all_reviews.empty:
        st.info("No movies to display yet.")
    else:
        # ---- Pie Chart ----
        genre_counts = all_reviews['predicted_genre'].value_counts()
        chart_data = pd.DataFrame({'Genre': genre_counts.index, 'Count': genre_counts.values})
        st.markdown("### 🥧 Predicted Genre Categorization")
        st.altair_chart(
            alt.Chart(chart_data).mark_arc(innerRadius=50).encode(
                theta=alt.Theta(field="Count", type="quantitative"),
                color=alt.Color(field="Genre", type="nominal"),
                tooltip=['Genre', 'Count']
            ),
            use_container_width=True
        )

        # ---- Movie Cards (2 per row, horizontally aligned) ----
        st.markdown("### 🎭 Movies by Predicted Genre")

        genres = all_reviews['predicted_genre'].unique()
        for genre in genres:
            st.markdown(f"#### {genre}")

            genre_movies = all_reviews[all_reviews['predicted_genre'] == genre]

            # Build cards in flexbox
            cards_html = "<div style='display: flex; flex-wrap: wrap; gap: 30px; justify-content: flex-start;'>"
            for _, row in genre_movies.iterrows():
                poster = get_poster_url(row['movie_name'])
                cards_html += f"""
                <div style='width: 45%; background-color: #222; border-radius: 12px; 
                            box-shadow: 0 2px 10px rgba(0,0,0,0.4); padding: 10px; text-align:center;'>
                    <img src='{poster if poster else "https://via.placeholder.com/180x250?text=No+Image"}' 
                         style='width:180px; height:250px; border-radius:10px; object-fit:cover; margin-bottom:10px;'>
                    <div style='font-size:16px; font-weight:500; color:#eee;'>{row['movie_name']}</div>
                    <div style='font-size:13px; color:#aaa; margin-top:4px;'>{row['predicted_genre']}</div>
                </div>
                """
            cards_html += "</div>"

            st.markdown(cards_html, unsafe_allow_html=True)


# -----------------------------
# REVIEW SUBMISSION
# -----------------------------
elif choice == "📝 Review Submission":
    st.subheader("📝 Submit a Movie Review")

    movie_name = st.text_input("🎬 Movie Name", value=st.session_state['movie_name'])
    st.session_state['movie_name'] = movie_name
    st.session_state['movie_info'] = fetch_movie_info(movie_name)

    tmdb_genres = []
    if st.session_state['movie_info']:
        info = st.session_state['movie_info']
        col1, col2 = st.columns([1,3])
        with col1:
            if info['poster_url']:
                st.image(info['poster_url'], width=150)
        with col2:
            st.markdown(f"### {info['title']} ({info['release_date']})")
            st.write(info['overview'])
        tmdb_genres = info.get("genre", [])

    review_text = st.text_area("✍️ Write your review here:", value=st.session_state['review_text'])
    st.session_state['review_text'] = review_text

    if st.button("🔮 Submit Review"):
        if review_text.strip() == "":
            st.warning("⚠️ Please enter a review.")
        else:
            tfidf_input = vectorizer.transform([review_text])
            predicted_genre = model.predict(tfidf_input)[0]

            review_data = {
                "movie_name": movie_name,
                "review": review_text,
                "predicted_genre": predicted_genre,
                "tmdb_genre": ", ".join(tmdb_genres) if tmdb_genres else "Unknown"
            }
            st.session_state['submitted_reviews'].append(review_data)

            # Append to CSV
            with open(CSV_FILE, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["movie_name","review","predicted_genre","tmdb_genre"])
                if f.tell() == 0:
                    writer.writeheader()
                writer.writerow(review_data)

            st.session_state['submitted_reviews'] = []
            st.markdown(f"""
            <div class='card'>
                <b>Movie:</b> {movie_name}<br>
                <b>TMDb Genres:</b> {', '.join(tmdb_genres) if tmdb_genres else "Unknown"}<br>
                <b>Predicted Genre:</b> {predicted_genre}<br>
                <b>Review:</b> {review_text}
            </div>
            """, unsafe_allow_html=True)

    # TMDb Reviews
    tmdb_reviews = fetch_tmdb_reviews(movie_name)
    if tmdb_reviews:
        st.markdown("### 📢 TMDb Users Reviews")
        col1, col2 = st.columns(2)
        half = len(tmdb_reviews)//2
        for idx, rev in enumerate(tmdb_reviews):
            short_review = rev['review'][:400] + ("..." if len(rev['review'])>400 else "")
            card_html = f"""
            <div class='card'>
                <b>{rev['movie_name']}:</b> {short_review}<br>
                <b>Predicted Genre:</b> {rev['predicted_genre']}<br>
                <b>TMDb Genre:</b> {', '.join(tmdb_genres) if tmdb_genres else 'Unknown'}
            </div>
            """
            if idx < half:
                with col1: st.markdown(card_html, unsafe_allow_html=True)
            else:
                with col2: st.markdown(card_html, unsafe_allow_html=True)

# -----------------------------
# SEGREGATED REVIEWS (VERTICAL)
# -----------------------------
elif choice == "📂 Categorised Movies":
    st.subheader("📄 Category based on genre ")

    all_reviews = pd.concat([df, pd.DataFrame(st.session_state['submitted_reviews'])], ignore_index=True) \
        if st.session_state['submitted_reviews'] else df.copy()

    # Filter by movie name
    movie_filter = st.text_input("🔍 Filter by Movie Name", key="seg_filter")
    if movie_filter.strip() != "":
        all_reviews = all_reviews[all_reviews['movie_name'].str.contains(movie_filter, case=False, na=False)]

    if all_reviews.empty:
        st.info("No reviews to display.")
    else:
        # Only keep Movie Name and Predicted Genre
        vertical_df = all_reviews[['movie_name', 'predicted_genre']].copy()
        vertical_df = vertical_df.rename(columns={
            'movie_name': 'Movie Name',
            'predicted_genre': 'Predicted Genre'
        })

        # Optional: sort by genre
        vertical_df = vertical_df.sort_values(by='Predicted Genre').reset_index(drop=True)

        st.dataframe(vertical_df)
