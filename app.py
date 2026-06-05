from flask import Flask, jsonify, request
from flask_cors import CORS
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app)

MOVIES = {
    1:  {"title": "The Shawshank Redemption", "genre": ["Drama"],             "year": 1994, "poster": "🏛️"},
    2:  {"title": "The Godfather",             "genre": ["Crime","Drama"],     "year": 1972, "poster": "🤌"},
    3:  {"title": "The Dark Knight",           "genre": ["Action","Thriller"], "year": 2008, "poster": "🦇"},
    4:  {"title": "Pulp Fiction",              "genre": ["Crime","Drama"],     "year": 1994, "poster": "💼"},
    5:  {"title": "Schindler's List",          "genre": ["Drama","History"],   "year": 1993, "poster": "📋"},
    6:  {"title": "Inception",                 "genre": ["Sci-Fi","Thriller"], "year": 2010, "poster": "🌀"},
    7:  {"title": "The Matrix",                "genre": ["Sci-Fi","Action"],   "year": 1999, "poster": "💊"},
    8:  {"title": "Goodfellas",                "genre": ["Crime","Drama"],     "year": 1990, "poster": "🔫"},
    9:  {"title": "Fight Club",                "genre": ["Drama","Thriller"],  "year": 1999, "poster": "🥊"},
    10: {"title": "Forrest Gump",              "genre": ["Drama","Romance"],   "year": 1994, "poster": "🍫"},
    11: {"title": "Interstellar",              "genre": ["Sci-Fi","Drama"],    "year": 2014, "poster": "🚀"},
    12: {"title": "The Silence of the Lambs",  "genre": ["Thriller","Crime"],  "year": 1991, "poster": "🦋"},
    13: {"title": "Saving Private Ryan",       "genre": ["War","Drama"],       "year": 1998, "poster": "🪖"},
    14: {"title": "Gladiator",                 "genre": ["Action","Drama"],    "year": 2000, "poster": "⚔️"},
    15: {"title": "The Lion King",             "genre": ["Animation","Drama"], "year": 1994, "poster": "🦁"},
    16: {"title": "Jurassic Park",             "genre": ["Sci-Fi","Adventure"],"year": 1993, "poster": "🦖"},
    17: {"title": "Titanic",                   "genre": ["Drama","Romance"],   "year": 1997, "poster": "🚢"},
    18: {"title": "Avatar",                    "genre": ["Sci-Fi","Adventure"],"year": 2009, "poster": "🌿"},
    19: {"title": "The Avengers",              "genre": ["Action","Sci-Fi"],   "year": 2012, "poster": "🦸"},
    20: {"title": "Joker",                     "genre": ["Crime","Drama"],     "year": 2019, "poster": "🃏"},
    21: {"title": "Parasite",                  "genre": ["Drama","Thriller"],  "year": 2019, "poster": "🏠"},
    22: {"title": "Whiplash",                  "genre": ["Drama","Music"],     "year": 2014, "poster": "🥁"},
    23: {"title": "La La Land",                "genre": ["Romance","Music"],   "year": 2016, "poster": "🎶"},
    24: {"title": "Get Out",                   "genre": ["Horror","Thriller"], "year": 2017, "poster": "👁️"},
    25: {"title": "Hereditary",                "genre": ["Horror","Drama"],    "year": 2018, "poster": "🕯️"},
}

SEED_RATINGS = {
    1: {1:5,2:4,3:5,4:3,7:4,8:3,9:4,11:5,12:3},
    2: {2:5,4:5,8:5,1:4,9:3,12:4,20:5,21:4},
    3: {6:5,7:5,11:5,16:4,18:4,19:3,3:4},
    4: {10:5,15:5,17:4,23:5,5:4,13:3,22:4},
    5: {3:5,14:5,19:5,7:4,6:4,11:3,18:4,1:3},
    6: {9:5,12:5,24:5,25:4,4:4,21:5,20:4,2:3},
    7: {22:5,23:5,10:4,17:5,15:3,5:4,1:3},
    8: {5:5,13:5,1:4,2:3,10:4,17:3,8:4,14:5},
}

user_ratings = {uid: dict(r) for uid, r in SEED_RATINGS.items()}
next_user_id = 100

def build_matrix():
    all_users  = sorted(user_ratings.keys())
    all_movies = sorted(MOVIES.keys())
    u_idx = {u: i for i, u in enumerate(all_users)}
    m_idx = {m: i for i, m in enumerate(all_movies)}
    rows, cols, data = [], [], []
    for uid, ratings in user_ratings.items():
        for mid, r in ratings.items():
            rows.append(u_idx[uid])
            cols.append(m_idx[mid])
            data.append(float(r))
    mat = csr_matrix((data, (rows, cols)), shape=(len(all_users), len(all_movies)))
    return mat, all_users, all_movies

def recommend_for_user(target_uid, n=8):
    mat, all_users, all_movies = build_matrix()
    if target_uid not in all_users:
        return []
    u_idx = {u: i for i, u in enumerate(all_users)}
    target_row = mat[u_idx[target_uid]]
    sim_scores = cosine_similarity(target_row, mat)[0]
    movie_scores = {}
    for uid, sim in zip(all_users, sim_scores):
        if uid == target_uid or sim <= 0:
            continue
        for mid, rating in user_ratings[uid].items():
            if mid not in user_ratings.get(target_uid, {}):
                movie_scores[mid] = movie_scores.get(mid, 0) + sim * rating
    already_rated = set(user_ratings.get(target_uid, {}).keys())
    ranked = sorted(
        [(mid, score) for mid, score in movie_scores.items() if mid not in already_rated],
        key=lambda x: x[1], reverse=True
    )
    results = []
    for mid, score in ranked[:n]:
        m = MOVIES[mid].copy()
        m["id"] = mid
        m["score"] = round(score, 3)
        m["genre"] = ", ".join(m["genre"])
        results.append(m)
    return results

def similar_movies(movie_id, n=6):
    mat, all_users, all_movies = build_matrix()
    if movie_id not in all_movies:
        return []
    m_idx = {m: i for i, m in enumerate(all_movies)}
    item_mat = mat.T
    target_col = item_mat[m_idx[movie_id]]
    sims = cosine_similarity(target_col, item_mat)[0]
    ranked = sorted(
        [(mid, sims[m_idx[mid]]) for mid in all_movies if mid != movie_id],
        key=lambda x: x[1], reverse=True
    )
    results = []
    for mid, sim in ranked[:n]:
        m = MOVIES[mid].copy()
        m["id"] = mid
        m["similarity"] = round(float(sim), 3)
        m["genre"] = ", ".join(m["genre"])
        results.append(m)
    return results

@app.route("/movies")
def get_movies():
    return jsonify([{**v, "id": k, "genre": ", ".join(v["genre"])} for k, v in MOVIES.items()])

@app.route("/user/create", methods=["POST"])
def create_user():
    global next_user_id
    uid = next_user_id
    next_user_id += 1
    user_ratings[uid] = {}
    return jsonify({"user_id": uid})

@app.route("/user/<int:uid>/ratings")
def get_ratings(uid):
    rated = user_ratings.get(uid, {})
    result = []
    for mid, r in rated.items():
        m = MOVIES[mid].copy()
        m["id"] = mid
        m["rating"] = r
        m["genre"] = ", ".join(m["genre"])
        result.append(m)
    return jsonify(result)

@app.route("/user/<int:uid>/rate", methods=["POST"])
def rate_movie(uid):
    body = request.get_json()
    movie_id = int(body["movie_id"])
    rating = float(body["rating"])
    if uid not in user_ratings:
        user_ratings[uid] = {}
    user_ratings[uid][movie_id] = rating
    return jsonify({"status": "ok", "user_id": uid, "movie_id": movie_id, "rating": rating})

@app.route("/user/<int:uid>/recommend")
def get_recommendations(uid):
    return jsonify(recommend_for_user(uid))

@app.route("/movie/<int:mid>/similar")
def get_similar(mid):
    return jsonify(similar_movies(mid))

@app.route("/stats")
def stats():
    total_ratings = sum(len(r) for r in user_ratings.values())
    mat, all_users, all_movies = build_matrix()
    density = total_ratings / (len(all_users) * len(all_movies)) * 100
    return jsonify({
        "total_users": len(user_ratings),
        "total_movies": len(MOVIES),
        "total_ratings": total_ratings,
        "matrix_density": round(density, 1),
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
