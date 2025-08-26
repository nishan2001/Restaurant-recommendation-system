from flask import Flask, jsonify, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# ---------- Load CSV ----------
DF = pd.read_csv("all_restaurants_reviews.csv")
DF.columns = [c.strip().lower() for c in DF.columns]
DF.rename(columns={"restaurant_name": "restaurant"}, inplace=True)
DF["rating"] = pd.to_numeric(DF["rating"], errors="coerce").fillna(0).astype(int)
DF["sentiment"] = DF["rating"].apply(lambda r: "Positive" if r >= 3 else "Negative")

# ---------- Load SVM Model ----------
# Make sure you have svm_model.pkl and tfidf_vectorizer.pkl
svm_model = joblib.load("svm_model.pkl")
tfidf_vectorizer = joblib.load("tfidf_vectorizer.pkl")

# ---------- Helper function ----------
def summarize_for(name: str):
    name = (name or "").strip().lower()
    if not name:
        return None

    sub = DF[DF["restaurant"].str.lower().str.contains(name)]
    if sub.empty:
        return None

    total = int(len(sub))
    avg_rating = round(float(sub["rating"].mean()), 2)
    rating_counts = {str(i): int((sub["rating"] == i).sum()) for i in range(1, 6)}
    pos = int((sub["sentiment"] == "Positive").sum())
    neg = int((sub["sentiment"] == "Negative").sum())
    examples_pos = sub[sub["sentiment"] == "Positive"]["cleaned_review"].head(3).tolist()
    examples_neg = sub[sub["sentiment"] == "Negative"]["cleaned_review"].head(3).tolist()
    display_name = sub["restaurant"].value_counts().idxmax()

    return {
        "restaurant": display_name,
        "total_reviews": total,
        "average_rating": avg_rating,
        "rating_counts": rating_counts,
        "positive": pos,
        "negative": neg,
        "examples": {"positive": examples_pos, "negative": examples_neg},
    }

# ---------- Routes ----------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/restaurants")
def restaurants():
    names = sorted(DF["restaurant"].dropna().unique().tolist())
    return jsonify(names)

@app.route("/api/summary")
def summary():
    name = request.args.get("restaurant", "")
    result = summarize_for(name)
    if result is None:
        return jsonify({"error": "Restaurant not found"}), 404
    return jsonify(result)

# ---------- New route: predict sentiment ----------
@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.json
    review = data.get("review", "").strip()
    if not review:
        return jsonify({"error": "Empty review"}), 400

    X = tfidf_vectorizer.transform([review])
    pred = svm_model.predict(X)[0]
    sentiment = "Positive" if pred == 1 else "Negative"
    return jsonify({"review": review, "sentiment": sentiment})

if __name__ == "__main__":
    app.run(debug=True)
