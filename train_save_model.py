import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import joblib

# Load CSV
df = pd.read_csv("all_restaurants_reviews.csv")
df["sentiment"] = df["rating"].apply(lambda r: 1 if r >= 3 else 0)  # 1=Positive, 0=Negative

# TF-IDF
tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df["cleaned_review"])
y = df["sentiment"]

# Train SVM
model = LinearSVC()
model.fit(X, y)

# Save model and vectorizer
joblib.dump(model, "svm_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully!")
