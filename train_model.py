import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

# Load dataset (must have 'review' and 'genre')
df = pd.read_csv("data/IMDB_Bollywood_Movie_Reviews_100.csv")

X = df['review']
y = df['genre']  # changed from sentiment to genre

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# TF-IDF vectorizer
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Define models
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "SVM": LinearSVC()
}

best_model = None
best_acc = 0

for name, clf in models.items():
    clf.fit(X_train_tfidf, y_train)
    y_pred = clf.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n=== {name} ===")
    print("Accuracy:", acc)
    print(classification_report(y_test, y_pred))
    
    if acc > best_acc:
        best_acc = acc
        best_model = clf

print("\n✅ Best Model Selected:", best_model)

# Save model & vectorizer
joblib.dump(best_model, "genre_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("✅ Genre model and vectorizer saved!")
