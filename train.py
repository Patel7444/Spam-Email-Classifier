import pandas as pd
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
from sklearn.pipeline import Pipeline
import joblib

# Download NLTK stopwords
nltk.download('stopwords')

# Load your dataset (USE YOUR EXACT PATH)
df = pd.read_csv(r"C:\Users\Arth patel\OneDrive\Attachments\Desktop\AI ML\spam email classifier\data\spam.csv", encoding='latin1')

# Use correct columns from your file
X = df['text']          # Email text
y = df['label_num']     # 0 (ham), 1 (spam)

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Pipeline
model = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english')),
    ('clf', MultinomialNB())
])

# Train
model.fit(X_train, Y_train)

# Predict
y_pred = model.predict(X_test)

# Metrics
accuracy = accuracy_score(Y_test, y_pred)
precision = precision_score(Y_test, y_pred)
recall = recall_score(Y_test, y_pred)
f1 = f1_score(Y_test, y_pred)

# Print results
print("📊 Model Performance Metrics:")
print("----------------------------------")
print("Accuracy  :", accuracy)
print("Precision :", precision)
print("Recall    :", recall)
print("F1-Score  :", f1)
print("\nClassification Report:\n")
print(classification_report(Y_test, y_pred))

# Save model
joblib.dump(model, r"C:\Users\Arth patel\OneDrive\Attachments\Desktop\AI ML\spam email classifier\model\saved_model.pkl")
print("\nModel saved successfully!")