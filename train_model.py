import numpy as np
import pandas as pd
import re
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

nltk.download('stopwords', quiet=True)

print("Loading dataset...")
news_dataset = pd.read_csv('train.csv')
print(f"Dataset loaded: {news_dataset.shape[0]} rows")

print("\nUsing subset for faster training (5000 samples)...")
news_dataset = news_dataset.sample(n=5000, random_state=42)

print("Checking for missing values...")
news_dataset = news_dataset.fillna('')

news_dataset['content'] = news_dataset['title'] + ' ' + news_dataset['text']

print("\nPreprocessing text data...")
port_stem = PorterStemmer()
stop_words = set(stopwords.words('english'))

def stemming(content):
    stemmed_content = re.sub('[^a-zA-Z]', ' ', content)
    stemmed_content = stemmed_content.lower()
    stemmed_content = stemmed_content.split()
    stemmed_content = [port_stem.stem(word) for word in stemmed_content if word not in stop_words]
    stemmed_content = ' '.join(stemmed_content)
    return stemmed_content

news_dataset['content'] = news_dataset['content'].apply(stemming)

print("Separating data and labels...")
X = news_dataset['content'].values
y = news_dataset['label'].values

y_binary = np.array([1 if label == 'real' else 0 for label in y])

print("\nConverting text to TF-IDF features...")
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(X)

print("Splitting data into training and test sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y_binary, test_size=0.2, stratify=y_binary, random_state=2)

print(f"Training set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

print("\nTraining Logistic Regression model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("Evaluating model...")
train_pred = model.predict(X_train)
train_accuracy = accuracy_score(y_train, train_pred)
print(f"Training Accuracy: {train_accuracy:.4f}")

test_pred = model.predict(X_test)
test_accuracy = accuracy_score(y_test, test_pred)
print(f"Test Accuracy: {test_accuracy:.4f}")

print("\nSaving model and vectorizer...")
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("Model training complete! Files saved: model.pkl, vectorizer.pkl")
print(f"\nModel Performance:")
print(f"  - Training Accuracy: {train_accuracy*100:.2f}%")
print(f"  - Test Accuracy: {test_accuracy*100:.2f}%")
