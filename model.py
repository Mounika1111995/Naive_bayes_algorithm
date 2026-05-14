import pandas as pd
import nltk
import string
import joblib

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Download stopwords
nltk.download('stopwords')

# Load dataset
df = pd.read_csv('bbc_text_cls.csv')

# Display first rows
print(df.head())

# Initialize stemmer
ps = PorterStemmer()

# Store stopwords once (IMPORTANT FIX)
stop_words = set(stopwords.words('english'))

# Text preprocessing function
def preprocess_text(text):

    # Convert to lowercase
    text = str(text).lower()

    # Remove punctuation
    text = ''.join([char for char in text if char not in string.punctuation])

    # Tokenization
    words = text.split()

    # Remove stopwords + stemming
    words = [ps.stem(word) for word in words if word not in stop_words]

    return ' '.join(words)

# Apply preprocessing
df['processed_text'] = df['text'].apply(preprocess_text)

# Features and labels
X = df['processed_text']
y = df['labels']

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = MultinomialNB()

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f'Accuracy: {accuracy:.2f}')

print(classification_report(y_test, y_pred))

# Save model and vectorizer
joblib.dump(model, 'naive_bayes_model.pkl')

joblib.dump(vectorizer, 'vectorizer.pkl')

print('Model and vectorizer saved successfully!')