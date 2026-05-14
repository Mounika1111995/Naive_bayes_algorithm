import streamlit as st
import joblib
import nltk
import string

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords')

# Load model and vectorizer
model = joblib.load('naive_bayes_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

# Stemmer
ps = PorterStemmer()

# Preprocessing function
def preprocess_text(text):
    text = text.lower()

    text = ''.join([char for char in text if char not in string.punctuation])

    words = text.split()

    words = [ps.stem(word) for word in words if word not in stopwords.words('english')]

    return ' '.join(words)

# Streamlit UI
st.title('BBC News Text Classification App')

st.write('Enter news text to predict category')

user_input = st.text_area('Enter Text Here')

if st.button('Predict'):
    processed_input = preprocess_text(user_input)

    vector_input = vectorizer.transform([processed_input])

    prediction = model.predict(vector_input)

    st.success(f'Predicted Category: {prediction[0]}')