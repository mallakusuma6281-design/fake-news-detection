import streamlit as st
import pickle
import re
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download stopwords
nltk.download('stopwords')

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Initialize stemmer
stemmer = PorterStemmer()

# Store stopwords
stop_words = set(stopwords.words('english'))

# Text cleaning function
def clean_text(text):

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Remove punctuation
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Tokenization
    words = text.split()

    # Remove stopwords and stemming
    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# Streamlit UI
st.title("Fake News Detection System")

st.write("Enter a news article below to check whether it is REAL or FAKE.")

news = st.text_area("Enter News Text")

if st.button("Predict"):

    cleaned_news = clean_text(news)

    news_vector = vectorizer.transform([cleaned_news])

    prediction = model.predict(news_vector)

    if prediction[0] == 1:
        st.success("REAL NEWS")
    else:
        st.error("FAKE NEWS")