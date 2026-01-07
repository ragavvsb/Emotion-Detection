import streamlit as st
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

# Download NLTK data quietly
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    if not isinstance(text, str): return ""
    # Simple cleaning: lowercase, remove non-letters, stem, remove stop words
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    return " ".join([stemmer.stem(w) for w in text.split() if w not in stop_words])

@st.cache_resource
def load_and_train_model():
    url = 'https://raw.githubusercontent.com/tlkh/text-emotion-classification/master/dataset/original/text_emotion.csv'
    df = pd.read_csv(url)
    
    # Preprocess entire dataset
    df['cleaned'] = df['content'].apply(preprocess)
    
    # Create Pipeline
    pipe = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000)),
        ('clf', LogisticRegression(max_iter=1000))
    ])
    
    # Train
    pipe.fit(df['cleaned'], df['sentiment'])
    return pipe

def main():
    st.set_page_config(page_title="Emotion Detector", page_icon="🙂")
    st.title("🧠 AI Emotion Detector")
    st.write("Type a sentence below to analyze its underlying emotion.")

    with st.spinner("Training model... (this happens only once)"):
        model = load_and_train_model()

    # User Input
    user_input = st.text_area("Enter text here:", height=100, placeholder="e.g., I am feeling really great today!")

    if st.button("Analyze Emotion"):
        if user_input.strip():
            # Process and Predict
            processed_text = preprocess(user_input)
            prediction = model.predict([processed_text])[0]
            probabilities = model.predict_proba([processed_text])[0]
            
            # Display Result
            st.success(f"**Predicted Emotion:** {prediction.upper()}")
            
            # Visualization
            st.subheader("Confidence Scores")
            classes = model.classes_
            prob_df = pd.DataFrame({'Emotion': classes, 'Probability': probabilities})
            prob_df = prob_df.set_index('Emotion').sort_values(by='Probability', ascending=False)
            
            st.bar_chart(prob_df)
            
            # Detailed breakdown
            with st.expander("See detailed probabilities"):
                st.table(prob_df.style.format("{:.2%}"))

        else:
            st.warning("Please enter some text first.")

if __name__ == "__main__":
    main()