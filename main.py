import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Ensure NLTK resources are available (download if needed - usually done once)
import nltk
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')
    nltk.download('punkt')

# Sample User Data (browsing history and social media posts)
user_data = {
    'user_id': [1, 1, 1, 2, 2, 2],
    'text': [
        "AI revolutionizing healthcare diagnostics",
        "New study on climate change impacts",
        "Machine learning algorithms for fraud detection",
        "Local sports team wins championship",
        "Cooking recipes for Italian cuisine",
        "Gardening tips for beginners"
    ]
}

user_df = pd.DataFrame(user_data)

# Sample News Articles
news_articles = {
    'article_id': [101, 102, 103, 104, 105, 106, 107],
    'title': [
        "AI in Medical Imaging",
        "Climate Change Report",
        "Fraud Detection with ML",
        "Sports News: Local Team",
        "Italian Pasta Recipes",
        "Beginner's Guide to Gardening",
        "Political Analysis"
    ],
    'content': [
        "Using artificial intelligence to analyze medical images for early disease detection.",
        "A comprehensive report on the latest climate change findings and projections.",
        "Applying machine learning techniques to identify and prevent fraudulent transactions.",
        "Coverage of the local sports team's championship victory.",
        "Delicious and easy-to-follow recipes for classic Italian pasta dishes.",
        "Simple gardening tips and tricks for beginners to grow their own vegetables and flowers.",
        "In-depth analysis of current political events and policies."
    ]
}

news_df = pd.DataFrame(news_articles)

# Preprocessing (Tokenization, Stop Word Removal)
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    word_tokens = word_tokenize(text)
    filtered_sentence = [w for w in word_tokens if not w.lower() in stop_words]
    return " ".join(filtered_sentence)

user_df['processed_text'] = user_df['text'].apply(preprocess_text)
news_df['processed_content'] = news_df['content'].apply(preprocess_text)

# Interest Extraction (TF-IDF Vectorization)
vectorizer = TfidfVectorizer()

# Combine user browsing history for each user
user_profiles = user_df.groupby('user_id')['processed_text'].apply(' '.join).reset_index()

user_vectors = vectorizer.fit_transform(user_profiles['processed_text'])
news_vectors = vectorizer.transform(news_df['processed_content'])

# Calculate Cosine Similarity
cosine_similarities = cosine_similarity(user_vectors, news_vectors)

# Recommendation Function
def recommend_articles(user_id, top_n=3):
    user_index = user_profiles[user_profiles['user_id'] == user_id].index[0]
    similarities = cosine_similarities[user_index]
    top_indices = np.argsort(similarities)[::-1][:top_n]
    recommended_articles = news_df.iloc[top_indices][['article_id', 'title']]
    return recommended_articles

# Example Recommendation for User 1
user_id = 1
recommendations = recommend_articles(user_id)
print(f"Recommended articles for user {user_id}:\n{recommendations}")

# Example Recommendation for User 2
user_id = 2
recommendations = recommend_articles(user_id)
print(f"\nRecommended articles for user {user_id}:\n{recommendations}")