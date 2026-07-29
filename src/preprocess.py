import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

import os

# Ensure NLTK data is stored in /tmp for read-only serverless filesystems (e.g. Vercel)
nltk_data_dir = os.path.join('/tmp', 'nltk_data')
if not os.path.exists(nltk_data_dir):
    try:
        os.makedirs(nltk_data_dir, exist_ok=True)
    except Exception:
        pass

if nltk_data_dir not in nltk.data.path:
    nltk.data.path.append(nltk_data_dir)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    try:
        nltk.download('stopwords', download_dir=nltk_data_dir, quiet=True)
    except Exception:
        nltk.download('stopwords', quiet=True)

stemmer = PorterStemmer()
try:
    stop_words = set(stopwords.words('english'))
except Exception:
    stop_words = set()

def preprocess_text(text: str) -> str:
    """
    Preprocess input text:
    1. Lowercase
    2. Remove URLs, HTML tags, special chars, numbers
    3. Remove punctuation
    4. Remove stopwords
    5. Apply Stemming
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # Convert to lower case
    text = text.lower()

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Remove non-alphabetical characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Tokenize by whitespace
    tokens = text.split()

    # Remove stopwords and apply Porter Stemming
    cleaned_tokens = [stemmer.stem(word) for word in tokens if word not in stop_words and len(word) > 2]

    return " ".join(cleaned_tokens)

def combine_title_and_text(title: str, text: str) -> str:
    """
    Combines headline title and body text into a single preprocessed feature string.
    """
    full_str = f"{title or ''} {text or ''}"
    return preprocess_text(full_str)
