import string
from nltk.stem import PorterStemmer
from .search_utils import load_stop_words

def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

def remove_stop_words(tokens: list[str]) -> list[str]:
    stop_words = load_stop_words()
    filtered_words = []
    for word in tokens:
        if word not in stop_words:
            filtered_words.append(word)
    return filtered_words

def stem_tokens(tokens: list[str]) -> list[str]:
    stemmer = PorterStemmer()
    stemmed_tokens = []
    for token in tokens:
        stemmed_token = stemmer.stem(token)
        stemmed_tokens.append(stemmed_token)
    return stemmed_tokens

def tokenize_text(text: str) -> list[str]:
    text = preprocess_text(text)
    tokens = text.split()

    valid_tokens = []
    for token in tokens:
        if token:
            valid_tokens.append(token)

    filtered_tokens = remove_stop_words(valid_tokens)
    filtered_tokens = stem_tokens(filtered_tokens)
    return filtered_tokens
