import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)   # remove urls
    text = re.sub(r'[^a-zA-Z]', ' ', text)                # keep letters
    words = text.lower().split()
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    return ' '.join(words)
