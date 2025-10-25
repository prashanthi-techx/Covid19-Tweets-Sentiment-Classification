from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

def vectorize_text(train_texts, max_features=5000):
    tfidf = TfidfVectorizer(max_features=max_features)
    X = tfidf.fit_transform(train_texts)
    return tfidf, X

def train_logistic(X_train, y_train):
    model = LogisticRegression(max_iter=300)
    model.fit(X_train, y_train)
    return model

def evaluate(model, X_val, y_val):
    preds = model.predict(X_val)
    print("Accuracy:", accuracy_score(y_val, preds))
    print(classification_report(y_val, preds))
