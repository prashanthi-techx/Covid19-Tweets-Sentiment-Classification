import os
from src.data_loader import load_data
from src.preprocess import clean_text
from src.models import vectorize_text, train_logistic, evaluate
from sklearn.model_selection import train_test_split

DATA_DIR = "data"
TRAIN_CSV = os.path.join(DATA_DIR, "Corona_NLP_train.csv")
TEST_CSV = os.path.join(DATA_DIR, "Corona_NLP_test.csv")

def main():
    print("Loading data...")
    train_df, test_df = load_data(TRAIN_CSV, TEST_CSV)

    print("Cleaning text (this may take a while)...")
    train_df['clean_text'] = train_df['OriginalTweet'].apply(clean_text)

    print("Vectorizing text...")
    tfidf, X = vectorize_text(train_df['clean_text'], max_features=5000)
    y = train_df['Sentiment']

    print("Train/validation split...")
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training model...")
    model = train_logistic(X_train, y_train)

    print("Evaluating on validation set...")
    evaluate(model, X_val, y_val)

if __name__ == "__main__":
    main()
