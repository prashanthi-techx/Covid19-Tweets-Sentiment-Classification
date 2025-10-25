import pandas as pd

def load_data(train_path, test_path):
    """
    Load CSV files and return two pandas DataFrames.
    """
    train_df = pd.read_csv(train_path, encoding='latin-1')
    test_df = pd.read_csv(test_path, encoding='latin-1')
    return train_df, test_df
