# In scripts/prepare_imdb_data.py
import pickle
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import requests
import os

def download_file(url, filename):
    """Downloads a file if it doesn't exist."""
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        try:
            r = requests.get(url, stream=True)
            r.raise_for_status()
            with open(filename, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            print("Download complete.")
        except requests.exceptions.RequestException as e:
            print(f"Error downloading {filename}: {e}")
            exit()
    else:
        print(f"{filename} already exists.")

def prepare_imdb_data():
    """
    Replicates the logic from imdb.ipynb:
    1. Downloads the necessary pkl and json files.
    2. Loads the pre-numericalized data.
    3. Filters reviews to keep only those with length < 400.
    4. Performs the exact train/dev/test split with random_state=1378.
    5. Inverts the vocabulary to convert numbers back to text.
    6. Saves the final filtered and split data to 'data/imdb_dataset.csv'.
    """
    # Ensure data directory exists
    os.makedirs('data', exist_ok=True)
    
    # Download the required files
    download_file('https://s3.amazonaws.com/text-datasets/imdb_full.pkl', 'data/imdb_full.pkl')
    download_file('https://s3.amazonaws.com/text-datasets/imdb_word_index.json', 'data/imdb_word_index.json')

    print("\nProcessing data...")
    # Load data
    data = pickle.load(open('data/imdb_full.pkl', 'rb'))
    vocab = json.load(open('data/imdb_word_index.json'))
    inv_vocab = {idx: word for word, idx in vocab.items()}
    
    (X_train, y_train), (X_test, y_test) = data

    # Filter by length < 400
    train_indices = [i for i, x in enumerate(X_train) if len(x) < 400]
    test_indices = [i for i, x in enumerate(X_test) if len(x) < 400]

    # Split train set into train and dev (validation)
    train_indices_split, dev_indices_split = train_test_split(train_indices, train_size=0.8, random_state=1378)
    
    # Split test set into a smaller test set and a remainder (which is discarded)
    test_indices_split, _ = train_test_split(test_indices, train_size=0.2, random_state=1378)

    # Create final datasets
    X = {'train': [X_train[i] for i in train_indices_split],
         'dev': [X_train[i] for i in dev_indices_split],
         'test': [X_test[i] for i in test_indices_split]}
    
    y = {'train': [y_train[i] for i in train_indices_split],
         'dev': [y_train[i] for i in dev_indices_split],
         'test': [y_test[i] for i in test_indices_split]}

    # Invert sequences from indices to text
    def invert_and_join(sequences):
        texts = [[inv_vocab.get(idx, '?') for idx in doc] for doc in sequences]
        return [" ".join(text) for text in texts]

    # Combine into a single DataFrame
    df_rows = []
    for split in ['train', 'dev', 'test']:
        texts = invert_and_join(X[split])
        for i, text in enumerate(texts):
            df_rows.append({'text': text, 'label': y[split][i], 'exp_split': split})
            
    df = pd.DataFrame(df_rows)
    output_path = 'data/imdb_dataset.csv'
    df.to_csv(output_path, index=False)
    print(f"\nFiltered and split data saved to '{output_path}'")
    print("\nSplit sizes:")
    print(df['exp_split'].value_counts())

if __name__ == '__main__':
    prepare_imdb_data()