# In main.py
import torch
import random
import pandas as pd
from utils.preprocess import IMDBProcessor

# --- Configuration ---
torch.manual_seed(42)
random.seed(42)
DATA_CSV_PATH = 'data/imdb_dataset.csv'
PROCESSED_DATA_PATH = 'data/processed_imdb.pt'
MIN_DF = 10

def main():
    print("Starting IMDB Data Processing Pipeline...")
    
    # --- Load the pre-split dataset ---
    print(f"\n--- Loading data from '{DATA_CSV_PATH}' ---")
    try:
        df = pd.read_csv(DATA_CSV_PATH)
    except FileNotFoundError:
        print(f"Error: '{DATA_CSV_PATH}' not found.")
        print("Please run 'python scripts/prepare_imdb_data.py' first.")
        return

    # Separate texts and labels by split
    texts = {split: df[df.exp_split == split]['text'].tolist() for split in df.exp_split.unique()}
    labels = {split: df[df.exp_split == split]['label'].tolist() for split in df.exp_split.unique()}

    # --- Initialize the Processor ---
    processor = IMDBProcessor()

    # --- Step 3: Tokenize all splits ---
    tokenized_texts = {split: processor.clean_and_tokenize(t) for split, t in texts.items()}

    # --- Step 4: Build Vocabulary from TRAINING data only ---
    processor.build_vocab(tokenized_texts['train'], min_df=MIN_DF)

    # --- Step 5 & 6: Numericalize all splits and Create Embedding Matrix ---
    sequences = {split: processor.numericalize(t) for split, t in tokenized_texts.items()}
    processor.create_embedding_matrix()

    # --- Save processed data ---
    print(f"\n--- Saving all processed data to '{PROCESSED_DATA_PATH}' ---")
    processed_data = {
        'sequences': sequences,
        'labels': labels,
        'word2idx': processor.word2idx,
        'idx2word': processor.idx2word,
        'embedding_matrix': processor.embedding_matrix
    }
    torch.save(processed_data, PROCESSED_DATA_PATH)
    print("Processing complete. Data is ready for model training.")

if __name__ == '__main__':
    main()