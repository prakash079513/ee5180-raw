# In utils/preprocess.py
import re
from tqdm import tqdm
import spacy
from collections import Counter
import numpy as np
import torch
from torchtext.vocab import FastText

# --- Constants for Special Tokens ---
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"

try:
    nlp = spacy.load("en_core_web_sm", disable=["parser", "tagger", "ner"])
except IOError:
    print("Spacy 'en_core_web_sm' model not found. Please run 'python -m spacy download en_core_web_sm'")
    exit()

class IMDBProcessor:
    def __init__(self):
        self.word2idx = None
        self.idx2word = None
        self.embedding_matrix = None

    def clean_and_tokenize(self, texts):
        print("Cleaning and tokenizing texts...")
        tokenized_texts = []
        for text in tqdm(texts):
            text = re.sub(r"\s+", " ", text.strip())
            tokens = [token.text.lower() for token in nlp(text)]
            tokens = ["qqq" if any(char.isdigit() for char in word) else word for word in tokens]
            tokenized_texts.append(tokens)
        return tokenized_texts

    def build_vocab(self, tokenized_train_texts, min_df):
        print(f"Building vocabulary with min_df={min_df}...")
        
        # Calculate document frequency
        doc_freq = Counter()
        for tokens in tokenized_train_texts:
            doc_freq.update(set(tokens))

        # Filter words by min_df
        vocab_words = [word for word, count in doc_freq.items() if count >= min_df]
        
        # --- Replicate the exact vocabulary index mapping ---
        self.word2idx = {}
        self.word2idx[PAD_TOKEN] = 0
        self.word2idx[UNK_TOKEN] = 1
        self.word2idx[SOS_TOKEN] = 2
        self.word2idx[EOS_TOKEN] = 3
        
        # Add the rest of the vocabulary, shifting indices by 4
        for i, word in enumerate(vocab_words):
            self.word2idx[word] = i + 4
            
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
        print(f"Vocabulary built. Target size should be ~13916. Actual size: {len(self.word2idx)}")

    def numericalize(self, tokenized_texts):
        print("Numericalizing sequences...")
        sequences = []
        unk_idx = self.word2idx[UNK_TOKEN]
        sos_idx = self.word2idx[SOS_TOKEN]
        eos_idx = self.word2idx[EOS_TOKEN]

        for tokens in tqdm(tokenized_texts):
            sequence = [sos_idx]
            for token in tokens:
                sequence.append(self.word2idx.get(token, unk_idx))
            sequence.append(eos_idx)
            sequences.append(sequence)
        return sequences

    def create_embedding_matrix(self, cache_dir='.vector_cache'):
        print("Loading FastText vectors and creating embedding matrix...")
        # Using modern torchtext.vocab to load pre-trained vectors
        fasttext = FastText(language='simple', cache=cache_dir)
        
        vocab_size = len(self.word2idx)
        embed_dim = fasttext.dim
        self.embedding_matrix = np.zeros((vocab_size, embed_dim))
        
        found_words = 0
        for word, idx in self.word2idx.items():
            if word in fasttext.stoi:
                self.embedding_matrix[idx] = fasttext[word].numpy()
                found_words += 1
            else:
                # Words not found in FastText will be initialized randomly
                self.embedding_matrix[idx] = np.random.randn(embed_dim)
        
        # Ensure PAD token embedding is all zeros
        self.embedding_matrix[self.word2idx[PAD_TOKEN]] = np.zeros(embed_dim)
        
        print(f"Found {found_words} / {vocab_size} words in FastText vocabulary.")
        print("Embedding matrix created.")