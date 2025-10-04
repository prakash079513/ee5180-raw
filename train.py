# In train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score
from tqdm import tqdm
import os

from model.bilstm import SentimentClassifier
from utils.data import IMDBDataset, collate_fn

# --- Logic from datasetBC.py ---
def filter_and_sort_data(sequences, labels, min_len=6):
    original_size = len(sequences)
    indices = [i for i, seq in enumerate(sequences) if len(seq) > min_len + 2]
    sequences = [sequences[i] for i in indices]
    labels = [labels[i] for i in indices]
    print(f"Filtered from {original_size} to {len(sequences)} samples (min_len > {min_len})")
    sorted_indices = np.argsort([len(seq) for seq in sequences])
    sequences = [sequences[i] for i in sorted_indices]
    labels = [labels[i] for i in sorted_indices]
    return sequences, labels

# --- Configuration ---
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
PROCESSED_DATA_PATH = 'data/processed_imdb.pt'
MODEL_SAVE_PATH = 'saved_models/'
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

# --- Final Hyperparameters from the original codebase ---
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 8
HIDDEN_SIZE = 128
WEIGHT_DECAY = 1e-5

def train_epoch(model, dataloader, optimizer, criterion):
    model.train()
    total_loss = 0
    for batch in tqdm(dataloader, desc="Training"):
        ids, lengths, labels = batch['ids'].to(DEVICE), batch['lengths'].to(DEVICE), batch['labels'].to(DEVICE).unsqueeze(1)
        optimizer.zero_grad()
        logits, _ = model(ids, lengths)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

def evaluate(model, dataloader, criterion):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            ids, lengths, labels = batch['ids'].to(DEVICE), batch['lengths'].to(DEVICE), batch['labels'].to(DEVICE).unsqueeze(1)
            logits, _ = model(ids, lengths)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            preds = torch.sigmoid(logits)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    avg_loss = total_loss / len(dataloader)
    roc_auc = roc_auc_score(all_labels, all_preds)
    accuracy = accuracy_score(all_labels, np.round(all_preds))
    return avg_loss, roc_auc, accuracy

def main():
    data = torch.load(PROCESSED_DATA_PATH)
    
    print("\nApplying final filtering and sorting...")
    train_seq_filtered, train_labels_filtered = filter_and_sort_data(data['sequences']['train'], data['labels']['train'])
    dev_seq, dev_labels = filter_and_sort_data(data['sequences']['dev'], data['labels']['dev'])
    test_seq, test_labels = filter_and_sort_data(data['sequences']['test'], data['labels']['test'])

    print("\nCreating Datasets and DataLoaders...")
    train_dataset = IMDBDataset(train_seq_filtered, train_labels_filtered)
    dev_dataset = IMDBDataset(dev_seq, dev_labels)
    test_dataset = IMDBDataset(test_seq, test_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    print("\nInitializing model...")
    embedding_matrix = data['embedding_matrix']
    model = SentimentClassifier(
        vocab_size=len(data['word2idx']),
        embed_size=embedding_matrix.shape[1],
        hidden_size=HIDDEN_SIZE,
        pre_trained_embeddings=embedding_matrix
    ).to(DEVICE)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_roc_auc = 0.0
    print("\nStarting training...")
    for epoch in range(NUM_EPOCHS):
        print(f"\n--- Epoch {epoch + 1}/{NUM_EPOCHS} ---")
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        dev_loss, dev_roc_auc, dev_accuracy = evaluate(model, dev_loader, criterion)
        print(f"Epoch {epoch + 1} | Train Loss: {train_loss:.4f} | Dev Loss: {dev_loss:.4f}")
        print(f"Dev Accuracy: {dev_accuracy:.4f} | Dev ROC-AUC: {dev_roc_auc:.4f}")
        
        if dev_roc_auc > best_roc_auc:
            best_roc_auc = dev_roc_auc
            torch.save(model.state_dict(), os.path.join(MODEL_SAVE_PATH, 'best_model.pt'))
            print(f"Model saved! New best ROC-AUC: {best_roc_auc:.4f}")

    print("\n--- Final Evaluation on Test Set ---")
    model.load_state_dict(torch.load(os.path.join(MODEL_SAVE_PATH, 'best_model.pt')))
    test_loss, test_roc_auc, test_accuracy = evaluate(model, test_loader, criterion)
    print(f"\n--- FINAL RESULTS ---\nTest Accuracy: {test_accuracy:.4f}\nTest ROC-AUC: {test_roc_auc:.4f}")
    print("Replication complete! Our target accuracy was ~0.90.")

if __name__ == '__main__':
    main()