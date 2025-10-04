# In plot_roc_curve.py
import torch
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import os
from tqdm import tqdm # <-- THIS LINE WAS ADDED

from model.bilstm import SentimentClassifier
from utils.data import IMDBDataset, collate_fn

# --- Configuration ---
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
PROCESSED_DATA_PATH = 'data/processed_imdb.pt'
MODEL_PATH = 'saved_models/best_model.pt'
BATCH_SIZE = 64
HIDDEN_SIZE = 128

def plot_roc(y_true, y_pred, roc_auc):
    """Generates and saves the ROC curve plot."""
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=14)
    plt.ylabel('True Positive Rate', fontsize=14)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=16)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True)
    
    # Save the plot
    output_path = 'roc_curve.png'
    plt.savefig(output_path)
    print(f"\nROC curve plot saved to '{output_path}'")
    plt.show()

def main():
    # --- 1. Load Data ---
    print("Loading processed data...")
    data = torch.load(PROCESSED_DATA_PATH, map_location=DEVICE)
    
    test_seq = data['sequences']['test']
    test_labels = data['labels']['test']
    
    test_dataset = IMDBDataset(test_seq, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    # --- 2. Load Model ---
    print(f"Loading best model from '{MODEL_PATH}'...")
    embedding_matrix = data['embedding_matrix']
    model = SentimentClassifier(
        vocab_size=len(data['word2idx']),
        embed_size=embedding_matrix.shape[1],
        hidden_size=HIDDEN_SIZE,
        pre_trained_embeddings=embedding_matrix
    ).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    # --- 3. Get Predictions ---
    print("Generating predictions on the test set...")
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Predicting"):
            ids, lengths = batch['ids'].to(DEVICE), batch['lengths'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            
            logits, _ = model(ids, lengths)
            preds = torch.sigmoid(logits)
            
            all_preds.extend(preds.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())
    
    # --- 4. Calculate AUC and Plot ---
    roc_auc = auc(*roc_curve(all_labels, all_preds)[:2])
    print(f"\nCalculated Test Set ROC-AUC: {roc_auc:.4f}")
    plot_roc(all_labels, all_preds, roc_auc)

if __name__ == '__main__':
    main()