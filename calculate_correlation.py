# In calculate_correlation.py
import torch
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os
from itertools import combinations

from model.bilstm import SentimentClassifier
from utils.data import IMDBDataset, collate_fn

# --- Placeholder & Helper Functions ---

def calculate_mutual_information(hidden_states, model_output_prob):
    """
    *** PLACEHOLDER FUNCTION ***
    This function needs to be replaced with the actual MI calculation.
    It should take the hidden states for a sentence and the final model
    prediction probability and return an MI score for each hidden state.
    
    Args:
        hidden_states (Tensor): Shape (seq_len, hidden_size * 2)
        model_output_prob (float): The final sigmoid prediction for this sentence.

    Returns:
        np.ndarray: An array of MI scores, shape (seq_len,)
    """
    # For now, we return random values as a placeholder.
    # Replace this with the real implementation.
    seq_len = hidden_states.shape[0]
    return np.random.rand(seq_len)

def weighted_kendall_tau(list1, list2, weights):
    """
    Calculates the Weighted Kendall's Tau based on the Shieh (1998) formula.
    """
    if len(list1) != len(list2) or len(list1) != len(weights):
        raise ValueError("All lists must have the same length.")
    
    n = len(list1)
    numerator = 0
    denominator = 0
    
    # Consider all pairs of items (i, j)
    for i, j in combinations(range(n), 2):
        # Calculate the weight of the pair
        pair_weight = weights[i] + weights[j]
        
        # Determine if the pair is concordant or discordant
        agreement_score = np.sign(list1[i] - list1[j]) * np.sign(list2[i] - list2[j])
        
        numerator += pair_weight * agreement_score
        denominator += pair_weight
        
    return numerator / denominator if denominator != 0 else 0

# --- Configuration ---
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
PROCESSED_DATA_PATH = 'data/processed_imdb.pt'
MODEL_PATH = 'saved_models/best_model.pt'
BATCH_SIZE = 1 # We process one sentence at a time for this analysis
HIDDEN_SIZE = 128

def main():
    # --- 1. Load Data & Model ---
    print("Loading data and best model...")
    data = torch.load(PROCESSED_DATA_PATH, map_location=DEVICE)
    test_dataset = IMDBDataset(data['sequences']['test'], data['labels']['test'])
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    embedding_matrix = data['embedding_matrix']
    model = SentimentClassifier(
        vocab_size=len(data['word2idx']),
        embed_size=embedding_matrix.shape[1],
        hidden_size=HIDDEN_SIZE,
        pre_trained_embeddings=embedding_matrix
    ).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    # --- 2. Gather Attention and MI for the entire test set ---
    print("Gathering attention and MI values from the test set...")
    all_sorted_attentions = []
    all_sorted_mis = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Analyzing"):
            ids, lengths = batch['ids'].to(DEVICE), batch['lengths'].to(DEVICE)
            
            # --- Get intermediate and final outputs from the model ---
            # We need the hidden states (encoder_outputs) for the MI calculation
            encoder_outputs = model.encoder(ids, lengths)
            mask = (ids == 0)
            attention_weights = model.attention(encoder_outputs, mask)
            context_vector = torch.sum(attention_weights.unsqueeze(2) * encoder_outputs, dim=1)
            logits = model.classifier_head(context_vector)
            prediction_prob = torch.sigmoid(logits).item()

            # --- Process this single sentence ---
            true_len = lengths.item()
            attn_np = attention_weights[0, :true_len].cpu().numpy()
            
            # Call the MI function (currently a placeholder)
            hidden_states_np = encoder_outputs[0, :true_len, :].cpu()
            mi_np = calculate_mutual_information(hidden_states_np, prediction_prob)

            # Sort both attention and MI according to attention's ranking
            sort_indices = np.argsort(attn_np)[::-1] # Descending
            sorted_attn = attn_np[sort_indices]
            sorted_mi = mi_np[sort_indices]

            all_sorted_attentions.append(sorted_attn)
            all_sorted_mis.append(sorted_mi)

    # --- 3. Create the "Grand Average" Profiles ---
    print("\nCreating the grand average profiles across the test set...")
    max_len = max(len(l) for l in all_sorted_attentions)
    
    # Pad all lists to the same length to average them
    padded_attentions = [np.pad(l, (0, max_len - len(l))) for l in all_sorted_attentions]
    padded_mis = [np.pad(l, (0, max_len - len(l))) for l in all_sorted_mis]
    
    avg_attention_profile = np.mean(padded_attentions, axis=0)
    avg_mi_profile = np.mean(padded_mis, axis=0)
    
    # --- 4. Calculate Final Correlation ---
    print("Calculating the final Weighted Kendall's Tau...")
    
    # We use the average attention profile as the weights, as per the paper
    correlation_score = weighted_kendall_tau(
        list1=avg_mi_profile, 
        list2=avg_attention_profile, 
        weights=avg_attention_profile
    )
    
    print("\n--- FINAL RESULT ---")
    print(f"Weighted Kendall Correlation (single run): {correlation_score:.4f}")

if __name__ == '__main__':
    main()