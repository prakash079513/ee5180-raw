# In run_analysis.py
import torch
from torch.utils.data import DataLoader
import numpy as np
from sklearn.cluster import KMeans
from tqdm import tqdm
import os
from itertools import combinations
import warnings

from model.bilstm import SentimentClassifier
from utils.data import IMDBDataset, collate_fn

# --- Helper Functions ---

def weighted_kendall_tau(list1, list2, weights):
    """Calculates the Weighted Kendall's Tau based on the Shieh (1998) formula."""
    if len(list1) != len(list2) or len(list1) != len(weights):
        raise ValueError("All lists must have the same length.")
    
    n = len(list1)
    numerator = 0
    denominator = 0
    
    # Consider all pairs of items (i, j)
    for i, j in combinations(range(n), 2):
        pair_weight = weights[i] + weights[j]
        agreement_score = np.sign(list1[i] - list1[j]) * np.sign(list2[i] - list2[j])
        
        numerator += pair_weight * agreement_score
        denominator += pair_weight
        
    return numerator / denominator if denominator != 0 else 0

def estimate_mi_for_rank(hidden_states_for_rank, logits_for_rank, n_clusters_hidden, n_clusters_logits):
    """
    Estimates Mutual Information for a given rank's collected hidden states and logits.
    Follows the paper's method of discretizing via k-means clustering.
    """
    # 1. Cluster hidden states
    # Find the optimal number of clusters (N) between 50-200
    actual_n_clusters_hidden = n_clusters_hidden
    while True:
        kmeans_hidden = KMeans(n_clusters=actual_n_clusters_hidden, random_state=42, n_init=10)
        hidden_labels = kmeans_hidden.fit_predict(hidden_states_for_rank)
        # Check if each centroid has at least two samples
        if np.all(np.bincount(hidden_labels) >= 2):
            break
        actual_n_clusters_hidden -= 1
        if actual_n_clusters_hidden < 50:
            warnings.warn("Could not find a suitable number of clusters for hidden states with min 2 samples.")
            return 0 # Cannot calculate MI
    
    # 2. Cluster output logits
    kmeans_logits = KMeans(n_clusters=n_clusters_logits, random_state=42, n_init=10)
    # Reshape logits to be (n_samples, 1) for k-means
    logits_labels = kmeans_logits.fit_predict(logits_for_rank.reshape(-1, 1))

    # 3. Calculate MI from discrete cluster labels
    # p(x,y)
    joint_prob = np.zeros((actual_n_clusters_hidden, n_clusters_logits))
    for h_label, l_label in zip(hidden_labels, logits_labels):
        joint_prob[h_label, l_label] += 1
    joint_prob /= len(hidden_labels)

    # p(x) and p(y)
    marginal_prob_hidden = np.sum(joint_prob, axis=1)
    marginal_prob_logits = np.sum(joint_prob, axis=0)

    # I(X;Y) = sum( p(x,y) * log( p(x,y) / (p(x)*p(y)) ) )
    mi = 0
    for i in range(actual_n_clusters_hidden):
        for j in range(n_clusters_logits):
            if joint_prob[i, j] > 1e-10: # Avoid log(0)
                mi += joint_prob[i, j] * np.log(joint_prob[i, j] / (marginal_prob_hidden[i] * marginal_prob_logits[j]))
    
    return mi

# --- Configuration ---
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
PROCESSED_DATA_PATH = 'data/processed_imdb.pt'
MODEL_PATH = 'saved_models/best_model.pt'
BATCH_SIZE = 1 # We must process one sentence at a time
HIDDEN_SIZE = 128
# MI Estimation Parameters from the paper
K_RANKS_TO_ANALYZE = 15 # Based on 10th percentile of IMDB lengths (~179)
N_CLUSTERS_LOGITS = 5
N_CLUSTERS_HIDDEN_START = 200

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

    # --- 2. Gather Hidden States, Attentions, and Logits ---
    print("Step 1/4: Gathering hidden states, attentions, and logits from the test set...")
    # These lists will store data for every token in the test set
    all_sorted_attentions = []
    all_sorted_hidden_states = []
    all_logits = [] # To be clustered later

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Analyzing"):
            ids, lengths = batch['ids'].to(DEVICE), batch['lengths'].to(DEVICE)
            
            encoder_outputs = model.encoder(ids, lengths)
            mask = (ids == 0)
            attention_weights = model.attention(encoder_outputs, mask)
            context_vector = torch.sum(attention_weights.unsqueeze(2) * encoder_outputs, dim=1)
            logits = model.classifier_head(context_vector)
            
            true_len = lengths.item()
            # We only care about the actual words, not <sos>, <eos>, or padding
            attn_np = attention_weights[0, 1:true_len-1].cpu().numpy()
            hidden_states = encoder_outputs[0, 1:true_len-1, :].cpu().numpy()
            
            # Sort both hidden states and attention weights by attention's ranking
            sort_indices = np.argsort(attn_np)[::-1] # Descending
            all_sorted_attentions.append(attn_np[sort_indices])
            all_sorted_hidden_states.append(hidden_states[sort_indices])
            all_logits.append(logits.item())

    # --- 3. Group Hidden States by Rank and Calculate MI ---
    print("\nStep 2/4: Grouping hidden states by rank and estimating MI for each rank...")
    
    # Create "bins" to hold all hidden states and logits for a given rank
    ranked_hidden_states = [[] for _ in range(K_RANKS_TO_ANALYZE)]
    ranked_logits = [[] for _ in range(K_RANKS_TO_ANALYZE)]

    for i in range(len(all_sorted_hidden_states)):
        # For each sentence, add its hidden states and logit to the correct rank bin
        for rank in range(min(K_RANKS_TO_ANALYZE, len(all_sorted_hidden_states[i]))):
            ranked_hidden_states[rank].append(all_sorted_hidden_states[i][rank])
            ranked_logits[rank].append(all_logits[i])

    # Calculate MI for each rank
    mi_profile = []
    for rank in tqdm(range(K_RANKS_TO_ANALYZE), desc="Calculating MI"):
        if len(ranked_hidden_states[rank]) < N_CLUSTERS_HIDDEN_START:
            # Not enough data to cluster reliably
            mi = 0
        else:
            mi = estimate_mi_for_rank(
                hidden_states_for_rank=np.array(ranked_hidden_states[rank]),
                logits_for_rank=np.array(ranked_logits[rank]),
                n_clusters_hidden=N_CLUSTERS_HIDDEN_START,
                n_clusters_logits=N_CLUSTERS_LOGITS
            )
        mi_profile.append(mi)

    # --- 4. Create Grand Average Attention Profile ---
    print("\nStep 3/4: Creating the grand average attention profile...")
    padded_attentions = [np.pad(l, (0, K_RANKS_TO_ANALYZE - len(l)), 'constant') for l in all_sorted_attentions]
    avg_attention_profile = np.mean([p[:K_RANKS_TO_ANALYZE] for p in padded_attentions], axis=0)
    
    # --- 5. Calculate Final Correlation ---
    print("\nStep 4/4: Calculating the final Weighted Kendall's Tau...")
    
    correlation_score = weighted_kendall_tau(
        list1=mi_profile, 
        list2=avg_attention_profile, 
        weights=avg_attention_profile
    )
    
    print("\n" + "="*50)
    print("--- FINAL RESULT (SINGLE RUN) ---")
    print(f"Weighted Kendall Correlation: {correlation_score:.4f}")
    print("="*50)

if __name__ == '__main__':
    main()