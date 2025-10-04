import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# --- Component 1: The BiLSTM Encoder ---
class BiLSTMEncoder(nn.Module):
    """
    A BiLSTM Encoder that takes word IDs and returns sequence and final hidden states.
    """
    def __init__(self, vocab_size, embed_size, hidden_size, pre_trained_embeddings):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        
        if pre_trained_embeddings is not None:
            print("Loading pre-trained embeddings into the model...")
            self.embedding.weight.data.copy_(torch.from_numpy(pre_trained_embeddings))
        
        self.lstm = nn.LSTM(
            input_size=embed_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )
        self.output_size = hidden_size * 2

    def forward(self, input_ids, lengths):
        """
        - input_ids: Tensor of shape (batch_size, seq_len)
        - lengths: Tensor of shape (batch_size,)
        """
        embedded = self.embedding(input_ids)
        packed_embedded = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, (h_n, c_n) = self.lstm(packed_embedded)
        encoder_outputs, _ = pad_packed_sequence(packed_output, batch_first=True)
        return encoder_outputs

# --- Component 2: The Attention Mechanism ---
class Attention(nn.Module):
    """
    Implements Tanh (Bahdanau-style) Attention.
    """
    def __init__(self, hidden_size):
        super().__init__()
        self.attn1 = nn.Linear(hidden_size, hidden_size // 2)
        self.attn2 = nn.Linear(hidden_size // 2, 1, bias=False)

    def forward(self, encoder_outputs, mask):
        """
        - encoder_outputs: Shape (batch_size, seq_len, hidden_size)
        - mask: Shape (batch_size, seq_len)
        """
        energy = torch.tanh(self.attn1(encoder_outputs))
        attention_scores = self.attn2(energy).squeeze(2)
        attention_scores = attention_scores.masked_fill(mask, -float('inf'))
        return torch.softmax(attention_scores, dim=1)

# --- Component 3: The Final Assembled Classifier ---
class SentimentClassifier(nn.Module):
    """
    The complete classification model.
    It combines the BiLSTMEncoder, Attention, and a final linear layer.
    """
    def __init__(self, vocab_size, embed_size, hidden_size, pre_trained_embeddings):
        super().__init__()
        self.encoder = BiLSTMEncoder(vocab_size, embed_size, hidden_size, pre_trained_embeddings)
        
        # The attention layer's input size is the encoder's output size
        self.attention = Attention(hidden_size * 2)
        
        # The final linear layer takes the context vector and maps it to a single output logit
        self.classifier_head = nn.Linear(hidden_size * 2, 1)

    def forward(self, input_ids, lengths):
        """
        The full forward pass of the model.
        - input_ids: Tensor of shape (batch_size, seq_len)
        - lengths: Tensor of shape (batch_size,)
        """
        # 1. Create a padding mask (True where it's a padding token)
        # The PAD_TOKEN has an ID of 0 in our vocabulary
        mask = (input_ids == 0)
        
        # 2. Get outputs from the encoder
        # Shape: (batch_size, seq_len, hidden_size * 2)
        encoder_outputs = self.encoder(input_ids, lengths)
        
        # 3. Get attention weights
        # Shape: (batch_size, seq_len)
        attention_weights = self.attention(encoder_outputs, mask)
        
        # 4. Compute the context vector (weighted sum of encoder outputs)
        # We need to add a dimension to the weights to multiply with encoder_outputs
        # Weights: (batch_size, seq_len, 1)
        # Context: (batch_size, hidden_size * 2)
        context_vector = torch.sum(attention_weights.unsqueeze(2) * encoder_outputs, dim=1)
        
        # 5. Pass the context vector through the final linear layer to get the prediction
        # Shape: (batch_size, 1)
        logits = self.classifier_head(context_vector)
        
        return logits, attention_weights