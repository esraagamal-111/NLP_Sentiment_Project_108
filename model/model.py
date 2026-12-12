import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence



class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, emedding_dim = 64, hidden_dim = 64, dropout= 0.3):
        super().__init__()
        # Embedding Layer
        self.embedding = nn.Embedding(
            vocab_size , embedding_dim = emedding_dim, padding_idx= 0 
        )

        # LSTM Layer
        self.lstm = nn.LSTM(
            input_size= emedding_dim, 
            hidden_size= hidden_dim,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):
        embedded = self.embedding(x)
        packed = pack_padded_sequence(
            embedded, 
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )
        _,(hidden,_) = self.lstm(packed)
        features = self.dropout(hidden[-1])
        return self.fc(features).squeeze(1)