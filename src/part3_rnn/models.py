import torch
import torch.nn as nn
import torch.nn.functional as F

class EncoderRNN(nn.Module):
    """
    Encodes the input sequence into a dense hidden state context vector.
    """
    def __init__(self, input_size, hidden_size, dropout_p=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        
        # Translates word indexes into dense math vectors
        self.embedding = nn.Embedding(input_size, hidden_size)
        
        # GRU is used instead of a basic RNN to prevent vanishing gradients
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, input_seq):
        embedded = self.dropout(self.embedding(input_seq))
        output, hidden = self.gru(embedded)
        return output, hidden

class DecoderRNN(nn.Module):
    """
    Decodes the hidden state context vector into the target language.
    """
    def __init__(self, hidden_size, output_size, dropout_p=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        
        self.embedding = nn.Embedding(output_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        
        # The output layer maps back to the exact size of our German vocabulary
        self.out = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, decoder_input, hidden):
        # The decoder processes one word at a time
        embedded = self.dropout(self.embedding(decoder_input))
        
        output, hidden = self.gru(embedded, hidden)
        
        # Squeeze out the sequence dimension since it's 1 word at a time
        prediction = self.out(output.squeeze(1))
        
        return prediction, hidden