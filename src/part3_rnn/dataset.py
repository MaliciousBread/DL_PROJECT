import os
import torch
import urllib.request
import zipfile
import unicodedata
import re
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

# ==========================================
# 1. Global Configuration & Special Tokens
# ==========================================
# We cap the maximum sentence length to 15 to prevent the RNN's 
# Backpropagation Through Time (BPTT) from overflowing your 4GB RTX 2050 VRAM.
MAX_LENGTH = 15 

PAD_TOKEN = 0
BOS_TOKEN = 1 # Beginning of Sequence
EOS_TOKEN = 2 # End of Sequence
UNK_TOKEN = 3 # Unknown Word

# ==========================================
# 2. Vocabulary Construction
# ==========================================
class Vocabulary:
    """Maps words to integer indices and vice versa."""
    def __init__(self, name):
        self.name = name
        self.word2idx = {"<pad>": PAD_TOKEN, "<bos>": BOS_TOKEN, "<eos>": EOS_TOKEN, "<unk>": UNK_TOKEN}
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.word2count = {}
        self.n_words = 4  # Start counting after the 4 special tokens

    def add_sentence(self, sentence):
        for word in sentence.split(' '):
            self.add_word(word)

    def add_word(self, word):
        if word not in self.word2idx:
            self.word2idx[word] = self.n_words
            self.word2count[word] = 1
            self.idx2word[self.n_words] = word
            self.n_words += 1
        else:
            self.word2count[word] += 1

# ==========================================
# 3. Data Cleaning & Tokenization
# ==========================================
def unicode_to_ascii(s):
    return ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn')

def normalize_string(s):
    """Lowercases, trims, and removes non-letter characters."""
    s = unicode_to_ascii(s.lower().strip())
    s = re.sub(r"([.!?])", r" \1", s)
    s = re.sub(r"[^a-zA-Z.!?äöüß]+", r" ", s) # Keeps German umlauts
    return s.strip()

def filter_pair(p):
    """Filters out sentences that are too long for our VRAM."""
    return len(p[0].split(' ')) < MAX_LENGTH and len(p[1].split(' ')) < MAX_LENGTH

# ==========================================
# 4. PyTorch Dataset & Padding (Collate)
# ==========================================
class TranslationDataset(Dataset):
    def __init__(self, pairs, input_lang, output_lang):
        self.pairs = pairs
        self.input_lang = input_lang
        self.output_lang = output_lang

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        # Convert words to integer indexes and append the <eos> token
        input_sentence = self.pairs[idx][0]
        target_sentence = self.pairs[idx][1]
        
        input_tensor = [self.input_lang.word2idx.get(w, UNK_TOKEN) for w in input_sentence.split(' ')]
        input_tensor.append(EOS_TOKEN)
        
        target_tensor = [self.output_lang.word2idx.get(w, UNK_TOKEN) for w in target_sentence.split(' ')]
        target_tensor.append(EOS_TOKEN)
        
        return torch.tensor(input_tensor, dtype=torch.long), torch.tensor(target_tensor, dtype=torch.long)

def collate_fn(batch):
    """
    Dynamically pads sequences in a batch to the length of the longest sequence in that specific batch.
    This is drastically more memory efficient than padding everything to MAX_LENGTH.
    """
    inputs, targets = zip(*batch)
    
    # Pad sequences with the <pad> token
    padded_inputs = pad_sequence(inputs, padding_value=PAD_TOKEN, batch_first=True)
    padded_targets = pad_sequence(targets, padding_value=PAD_TOKEN, batch_first=True)
    
    return padded_inputs, padded_targets

# ==========================================
# 5. Main Execution Function
# ==========================================
def get_translation_dataloaders(batch_size=64):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"NLP Pipeline utilizing device: {device}")

    # Ensure the raw data folder exists
    os.makedirs('../data/raw', exist_ok=True)
    zip_path = '../data/raw/deu-eng.zip'
    txt_path = '../data/raw/deu.txt'

    # Download the dataset if it doesn't exist (using the standard Tatoeba dataset)
    if not os.path.exists(txt_path):
        if os.path.exists(zip_path):
            print("Found local deu-eng.zip! Extracting offline...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall('../data/raw/')
            print("Extraction complete!")
        else:
            raise FileNotFoundError(
                "Cannot reach the server. Please download 'https://www.manythings.org/anki/deu-eng.zip' "
                "via your web browser and place the zip file exactly at 'data/raw/deu-eng.zip'."
            )

    # Read and clean the lines
    print("Building vocabulary and filtering sequences...")
    lines = open(txt_path, encoding='utf-8').read().strip().split('\n')
    
    pairs = []
    for l in lines:
        # The file format is: English \t German \t Attribution
        parts = l.split('\t')
        if len(parts) >= 2:
            pairs.append([normalize_string(parts[0]), normalize_string(parts[1])])
            
    # Filter by MAX_LENGTH
    pairs = [p for p in pairs if filter_pair(p)]
    
    # Build Vocabularies
    input_lang = Vocabulary("english")
    output_lang = Vocabulary("german")
    
    for pair in pairs:
        input_lang.add_sentence(pair[0])
        output_lang.add_sentence(pair[1])
        
    print(f"Counted words: {input_lang.n_words} English | {output_lang.n_words} German")
    print(f"Total valid sentence pairs: {len(pairs)}")

    # Create the DataLoader
    dataset = TranslationDataset(pairs, input_lang, output_lang)
    
    # Note: We do NOT push data to the GPU here. Sequences will be pushed batch-by-batch during training.
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    
    return dataloader, input_lang, output_lang