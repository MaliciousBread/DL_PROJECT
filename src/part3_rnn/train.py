import torch
import torch.nn as nn
import torch.optim as optim
import random
import os

# Special tokens matching dataset.py
PAD_TOKEN = 0
SOS_TOKEN = 1
EOS_TOKEN = 2
UNK_TOKEN = 3

def train_seq2seq(encoder, decoder, dataloader, epochs=10, lr=0.001, teacher_forcing_ratio=0.5):
    """
    Trains the Seq2Seq model using Teacher Forcing.
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    encoder = encoder.to(device)
    decoder = decoder.to(device)

    encoder_optimizer = optim.Adam(encoder.parameters(), lr=lr)
    decoder_optimizer = optim.Adam(decoder.parameters(), lr=lr)
    
    # Ignore the <pad> token so the model doesn't get rewarded for just predicting padding
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN)

    for epoch in range(epochs):
        encoder.train()
        decoder.train()
        total_loss = 0

        for input_tensor, target_tensor in dataloader:
            input_tensor, target_tensor = input_tensor.to(device), target_tensor.to(device)

            encoder_optimizer.zero_grad()
            decoder_optimizer.zero_grad()

            batch_size = input_tensor.size(0)
            target_length = target_tensor.size(1)

            # 1. Pass sequence through Encoder
            _, encoder_hidden = encoder(input_tensor)
            
            # 2. Prepare Decoder initial state
            decoder_input = torch.full((batch_size, 1), SOS_TOKEN, dtype=torch.long, device=device)
            decoder_hidden = encoder_hidden

            loss = 0
            # Flip a coin for Teacher Forcing
            use_teacher_forcing = True if random.random() < teacher_forcing_ratio else False

            # 3. Unfold the Decoder step-by-step
            for di in range(target_length):
                decoder_output, decoder_hidden = decoder(decoder_input, decoder_hidden)
                
                # Compare prediction to the actual German word at this position
                target_word = target_tensor[:, di]
                loss += criterion(decoder_output, target_word)

                if use_teacher_forcing:
                    # Feed the ACTUAL target word as the next input
                    decoder_input = target_word.unsqueeze(1) 
                else:
                    # Feed the model's PREDICTION as the next input
                    topv, topi = decoder_output.topk(1)
                    decoder_input = topi.detach()

            loss.backward()
            encoder_optimizer.step()
            decoder_optimizer.step()

            total_loss += loss.item() / target_length

        print(f"Epoch [{epoch+1}/{epochs}] | Seq2Seq Training Loss: {total_loss/len(dataloader):.4f}")

    # Save weights
    os.makedirs('results/saved_models', exist_ok=True)
    torch.save(encoder.state_dict(), 'results/saved_models/encoder.pth')
    torch.save(decoder.state_dict(), 'results/saved_models/decoder.pth')
    
    return encoder, decoder


def evaluate_sentence(encoder, decoder, sentence, input_lang, output_lang):
    """
    Translates a single English sentence into German for testing.
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    encoder.eval()
    decoder.eval()
    
    with torch.no_grad():
        # Clean and Tokenize English Input
        input_indices = [input_lang.word2idx.get(w.lower(), UNK_TOKEN) for w in sentence.split(' ')]
        input_indices.append(EOS_TOKEN)
        input_tensor = torch.tensor(input_indices, dtype=torch.long, device=device).unsqueeze(0)
        
        _, encoder_hidden = encoder(input_tensor)
        
        decoder_input = torch.tensor([[SOS_TOKEN]], device=device)
        decoder_hidden = encoder_hidden
        
        decoded_words = []
        
        for _ in range(15): # Max length
            decoder_output, decoder_hidden = decoder(decoder_input, decoder_hidden)
            topv, topi = decoder_output.topk(1)
            
            if topi.item() == EOS_TOKEN:
                break
            elif topi.item() != PAD_TOKEN and topi.item() != SOS_TOKEN:
                decoded_words.append(output_lang.idx2word[topi.item()])
                
            decoder_input = topi.squeeze().detach().unsqueeze(0)
            
        return ' '.join(decoded_words)


def calculate_bleu_score(encoder, decoder, test_pairs, input_lang, output_lang):
    """
    Calculates the BLEU metric across a subset of sentence pairs.
    """
    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    except ImportError:
        print("Note: Run '!pip install nltk' to see the exact BLEU metric.")
        return 0.0
        
    print("Calculating BLEU Score...")
    score = 0
    smooth = SmoothingFunction().method1
    
    for pair in test_pairs:
        english_sent, actual_german = pair[0], pair[1]
        predicted_german = evaluate_sentence(encoder, decoder, english_sent, input_lang, output_lang)
        
        reference = [actual_german.split(' ')]
        candidate = predicted_german.split(' ')
        
        score += sentence_bleu(reference, candidate, smoothing_function=smooth)
        
    avg_bleu = (score / len(test_pairs)) * 100
    print(f"Final Model BLEU Score: {avg_bleu:.2f}")
    return avg_bleu