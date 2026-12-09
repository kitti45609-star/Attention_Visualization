
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import re

from model.encoder import Encoder
from model.decoder import Decoder

# SETTINGS
EPOCHS = 10
BATCH_SIZE = 64
MAX_LEN = 15
EMBEDDING_SIZE = 64
HIDDEN_SIZE = 128
DEVICE = torch.device("cpu")

print("Loading dataset...")
df = pd.read_csv("dataset/translation.csv")
df = df.dropna().iloc[:10000]

def tokenize(sentence):
    return re.findall(r"\w+|[^\w\s]", str(sentence).lower())

print("Preparing vocabulary...")
en_sentences = [tokenize(x)[:MAX_LEN-2] for x in df.iloc[:, 0]]
fr_sentences = [tokenize(x)[:MAX_LEN-2] for x in df.iloc[:, 1]]

def build_vocab(sentences):
    counter = Counter()
    for sentence in sentences:
        counter.update(sentence)
    vocab = {"<pad>": 0, "<unk>": 1, "<sos>": 2, "<eos>": 3}
    for word, _ in counter.most_common():
        if word not in vocab:
            vocab[word] = len(vocab)
    return vocab

en_vocab = build_vocab(en_sentences)
fr_vocab = build_vocab(fr_sentences)

class TranslationDataset(Dataset):
    def __len__(self):
        return len(en_sentences)

    def __getitem__(self, index):
        source = [2] + [en_vocab.get(w, 1) for w in en_sentences[index]] + [3]
        target = [2] + [fr_vocab.get(w, 1) for w in fr_sentences[index]] + [3]
        return source, target

def collate_fn(batch):
    sources, targets = zip(*batch)
    sources = [s[:MAX_LEN] for s in sources]
    targets = [t[:MAX_LEN] for t in targets]
    max_source = max(map(len, sources))
    max_target = max(map(len, targets))

    source_tensor = torch.zeros(len(batch), max_source, dtype=torch.long)
    target_tensor = torch.zeros(len(batch), max_target, dtype=torch.long)

    for i, sentence in enumerate(sources):
        source_tensor[i, :len(sentence)] = torch.tensor(sentence)
    for i, sentence in enumerate(targets):
        target_tensor[i, :len(sentence)] = torch.tensor(sentence)

    return source_tensor, target_tensor

loader = DataLoader(
    TranslationDataset(),
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

print("Creating attention model...")
encoder = Encoder(len(en_vocab), EMBEDDING_SIZE, HIDDEN_SIZE).to(DEVICE)
decoder = Decoder(len(fr_vocab), EMBEDDING_SIZE, HIDDEN_SIZE).to(DEVICE)

criterion = nn.CrossEntropyLoss(ignore_index=0)
optimizer = torch.optim.Adam(
    list(encoder.parameters()) + list(decoder.parameters()),
    lr=0.001
)

print("Starting training...")

for epoch in range(EPOCHS):
    encoder.train()
    decoder.train()
    total_loss = 0

    for batch_no, (source, target) in enumerate(loader, 1):
        source = source.to(DEVICE)
        target = target.to(DEVICE)

        optimizer.zero_grad()

        encoder_outputs, hidden = encoder(source)
        decoder_input = target[:, 0].unsqueeze(1)

        loss = 0

        for step in range(1, target.size(1)):
            prediction, hidden, _ = decoder(
                decoder_input, hidden, encoder_outputs
            )
            loss += criterion(prediction, target[:, step])
            decoder_input = target[:, step].unsqueeze(1)

        loss = loss / max(target.size(1) - 1, 1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(decoder.parameters()), 1.0
        )
        optimizer.step()

        total_loss += loss.item()

        if batch_no % 25 == 0:
            print(f"Epoch {epoch+1} - Batch {batch_no}/{len(loader)}")

    average_loss = total_loss / len(loader)
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {average_loss:.4f}")

torch.save({
    "encoder": encoder.state_dict(),
    "decoder": decoder.state_dict(),
    "en_vocab": en_vocab,
    "fr_vocab": fr_vocab,
    "embedding_size": EMBEDDING_SIZE,
    "hidden_size": HIDDEN_SIZE
}, "model/translation_model.pth")

print("Training completed!")
print("Improved model saved successfully!")
