"""Create a small synthetic text classification dataset."""
import os
import random
import torch
from torch.utils.data import TensorDataset

random.seed(42)
torch.manual_seed(42)

# Synthetic spam vs ham-style messages for binary text classification
spam_templates = [
    "WINNER! You have won a free prize. Click here to claim now.",
    "Urgent: Your account needs verification. Update your details immediately.",
    "Free entry in a 2 million draw. Text YES to enter.",
    "Congratulations! You are our lucky winner. Call now to collect.",
    "Limited time offer. Buy one get one free. Act fast.",
]
ham_templates = [
    "Hi, are we still meeting for lunch tomorrow at noon?",
    "The project report is ready. I will send it after review.",
    "Can you pick up groceries on your way home?",
    "Reminder: team meeting at 3pm in conference room B.",
    "Thanks for your help with the presentation earlier.",
]

def generate_samples(count=200):
    texts, labels = [], []
    for _ in range(count // 2):
        texts.append(random.choice(spam_templates))
        labels.append(1)  # spam
        texts.append(random.choice(ham_templates))
        labels.append(0)  # ham
    return texts, labels

def main():
    texts, labels = generate_samples(400)

    # Simple tokenization: character-level or whitespace split -> vocab
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for t in texts:
        for w in t.lower().split():
            if w not in vocab:
                vocab[w] = len(vocab)

    def encode(text, max_len=32):
        ids = [vocab.get(w, vocab["<UNK>"]) for w in text.lower().split()]
        if len(ids) < max_len:
            ids += [vocab["<PAD>"]] * (max_len - len(ids))
        return ids[:max_len]

    input_ids = torch.tensor([encode(t) for t in texts], dtype=torch.long)
    targets = torch.tensor(labels, dtype=torch.long)

    os.makedirs("data", exist_ok=True)
    torch.save({
        "input_ids": input_ids,
        "labels": targets,
        "vocab": vocab,
    }, "data/text_classifier_data.pt")
    print(f"Saved dataset: {len(texts)} samples, vocab size {len(vocab)}")

if __name__ == "__main__":
    main()
