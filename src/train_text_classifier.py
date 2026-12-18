"""Lightweight text classification with PyTorch (no HuggingFace, no LoRA)."""

import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class SimpleClassifier(nn.Module):
    def __init__(self, vocab_size, hidden_size=128, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 128, padding_idx=0)
        self.pooling = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(128, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, input_ids, attention_mask):
        x = self.embedding(input_ids)  # (batch, seq_len, 128)
        x = x.permute(0, 2, 1)  # (batch, 128, seq_len)
        x = self.pooling(x).squeeze(-1)  # (batch, 128)
        return self.classifier(x)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=32)
    parser.add_argument("--output_dir", default="models/text_classifier")
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}", flush=True)

    # Load dataset created by create_dataset.py
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "text_classifier_data.pt")
    if not os.path.exists(data_path):
        print("Dataset not found. Run src/create_dataset.py first.", flush=True)
        return

    data = torch.load(data_path, weights_only=False)
    input_ids = data["input_ids"].to(device)
    labels = data["labels"].to(device)
    vocab = data["vocab"]

    dataset = TensorDataset(input_ids, labels)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    model = SimpleClassifier(vocab_size=len(vocab)).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} of {total:,} total", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total_count = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb, None)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == yb).sum().item()
            total_count += yb.size(0)
        train_acc = correct / total_count

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb, None)
                pred = logits.argmax(dim=1)
                val_correct += (pred == yb).sum().item()
                val_total += yb.size(0)
        val_acc = val_correct / val_total

        print(
            f"Epoch {epoch+1}/{args.epochs} - train_acc {train_acc:.4f} - val_acc {val_acc:.4f}",
            flush=True,
        )

    os.makedirs(args.output_dir, exist_ok=True)
    model_path = os.path.join(args.output_dir, "model.pt")
    torch.save(model.state_dict(), model_path)
    # Save vocab too
    import json
    with open(os.path.join(args.output_dir, "vocab.json"), "w") as f:
        json.dump(vocab, f)
    print(f"Model saved to {model_path}", flush=True)


if __name__ == "__main__":
    main()
