"""Data of the empirical evaluation (dissertation, Section 3.3.5).

One client is simulated. With fraction=0.01 the client holds the first 1% of the
training data (the share of one of 100 clients); with fraction=1.0 it holds all of it.
"""
import os
import urllib.request

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

SHAKESPEARE_URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/master/"
                   "data/tinyshakespeare/input.txt")
SEQ_LENGTH = 80


def mnist_loader(data_dir, fraction, batch_size=32):
    """First `fraction` of the 60,000 MNIST training images; pixels scaled to [0, 1]."""
    train = datasets.MNIST(root=data_dir, train=True, download=True,
                           transform=transforms.ToTensor())
    size = int(fraction * len(train))          # 600 for 1%, 60,000 for 100%
    subset = Subset(train, range(size))
    return DataLoader(subset, batch_size=batch_size, shuffle=True)


class ShakespeareDataset(Dataset):
    """Overlapping sequences of SEQ_LENGTH characters, one starting at every position.

    The target of each sequence is the same sequence shifted forward by one character.
    """

    def __init__(self, encoded, seq_length=SEQ_LENGTH):
        self.data = torch.tensor(encoded, dtype=torch.long)
        self.seq_length = seq_length

    def __len__(self):
        return len(self.data) - self.seq_length

    def __getitem__(self, idx):
        seq = self.data[idx:idx + self.seq_length]
        target = self.data[idx + 1:idx + 1 + self.seq_length]
        return seq, target


def shakespeare_loader(data_dir, fraction, batch_size=16):
    """First `fraction` of the 1,115,394 characters of Tiny Shakespeare.

    Returns the loader and the vocabulary size (58 characters for 1%, 65 for 100%).
    """
    path = os.path.join(data_dir, "tinyshakespeare", "input.txt")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("Downloading Tiny Shakespeare ...")
        urllib.request.urlretrieve(SHAKESPEARE_URL, path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    text = text[:int(fraction * len(text))]   # 11,153 characters for 1%
    chars = sorted(set(text))
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    dataset = ShakespeareDataset([char_to_idx[ch] for ch in text])
    return DataLoader(dataset, batch_size=batch_size, shuffle=True), len(chars)
