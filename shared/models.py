"""Models of the empirical evaluation (dissertation, Section 3.3.4)."""
import torch.nn as nn


class CNNModel(nn.Module):
    """CNN for MNIST: 421,642 parameters.

    conv1: 1 -> 32 filters, 3x3, stride 1, padding 1, ReLU, 2x2 max-pool (stride 2)   320
    conv2: 32 -> 64 filters, 3x3, stride 1, padding 1, ReLU, 2x2 max-pool (stride 2)  18,496
    fc1:   64*7*7 = 3,136 -> 128, ReLU                                                401,536
    fc2:   128 -> 10 (one output per digit class)                                     1,290
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


class LSTMModel(nn.Module):
    """Character-level LSTM for Shakespeare: 798,720 + 265V parameters (V = vocabulary size).

    embedding: V -> 8                                  8V
    lstm:      2 stacked layers, 256 hidden units      272,384 + 526,336
    fc:        256 -> V (next-character scores)        257V

    The output layer is applied at every time step, so the next character is
    predicted at every position of the input sequence.
    """

    def __init__(self, vocab_size, embedding_dim=8, hidden_dim=256, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        x, _ = self.lstm(x)
        return self.fc(x)
