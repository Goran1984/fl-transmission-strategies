"""Checks the parameter counts and transmission sizes reported in the dissertation (Table 4.5)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from shared.measure import size_kb  # noqa: E402
from shared.models import CNNModel, LSTMModel  # noqa: E402


def count(model):
    return sum(p.numel() for p in model.parameters())


def test_cnn():
    m = CNNModel()
    assert count(m) == 421_642
    assert [p.numel() for p in m.parameters()] == [288, 32, 18_432, 64, 401_408, 128, 1_280, 10]
    assert round(size_kb(m.state_dict()), 2) == 1647.04
    assert m(torch.zeros(2, 1, 28, 28)).shape == (2, 10)


def test_lstm():
    for vocab, n, kb in ((58, 814_090, 3180.04), (65, 815_945, 3187.29)):
        m = LSTMModel(vocab)
        assert count(m) == 798_720 + 265 * vocab == n
        assert round(size_kb(m.state_dict()), 2) == kb
        assert m(torch.zeros(2, 80, dtype=torch.long)).shape == (2, 80, vocab)


if __name__ == "__main__":
    test_cnn()
    test_lstm()
    print("All tests passed.")
