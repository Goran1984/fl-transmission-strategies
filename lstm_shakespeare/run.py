"""Character-level LSTM on Tiny Shakespeare: parameter-weight versus gradient transmission (dissertation, Section 3.3)."""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from shared.data import shakespeare_loader     # noqa: E402
from shared.measure import STRATEGIES, run_experiment  # noqa: E402
from shared.models import LSTMModel            # noqa: E402

EPOCHS, BATCH_SIZE = 1, 16


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strategy", choices=STRATEGIES, required=True)
    ap.add_argument("--fraction", type=float, default=0.01, help="0.01 (1%%) or 1.0 (100%%)")
    ap.add_argument("--runs", type=int, default=None,
                    help="default: 100 for 1%% of the data, 25 for the full data")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out-dir", default="./results")
    a = ap.parse_args()
    if a.seed is not None:
        torch.manual_seed(a.seed)
    runs = a.runs or (100 if a.fraction < 1 else 25)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader, vocab_size = shakespeare_loader(a.data_dir, a.fraction, BATCH_SIZE)
    model = LSTMModel(vocab_size).to(device)
    name = f"lstm_shakespeare_{a.strategy}_{int(round(a.fraction * 100))}pct"
    run_experiment(name, model, loader, EPOCHS, a.strategy, runs, device, a.out_dir)


if __name__ == "__main__":
    main()
