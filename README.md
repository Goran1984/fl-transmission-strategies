# Parameter-Weight versus Gradient Transmission in Federated Learning

Implementation of the empirical evaluation of FL data-transmission strategies in the
dissertation (Chapter 3, Section 3.3; results in Chapter 4, Section 4.3).

The evaluation compares the two dense transmission strategies of federated learning (FL),
without any compression, sparsification or quantization:

* **Parameter weights:** the client trains its local model and sends the final weights and biases.
* **Gradients:** the client trains in the same way, and also accumulates and averages the
  mini-batch gradients in each epoch; it sends the averaged gradients of the last epoch.

For each strategy, the client-side process is timed and the size of the update is recorded.

## Repository layout

| Path | Content |
|---|---|
| `shared/models.py` | CNN (MNIST) and character-level LSTM (Shakespeare) |
| `shared/data.py` | 1% and 100% data subsets, sequence construction |
| `shared/measure.py` | Timed client process for both strategies, size calculation, CSV output |
| `cnn_mnist/run.py` | CNN on MNIST |
| `lstm_shakespeare/run.py` | LSTM on Tiny Shakespeare |
| `tests/test_model_sizes.py` | Parameter counts and transmission sizes of Table 4.5 |

## Models

| CNN (MNIST) | Parameters |
|---|---|
| Conv 1 → 32 filters, 3 × 3, stride 1, padding 1, ReLU, 2 × 2 max-pool | 320 |
| Conv 32 → 64 filters, 3 × 3, stride 1, padding 1, ReLU, 2 × 2 max-pool | 18,496 |
| Fully connected 3,136 → 128, ReLU | 401,536 |
| Fully connected 128 → 10 | 1,290 |
| **Total** | **421,642** |

| LSTM (Shakespeare), vocabulary of V characters | Parameters |
|---|---|
| Embedding V → 8 | 8V |
| LSTM layer 1, 256 hidden units | 272,384 |
| LSTM layer 2, 256 hidden units | 526,336 |
| Fully connected 256 → V, applied at every time step | 257V |
| **Total** | **798,720 + 265V** (814,090 for V = 58; 815,945 for V = 65) |

## Experimental settings

| Setting | CNN, MNIST | LSTM, Tiny Shakespeare |
|---|---|---|
| Loss, optimizer | Cross-entropy, Adam, lr 0.001 | Cross-entropy, Adam, lr 0.001 |
| Local epochs | 5 | 1 |
| Mini-batch size | 32 | 16 |
| Input | 28 × 28 images, pixels scaled to [0, 1] | Overlapping 80-character sequences; target shifted by one character |
| 1% scenario | First 600 of 60,000 images (19 mini-batches per epoch) | First 11,153 of 1,115,394 characters: 11,073 sequences, 58 characters (693 mini-batches) |
| 100% scenario | 60,000 images (1,875 mini-batches per epoch) | 1,115,314 sequences, 65 characters (69,708 mini-batches) |
| Repetitions | 100 (1%), 25 (100%) | 100 (1%), 25 (100%) |
| Value type | float32 (4 bytes) | float32 (4 bytes) |

One client is simulated: with 1% of the data, it holds the share of one of 100 clients.

**Computation time** is the wall-clock time from the start of local training until the update
is ready for transmission; for the gradient strategy, it includes the accumulation and averaging
of the gradients. Extracting the update and the network transfer are not timed.
**Transmission size** is the number of values in the update × 4 bytes, reported in KB
(1 KB = 1,024 bytes).

The experiments of the dissertation were run on an Intel Xeon E5-2650 v2 processor with 96 GB
of memory under Windows Server 2019 (Section 3.5). Computation times depend on the hardware;
transmission sizes do not.

## Usage

```bash
pip install -r requirements.txt

python cnn_mnist/run.py --strategy parameters --fraction 0.01
python cnn_mnist/run.py --strategy gradients  --fraction 0.01
python cnn_mnist/run.py --strategy parameters --fraction 1.0
python cnn_mnist/run.py --strategy gradients  --fraction 1.0

python lstm_shakespeare/run.py --strategy parameters --fraction 0.01
python lstm_shakespeare/run.py --strategy gradients  --fraction 0.01
python lstm_shakespeare/run.py --strategy parameters --fraction 1.0
python lstm_shakespeare/run.py --strategy gradients  --fraction 1.0

python tests/test_model_sizes.py
```

Options: `--runs` (default 100 for 1%, 25 for 100%), `--seed` (optional), `--data-dir`
(default `./data`; MNIST and Tiny Shakespeare are downloaded automatically) and `--out-dir`
(default `./results`). Each run prints the time of every repetition and writes a CSV file,
for example `results/cnn_mnist_gradients_1pct.csv`, with the time and size of each
repetition and the average.

## Results reported in the dissertation (Table 4.5)

| Model | Strategy | 1%: time (s) | 1%: size (KB) | 100%: time (s) | 100%: size (KB) |
|---|---|---|---|---|---|
| CNN, MNIST | Parameters | 3.04 | 1647.04 | 391.85 | 1647.04 |
| CNN, MNIST | Gradients | 4.14 | 1647.04 | 415.43 | 1647.04 |
| LSTM, Shakespeare | Parameters | 46.03 | 3180.04 | 5947.54 | 3187.29 |
| LSTM, Shakespeare | Gradients | 65.64 | 3180.04 | 7135.62 | 3187.29 |

Both strategies transmit exactly the same number of values, so their sizes are equal; the
gradient strategy needs more computation time because of the accumulation and averaging.
