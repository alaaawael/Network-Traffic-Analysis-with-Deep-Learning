# Network Traffic Analysis with Deep Learning

Classify network packets as normal or malicious with a small neural network, then sniff live traffic and label it as it arrives.

![Training curves](images/kdd-training-curves.png)

Training and validation accuracy and loss for each of the 20 epochs.

## What it does

Two halves in one script. First it trains a classifier on the KDD Cup 1999 dataset to separate normal traffic from attacks. Then it captures real packets from a network interface with Scapy, turns each one into the same feature vector the model was trained on, and prints a prediction for every packet while writing them to a log.

The problem it solves: an intrusion detector that only works on a saved CSV is not an intrusion detector. This one runs against live traffic.

## Features

- Loads and preprocesses the KDD Cup 1999 10% subset (41 features, one label)
- Trains a Keras classifier on the processed features and reports accuracy and loss curves
- Generates adversarial examples with the Fast Gradient Method to test how brittle the model is
- Captures live packets with Scapy and classifies each one in real time
- Writes every prediction to `packet_log.txt` with a timestamp

## Tech stack

- Python 3
- TensorFlow / Keras
- Scapy for packet capture
- pandas, NumPy, scikit-learn
- Matplotlib for the training plots

## Project structure

```
Network-Traffic-Analysis-with-Deep-Learning/
├── SourceCode.py          # training, evaluation, adversarial examples, live capture
├── requirements.txt
├── LICENSE                # MIT
├── output.jpg             # training accuracy and loss curves
├── output example.jpg     # example console output during capture
└── packet_log.txt         # predictions written during a capture run
```

## Setup

```bash
git clone https://github.com/alaaawael/Network-Traffic-Analysis-with-Deep-Learning.git
cd Network-Traffic-Analysis-with-Deep-Learning

python -m venv venv
# Windows: venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

Then get the data, either way round:

1. Download `kddcup.data_10_percent.gz` from the [KDD Cup 1999 page](https://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html) and unzip it, or let scikit-learn fetch it:

   ```python
   from sklearn.datasets import fetch_kddcup99
   data = fetch_kddcup99(percent10=True)
   ```

2. Set the dataset path at the top of `SourceCode.py`.

That is everything the training and evaluation path needs. The live capture half needs root and a network interface (administrator on Windows, `sudo` on macOS and Linux), so if you want to reproduce the results below, the training path is the one to follow.

## Usage

```bash
python SourceCode.py
```

The script trains the model, prints the evaluation, then sniffs on the interface named in the script (default `Wi-Fi`) for about 30 seconds. Change the interface name to your own, which you can list with:

```python
from scapy.all import get_if_list
print(get_if_list())
```

Predictions look like this and are also appended to `packet_log.txt`:

```
2026-05-23 17:11:04 | 192.168.1.7 -> 142.250.200.14 | TCP | normal (0.98)
2026-05-23 17:11:05 | 192.168.1.7 -> 45.33.32.156   | TCP | malicious (0.87)
```

## Results

A 20-epoch run on the KDD Cup 1999 10% file: 494,021 training rows, 163,027 test rows.

| Metric | Value |
| --- | --- |
| Test accuracy | 0.9988 |
| Test loss | 0.0060 |
| Accuracy after the FGM attack (eps 0.1) | 0.743 |
| Loss after the FGM attack (eps 0.1) | 2.27 |

Per class:

| Class | Precision | Recall |
| --- | --- | --- |
| dos | ~1.00 | ~1.00 |
| normal | ~1.00 | ~1.00 |
| probe | 0.99 | 0.96 |
| r2l | 0.87 | 0.88 |
| u2r | 0.00 | 0.00 |

Two things to read these numbers with. Roughly 79% of the dataset is `dos` traffic, so a model that handles `dos` and `normal` already scores close to 1.0, and the headline accuracy is flattered by that mix. And `u2r` is not learned at all: 19 test samples, none of them caught. The `r2l` and `u2r` rows are where a detector like this would actually be judged, and they are the weak part.

The adversarial rows say the rest: the same model falls from 0.9988 to 0.743 under a small FGM perturbation. KDD Cup 1999 is also an old dataset with easier attack classes than real traffic, so treat the clean accuracy as a sanity check rather than a production claim.

## What I learned

- Turning raw packets into the feature vector a model expects, which is most of the work in any traffic classifier.
- Feature scaling and label encoding for a wide tabular dataset.
- Why adversarial examples matter: a small perturbation changes the prediction, which says a lot about how much a model like this can be trusted.
- Capturing packets with Scapy and running inference inside the capture callback without dropping traffic.

## What is next

- Wrap the classifier behind a FastAPI endpoint so packets can be scored from another process.
- Train on a modern dataset (CICIDS2017) and compare.
- Add a rolling window that flags a burst of malicious packets rather than single packets.
- Package it with Docker, with `--net=host` for capture.

## License

MIT, see [LICENSE](LICENSE).
