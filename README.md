# ResNet vs Plain CNN on CIFAR-10

This project accompanies the paper review of *Deep Residual Learning for Image
Recognition* (He et al., CVPR 2016). It implements, from scratch, a plain CNN
(no skip connections) and a residual CNN (hand-written residual blocks, not
`torchvision.models.resnet*`), and trains both on CIFAR-10 under an identical
experimental setup for a fair comparison.

## Project structure

```
resnet_project/
├── README.md
├── requirements.txt
├── src/
│   ├── models.py     # PlainCNN and ResNetCIFAR (custom BasicBlock) definitions
│   └── train.py       # training loop, plots, confusion matrices, comparison table
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

A GPU is strongly recommended but not required. On CPU, reduce `--epochs`
for a quicker (lower-accuracy) run.

## Running

```bash
cd src
python train.py --epochs 20 --batch-size 128 --lr 0.1
        aslo use this link to run it on colab https://colab.research.google.com/drive/1wIsmVsl6_HXJYodWPCR6lcSCf_dU5a7b?usp=sharing
```

The first run downloads CIFAR-10 automatically (via `torchvision.datasets.CIFAR10`,
~170 MB) into `./data`. All results are written to `./outputs/`:

- `loss_curves.png` — train/val loss for both models, overlaid
- `accuracy_curves.png` — train/val accuracy for both models, overlaid
- `confusion_matrix_PlainCNN.png`, `confusion_matrix_ResNet.png`
- `comparison_table.csv` — params, final test accuracy, training time, best val accuracy
- `run_summary.json` — full per-epoch history + metadata, for building the report
- `PlainCNN_weights.pt`, `ResNet_weights.pt` — trained weights

### Useful flags

| Flag | Default | Meaning |
|---|---|---|
| `--epochs` | 20 | epochs to train, same for both models |
| `--batch-size` | 128 | same for both models |
| `--lr` | 0.1 | initial SGD learning rate (cosine-annealed) |
| `--momentum` | 0.9 | SGD momentum |
| `--weight-decay` | 5e-4 | L2 regularization |
| `--blocks-per-stage` | 3 3 3 | blocks per stage; depth = 6n+2 (default = 20 layers, applied identically to both models) |

Both models share: dataset, preprocessing/normalization, data augmentation
(random crop + horizontal flip), batch size, optimizer, learning-rate
schedule, and number of epochs — the only architectural difference is the
presence of the residual shortcut connections.

## Sanity-checking the models without training

```bash
cd src
python models.py
```

This runs a forward pass on a dummy batch and prints output shape and
trainable parameter count for both models, so you can confirm the code
works before committing to a full training run.

## figures and and results

![Accuracy curve](outputs/accuracy_curves.png)
![Training Loss Curves](outputs/loss_curves.png)
![Confusion Matrix for the Plain CNN](outputs/confusion_matrix_PlainCNN.png) ![Confusion Matrix for Resnet](outputs/confusion_matrix_ResNet.png)

[Comparison Table](outputs/comparison_table.csv)