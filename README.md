# Neural Network from Scratch & Comparison with Spiking Neural Networks

A complete multi-layer neural network pipeline for MNIST, built with **NumPy only** (no PyTorch, TensorFlow, JAX or Keras). It covers data preparation, a linear baseline, forward pass, backpropagation, gradient checking, optimizers, experiments, evaluation, and a small Spiking Neural Network (SNN) comparison.

## Results

| Model | Test accuracy |
|---|---|
| Linear classifier baseline | 0.9220 |
| ANN 784-128-64-10 (ReLU, Xavier, Adam, L2 1e-3) | **0.9698** |
| SNN 784-64-10 (surrogate BPTT, 5k train) | about 0.86 (1k test) |

Final ANN: 8 epochs, batch 128, lr 0.001, about 47 s training time.

## Setup

```bash
pip install -r requirements.txt
```

Run all commands from the project root.

## Quick start

```bash
python -m src.data.load_data              # download MNIST to data/raw/mnist
python -m src.data.preprocessing          # create data/processed/*.npy (takes a moment)
python -m experiments.run_final_evaluation  # train final model, print test accuracy
```

## Project structure

```
neural-network-from-scratch/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/mnist/            MNIST .gz files
│   └── processed/            X_train.npy ... y_test.npy
├── notebooks/                01 to 10, each runs without errors
├── src/
│   ├── data/                 load_data, data_split, preprocessing
│   ├── models/               linear_classifier, neural_network
│   ├── layers/               linear, activations
│   ├── training/             loss, backpropagation, optimizers, trainer
│   ├── evaluation/           metrics, evaluate
│   └── utils/                initialization, gradient_check, reproducibility
├── experiments/              initialization, activations, optimizers,
│                             regularization, hyperparameters, results
├── visualizations/           loss/accuracy curves, confusion matrices,
│                             experiment comparisons
├── reports/                  technical_report.pdf, presentation/
└── docs/                     ann_theory, backpropagation_math,
                              snn_theory, ann_vs_snn, progress notes
```

## Modules (`src/`)

| File | What it does |
|---|---|
| `src/data/load_data.py` | Downloads and parses the MNIST IDX files |
| `src/data/data_split.py` | 50,000 train / 10,000 validation split, fixed seed |
| `src/data/preprocessing.py` | Scale to 0..1, center and normalize using train stats only |
| `src/models/linear_classifier.py` | Baseline `XW + b`, softmax, cross-entropy, SGD |
| `src/layers/linear.py` | Fully connected layer with forward and backward |
| `src/layers/activations.py` | ReLU, Sigmoid, Tanh with backward |
| `src/models/neural_network.py` | Stack of layers, forward pass, parameter count |
| `src/training/loss.py` | Softmax, cross-entropy, L2 penalty |
| `src/training/backpropagation.py` | Chain rule backward pass + L2 gradient |
| `src/training/optimizers.py` | SGD, Momentum, Nesterov, Adam |
| `src/training/trainer.py` | Epoch/mini-batch loop with history |
| `src/utils/initialization.py` | zero, small, xavier, he init |
| `src/utils/gradient_check.py` | Numerical gradient check |
| `src/evaluation/metrics.py` | Accuracy, confusion matrix, precision/recall |
| `src/evaluation/evaluate.py` | Full test report and confusion matrix plot |

## Notebooks

| Notebook | Topic |
|---|---|
| `01_data_exploration.ipynb` | Shapes, class counts, sample images |
| `02_data_preprocessing.ipynb` | Split, center, normalize, save `.npy` |
| `03_linear_classifier.ipynb` | Baseline model and curves |
| `04_neural_network_from_scratch.ipynb` | Build and train the ANN |
| `05_gradient_checking.ipynb` | Numerical vs analytical gradients |
| `06_activation_initialization_experiments.ipynb` | Init and activation results |
| `07_optimizer_comparison.ipynb` | SGD vs Momentum vs Nesterov vs Adam |
| `08_hyperparameter_tuning.ipynb` | L2, learning rate, batch, size |
| `09_final_model_evaluation.ipynb` | Final train, test accuracy, confusion matrix |
| `10_ann_vs_snn_comparison.ipynb` | Spike encoding, LIF, SNN training, ANN vs SNN |

Notebooks use the chosen settings, not the experiment loops. Each notebook adds `..` to `sys.path`, so run them from the `notebooks/` folder (or open in Jupyter with the project as working directory).

## Experiments

Each script saves a CSV table in `experiments/results/` and a plot in `visualizations/experiment_comparisons/`.

```bash
python -m experiments.initialization.run_initialization
python -m experiments.activations.run_activations
python -m experiments.optimizers.run_optimizers
python -m experiments.regularization.run_regularization
python -m experiments.hyperparameters.run_hyperparameters
python -m experiments.run_final_evaluation
```

Experiments use the first 10,000 training images for speed. The final model uses all 50,000.

## Documentation

- `docs/ann_theory.md` — neurons, layers, activations, loss, optimization, init
- `docs/backpropagation_math.md` — full gradient derivation and gradient check
- `docs/snn_theory.md` — spike encoding, LIF neuron, RC math, surrogate gradients, BPTT
- `docs/ann_vs_snn.md` — side-by-side ANN vs SNN comparison
- `docs/progress_stages_1_4.md`, `docs/progress_stages_5_to_7.md` — build notes

## Reproducibility

All random choices use fixed seeds (`default_rng(seed)` with seed 0 or 42 depending on the module). Data split uses seed 42. Training shuffles use seed 0.
