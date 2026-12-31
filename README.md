# Deep Learning Lab

**What changes when a network sees structure?** Train two models with nearly the same number of weights, move a handwritten digit by one pixel, and watch their predictions diverge. Then try an even smaller change to a sequence model. Ask the question before it reads the data.

Eleven independent Jupyter notebooks connect the equations to working NumPy and PyTorch code. Each contains an experiment, plots from an executed run and a question you can test. All models train on CPU. Once the Python packages are installed, the experiments use local data and need no network access.

**New in v0.2 · Why does a CNN misread a digit when no ink is lost?** In [notebook 10](notebooks/10_translation_robustness.ipynb), shift a digit, then move it back to check exactly what survived. In [notebook 11](notebooks/11_inside_the_cnn.ipynb), compute a filter response by hand and follow a real 0 that becomes an 8.

![Comparison of vision, memory and representation learning methods over three training seeds](docs/reference/comparison.png)

## Start here

Use Python 3.12 for the tested setup. Run the following from the extracted `deep-learning-lab` folder on macOS or Linux. Substitute `python3` if it already points to Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[lab,dev]"
python -m deep_learning_lab vision --quick
python -m jupyterlab
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. The commands beginning with `python -m` are the same. For a smaller CPU-only Linux install, see [Environment notes](docs/reproduce.md).

Open **01** for the math, **03** for a visual first experiment, or **04–05** for the sequence comparison. Choose the Python kernel from this environment and use **Restart Kernel and Run All Cells**. Each notebook starts from scratch. The stored outputs let you read the results before running anything.

| Notebook | Question you will answer |
|---|---|
| [01 · Backpropagation](notebooks/01_backpropagation.ipynb) | Do the NumPy gradients agree with finite differences and PyTorch autograd? |
| [02 · Optimization](notebooks/02_optimization.ipynb) | How do momentum, AdamW and dropout affect the learning curves? |
| [03 · Spatial structure](notebooks/03_spatial_structure.ipynb) | How much translation robustness comes from convolution and how much from training data? |
| [04 · Recurrent memory](notebooks/04_recurrent_memory.ipynb) | Can an RNN, LSTM or GRU remember which value belongs to which key? |
| [05 · Attention](notebooks/05_attention.ipynb) | Which record does attention retrieve, and what happens if we force uniform weights? |
| [06 · Autoencoders](notebooks/06_autoencoders.ipynb) | Do good reconstructions imply useful features? Compare PCA, ordinary and denoising autoencoders. |
| [07 · Contrastive learning](notebooks/07_contrastive_learning.ipynb) | Can two noisy views teach an encoder digit identity with no labels during pretraining? |
| [08 · Variational autoencoder](notebooks/08_variational_autoencoder.ipynb) | How does the KL penalty change the latent space and the images it generates? |
| [09 · Knowledge distillation](notebooks/09_distillation.ipynb) | Would you choose the distilled model under a 1,500-parameter budget? |
| [10 · Translation robustness](notebooks/10_translation_robustness.ipynb) | How much does each architecture gain from shifts during training? Does the gain survive a second pixel? |
| [11 · Inside the CNN](notebooks/11_inside_the_cnn.ipynb) | Can a filter follow a stroke while the final prediction changes? |

## Run the experiments

```bash
# Run two epochs per trained model as a smoke test.
python -m deep_learning_lab all --quick

# Repeat a single study with checkpoints.
python -m deep_learning_lab vision --seeds 7 --save-weights --output runs/vision

# Reproduce all three studies and the report above.
python -m deep_learning_lab all --seeds 7 19 41 --output runs/reproduction

# Run the separate four-condition translation study.
python -m deep_learning_lab robustness --seeds 7 19 41 --save-weights
```

The default `all` runs `vision`, `memory` and `features`. Request `robustness` separately. An omitted output path creates a new timestamped folder inside `runs/`. The CLI writes a Markdown report, comparison chart, CSV tables and JSON with hyperparameters, package versions and loss histories. Existing results are protected from overwrite. The command `dl-lab` is equivalent to `python -m deep_learning_lab`.

## One pixel right, every stroke intact

Of 270 test digits, 238 came back **pixel for pixel** after a one-pixel shift right and back. On those same 238 digits, the plain CNN averaged **99.30%** accuracy before moving and **57.42%** after moving. Training with random shifts raised shifted accuracy to **95.52%**. Even the MLP improved from **43.00%** to **88.38%**.

A shared filter can still find the same stroke one column over. That move can put responses in different pooling windows, expose new edge responses and send features to different classifier weights. The [three-seed results](docs/reference/robustness/README.md) rule out lost ink as a necessary cause of these failures. They leave open which operations matter most. The original benchmarks below use the entire test split and their own reference run.

## Three results worth investigating

- **One pixel matters.** The CNN averaged 99.26% on centered test digits and 56.91% after a one-pixel shift to the right. The same architecture trained with random shifts reached 94.44% on shifted images and 98.77% on centered ones.
- **Query order changes the memory problem.** Asking the GRU first raised its four-pair accuracy from 25.81% to 98.73%. At eight pairs the query-first model fell to 48.05%. Both attention models solved the particular synthetic task at both lengths.
- **The evaluation question matters.** The ordinary autoencoder had the lowest clean reconstruction error among the neural decoders. Its denoising error was 0.04077, compared with 0.02480 for the denoising model. A linear readout with only 50 labels showed a much smaller gap between the two.

These are means across three seeds on fixed held-out splits. The notebooks use validation examples for exploration. The [reference report](docs/reference/README.md) gives the test scores and sample standard deviations. Read the [experiment design](docs/methods.md) for baselines and limitations.

## Explore the code

- [NumPy derivatives](src/deep_learning_lab/scratch.py), [offline data](src/deep_learning_lab/data.py) and [training loop](src/deep_learning_lab/training.py)
- [Vision](src/deep_learning_lab/vision.py), [sequence models](src/deep_learning_lab/memory.py) and [representation learning](src/deep_learning_lab/features.py)
- [Study recipes](src/deep_learning_lab/experiments.py), [reporting](src/deep_learning_lab/cli.py) and [plots](src/deep_learning_lab/plots.py)
- [Matched translations and metrics](src/deep_learning_lab/robustness.py), [robustness reports](src/deep_learning_lab/robustness_report.py) and [CNN tracing](src/deep_learning_lab/trace.py)

Run `python -m pytest -q` for the tests. Run `python tools/check_notebooks.py` to execute the complete notebook series in isolated processes. See [Reproducing a run](docs/reproduce.md) for version constraints, checkpoint loading and troubleshooting.
