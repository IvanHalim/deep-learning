# Reproducing a run

## Environment notes

The reference run used Python 3.12 on Linux with the CPU build of PyTorch. The main dependencies and their observed versions are listed in [the reference JSON](reference/results.json). For the same direct package versions use the following commands in an activated Python 3.12 virtual environment from the project root.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-py312.txt -e ".[lab,dev]"
python -m pip check
```

The first command selects the CPU wheel index on Linux. On macOS use the default package index for PyTorch and the standard setup in the [README](../README.md). The constraints describe the tested direct dependencies. They do not freeze all platform-specific transitive dependencies.

If you only need the terminal experiments, install `python -m pip install -e .`. The `lab` extra adds JupyterLab and the notebook runner. The `dev` extra adds pytest and Ruff. The experiments assume CPU tensors, including on machines with an accelerator.

### Check the active kernel

If a notebook cannot import the package, print `import sys` followed by `print(sys.executable)` in a code cell. Compare the path to the virtual environment you installed into. To make the environment easy to select in an existing JupyterLab installation, run this in the activated environment and then select **Deep Learning Lab**.

```bash
python -m ipykernel install --user --name deep-learning-lab --display-name "Deep Learning Lab"
```

If your shell still uses an older system Python, create the virtual environment with the explicit Python 3.12 executable. The project requires Python 3.10 or newer. Leave the system interpreter in place.

### Smoke test and full run

```bash
python -m deep_learning_lab --help
python -m deep_learning_lab memory --quick
python -m deep_learning_lab all --seeds 7 19 41 --output runs/three-seeds
```

The quick run uses two epochs and reduces the number of generated memory examples. Its scores are useful for checking execution only. A full run uses every recipe in [experiments.py](../src/deep_learning_lab/experiments.py). The three-seed run includes 57 model or baseline records. Use a different output folder for each rerun.

| Output | How to use it |
|---|---|
| `README.md` | Compare seed means and sample standard deviations. Accuracy is displayed on a 0–100 scale. |
| `comparison.png` | Inspect paired conditions on the same axis. The feature names end in the representation dimension. |
| `metrics.csv` | Filter by study, model, seed and metric. Accuracy is stored as a fraction in [0, 1]. |
| `results.json` | Replot per-epoch losses, find each restored epoch, and check settings and package versions. |
| `*.pt` | Optional neural weights selected by validation. No optimizer state or training data is stored. |

### Reload an augmented CNN

First run the vision command below. Then run the Python example from the same folder.

```bash
python -m deep_learning_lab vision --seeds 7 --save-weights --output runs/checkpoints
```

```python
from pathlib import Path
import torch

from deep_learning_lab.data import digits
from deep_learning_lab.vision import cnn

path = Path("runs/checkpoints/vision-cnn_aug-7.pt")
model = cnn()
model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
model.eval()

sample = digits().test
with torch.no_grad():
    predicted = model(sample.x).argmax(dim=1)
print("First ten predictions", predicted[:10].tolist())
print("Test accuracy", (predicted == sample.y).float().mean().item())
```

The same pattern works with the corresponding model factory in the study recipe. Both small students use `mlp(width=16)`. The two GRU experiments share an architecture and use different query positions. For the random feature control the saved module is the encoder alone. The logistic probe and PCA are fitted locally whenever you rerun the features study.

## Development checks

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python tools/check_notebooks.py
```

The runner starts a fresh process with an in-process IPython kernel for each notebook, validates its structure and executes every code cell. It captures text and inline figures without starting a web server. Run `python tools/check_notebooks.py --match "05*"` to check one lesson. Add `--write` only when you intend to refresh stored outputs.

## Start a new experiment

Use the validation split while developing a hypothesis. This example changes the MLP width and keeps the optimizer recipe constant.

```python
from deep_learning_lab.data import digits
from deep_learning_lab.experiments import VISION
from deep_learning_lab.training import accuracy, fit, seed_all
from deep_learning_lab.vision import mlp

data = digits()
for width in (16, 32, 80):
    seed_all(7)
    model = mlp(width=width)
    history = fit(model, data.train, data.val, VISION, seed=7)
    print(width, history.best_epoch, accuracy(model, data.val))
```

Log the hypothesis, changed variable, held-fixed variables, selection rule, evaluation split and most informative failure. Changing width alters the parameter count and may change the effective learning dynamics. Repeat promising comparisons across seeds before making a claim.
