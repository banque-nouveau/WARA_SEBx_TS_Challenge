# SEB Submission Guidelines

For each evaluation sample, your model receives price-window `features`, a stock identifier (`issue_ids`), and a sample date (`test_dates`). You can use these inputs, along with any open-source external data available online, to identify the relevant regime during the inference and incorporate it into your predictions.

We do not require participants to use GPUs or unnecessarily complex transformer architectures; interpretable regime-modeling approaches built with simpler machine learning or neural network models are equally welcome and may be more valuable and applicable in banking.

For questions or issues, contact [alireza.javid@seb.se](mailto:alireza.javid@seb.se).

## Deadline

Submit by **28 February 2027 at 23:59 CET**.

## Required files

Your upload must be one ZIP file with:

```text
team_a.zip
├── amgm/
│   └── models/
│       └── mymodel.py
├── workspace/
│   └── ... optional trained artifacts
├── Technical_paper.pdf
└── pyproject.toml
```

You may add other source code, training code, or a README. The four required items are `amgm/models/mymodel.py`, `pyproject.toml`, `Technical_paper.pdf`, and a `workspace/` entry. 

Your report in `Technical_paper.pdf` should be up to 4 pages, following an IEEE/ACM style format, describing the proposed methodology, model architecture and training process, feature engineering and auxiliary data integration framework, as well as the achieved performance.

The required items can be at the ZIP root or inside one common top-level folder.

## Model interface

`amgm/models/mymodel.py` must define a class named `model` with a `predict` method:

```python
import numpy as np


class model:
    def __init__(self):
        # Initialize your model and load any artifacts here.
        pass

    def predict(self, inputs):
        # Return one residual-percentage prediction per input sample.
        return predictions
```

The `inputs` object provides:

- `features`: NumPy array with shape `(N, 252, 1)`
- `issue_ids`: stock identifiers in sample order
  - **Track A:** Issue IDs from the challenge's [Core Stock Universe Dataset](https://github.com/banque-nouveau/WARA_SEBx_TS_Challenge/tree/main/Data).
  - **Track B:** Yahoo Finance ticker symbols obtained using yfinance.
- `test_dates`: sample dates in input order

`predict` must return:

- One value per sample, in input order
- A result convertible to `np.float64`
- Shape `(N,)` after conversion
- Finite values only—no `NaN` or infinity

## Minimal example

A simple package that reads a value from `workspace/` can look like this:

```text
team_a.zip
├── amgm/
│   ├── __init__.py
│   ├── config.py
│   └── models/
│       ├── __init__.py
│       └── mymodel.py
├── workspace/
│   └── bias.txt
├── Technical_paper.pdf
└── pyproject.toml
```

Example `amgm/config.py`, which resolves the workspace relative to this file:

```python
from pathlib import Path

ws_dir = Path(__file__).resolve().parent.parent / "workspace"
```

Example `workspace/bias.txt`:

```text
0.0
```

Example `amgm/models/mymodel.py`:

```python
import numpy as np
from sklearn.linear_model import LinearRegression

from amgm import config


class model:
    def predict(self, inputs):
        bias = float((config.ws_dir / "bias.txt").read_text())
        predictions = []
        observed_days = np.arange(inputs.features.shape[1]).reshape(-1, 1)
        future_day = np.array([[inputs.features.shape[1] + 20]])

        for window in inputs.features[:, :, 0]:
            regressor = LinearRegression().fit(observed_days, window)
            future_price = regressor.predict(future_day)[0]
            predictions.append(100 * (future_price - window[-1]) / window[-1] + bias)

        return np.asarray(predictions, dtype=np.float64)
```

Example `pyproject.toml`:

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "team-a-submission"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "numpy>=1.26",
    "scikit-learn>=1.3",
]

[tool.hatch.build.targets.wheel]
packages = ["amgm"]
```

This example reads a text file during prediction; replace it with your own
checkpoint or other files as needed. If your model needs no files, `workspace/`
may be empty, but the ZIP must still include it. Add `__init__.py` files where
shown, and replace the example prediction logic with your model.

Import helper modules using their full package names, for example
`from amgm.models.features import my_function`. Relative imports directly from
`mymodel.py` (such as `from .features import my_function`) are not supported
by the current model loader.



## Saved model files

Saved model files are optional. A pure scikit-learn model, rule-based model, or other implementation is valid.

If you use checkpoints or similar files, place them under `workspace/`. For
example, include `amgm/config.py` in your submission:

```python
from pathlib import Path

ws_dir = Path(__file__).resolve().parent.parent / "workspace"
```

Then your model can use:

```python
from amgm import config

model_path = config.ws_dir / "model.pkl"
```

The evaluator does not create or modify your config. If your model imports
`amgm.config`, include it in the ZIP and define `ws_dir` yourself. Do not
assume the evaluator starts in your extracted submission directory.

## Dependencies

`pyproject.toml` must describe your Python project and declare every package imported by your submission. For example:

```toml
[project]
name = "team-a-submission"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "joblib>=1.3.0",
    "scikit-learn>=1.3",
]
```

Your versions must be compatible with the leaderboard's base dependencies. Missing or incompatible dependencies cause the evaluation to fail.

## ZIP naming and upload

1. Sign in with the email address registered for the competition.
2. Your team name is displayed in the sidebar.
3. Name the ZIP exactly after the team, for example `team_a.zip`.
4. Click **Upload & Evaluate**. 
5. Return to the leaderboard later to check the result.

The name is case-sensitive, while the `.zip` extension is not. 
Unsafe ZIP paths, such as absolute paths or paths containing `..`, are rejected.

Uploads for a team are disabled while an evaluation is pending. The evaluation has a 5-minute timeout. A later accepted upload replaces that team's previous submission and updates its result.

## Evaluation

Your model is evaluated automatically on the official historical and live datasets. The same `predict` method is used for both.

Reported metrics include RMSE, MSE, MAE, MAE per residual bin, and average MAE across populated bins. RMSE is the primary ranking metric; lower is better.

Runtime notes:

- Use Python 3.12-compatible dependencies
- Do not rely on a GPU. Support for GPU might be added in future.
- Environment creation, dependency installation, and evaluation each have a 5-minute timeout
- No process-level memory limit is currently enforced, but excessive memory use can cause evaluation to fail or timeout

Evaluation executes your code with server-side permissions. Never include secrets, credentials, private keys, or private data in a submission.

## Common errors

| Error | Check |
| --- | --- |
| Missing required file | Include `mymodel.py`, `pyproject.toml`, `Technical_paper.pdf`, and `workspace/` |
| Model class not found | Define `class model:` in `mymodel.py` |
| Import or installation error | Declare all dependencies in `pyproject.toml` |
| Prediction shape mismatch | Return exactly `(N,)` after conversion |
| Non-finite predictions | Remove `NaN` and infinite values |
| Checkpoint not found | Include your checkpoint and configure its path relative to the submission |
| Timeout | Reduce installation, model loading, or prediction time |

## Before uploading

- [ ] ZIP name matches the registered team name
- [ ] `amgm/models/mymodel.py` defines `class model`
- [ ] `predict` returns finite values with shape `(N,)`
- [ ] `pyproject.toml` declares all dependencies
- [ ] `Technical_paper.pdf` is next to `pyproject.toml`
- [ ] Required files are available under `workspace/`, if used
- [ ] The ZIP contains no secrets, virtual environment, or official test data