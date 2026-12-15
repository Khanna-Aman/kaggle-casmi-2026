# Security

This is a finished competition repository, not a maintained production service. If you discover a security concern (such as an accidentally committed secret or unsafe deserialization path), please report it privately via GitHub's **Report a vulnerability** button on the Security tab.

## Deserialization & Untrusted Artifact Policy

- All tabular, array, and JSON inputs are loaded via safe parsers (`np.load(..., allow_pickle=False)`, `pandas.read_csv`, `json.loads`).
- Weight-soup utilities (`training/weight_soup.py`) enforce `torch.load(..., weights_only=True)` and reject `NaN`/`Inf` tensors before saving.
- Third-party competition checkpoints requiring `weights_only=False` are intentionally excluded from this repository and are never redistributed here.
- No credentials or API tokens are stored in this repository. Competition data downloads (if reproduced locally) use the user's external Kaggle credentials (`~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` / `KAGGLE_KEY`).
