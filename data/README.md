# Data

This repo does **not** commit datasets. The raw file is fetched on demand by
`credit_risk.data.download()` (called automatically by `make train`).

- **Source:** UCI Machine Learning Repository — *Statlog (German Credit Data)*.
  - Landing page: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
  - File downloaded: `https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data`
- **License / terms:** UCI datasets are provided for research/educational use under the
  repository's terms; this dataset is freely available and routinely redistributed in ML
  tutorials and libraries. We do **not** redistribute it here — it is downloaded directly
  from UCI at runtime, so no licensing friction.
- **How to obtain:**
  ```bash
  make train                      # downloads to data/raw/german.data, then trains
  # or, just the download:
  uv run python -c "from credit_risk.data import download; print(download())"
  ```
- **Expected layout:**
  ```
  data/
  ├── raw/german.data   # original, untouched (gitignored)
  ├── interim/          # intermediate transforms (unused here)
  └── processed/        # model-ready (unused; preprocessing lives in the Pipeline)
  ```
- **Size / notes:** ~80 KB, 1,000 rows, 20 features, no missing values, no PII (the rows
  are anonymised, coded categorical attributes). The raw file uses codes like `A11`/`A34`,
  which `credit_risk.data.load_raw` decodes into readable labels.
- **Citation:** Hofmann, H. (1994). *Statlog (German Credit Data)*. UCI Machine Learning
  Repository. https://doi.org/10.24432/C5NC77
