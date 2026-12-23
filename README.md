# Student social media survey

The response measures **self-reported impact** from 0 (not at all) to 4 (extremely). It does not measure grades. The model uses reported time, break length and procrastination frequency. The numeric time bins are approximations. Strategy means describe associations only. They cannot establish which intervention works.

Running the script writes three plots into the working directory and prints holdout MSE and R². Compare against the training mean and interpret weak scores cautiously.

## Reproduce the analysis

From this repository's root, use Python 3.11 and the bundled CSV.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python model.py
```

Training uses a fixed split and seed. Results describe one holdout on this dataset and can vary across library versions. No API key, external dataset or saved model is required for the Python run.

The seeded run produced R² of 0.115, indicating limited predictive value.
