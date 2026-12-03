# TinyTorch Fraud Detection (Kaggle)

This teaching notebook implements a small NumPy/CuPy reverse-mode autodiff core and applies it to rare payment fraud detection. It compares TinyTorch with logistic regression, histogram gradient boosting and a legit-only autoencoder, then calibrates scores and selects an approve / step-up / block policy from explicit validation costs. It includes a two-threshold cost heatmap, a transaction decision dashboard, and a flow diagram for project presentations.

## Run on Kaggle

1. Create a Kaggle notebook and set Accelerator to one GPU (the notebook falls back to CPU if CuPy is unavailable).
2. Attach `mlg-ulb/creditcardfraud`, or enable internet for the KaggleHub download fallback.
3. Run all cells. `QUICK_MODE=True` keeps the training short. Set it to `False` for more epochs and 1,000 bootstrap resamples.
4. The saved weights and policy are written to `/kaggle/working/tinytorch_fraud.npz`.

## Expected results

The notebook prints split class counts, gradient checks, imbalance comparisons, test PR-AUC confidence intervals, held-out calibration scores, policy costs and latency. It visualizes real held-out example decisions, score distributions, routed actions, feature ablations, and the decision-cost surface. Exact numbers depend on the Kaggle backend and run. The temporal test period is small in fraud count, so confidence intervals can be wide; gradient boosting may beat TinyTorch.

## Files

- `fraud_tinytorch_kaggle.ipynb` — complete tutorial and runnable pipeline.
- `README.md` — run instructions and dataset caveats.

## Limitations

The public dataset contains anonymized European card activity from two days in 2013. It is not current and is not representative of UPI. The notebook is for learning and interview discussion, not production payment decisions. Quick mode uses one seed, very few training epochs, and 100 bootstrap resamples, so its strategy rankings and intervals are only a smoke demonstration. Full mode compares imbalance strategies over three seeds and uses 1,000 bootstrap resamples. Set `QUICK_MODE=False` for that longer run. Calibration is fitted on validation and evaluated on test; test has few fraud examples, so calibration estimates remain noisy.


## Verification status in this workspace

The notebook JSON and all Python code cells are syntax-checked, and core autodiff smoke checks run on NumPy. The current enhanced notebook could not be fully executed in this workspace, which lacks `creditcard.csv`, scikit-learn, CuPy/GPU, and a Jupyter runner. A previously executed Kaggle version used a Tesla T4, but its outputs predate the latest calibration and visualization changes. Run this final version in Kaggle to regenerate current tables and timings.
