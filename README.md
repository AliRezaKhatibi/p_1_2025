# Neural networks for binary classification

This educational TensorFlow notebook uses 240 synthetic two-dimensional samples from overlapping distributions (80 central class-1 samples and 160 broader class-0 samples). It compares three neural-network widths and a class-dependent training-data filter.

## Run

Install dependencies in a Python environment supported by TensorFlow:

```bash
python -m pip install tensorflow numpy matplotlib jupyter
jupyter notebook
```

Open [code.ipynb](code.ipynb) and run the cells in order.

## Evaluation protocol

- A deterministic stratified 60/20/20 train/validation/test split is shared by every model.
- Radius-based filtering is restricted to training examples; validation and test distributions remain unchanged.
- The unfiltered and filtered 12×12 networks use the same architecture and seed.
- Training, validation and held-out test scores are reported separately, including balanced accuracy to account for class imbalance.

The filter deliberately removes ambiguous labeled points from the training set; increased training accuracy alone is not evidence of improved generalization. The notebook retains graphical decision-boundary demonstrations. Test scores are descriptive and must not be used to tune models.

No particular accuracy improvement is guaranteed.
