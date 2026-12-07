# Neural network classification on synthetic data

This TensorFlow experiment compares several feed-forward neural networks on a synthetic binary classification problem with two input features. One class is concentrated near the center, while the other is more dispersed. A separate experiment applies a radius-based filter to training samples only.

[Open the original notebook](code.ipynb). The evaluation measures generalization on a shared unfiltered holdout; the filtered architecture also changes network width, so it is not a controlled comparison of filtering alone.

## Reproducible classifier evaluation
The current `code.ipynb` uses one deterministic stratified split of the original 240 points (192 training / 48 holdout). All four architectures report training accuracy, unfiltered holdout accuracy, balanced accuracy and confusion matrices. The class-dependent radius filter is restricted to training data; original screenshots and HTML are historical illustrations, not current held-out metrics. The filtered 12×6 architecture differs from the other widths, so its score alone does not isolate a filtering effect.

From the repository root with Python 3.11:
```sh
python -m pip install tensorflow numpy matplotlib pandas scikit-learn jupyter
python tests/smoke_holdout.py
jupyter notebook code.ipynb
```
