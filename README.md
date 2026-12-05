# Using neural networks for data classification
use neural network for make a model with use tensorflow
In this project, unreal data (the data has two features) has been used, which is two types of data with zero and one labels, the frequency of one type of data is in the center and the other is spread, and the data has been categorized with neural networks and the number of different layers and neurons, and finally, the accuracy of the model has been increased by cleaning and removing noise.
Code of thise work: [code.ipynb](https://github.com/AliRezaKhatibi/p_1_2025/blob/a3983dd544ef8d41e2a67f79dc0c04935ea61c8c/code.ipynb)


## Reproducible classifier evaluation
The current `code.ipynb` uses one deterministic stratified split of the original 240 points (192 training / 48 holdout). All four architectures report training accuracy, unfiltered holdout accuracy, balanced accuracy and confusion matrices. The class-dependent radius filter is restricted to training data; original screenshots and HTML are historical illustrations, not current held-out metrics. The filtered 12×6 architecture differs from the other widths, so its score alone does not isolate a filtering effect.

From the repository root with Python 3.11:
```sh
python -m pip install tensorflow numpy matplotlib pandas scikit-learn jupyter
python tests/smoke_holdout.py
jupyter notebook code.ipynb
```
