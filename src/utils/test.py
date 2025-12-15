from src.data.loaders import DATASETS

for name, fn in DATASETS.items():
    X, y = fn()
    print(name, X.shape, y.value_counts().to_dict())