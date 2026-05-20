from sklearn.datasets import make_classification
import pandas as pd

X, y = make_classification(
    n_samples=5000,
    n_features=20,
    n_informative=8,
    n_redundant=4,
    n_repeated=0,
    n_classes=2,
    weights=[0.95, 0.05],
    flip_y=0.01,
    class_sep=1.0,
    random_state=42,
)

df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(20)])
df["label"] = y

df.to_csv("data/imbalanced_synthetic.csv", index=False)

print("Saved to data/imbalanced_synthetic.csv")
print(df["label"].value_counts())
print(df.shape)