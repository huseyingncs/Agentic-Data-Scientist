from sklearn.datasets import load_breast_cancer
import pandas as pd

data = load_breast_cancer(as_frame=True)
df = data.frame.copy()
df = df.rename(columns={"target": "label"})

df.to_csv("data/breast_cancer.csv", index=False)

print("Saved to data/breast_cancer.csv")
print("Shape:", df.shape)
print(df.head())