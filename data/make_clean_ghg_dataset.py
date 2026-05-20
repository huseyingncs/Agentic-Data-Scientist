import pandas as pd

# Load original dataset
df = pd.read_csv("data/global_corporate_ghg_emissions_2022_2023.csv")

# Columns to drop for cleaned version
drop_cols = [
    "company_id",
    "company_name",
    "ticker",
    "notes",
    "data_collection_date",
]

df_clean = df.drop(columns=drop_cols, errors="ignore")

# Save cleaned dataset
df_clean.to_csv("data/global_corporate_ghg_emissions_cleaned.csv", index=False)

print("Saved cleaned dataset to data/global_corporate_ghg_emissions_cleaned.csv")
print("Original shape:", df.shape)
print("Cleaned shape:", df_clean.shape)
print("Remaining columns:")
print(df_clean.columns.tolist())