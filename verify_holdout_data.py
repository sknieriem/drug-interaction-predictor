import pandas as pd

df = pd.read_parquet(r'C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\patient_sequences_holdout.parquet')

print(f'Total patients: {len(df):,}')
print(f'Train: {(df["split"]=="train").sum():,}')
print(f'Test: {(df["split"]=="test").sum():,}')
print(f'\nColumns: {df.columns.tolist()}')
print(f'\nTrain interaction rate: {df[df["split"]=="train"]["has_interaction"].mean():.2%}')
print(f'Test interaction rate: {df[df["split"]=="test"]["has_interaction"].mean():.2%}')
print('\n✓ Data verification complete - ready for training!')
