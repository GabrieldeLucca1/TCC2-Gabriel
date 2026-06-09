import pandas as pd
import numpy as np

df = pd.read_csv(r'c:\Users\Pichau\TCC\data\cloud_instances_training_data.csv', low_memory=False)
print('=== DATASET COMPLETO ===')
print(f'Total: {len(df)} linhas')
print(f'Colunas: {list(df.columns)}')
print()
print('=== price_type ===')
print(df['price_type'].value_counts())
print()
print('=== provider ===')
print(df['provider'].value_counts())
print()
print('=== region ===')
print(df['region'].value_counts())
print()

# Separar populations
od = df[df['price_type']=='on_demand']
sp = df[df['price_type']=='spot']

print('=== ONDEMAND stats ===')
print(f'Linhas: {len(od)}')
print(od[['vcpus','ram_gb','price_per_hour_usd']].describe().round(4).to_string())
print()

print('=== SPOT stats ===')
print(f'Linhas: {len(sp)}')
print(sp[['vcpus','ram_gb','price_per_hour_usd']].describe().round(4).to_string())
print()

# Comparar Preco OnDemand vs Spot (mesma configuracao)
merged = od.merge(
    sp,
    on=['provider','instance_type','region','os','vcpus','ram_gb'],
    suffixes=('_od','_sp')
)
print('=== OnDemand vs Spot (mesma config) ===')
print(f'Pares identicos: {len(merged)}')
if len(merged) > 0:
    merged['savings_pct'] = (
        (merged['price_per_hour_usd_od'] - merged['price_per_hour_usd_sp'])
        / merged['price_per_hour_usd_od'] * 100
    )
    print(f'Media savings: {merged["savings_pct"].mean():.1f}%')
    print(f'Min savings: {merged["savings_pct"].min():.1f}%')
    print(f'Max savings: {merged["savings_pct"].max():.1f}%')
    print(merged[['instance_type','price_per_hour_usd_od','price_per_hour_usd_sp','savings_pct']].head(10).to_string())
