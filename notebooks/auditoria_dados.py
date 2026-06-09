import pandas as pd
import numpy as np

df = pd.read_csv(r'c:\Users\Pichau\TCC\data\cloud_instances_training_data.csv', low_memory=False)
df_od = df[df['price_type'] == 'on_demand'].copy()

print('=' * 70)
print('AUDITORIA DE DADOS — INSTANCIAS ON-DEMAND')
print('=' * 70)

print(f'\n1. VOLUMETRIA')
print(f'  Total registros: {len(df)}')
print(f'  On-Demand: {len(df_od)}')
print(f'  Spot: {(df["price_type"]=="spot").sum()}')

print(f'\n2. DISTRIBUICAO POR PROVEDOR')
for p, cnt in df_od['provider'].value_counts().items():
    print(f'  {p}: {cnt} ({cnt/len(df_od)*100:.1f}%)')

print(f'\n3. DISTRIBUICAO POR CATEGORIA')
for c, cnt in df_od['category'].value_counts().items():
    print(f'  {c}: {cnt} ({cnt/len(df_od)*100:.1f}%)')

print(f'\n4. DISTRIBUICAO POR FAMILIA (top 15)')
for f, cnt in df_od['instance_family'].value_counts().head(15).items():
    print(f'  {f}: {cnt}')

print(f'\n5. DISTRIBUICAO DE VCPUS')
print(f'  Min: {df_od["vcpus"].min()}')
print(f'  Max: {df_od["vcpus"].max()}')
print(f'  Media: {df_od["vcpus"].mean():.1f}')
print(f'  Mediana: {df_od["vcpus"].median():.0f}')
print(f'  Desvio: {df_od["vcpus"].std():.1f}')

print(f'\n6. DISTRIBUICAO DE RAM (GB)')
print(f'  Min: {df_od["ram_gb"].min()}')
print(f'  Max: {df_od["ram_gb"].max()}')
print(f'  Media: {df_od["ram_gb"].mean():.1f}')
print(f'  Mediana: {df_od["ram_gb"].median():.0f}')

print(f'\n7. DISTRIBUICAO DE PRECOS (USD/h)')
print(f'  Min: {df_od["price_per_hour_usd"].min():.4f}')
print(f'  Max: {df_od["price_per_hour_usd"].max():.2f}')
print(f'  Media: {df_od["price_per_hour_usd"].mean():.4f}')
print(f'  Mediana: {df_od["price_per_hour_usd"].median():.4f}')
print(f'  P25: {df_od["price_per_hour_usd"].quantile(0.25):.4f}')
print(f'  P75: {df_od["price_per_hour_usd"].quantile(0.75):.4f}')

print(f'\n8. DISTRIBUICAO DE GPU_COUNT')
for g, cnt in df_od['gpu_count'].value_counts().sort_index().items():
    print(f'  {g}: {cnt} ({cnt/len(df_od)*100:.1f}%)')

print(f'\n9. DADOS FALTANTES (colunas com valores nulos)')
missing = df_od.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
for col, cnt in missing.items():
    print(f'  {col}: {cnt} ({cnt/len(df_od)*100:.1f}%)')

print(f'\n10. COLUNAS DO DATASET')
for col in sorted(df_od.columns):
    print(f'  {col}')

print(f'\n11. TIPO DE PRECO')
for pt, cnt in df_od['price_type'].value_counts().items():
    print(f'  {pt}: {cnt}')

print(f'\n12. SISTEMA OPERACIONAL')
for os, cnt in df_od['os'].value_counts().items():
    print(f'  {os}: {cnt}')

print(f'\n13. REGIOES')
for r, cnt in df_od['region'].value_counts().items():
    print(f'  {r}: {cnt}')

print(f'\n14. ARQUITETURAS')
for a, cnt in df_od['architecture'].value_counts().head(10).items():
    print(f'  {a}: {cnt}')

print(f'\n15. DUPLICIDADES')
dup = df_od.duplicated(subset=['provider', 'instance_type', 'region', 'os'])
print(f'  Linhas duplicadas: {dup.sum()}')

print(f'\n16. MEMORY_OPTIMIZED_COUNT')
mem_opt = (df_od['category'] == 'memory_optimized').sum()
print(f'  Memory optimized: {mem_opt} ({mem_opt/len(df_od)*100:.1f}%)')

print(f'\n17. COMPUTE_OPTIMIZED_COUNT')
comp_opt = (df_od['category'] == 'compute_optimized').sum()
print(f'  Compute optimized: {comp_opt} ({comp_opt/len(df_od)*100:.1f}%)')

print(f'\n18. ACCELERATED_COMPUTING_COUNT')
acc = (df_od['category'] == 'accelerated_computing').sum()
print(f'  Accelerated computing: {acc} ({acc/len(df_od)*100:.1f}%)')

print(f'\n19. GENERAL_PURPOSE_COUNT')
gp = (df_od['category'] == 'general_purpose').sum()
print(f'  General purpose: {gp} ({gp/len(df_od)*100:.1f}%)')

print(f'\n20. ANALISE DE OUTLIERS (IQR)')
for col in ['vcpus', 'ram_gb', 'price_per_hour_usd']:
    Q1 = df_od[col].quantile(0.25)
    Q3 = df_od[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = ((df_od[col] < Q1 - 1.5*IQR) | (df_od[col] > Q3 + 1.5*IQR)).sum()
    print(f'  {col}: {outliers} outliers ({outliers/len(df_od)*100:.1f}%)')
    print(f'    Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f}')

print(f'\n21. BARRENSTONE_COUNT')
burstable = df_od['burstable'].sum()
print(f'  Burstable instances: {burstable} ({burstable/len(df_od)*100:.1f}%)')

print(f'\n22. ENHANCED_NETWORKING_COUNT')
enhanced = df_od['enhanced_networking'].sum()
print(f'  Enhanced networking: {enhanced} ({enhanced/len(df_od)*100:.1f}%)')

print(f'\n23. NETWORK_PERFORMANCE unique values')
for n, cnt in df_od['network_performance'].value_counts().head(10).items():
    print(f'  {n}: {cnt}')

print(f'\n24. CLUSTER FEATURES ANALYSIS')
print('  Colunas que contem preco (DEVEM SER REMOVIDAS do clustering):')
leakage_cols = ['cost_per_vcpu_hour', 'cost_per_gb_ram_hour', 'price_per_vcpu',
                'price_per_ram_gb', 'value_ratio', 'value_label', 'anomaly_score',
                'is_deal', 'cluster_id', 'pca_x', 'pca_y']
for col in leakage_cols:
    if col in df_od.columns:
        null_pct = df_od[col].isnull().mean() * 100
        print(f'    {col}: {null_pct:.1f}% null')

print(f'\n25. FEATURES TECNICAS (OK para usar)')
tech_cols = ['vcpus', 'ram_gb', 'gpu_count', 'ram_per_vcpu', 'provider', 'region',
             'os', 'category', 'instance_family', 'architecture', 'network_performance',
             'burstable', 'enhanced_networking']
for col in tech_cols:
    if col in df_od.columns:
        null_pct = df_od[col].isnull().mean() * 100
        unique = df_od[col].nunique()
        print(f'    {col}: {unique} unique values, {null_pct:.1f}% null')
