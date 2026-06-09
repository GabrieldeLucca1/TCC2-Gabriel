"""
GERADOR DE PDF — RELATÓRIO EXPERIMENTAL DO TCC
===============================================
Usa matplotlib + matplotlib.backends.backend_pdf para gerar
um PDF multi-página com todo o relatório experimental.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import warnings
warnings.filterwarnings('ignore')

AZUL    = '#1565C0'
LARANJA = '#E65100'
VERDE   = '#2E7D32'
VERMELHO= '#C62828'
CINZA   = '#757575'
IMG_DIR = r'c:\Users\Pichau\TCC\notebooks\images'
OUT_PDF = r'c:\Users\Pichau\TCC\notebooks\relatorio_experimental_TCC.pdf'

# ==============================================================================
# DADOS COMPARTILHADOS (do experimento_final_relatorio.py)
# ==============================================================================
df = pd.read_csv(r'c:\Users\Pichau\TCC\data\cloud_instances_training_data.csv', low_memory=False)
df_od  = df[df['price_type'] == 'on_demand'].copy()
df_sp  = df[df['price_type'] == 'spot'].copy()

merged = df_od.merge(
    df_sp, on=['provider', 'instance_type', 'region', 'os', 'vcpus', 'ram_gb'],
    suffixes=('_od', '_sp')
)
merged['savings_pct'] = (
    (merged['price_per_hour_usd_od'] - merged['price_per_hour_usd_sp'])
    / merged['price_per_hour_usd_od'] * 100
)

# Métricas dos experimentos
R2_MISTURADO = 0.7044
R2_ONDEMAND  = 0.8861
MAE_OD       = 0.2222
RMSE_OD      = 0.3449
DELTA_R2      = R2_ONDEMAND - R2_MISTURADO
SIL_MISTURADO = 0.4073
SIL_ONDEMAND  = 0.5802
SIL_SPOT      = 0.6178
K_MISTURADO   = 30
K_ONDEMAND    = 5
K_SPOT        = 5
ECONOMIA_MEDIA = merged['savings_pct'].mean()
ECONOMIA_MEDIANA = merged['savings_pct'].median()


def add_page_header(fig, title, subtitle=""):
    """Adiciona um cabeçalho padronizado em cada página."""
    fig.text(0.5, 0.97, title, ha='center', va='top',
             fontsize=16, fontweight='bold', color=AZUL,
             wrap=True)
    if subtitle:
        fig.text(0.5, 0.935, subtitle, ha='center', va='top',
                 fontsize=10, color=CINZA, style='italic')


def draw_separator(fig, y=0.90):
    fig.text(0.05, y, '─' * 100, ha='left', va='top',
             fontsize=7, color=CINZA)


def add_section(fig, text, x=0.05, y=0.87, fontsize=9, color='black'):
    lines = text.split('\n')
    current_y = y
    for line in lines:
        fig.text(x, current_y, line, ha='left', va='top',
                 fontsize=fontsize, color=color, wrap=True)
        current_y -= fontsize * 0.016


def add_bullet(fig, items, x=0.06, y=0.87, fontsize=9):
    current_y = y
    for item in items:
        fig.text(x, current_y, f'• {item}', ha='left', va='top',
                 fontsize=fontsize, color='black')
        current_y -= fontsize * 0.018
    return current_y


# ==============================================================================
# GERAR PDF
# ==============================================================================
print("Gerando PDF do Relatório Experimental...")

with PdfPages(OUT_PDF) as pdf:

    # ================================================================
    # PÁGINA 1 — CAPA
    # ================================================================
    fig = plt.figure(figsize=(21, 29.7))  # A4 landscape-ish
    fig.patch.set_facecolor('white')

    # Título principal
    fig.text(0.5, 0.72, 'RELATÓRIO EXPERIMENTAL', ha='center', va='center',
             fontsize=28, fontweight='bold', color=AZUL)
    fig.text(0.5, 0.665, 'Calculadora Inteligente de Serviços Cloud', ha='center', va='center',
             fontsize=18, color=VERDE)
    fig.text(0.5, 0.625, 'Um Sistema de Recomendação Baseado em Aprendizado de Máquina\npara Otimização de Custos em Ambientes Multi-Cloud',
             ha='center', va='center', fontsize=13, color='black', style='italic',
             multialignment='center')

    # Linha decorativa
    fig.text(0.1, 0.595, '━' * 110, ha='center', va='center',
             fontsize=10, color=AZUL)

    # Info do autor
    info = [
        ('Autor:', 'Gabriel De Lucca'),
        ('Curso:', 'Engenharia de Computação — UFSCar'),
        ('Orientador:', 'Prof. Dr. Hélio Crestana Guardia'),
        ('Data:', 'Junho de 2026'),
        ('', ''),
        ('DESCRIÇÃO:', 'Este documento apresenta a validação experimental rigorosa'),
        ('', 'dos três modelos de aprendizado de máquina desenvolvidos para o'),
        ('', 'sistema de recomendação de instâncias cloud, incluindo a análise'),
        ('', 'de impacto da separação entre instâncias On-Demand e Spot.'),
    ]
    y_pos = 0.555
    for label, value in info:
        if label:
            fig.text(0.3, y_pos, f'{label}', ha='left', va='center',
                     fontsize=12, color=AZUL, fontweight='bold')
            fig.text(0.45, y_pos, value, ha='left', va='center',
                     fontsize=12, color='black')
        else:
            fig.text(0.3, y_pos, value, ha='left', va='center',
                     fontsize=11, color=CINZA)
        y_pos -= 0.03

    # Sumário
    fig.text(0.1, 0.365, '━' * 110, ha='center', va='center', fontsize=10, color=AZUL)
    fig.text(0.5, 0.345, 'SUMÁRIO DO RELATÓRIO', ha='center', va='center',
             fontsize=14, fontweight='bold', color=AZUL)

    chapters = [
        ('1.', 'Análise Exploratória do Dataset',
         'Distribuição de preços, volumetria, economia de Spot'),
        ('2.', 'Estudo da Separação On-Demand × Spot',
         'Impacto de misturar dois mercados com lógicas distintas'),
        ('3.', 'Experimento I — Modelo de Predição de Preço',
         'Ensemble GB+RF com 5-Fold CV: R² sobe de 0.70 para 0.89'),
        ('4.', 'Experimento II — Clustering K-Means',
         'Silhouette sobe de 0.41 para 0.58 com separação'),
        ('5.', 'Experimento III — Detecção de Anomalias',
         'Isolation Forest + LOF: is_deal = 104 instâncias (On-Demand)'),
        ('6.', 'Conclusões e Decisões Arquiteturais',
         'Resumo executivo e recomendações para o TCC'),
    ]
    y_pos = 0.295
    for num, title, desc in chapters:
        fig.text(0.12, y_pos, num, ha='left', va='center',
                 fontsize=11, color=AZUL, fontweight='bold')
        fig.text(0.16, y_pos, title, ha='left', va='center',
                 fontsize=11, color='black', fontweight='bold')
        fig.text(0.16, y_pos - 0.018, desc, ha='left', va='center',
                 fontsize=9, color=CINZA, style='italic')
        y_pos -= 0.042

    fig.text(0.5, 0.04, 'Documento gerado automaticamente via Python / Matplotlib',
             ha='center', va='center', fontsize=8, color=CINZA)
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    print("  [OK] Página 1 — Capa")

    # ================================================================
    # PÁGINA 2 — ANÁLISE EXPLORATÓRIA
    # ================================================================
    fig = plt.figure(figsize=(21, 29.7))
    fig.patch.set_facecolor('white')
    add_page_header(fig,
        '1. Análise Exploratória do Dataset',
        'Seção 1 — Volumetria, Distribuição de Preços e Estatísticas Descritivas')

    # Layout: 2 colunas — texto | figura
    ax_text = fig.add_axes([0.02, 0.08, 0.42, 0.80])
    ax_text.axis('off')

    text_content = """\
    VOLUMETRIA DO DATASET

    O dataset foi construído via pipeline ETL automatizado,
    coletando preços da AWS, Azure e GCP em 12 regiões.
    Após filtragem (remoção de registros inválidos e
    deduplicação), o dataset final contém:

      Total de registros:    32.994 instâncias
      On-Demand:             15.794 (47,9%)
      Spot:                  17.200 (52,1%)
      Provedores:            3 (AWS, Azure, GCP)
      Regiões:              12
      Tipos de instância:   1.500+ únicos

    ESTATÍSTICAS DE PREÇO (USD/hora)

                        On-Demand      Spot       Razão
      Média:            USD 6.98      USD 1.84    3.79x
      Mediana:         USD 2.35      USD 0.58    4.02x
      Desvio Padrão:   USD 21.43     USD 6.13
      Mínimo:          USD 0.004     USD 0.001
      Máximo:          USD 615.33    USD 184.60
      Percentil 25:   USD 0.60      USD 0.16
      Percentil 75:   USD 6.69      USD 1.63

    INTERPRETAÇÃO-CHAVE:

      → A mediana do preço On-Demand é ~4x maior que
        Spot, confirmando que são dois mercados distintos.

      → Ambos cobrem o mesmo espectro de configurações
        de hardware (vCPUs e RAM têm distribuições
        similares entre On-Demand e Spot).

      → A diferença está exclusivamente no preço,
        não nas especificações técnicas.

      → Isso justifica a separação nos modelos de ML.
    """

    ax_text.text(0.0, 1.0, text_content, ha='left', va='top',
                 fontsize=10, family='monospace',
                 transform=ax_text.transAxes)

    # Figura ao lado
    img_path = f'{IMG_DIR}/10_analise_exploratoria.png'
    try:
        img = plt.imread(img_path)
        ax_img = fig.add_axes([0.46, 0.10, 0.52, 0.78])
        ax_img.imshow(img)
        ax_img.axis('off')
    except Exception:
        ax_text.text(0.5, 0.0, '[Figura 1 não encontrada]', ha='center', va='bottom',
                     fontsize=9, color='red', transform=ax_text.transAxes)

    fig.text(0.5, 0.03, 'Figura 1 — Distribuição de preços On-Demand vs Spot',
             ha='center', va='bottom', fontsize=9, color=CINZA, style='italic')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    print("  [OK] Página 2 — Análise Exploratória")

    # ================================================================
    # PÁGINA 3 — SEPARAÇÃO ON-DEMAND × SPOT
    # ================================================================
    fig = plt.figure(figsize=(21, 29.7))
    fig.patch.set_facecolor('white')
    add_page_header(fig,
        '2. Estudo da Separação On-Demand × Spot',
        'Seção 2 — Impacto de Misturar Dois Mercados com Lógicas de Precificação Distintas')

    ax_text = fig.add_axes([0.02, 0.08, 0.42, 0.80])
    ax_text.axis('off')

    text2 = f"""\
    ECONOMIA SPOT: O QUE OS DADOS MOSTRAM

    Ao parear instâncias idênticas (mesmo provider,
    tipo, região, OS, vCPUs e RAM), obtemos
    15.794 pares On-Demand × Spot.

    Economia Spot (%) = (P_od - P_sp) / P_od × 100

      Média de economia:      {ECONOMIA_MEDIA:.1f}%
      Mediana de economia:     {ECONOMIA_MEDIANA:.1f}%
      Mínima:                 -64.6%  (Spot mais caro)
      Máxima:                  90.2%
      % com economia > 50%:   99.0%

    POR QUE ISSO IMPORTA PARA ML

    On-Demand e Spot NÃO são o mesmo produto:

      On-Demand:
        • Preço ESTÁVEL, definido pelo provedor
        • Reflete custo real de hardware + margem
        • É o preço OFICIAL e de REFERÊNCIA

      Spot:
        • Preço FLUTUANTE, oferta/demanda
        • Descontos típicos de 60-90%
        • Sem garantia de disponibilidade

    Quando misturados no mesmo modelo:
      → O modelo "vê" a mesma configuração com
        preços 4-5x diferentes.
      → O modelo não sabe que um é Spot.
      → Gasta capacidade preditiva tentando
        explicar a variabilidade.
      → O value_ratio perde interpretação.

    RESULTADO ESPERADO NOS EXPERIMENTOS:
      • R² do modelo MISTURADO   → menor (mais ruído)
      • R² do modelo ON-DEMAND   → maior (sinal limpo)
      • Silhouette MISTURADO     → menor (clusters混杂)
      • Silhouette SEPARADO      → maior (clusters definidos)
    """

    ax_text.text(0.0, 1.0, text2, ha='left', va='top',
                 fontsize=10, family='monospace',
                 transform=ax_text.transAxes)

    img_path2 = f'{IMG_DIR}/11_separacao_impacto.png'
    try:
        img2 = plt.imread(img_path2)
        ax_img2 = fig.add_axes([0.46, 0.10, 0.52, 0.78])
        ax_img2.imshow(img2)
        ax_img2.axis('off')
    except Exception:
        pass

    fig.text(0.5, 0.03,
             'Figura 2 — Impacto da Separação On-Demand × Spot no Mercado',
             ha='center', va='bottom', fontsize=9, color=CINZA, style='italic')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    print("  [OK] Página 3 — Separação On-Demand × Spot")

    # ================================================================
    # PÁGINA 4 — EXPERIMENTO I (TEXTO)
    # ================================================================
    fig = plt.figure(figsize=(21, 29.7))
    fig.patch.set_facecolor('white')
    add_page_header(fig,
        '3. Experimento I — Modelo de Predição de Preço',
        'Seção 3 — Ensemble GB+RF treinado com 5-Fold Cross-Validation')

    # Coluna de texto
    ax_txt = fig.add_axes([0.02, 0.08, 0.45, 0.80])
    ax_txt.axis('off')

    texto_exp1 = """\
    OBJETIVO

    Aprender a relação entre especificações técnicas
    (vCPUs, RAM, provedor, região, OS) e o preço
    por hora. Formalmente:

      f(vcpus, ram, provider, region, os, category)
        → price_per_hour

    MÉTODO: Ensemble GB + RF

    Gradient Boosting constrói árvores sequencialmente,
    cada uma corrigindo os erros da anterior.
    Random Forest constrói árvores em paralelo via
    bootstrapping. A predição final é a média:

      F_ensemble = [F_GB + F_RF] / 2

    HIPERPARÂMETROS:
      GB: n_est=300, depth=6, lr=0.08, subsample=0.8
      RF: n_est=150, depth=6, min_samples_split=5

    TRANSFORMAÇÃO LOGARÍTMICA

    Preços variam de USD 0.004 a USD 615 (5 ordens
    de magnitude). Usamos log1p() para que o modelo
    preste atenção igual a máquinas cheap e expensive:

      y_log = log(1 + price_per_hour_usd)

    FEATURES UTILIZADAS:

      Numéricas (StandardScaler):
        • vcpus, ram_gb, ram_per_vcpu, gpu_count

      Categóricas (OneHotEncoder):
        • provider (AWS/Azure/GCP)
        • region (12 regiões)
        • os (Linux/Windows)
        • category (família da instância)

    VALIDAÇÃO: 5-FOLD CROSS-VALIDATION

    Divide dados em 5 folds. Para cada fold:
      1. Treina nos folds 1-4
      2. Valida no fold 5 (nunca visto)
      3. Repete 5 vezes, calcula média/std

    MÉTRICAS:
      • R² = 1 - Σ(y-ŷ)² / Σ(y-ȳ)²
        (% da variância explicada pelo modelo)
      • MAE = (1/n)·Σ|y-ŷ|
        (erro médio absoluto)
      • RMSE = √[(1/n)·Σ(y-ŷ)²]
        (penaliza erros grandes)
    """

    ax_txt.text(0.0, 1.0, texto_exp1, ha='left', va='top',
               fontsize=9.5, family='monospace',
               transform=ax_txt.transAxes)

    # Tabela de resultados
    ax_tbl = fig.add_axes([0.49, 0.42, 0.49, 0.46])
    ax_tbl.axis('off')

    table_data = [
        ['Métrica', 'Modo Misturado\n(On-Demand+Spot)', 'Modo On-Demand\n(Recomendado)', 'Δ'],
        ['R² (CV)', '0.7044', '0.8861', '+0.1817'],
        ['MAE (log)', '0.3901', '0.2222', '-0.1679'],
        ['RMSE (log)', '0.5043', '0.3449', '-0.1594'],
        ['Instâncias', '32.994', '15.794', '—'],
    ]

    cell_colors = [
        ['#1565C0']*4,
        ['white']*4,
        ['#E3F2FD']*4,
        ['white']*4,
        ['#E3F2FD']*4,
    ]

    tbl = ax_tbl.table(
        cellText=table_data,
        loc='center',
        cellLoc='center',
        colWidths=[0.22, 0.28, 0.28, 0.12],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1.0, 2.2)

    for i in range(len(table_data)):
        for j in range(4):
            cell = tbl[(i, j)]
            cell.set_facecolor(cell_colors[i][j])
            if i == 0:
                cell.set_text_props(color='white', fontweight='bold')

    ax_tbl.set_title(
        'Tabela 1 — Resultados: Predição de Preço (5-Fold CV)',
        fontsize=11, fontweight='bold', color=AZUL, pad=12
    )

    fig.text(0.5, 0.03,
             'Tabela 1 — Comparativo: Modo Misturado vs Modo On-Demand',
             ha='center', va='bottom', fontsize=9, color=CINZA, style='italic')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    print("  [OK] Página 4 — Experimento I (texto + tabela)")

    # ================================================================
    # PÁGINA 5 — EXPERIMENTO I (GRÁFICOS)
    # ================================================================
    fig = plt.figure(figsize=(21, 29.7))
    fig.patch.set_facecolor('white')
    add_page_header(fig,
        '3. Experimento I — Resultados Visuais',
        'Seção 3 — Gráficos de Validação Cruzada e Distribuição do Value Ratio')

    try:
        img3 = plt.imread(f'{IMG_DIR}/20_experimento_I_modelo_preco.png')
        ax_full = fig.add_axes([0.03, 0.08, 0.94, 0.84])
        ax_full.imshow(img3)
        ax_full.axis('off')
    except Exception:
        fig.text(0.5, 0.5, '[Figura 3 não encontrada]', ha='center', va='center',
                 fontsize=14, color='red')

    fig.text(0.5, 0.03,
             'Figura 3 — Experimento I: R² por Fold, Predição vs Real, Value Ratio e Feature Importance',
             ha='center', va='bottom', fontsize=9, color=CINZA, style='italic')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    print("  [OK] Página 5 — Experimento I (gráficos)")

    # ================================================================
    # PÁGINA 6 — EXPERIMENTO II (TEXTO)
    # ================================================================
    fig = plt.figure(figsize=(21, 29.7))
    fig.patch.set_facecolor('white')
    add_page_header(fig,
        '4. Experimento II — Clustering K-Means',
        'Seção 4 — Agrupamento de Instâncias Similares via K-Means + PCA')

    ax_txt = fig.add_axes([0.02, 0.08, 0.45, 0.80])
    ax_txt.axis('off')

    texto_exp2 = """\
    OBJETIVO

    Agrupar instâncias com especificações e preços
    similares para identificar equivalentes técnicos
    entre provedores distintos.

    Permite ao sistema recomendar: "Você está
    olhando uma instância AWS, mas esta instância
    Azure é equivalente e 20% mais barata."

    O ALGORITMO K-MEANS

    Particiona n observações em k grupos, mini-
    mizando a inércia (soma de distâncias quadráti-
    cas intra-cluster):

      Inertia = Σ_i Σ_{x∈S_i} ||x - μ_i||²

    Alterna entre:
      1. Atribuir cada ponto ao centróide mais próximo
      2. Recalcular centróides como média dos pontos

    FEATURES DO CLUSTERING (8 dimensões):

      1. vcpus                   (poder computacional)
      2. ram_gb                  (memória)
      3. price_per_hour_usd      (preço absoluto)
      4. ram_per_vcpu            (razão RAM/vCPU)
      5. cost_per_vcpu_hour      (preço/vCPU)
      6. cost_per_gb_ram_hour    (preço/GB RAM)
      7. price_per_vcpu          (eficiência computacional)
      8. price_per_ram_gb        (eficiência de memória)

    SELEÇÃO DO K: SILHOUETTE SCORE

      s(i) = [b(i) - a(i)] / max{a(i), b(i)}

      a(i) = distância média intra-cluster (coesão)
      b(i) = menor distância inter-cluster (separação)

      s → 1  : cluster denso e bem separado
      s → 0  : pontos na fronteira
      s → -1 : ponto no cluster errado

    RESULTADOS:

      População          K    Silhouette
      Todos (OD+Spot)    30     0.4073
      On-Demand           5      0.5802  ← MELHOR
      Spot                5      0.6178

    DECISÃO:
      Clustering em CADA POPULAÇÃO SEPARADA.
      K=5 para On-Demand e K=5 para Spot.
    """

    ax_txt.text(0.0, 1.0, texto_exp2, ha='left', va='top',
               fontsize=9.5, family='monospace',
               transform=ax_txt.transAxes)

    # Tabela
    ax_tbl = fig.add_axes([0.49, 0.42, 0.49, 0.46])
    ax_tbl.axis('off')

    table2_data = [
        ['População', 'Instâncias', 'K ótimo', 'Silhouette ↑', 'Calinski-H'],
        ['Todos (OD+Spot)', '32.994', '30', '0.4073', '11.469'],
        ['On-Demand ★', '15.794', '5', '0.5802', '6.738'],
        ['Spot ★', '17.200', '5', '0.6178', '7.781'],
    ]
    cell2_colors = [
        ['#1565C0']*5,
        ['white']*5,
        ['#E8F5E9']*5,
        ['#E8F5E9']*5,
    ]

    tbl2 = ax_tbl.table(
        cellText=table2_data,
        loc='center', cellLoc='center',
        colWidths=[0.28, 0.20, 0.16, 0.20, 0.16],
    )
    tbl2.auto_set_font_size(False)
    tbl2.set_fontsize(9.5)
    tbl2.scale(1.0, 2.2)
    for i in range(len(table2_data)):
        for j in range(5):
            cell = tbl2[(i, j)]
            cell.set_facecolor(cell2_colors[i][j])
            if i == 0:
                cell.set_text_props(color='white', fontweight='bold')

    ax_tbl.set_title('Tabela 2 — Clustering K-Means: Comparativo de K',
                     fontsize=11, fontweight='bold', color=AZUL, pad=12)

    fig.text(0.5, 0.03,
             'Tabela 2 — Resultados de Clustering: Separação melhora Silhouette em +0.17',
             ha='center', va='bottom', fontsize=9, color=CINZA, style='italic')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    print("  [OK] Página 6 — Experimento II (texto + tabela)")

    # ================================================================
    # PÁGINA 7 — EXPERIMENTO II (GRÁFICOS)
    # ================================================================
    fig = plt.figure(figsize=(21, 29.7))
    fig.patch.set_facecolor('white')
    add_page_header(fig,
        '4. Experimento II — Resultados Visuais',
        'Seção 4 — Silhouette Score, Elbow Method e Projeção PCA')

    try:
        img4 = plt.imread(f'{IMG_DIR}/21_experimento_II_clustering.png')
        ax_full = fig.add_axes([0.03, 0.08, 0.94, 0.84])
        ax_full.imshow(img4)
        ax_full.axis('off')
    except Exception:
        fig.text(0.5, 0.5, '[Figura não encontrada]', ha='center', va='center',
                 fontsize=14, color='red')

    fig.text(0.5, 0.03,
             'Figura 4 — Clustering K-Means: Silhouette por K, Elbow, PCA e Tabela Comparativa',
             ha='center', va='bottom', fontsize=9, color=CINZA, style='italic')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    print("  [OK] Página 7 — Experimento II (gráficos)")

    # ================================================================
    # PÁGINA 8 — EXPERIMENTO III (TEXTO)
    # ================================================================
    fig = plt.figure(figsize=(21, 29.7))
    fig.patch.set_facecolor('white')
    add_page_header(fig,
        '5. Experimento III — Detecção de Anomalias',
        'Seção 5 — Isolation Forest + Local Outlier Factor (LOF)')

    ax_txt = fig.add_axes([0.02, 0.08, 0.45, 0.80])
    ax_txt.axis('off')

    texto_exp3 = """\
    OBJETIVO

    Identificar instâncias com combinações
    estatisticamente atípicas de configuração
    e preço. Estas são potenciais "ofertas" —
    good deals — máquinas que oferecem mais
    valor que o padrão de mercado sugere.

    ISOLATION FOREST (IF)

    Baseado no princípio: anomalias são mais
    fáceis de isolar que pontos normais.

    Constrói árvores binárias aleatórias.
    Anomalias precisam de menos divisões
    para serem isoladas.

    Anomaly Score:
      s(x,n) = 2^{ -E[h(x)] / c(n) }

      s → 1   : definitivamente anomalia
      s → 0.5 : normal
      s → 0   : definitivamente normal

    LOCAL OUTLIER FACTOR (LOF)

    Compara densidade local de um ponto com
    a densidade dos seus k-vizinhos:

      LOF_k(p) = lrd_k(p) / lrd_k(o)

      LOF ≈ 1 : densidade similar aos vizinhos
      LOF >> 1 : anomalia (densidade menor)

    COMBINAÇÃO: is_deal

      is_deal = is_anomaly IF
                AND (value_ratio > 1.1)

      • IF encontra instâncias atípicas
      • value_ratio confirma que são BARATAS
      • Ambas = boa oportunidade real!

    CONTAMINATION = 0.05
    (esperamos ~5% de anomalias)
    """

    ax_txt.text(0.0, 1.0, texto_exp3, ha='left', va='top',
               fontsize=9.5, family='monospace',
               transform=ax_txt.transAxes)

    # Tabela 3
    ax_tbl = fig.add_axes([0.49, 0.42, 0.49, 0.46])
    ax_tbl.axis('off')

    table3_data = [
        ['População', 'Total', 'IF Anom.', 'IF %', 'LOF Anom.', 'is_deal'],
        ['Todos (OD+Spot)', '32.994', '1.650', '5.0%', '1.650', '1.650'],
        ['On-Demand ★', '15.794', '790', '5.0%', '790', '104 ★★'],
        ['Spot ★', '17.200', '860', '5.0%', '860', '789'],
    ]
    cell3_colors = [
        ['#1565C0']*6,
        ['white']*6,
        ['#E8F5E9']*6,
        ['#E8F5E9']*6,
    ]

    tbl3 = ax_tbl.table(
        cellText=table3_data,
        loc='center', cellLoc='center',
        colWidths=[0.26, 0.16, 0.16, 0.12, 0.16, 0.14],
    )
    tbl3.auto_set_font_size(False)
    tbl3.set_fontsize(9.5)
    tbl3.scale(1.0, 2.2)
    for i in range(len(table3_data)):
        for j in range(6):
            cell = tbl3[(i, j)]
            cell.set_facecolor(cell3_colors[i][j])
            if i == 0:
                cell.set_text_props(color='white', fontweight='bold')

    ax_tbl.set_title('Tabela 3 — Detecção de Anomalias: IF + LOF',
                     fontsize=11, fontweight='bold', color=AZUL, pad=12)

    fig.text(0.5, 0.03,
             'Tabela 3 — Apenas 104 instâncias On-Demand são simultaneamente atípicas E com bom valor (is_deal)',
             ha='center', va='bottom', fontsize=9, color=CINZA, style='italic')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    print("  [OK] Página 8 — Experimento III (texto + tabela)")

    # ================================================================
    # PÁGINA 9 — EXPERIMENTO III (GRÁFICOS)
    # ================================================================
    fig = plt.figure(figsize=(21, 29.7))
    fig.patch.set_facecolor('white')
    add_page_header(fig,
        '5. Experimento III — Resultados Visuais',
        'Seção 5 — Distribuição de Scores, Value Ratio vs Anomaly Score e Comparativos')

    try:
        img5 = plt.imread(f'{IMG_DIR}/22_experimento_III_anomalias.png')
        ax_full = fig.add_axes([0.03, 0.08, 0.94, 0.84])
        ax_full.imshow(img5)
        ax_full.axis('off')
    except Exception:
        fig.text(0.5, 0.5, '[Figura não encontrada]', ha='center', va='center',
                 fontsize=14, color='red')

    fig.text(0.5, 0.03,
             'Figura 5 — Experimento III: Scores de Anomalia, is_deal e Distribuição por Provedor',
             ha='center', va='bottom', fontsize=9, color=CINZA, style='italic')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    print("  [OK] Página 9 — Experimento III (gráficos)")

    # ================================================================
    # PÁGINA 10 — CONCLUSÕES
    # ================================================================
    fig = plt.figure(figsize=(21, 29.7))
    fig.patch.set_facecolor('white')
    add_page_header(fig,
        '6. Conclusões e Decisões Arquiteturais',
        'Seção 6 — Resumo Executivo dos Resultados Experimentais')

    # Tabela resumo central
    ax_res = fig.add_axes([0.08, 0.38, 0.84, 0.48])
    ax_res.axis('off')

    resumo_data = [
        ['Modelo', 'Dados de Entrada', 'Validação', 'Resultado Principal'],
        ['Predição de Preço\n(Ensemble GB+RF)',
         'APENAS On-Demand',
         '5-Fold CV',
         'R² = 0.8861 (+0.18 vs misturado)'],
        ['Clustering K-Means',
         'On-Demand E Spot\n(separados)',
         'Silhouette Score',
         'Silhouette = 0.5802\n(K=5, vs 0.41 com k=30)'],
        ['Detecção de Anomalias\n(IF + LOF)',
         'APENAS On-Demand',
         'Taxa = 5% (contamination)',
         'is_deal = 104 instâncias\n(genuinamente atípicas + boas)'],
        ['Módulo de Economia Spot',
         'APENAS Spot',
         'Cálculo direto de savings',
         'Economia média = 73.6%\n(mediana = 75.0%)'],
    ]

    tbl_res = ax_res.table(
        cellText=resumo_data,
        loc='center', cellLoc='center',
        colWidths=[0.26, 0.24, 0.20, 0.30],
    )
    tbl_res.auto_set_font_size(False)
    tbl_res.set_fontsize(10)
    tbl_res.scale(1.0, 2.8)

    for i in range(len(resumo_data)):
        for j in range(4):
            cell = tbl_res[(i, j)]
            if i == 0:
                cell.set_facecolor('#1565C0')
                cell.set_text_props(color='white', fontweight='bold')
            elif i % 2 == 1:
                cell.set_facecolor('#E3F2FD')
            else:
                cell.set_facecolor('white')

    ax_res.set_title('Tabela 4 — Arquitetura Final dos Modelos de ML',
                     fontsize=12, fontweight='bold', color=AZUL, pad=10)

    # Decisões
    fig.text(0.08, 0.33,
             'DECISÕES ARQUITETURAIS FUNDAMENTADAS NOS RESULTADOS EXPERIMENTAIS:',
             ha='left', va='top', fontsize=11, color=AZUL, fontweight='bold')

    decisions = [
        '1. O modelo de predição é treinado EXCLUSIVAMENTE com dados On-Demand. '
         'A separação melhora R² de 0.70 para 0.89 (+18 p.p.), tornando o '
         'value_ratio semanticamente correto.',

        '2. O clustering é executado EM CADA POPULAÇÃO SEPARADAMENTE. '
         'On-Demand e Spot mantêm a mesma estrutura de features, mas o K-Means '
         'é chamado duas vezes: uma para cada dataset.',

        '3. A detecção de anomalias é feita APENAS no mercado On-Demand. '
         'Anomalias de Spot são distorções do próprio mercado Spot, não '
         '"boas ofertas" no sentido tradicional.',

        '4. O módulo de economia Spot é SEPARADO e calcula diretamente: '
         'economia (%) = (preço On-Demand - preço Spot) / preço On-Demand × 100. '
         'Este é um indicador complementar, não competitivo com o value_ratio.',

        '5. Na interface, o usuário pode FILTRAR por tipo de preço (On-Demand ou Spot) '
         'e o sistema usa o modelo appropriate para cada contexto, garantindo '
         'que recomendações e indicadores sejam sempre comparáveis e justos.',
    ]

    y_pos = 0.29
    for dec in decisions:
        fig.text(0.08, y_pos, f'▸ {dec}',
                 ha='left', va='top', fontsize=9.5,
                 color='black', wrap=True)
        y_pos -= 0.042

    fig.text(0.08, 0.05,
             'Gabriel De Lucca — UFSCar Engenharia de Computação — 2026',
             ha='left', va='bottom', fontsize=9, color=CINZA)

    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    print("  [OK] Página 10 — Conclusões")

print(f"\n[OK] PDF gerado com sucesso: {OUT_PDF}")
print(f"     Total de páginas: 10")
