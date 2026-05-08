"""
Maman 21 - Data Mining 20595
Question 1, Sections A + B
Oral Cancer Prediction
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ─── Plot ─────────────────────────────
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 11
SAVE_DIR = os.path.dirname(os.path.abspath(__file__))

def save_fig(name):
    path = os.path.join(SAVE_DIR, name)
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  [saved] {name}")

# ─── Data ─────────────────────────────────────────────────
print("=" * 60)
print("Loading data...")
df = pd.read_csv(os.path.join(SAVE_DIR, 'oral_cancer_prediction_dataset.csv'))
TARGET = 'Oral Cancer (Diagnosis)'
print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

# ─── Column groups ─────────────────────────────────────────────
LEAKAGE_COLS = [
    'Tumor Size (cm)', 'Cancer Stage', 'Treatment Type',
    'Survival Rate (5-Year, %)', 'Cost of Treatment (USD)',
    'Economic Burden (Lost Workdays per Year)', 'Early Diagnosis'
]
ID_COL = 'ID'

FEATURE_COLS = [c for c in df.columns
                if c not in LEAKAGE_COLS + [ID_COL, TARGET]]

BINARY_COLS = [c for c in FEATURE_COLS
               if df[c].dtype == 'object' and df[c].nunique() == 2]
MULTI_CAT_COLS = [c for c in FEATURE_COLS
                  if df[c].dtype == 'object' and df[c].nunique() > 2]
NUMERIC_COLS = [c for c in FEATURE_COLS if df[c].dtype != 'object']

print(f"\nSelected features ({len(FEATURE_COLS)}):")
print(f"  Binary ({len(BINARY_COLS)}): {BINARY_COLS}")
print(f"  Multi-category ({len(MULTI_CAT_COLS)}): {MULTI_CAT_COLS}")
print(f"  Numeric ({len(NUMERIC_COLS)}): {NUMERIC_COLS}")
print(f"  Leakage columns removed ({len(LEAKAGE_COLS)}): {LEAKAGE_COLS}")

# ════════════════════════════════════════════════════════
# Figure 1: Target variable distribution
# ════════════════════════════════════════════════════════
print("\n-- Figure 1: Target distribution --")
counts = df[TARGET].value_counts().reindex(['No', 'Yes'])
colors = ['#2ecc71', '#e74c3c']
fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(counts.index, counts.values, color=colors, edgecolor='white', width=0.5)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
            f'{val:,}\n({val/len(df)*100:.1f}%)', ha='center', fontsize=10)
ax.set_title('Oral Cancer Diagnosis – Class Distribution', fontsize=13)
ax.set_xlabel('Diagnosis')
ax.set_ylabel('Number of Records')
ax.set_ylim(0, max(counts.values) * 1.15)
save_fig('fig1_target_distribution.png')

# ════════════════════════════════════════════════════════
# Figure 2: Missing values
# ════════════════════════════════════════════════════════
print("-- Figure 2: Missing values --")
missing = df.isnull().sum()
fig, ax = plt.subplots(figsize=(5, 4))
if missing.sum() == 0:
    ax.text(0.5, 0.5, 'No Missing Values\n(0 across all columns)',
            ha='center', va='center', fontsize=14, color='green',
            transform=ax.transAxes,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#eafaf1', edgecolor='green'))
    ax.axis('off')
else:
    missing[missing > 0].plot(kind='barh', ax=ax, color='#e74c3c')
    ax.set_xlabel('Missing Count')
ax.set_title('Missing Values Check', fontsize=13)
save_fig('fig2_missing_values.png')

# ════════════════════════════════════════════════════════
# Figure 3: Age distribution by diagnosis
# ════════════════════════════════════════════════════════
print("-- Figure 3: Age distribution --")
fig, ax = plt.subplots(figsize=(7, 4))
colors_map = {'Yes': '#e74c3c', 'No': '#2ecc71'}
for label, grp in df.groupby(TARGET):
    ax.hist(grp['Age'], bins=30, alpha=0.6,
            label=f'Cancer: {label}',
            color=colors_map[label], edgecolor='white')
ax.set_title('Age Distribution by Diagnosis', fontsize=13)
ax.set_xlabel('Age')
ax.set_ylabel('Frequency')
ax.legend(title='Oral Cancer')
save_fig('fig3_age_distribution.png')

# ════════════════════════════════════════════════════════
# Figure 4: Cancer rate per binary risk factor
# ════════════════════════════════════════════════════════
print("-- Figure 4: Binary risk factors --")
df_enc = df.copy()
df_enc[TARGET] = (df_enc[TARGET] == 'Yes').astype(int)

# Build cancer rate per binary feature, handling Yes/No and Male/Female correctly
risk_rates = {}
for col in BINARY_COLS:
    unique_vals = df[col].unique().tolist()
    val_a = unique_vals[0]   # e.g. 'Yes' or 'Male'
    val_b = unique_vals[1]
    risk_rates[col] = {
        val_a: df_enc[df_enc[col] == val_a][TARGET].mean(),
        val_b: df_enc[df_enc[col] == val_b][TARGET].mean(),
    }

# For display: pick the "positive" value per column (Yes or Male)
positive_val = {col: ('Yes' if 'Yes' in df[col].unique() else 'Male') for col in BINARY_COLS}
present_rate = pd.Series({col: risk_rates[col][positive_val[col]] for col in BINARY_COLS})
absent_rate  = pd.Series({col: list(risk_rates[col].values())[1] for col in BINARY_COLS})

short_names = {
    'White or Red Patches in Mouth': 'White/Red Patches',
    'Family History of Cancer': 'Family History',
    'Compromised Immune System': 'Immune System',
    'Chronic Sun Exposure': 'Sun Exposure',
    'Unexplained Bleeding': 'Unexpl. Bleeding',
    'Difficulty Swallowing': 'Diff. Swallowing',
    'Poor Oral Hygiene': 'Poor Oral Hygiene',
    'Alcohol Consumption': 'Alcohol',
    'Betel Quid Use': 'Betel Quid',
    'HPV Infection': 'HPV Infection',
    'Tobacco Use': 'Tobacco Use',
    'Oral Lesions': 'Oral Lesions',
    'Gender': 'Gender (Male=Yes)',
}

order = present_rate.sort_values().index
present_sorted = present_rate[order]
absent_sorted  = absent_rate[order]
labels = [short_names.get(c, c) for c in order]

fig, ax = plt.subplots(figsize=(9, 6))
x = np.arange(len(order))
width = 0.38
ax.barh(x - width/2, present_sorted.values, width,
        label='Factor Present (Yes/Male)', color='#e74c3c', alpha=0.85)
ax.barh(x + width/2, absent_sorted.values, width,
        label='Factor Absent (No/Female)', color='#2ecc71', alpha=0.85)
ax.set_yticks(x)
ax.set_yticklabels(labels, fontsize=9)
ax.set_xlabel('Cancer Rate')
ax.set_title('Cancer Rate by Binary Risk Factor', fontsize=13)
ax.axvline(0.5, color='gray', linestyle='--', linewidth=0.8, label='Baseline (50%)')
ax.set_xlim(0, 0.65)
ax.legend(fontsize=9, loc='lower right')
plt.tight_layout()
save_fig('fig4_binary_risk_factors.png')

# ════════════════════════════════════════════════════════
# Figure 5: Diet vs diagnosis
# ════════════════════════════════════════════════════════
print("-- Figure 5: Diet --")
diet_order = ['Low', 'Moderate', 'High']
diet_cancer = df.groupby(['Diet (Fruits & Vegetables Intake)', TARGET]).size().unstack()
diet_cancer = diet_cancer.reindex(diet_order)
diet_cancer_pct = diet_cancer.div(diet_cancer.sum(axis=1), axis=0)

fig, ax = plt.subplots(figsize=(6, 4))
diet_cancer_pct[['No', 'Yes']].plot(kind='bar', ax=ax,
    color=['#2ecc71', '#e74c3c'], edgecolor='white', rot=0)
ax.set_title('Cancer Rate by Diet Level (Fruits & Vegetables)', fontsize=13)
ax.set_xlabel('Diet Level')
ax.set_ylabel('Proportion')
ax.legend(['No Cancer', 'Cancer'], title='Diagnosis')
ax.set_ylim(0, 0.65)
for p in ax.patches:
    ax.annotate(f'{p.get_height():.1%}',
                (p.get_x() + p.get_width()/2, p.get_height() + 0.01),
                ha='center', fontsize=8)
save_fig('fig5_diet.png')

# ════════════════════════════════════════════════════════
# Figure 6: Correlation of all encoded features with target
# ════════════════════════════════════════════════════════
print("-- Figure 6: Feature correlations with target --")

# קידוד הפיצרים לקורלציה
df_corr = df[FEATURE_COLS + [TARGET]].copy()
df_corr[TARGET] = (df_corr[TARGET] == 'Yes').astype(int)

# Binary: consistently encode the "risk/positive" value as 1
# Yes=1 for Yes/No columns, Male=1 for Gender
POSITIVE_VAL = {col: ('Yes' if 'Yes' in df[col].unique() else 'Male') for col in BINARY_COLS}
for col in BINARY_COLS:
    df_corr[col] = (df_corr[col] == POSITIVE_VAL[col]).astype(int)

# Diet: Low=0, Moderate=1, High=2 (higher quality = more protection)
diet_map = {'Low': 0, 'Moderate': 1, 'High': 2}
df_corr['Diet (Fruits & Vegetables Intake)'] = \
    df_corr['Diet (Fruits & Vegetables Intake)'].map(diet_map)

# Country: drop for correlation (too many dummies)
df_corr = df_corr.drop(columns=['Country'])

# Compute correlations with target
corr_with_target = df_corr.corr()[TARGET].drop(TARGET).sort_values()

short_names_all = {**short_names,
    'Diet (Fruits & Vegetables Intake)': 'Diet Quality',
    'Age': 'Age',
}
corr_with_target.index = [short_names_all.get(i, i) for i in corr_with_target.index]

colors_bar = ['#e74c3c' if v > 0 else '#3498db' for v in corr_with_target.values]

fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(corr_with_target.index, corr_with_target.values,
        color=colors_bar, edgecolor='white', alpha=0.85)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel("Pearson Correlation with Target (Oral Cancer)")
ax.set_title("Feature Correlation with Target Variable", fontsize=13)
span = corr_with_target.abs().max()
for i, v in enumerate(corr_with_target.values):
    offset = span * 0.08
    ax.text(v + (offset if v >= 0 else -offset), i,
            f'{v:.4f}', va='center', ha='left' if v >= 0 else 'right', fontsize=8)
# Add padding so labels don't clip
ax.set_xlim(corr_with_target.min() * 1.4, corr_with_target.max() * 1.6)
plt.tight_layout()
save_fig('fig6_correlations.png')

# ════════════════════════════════════════════════════════
# Summary printout
# ════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Summary for Section B:")
print(f"  Rows: {df.shape[0]:,} | Columns: {df.shape[1]}")
print(f"  Missing values: {df.isnull().sum().sum()}")
print(f"  Age range: {int(df['Age'].min())}–{int(df['Age'].max())} (mean {df['Age'].mean():.1f})")
print(f"  Target: No={counts['No']:,} ({counts['No']/len(df)*100:.1f}%), "
      f"Yes={counts['Yes']:,} ({counts['Yes']/len(df)*100:.1f}%)")

print("\n✓ All figures saved to project folder")
print("=" * 60)
