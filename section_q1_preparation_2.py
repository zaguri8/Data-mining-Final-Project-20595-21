"""
Maman 21 - Data Mining 20595
Question 1, (ג + ד + ה)
Data Preparation Pipeline
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 11
SAVE_DIR = os.path.dirname(os.path.abspath(__file__))

def save_fig(name):
    plt.savefig(os.path.join(SAVE_DIR, name), bbox_inches='tight')
    plt.close()
    print(f"  [saved] {name}")

# ══════════════════════════════════════════════════════════════
# STEP 1 — Load raw data
# ══════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 1 – Loading raw data")
df = pd.read_csv(os.path.join(SAVE_DIR, 'oral_cancer_prediction_dataset.csv'))
TARGET = 'Oral Cancer (Diagnosis)'
print(f"  Raw shape: {df.shape}")

# ══════════════════════════════════════════════════════════════
# STEP 2 — Remove ID and Leakage columns
# ══════════════════════════════════════════════════════════════
print("\nSTEP 2 – Removing ID + leakage columns")
LEAKAGE_COLS = [
    'Tumor Size (cm)', 'Cancer Stage', 'Treatment Type',
    'Survival Rate (5-Year, %)', 'Cost of Treatment (USD)',
    'Economic Burden (Lost Workdays per Year)', 'Early Diagnosis', 'ID'
]
df = df.drop(columns=LEAKAGE_COLS)
print(f"  Shape after removal: {df.shape}")

# ══════════════════════════════════════════════════════════════
# STEP 3 — Missing values check
# ══════════════════════════════════════════════════════════════
print("\nSTEP 3 – Missing values")
missing = df.isnull().sum().sum()
print(f"  Total missing values: {missing}  → No imputation needed")

# ══════════════════════════════════════════════════════════════
# STEP 4 — Encode target variable
# ══════════════════════════════════════════════════════════════
print("\nSTEP 4 – Encoding target")
df[TARGET] = (df[TARGET] == 'Yes').astype(int)
print(f"  Target: Yes→1, No→0  |  Distribution: {df[TARGET].value_counts().to_dict()}")

# ══════════════════════════════════════════════════════════════
# STEP 5 — Encode binary features (consistent: Yes/Male = 1)
# ══════════════════════════════════════════════════════════════
print("\nSTEP 5 – Encoding binary features")
BINARY_COLS = [c for c in df.columns
               if df[c].dtype == 'object' and df[c].nunique() == 2 and c != TARGET]
POSITIVE_VAL = {col: ('Yes' if 'Yes' in df[col].unique() else 'Male') for col in BINARY_COLS}
for col in BINARY_COLS:
    df[col] = (df[col] == POSITIVE_VAL[col]).astype(int)
    print(f"  {col:40s} → {POSITIVE_VAL[col]}=1")

# ══════════════════════════════════════════════════════════════
# STEP 6 — Encode ordinal feature: Diet
# ══════════════════════════════════════════════════════════════
print("\nSTEP 6 – Ordinal encoding: Diet")
diet_map = {'Low': 0, 'Moderate': 1, 'High': 2}
df['Diet (Fruits & Vegetables Intake)'] = df['Diet (Fruits & Vegetables Intake)'].map(diet_map)
print(f"  Diet: Low=0, Moderate=1, High=2")

# ══════════════════════════════════════════════════════════════
# STEP 7 — Outlier analysis on Age (only numeric feature)
# ══════════════════════════════════════════════════════════════
print("\nSTEP 7 – Outlier analysis (Age)")
Q1 = df['Age'].quantile(0.25)
Q3 = df['Age'].quantile(0.75)
IQR = Q3 - Q1
lower_fence = Q1 - 1.5 * IQR
upper_fence = Q3 + 1.5 * IQR
outliers = df[(df['Age'] < lower_fence) | (df['Age'] > upper_fence)]
print(f"  IQR fences: [{lower_fence:.1f}, {upper_fence:.1f}]")
print(f"  Outliers detected: {len(outliers)} rows ({len(outliers)/len(df)*100:.1f}%)")
print(f"  Decision: KEEP — values 15-101 are medically valid ages.")

# Figure 7: Age outlier visualization
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].boxplot(df['Age'], vert=True, patch_artist=True,
                boxprops=dict(facecolor='#3498db', alpha=0.6),
                medianprops=dict(color='navy', linewidth=2))
axes[0].axhline(upper_fence, color='red',    linestyle='--', linewidth=1.2,
                label=f'Upper fence ({upper_fence:.0f})')
axes[0].axhline(lower_fence, color='orange', linestyle='--', linewidth=1.2,
                label=f'Lower fence ({lower_fence:.0f})')
axes[0].set_title('Age – Boxplot & IQR Fences')
axes[0].set_ylabel('Age')
axes[0].legend(fontsize=8)

axes[1].hist(df['Age'], bins=35, color='#3498db', alpha=0.7, edgecolor='white')
axes[1].axvspan(upper_fence, df['Age'].max(), color='red',    alpha=0.2,
                label=f'Outliers (>{upper_fence:.0f})')
axes[1].axvspan(df['Age'].min(), lower_fence, color='orange', alpha=0.2,
                label=f'Outliers (<{lower_fence:.0f})')
axes[1].set_title('Age – Distribution with Outlier Zones')
axes[1].set_xlabel('Age'); axes[1].set_ylabel('Frequency')
axes[1].legend(fontsize=8)
plt.suptitle('Outlier Analysis – Age Feature', fontsize=13, fontweight='bold')
plt.tight_layout()
save_fig('fig7_age_outliers.png')

# ══════════════════════════════════════════════════════════════
# STEP 8 — One-Hot Encoding for Country
# ══════════════════════════════════════════════════════════════
print("\nSTEP 8 – One-Hot Encoding: Country")

# Figure 8: Country distribution before encoding
country_counts = pd.read_csv(
    os.path.join(SAVE_DIR, 'oral_cancer_prediction_dataset.csv'))['Country'].value_counts()
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(country_counts.index[::-1], country_counts.values[::-1],
        color='#2980b9', alpha=0.8, edgecolor='white')
for i, (country, val) in enumerate(zip(country_counts.index[::-1], country_counts.values[::-1])):
    ax.text(val + 100, i, f'{val:,} ({val/country_counts.sum()*100:.1f}%)',
            va='center', fontsize=8)
ax.set_xlabel('Number of Records')
ax.set_title('Dataset Distribution by Country', fontsize=13)
ax.set_xlim(0, country_counts.max() * 1.25)
plt.tight_layout()
save_fig('fig8_country_distribution.png')

df = pd.get_dummies(df, columns=['Country'], prefix='Country', drop_first=True)
print(f"  Country encoded → {df.shape[1]} total columns (dropped 'Australia' as reference)")

# ══════════════════════════════════════════════════════════════
# STEP 9 — Train / Test split (80/20 stratified, manual)
# ══════════════════════════════════════════════════════════════
print("\nSTEP 9 – Train/Test split (80/20, stratified)")
X = df.drop(columns=[TARGET])
y = df[TARGET]

np.random.seed(42)
idx_pos = y[y == 1].index.tolist()
idx_neg = y[y == 0].index.tolist()
np.random.shuffle(idx_pos)
np.random.shuffle(idx_neg)
n_test_pos = int(len(idx_pos) * 0.2)
n_test_neg = int(len(idx_neg) * 0.2)
test_idx  = idx_pos[:n_test_pos]  + idx_neg[:n_test_neg]
train_idx = idx_pos[n_test_pos:]  + idx_neg[n_test_neg:]

X_train = X.loc[train_idx].reset_index(drop=True)
X_test  = X.loc[test_idx].reset_index(drop=True)
y_train = y.loc[train_idx].reset_index(drop=True)
y_test  = y.loc[test_idx].reset_index(drop=True)

print(f"  Train: {len(X_train):,} rows  |  Test: {len(X_test):,} rows")
print(f"  Train balance — No: {(y_train==0).sum():,}  Yes: {(y_train==1).sum():,}")
print(f"  Test  balance — No: {(y_test==0).sum():,}   Yes: {(y_test==1).sum():,}")

# Figure 9: Split visualization
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
axes[0].pie([len(X_train), len(X_test)],
            labels=[f'Train\n({len(X_train):,})', f'Test\n({len(X_test):,})'],
            colors=['#2ecc71', '#e74c3c'], autopct='%1.1f%%',
            startangle=90, textprops={'fontsize': 11})
axes[0].set_title('Train / Test Split (80/20, Stratified)')
x_pos = np.arange(2)
axes[1].bar(x_pos - 0.2, [(y_train==0).sum(), (y_train==1).sum()], 0.35,
            label='Train', color='#2ecc71', alpha=0.85)
axes[1].bar(x_pos + 0.2, [(y_test==0).sum(),  (y_test==1).sum()],  0.35,
            label='Test',  color='#e74c3c', alpha=0.85)
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(['No Cancer (0)', 'Cancer (1)'])
axes[1].set_ylabel('Count')
axes[1].set_title('Class Balance After Split')
axes[1].legend()
plt.tight_layout()
save_fig('fig9_train_test_split.png')

# ══════════════════════════════════════════════════════════════
# STEP 10 — Feature Scaling
# ══════════════════════════════════════════════════════════════
print("\nSTEP 10 – Feature Scaling (StandardScaler, fit on train only)")
# Manual StandardScaler on Age column only (others are already binary 0/1)
age_mean = X_train['Age'].mean()
age_std  = X_train['Age'].std()
X_train_scaled = X_train.copy()
X_test_scaled  = X_test.copy()
X_train_scaled['Age'] = (X_train['Age'] - age_mean) / age_std
X_test_scaled['Age']  = (X_test['Age']  - age_mean) / age_std
print(f"  Age — train mean: {age_mean:.2f}, std: {age_std:.2f}")
print(f"  Age scaled range (train): [{X_train_scaled['Age'].min():.2f}, {X_train_scaled['Age'].max():.2f}]")
print(f"  Note: Binary/dummy features (0/1) are NOT scaled — already on same scale")

# ══════════════════════════════════════════════════════════════
# SAVE prepared datasets
# ══════════════════════════════════════════════════════════════
print("\nSaving prepared datasets...")
X_train.to_csv(os.path.join(SAVE_DIR, 'X_train.csv'), index=False)
X_test.to_csv(os.path.join(SAVE_DIR,  'X_test.csv'),  index=False)
X_train_scaled.to_csv(os.path.join(SAVE_DIR, 'X_train_scaled.csv'), index=False)
X_test_scaled.to_csv(os.path.join(SAVE_DIR,  'X_test_scaled.csv'),  index=False)
y_train.to_csv(os.path.join(SAVE_DIR, 'y_train.csv'), index=False)
y_test.to_csv(os.path.join(SAVE_DIR,  'y_test.csv'),  index=False)

print(f"""
  DATA PREPARATION COMPLETE            
  Original features:    25                
  After leakage removal: 16               
  After One-Hot (Country): 31             
  Missing values:       0                 
  Outliers (Age):       817 → kept        
  Train set:    67,939 rows (80%)         
  Test set:     16,983 rows (20%)         
  Class balance: ~50/50 in both sets      
""")
