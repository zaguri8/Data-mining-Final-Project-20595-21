"""
Maman 21 - Data Mining 20595
Question 2 – Classification
Decision Tree + KNN
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, time

plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 11
SAVE_DIR = os.path.dirname(os.path.abspath(__file__))

def save_fig(name):
    plt.savefig(os.path.join(SAVE_DIR, name), bbox_inches='tight')
    plt.close()
    print(f"  [saved] {name}")

np.random.seed(42)

# ══════════════════════════════════════════════════════════════
# 1. LOAD PREPARED DATA
# ══════════════════════════════════════════════════════════════
print("=" * 60)
print("Loading prepared datasets...")
X_train = pd.read_csv(os.path.join(SAVE_DIR, 'X_train.csv')).values.astype(float)
X_test  = pd.read_csv(os.path.join(SAVE_DIR, 'X_test.csv')).values.astype(float)
X_train_scaled = pd.read_csv(os.path.join(SAVE_DIR, 'X_train_scaled.csv')).values.astype(float)
X_test_scaled  = pd.read_csv(os.path.join(SAVE_DIR, 'X_test_scaled.csv')).values.astype(float)
y_train = pd.read_csv(os.path.join(SAVE_DIR, 'y_train.csv')).values.ravel().astype(int)
y_test  = pd.read_csv(os.path.join(SAVE_DIR, 'y_test.csv')).values.ravel().astype(int)
feat_names = pd.read_csv(os.path.join(SAVE_DIR, 'X_train.csv')).columns.tolist()

print(f"  X_train: {X_train.shape}  |  X_test: {X_test.shape}")


DT_TRAIN_SIZE  = 15000
KNN_TRAIN_SIZE = 5000

dt_idx  = np.random.choice(len(X_train), DT_TRAIN_SIZE,  replace=False)
knn_idx = np.random.choice(len(X_train), KNN_TRAIN_SIZE, replace=False)

Xdt,  ydt  = X_train[dt_idx],         y_train[dt_idx]
Xknn, yknn = X_train_scaled[knn_idx],  y_train[knn_idx]
Xte,  yte  = X_test,                   y_test
Xte_s      = X_test_scaled

print(f"  DT train sample:  {Xdt.shape}")
print(f"  KNN train sample: {Xknn.shape}")
print(f"  Test (full):      {Xte.shape}")


def confusion_matrix(y_true, y_pred):
    TP = int(((y_true == 1) & (y_pred == 1)).sum())
    TN = int(((y_true == 0) & (y_pred == 0)).sum())
    FP = int(((y_true == 0) & (y_pred == 1)).sum())
    FN = int(((y_true == 1) & (y_pred == 0)).sum())
    return np.array([[TN, FP], [FN, TP]])

def metrics(y_true, y_pred, y_prob=None):
    cm = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
    acc  = (TP + TN) / len(y_true)
    prec = TP / (TP + FP) if (TP + FP) > 0 else 0
    rec  = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    auc  = roc_auc(y_true, y_prob) if y_prob is not None else None
    return {'Accuracy': acc, 'Precision': prec, 'Recall': rec,
            'F1': f1, 'AUC': auc, 'CM': cm}

def roc_auc(y_true, y_prob):
    """Manual ROC-AUC via trapezoidal rule."""
    thresholds = np.linspace(0, 1, 100)
    tprs, fprs = [], []
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        cm = confusion_matrix(y_true, pred)
        TN, FP, FN, TP = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
        tprs.append(TP / (TP + FN) if (TP + FN) > 0 else 0)
        fprs.append(FP / (FP + TN) if (FP + TN) > 0 else 0)
    fprs, tprs = np.array(fprs[::-1]), np.array(tprs[::-1])
    return float(np.trapz(tprs, fprs))

# ══════════════════════════════════════════════════════════════
# DECISION TREE
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("DECISION TREE — building from scratch")

def gini(y):
    if len(y) == 0: return 0.0
    p = y.mean()
    return 1.0 - p * p - (1 - p) * (1 - p)

def best_split(X, y, min_samples):
    n = len(y)
    base_gini = gini(y)
    best = {'gain': 0.0, 'feat': None, 'thresh': None}

    for f in range(X.shape[1]):
        vals = np.unique(X[:, f])
        if len(vals) <= 2:
            thresholds = vals[:-1] + 0.5  
        else:
            thresholds = np.percentile(X[:, f], np.linspace(10, 90, 9))
            thresholds = np.unique(thresholds)

        for t in thresholds:
            mask = X[:, f] <= t
            nl, nr = mask.sum(), (~mask).sum()
            if nl < min_samples or nr < min_samples:
                continue
            g = (nl * gini(y[mask]) + nr * gini(y[~mask])) / n
            gain = base_gini - g
            if gain > best['gain']:
                best = {'gain': gain, 'feat': f, 'thresh': t}

    return best

def build_tree(X, y, depth, max_depth, min_samples, importances):
    node = {'leaf': True, 'value': int(y.mean() >= 0.5),
            'prob': float(y.mean()), 'n': len(y)}

    if depth >= max_depth or len(y) < min_samples or gini(y) < 1e-6:
        return node

    split = best_split(X, y, min_samples)
    if split['feat'] is None:
        return node

    importances[split['feat']] += len(y) * split['gain']
    mask = X[:, split['feat']] <= split['thresh']

    node.update({
        'leaf': False, 'feat': split['feat'], 'thresh': split['thresh'],
        'left':  build_tree(X[mask],  y[mask],  depth+1, max_depth, min_samples, importances),
        'right': build_tree(X[~mask], y[~mask], depth+1, max_depth, min_samples, importances),
    })
    return node

def _pred_one(node, x):
    if node['leaf']:
        return node['value'], node['prob']
    if x[node['feat']] <= node['thresh']:
        return _pred_one(node['left'], x)
    return _pred_one(node['right'], x)

def predict_dt(tree, X):
    preds, probs = [], []
    for x in X:
        v, p = _pred_one(tree, x)
        preds.append(v); probs.append(p)
    return np.array(preds), np.array(probs)

# --- Train DT ---
MAX_DEPTH, MIN_SPLIT = 5, 30
t0 = time.time()
importances = np.zeros(X_train.shape[1])
dt_tree = build_tree(Xdt, ydt, 0, MAX_DEPTH, MIN_SPLIT, importances)
importances = importances / importances.sum() if importances.sum() > 0 else importances
print(f"  Training time: {time.time()-t0:.2f}s  (depth={MAX_DEPTH}, sample={DT_TRAIN_SIZE})")

# --- Predict DT ---
t0 = time.time()
dt_pred, dt_prob = predict_dt(dt_tree, Xte)
print(f"  Prediction time: {time.time()-t0:.2f}s  (n={len(Xte)})")

dt_m = metrics(yte, dt_pred, dt_prob)
print(f"  Accuracy={dt_m['Accuracy']:.4f}  Precision={dt_m['Precision']:.4f}"
      f"  Recall={dt_m['Recall']:.4f}  F1={dt_m['F1']:.4f}  AUC={dt_m['AUC']:.4f}")

# ══════════════════════════════════════════════════════════════
# 4. K-NEAREST NEIGHBORS — from scratch
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("KNN — building from scratch")

K = 11  # odd number to avoid ties

def predict_knn(X_tr, y_tr, X_te, k, batch_size=150):
    preds, probs = [], []
    for start in range(0, len(X_te), batch_size):
        batch = X_te[start:start + batch_size]
        # Euclidean distances: (batch_size, n_train)
        diff  = batch[:, np.newaxis, :] - X_tr[np.newaxis, :, :]
        dists = np.sqrt((diff ** 2).sum(axis=2))
        k_idx = np.argpartition(dists, k, axis=1)[:, :k]
        k_labels = y_tr[k_idx]
        p = k_labels.mean(axis=1)
        preds.extend((p >= 0.5).astype(int).tolist())
        probs.extend(p.tolist())
    return np.array(preds), np.array(probs)

t0 = time.time()
knn_pred, knn_prob = predict_knn(Xknn, yknn, Xte_s, K)
print(f"  Prediction time: {time.time()-t0:.2f}s  (k={K}, train={KNN_TRAIN_SIZE}, test={len(Xte_s)})")

knn_m = metrics(yte, knn_pred, knn_prob)
print(f"  Accuracy={knn_m['Accuracy']:.4f}  Precision={knn_m['Precision']:.4f}"
      f"  Recall={knn_m['Recall']:.4f}  F1={knn_m['F1']:.4f}  AUC={knn_m['AUC']:.4f}")

# ══════════════════════════════════════════════════════════════
# 5. FIGURES
# ══════════════════════════════════════════════════════════════

# ── Fig 10 & 11: Confusion Matrices ─────────────────────────
def plot_cm(cm, title, filename, cmap='Blues'):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.colorbar(im, ax=ax)
    classes = ['No Cancer (0)', 'Cancer (1)']
    tick_marks = np.arange(2)
    ax.set_xticks(tick_marks); ax.set_xticklabels(classes, fontsize=9)
    ax.set_yticks(tick_marks); ax.set_yticklabels(classes, fontsize=9)
    thresh = cm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i,j]:,}',
                    ha='center', va='center', fontsize=13,
                    color='white' if cm[i,j] > thresh else 'black')
    labels = [['TN', 'FP'], ['FN', 'TP']]
    for i in range(2):
        for j in range(2):
            ax.text(j, i + 0.3, labels[i][j], ha='center', va='center',
                    fontsize=8, color='gray')
    ax.set_ylabel('Actual'); ax.set_xlabel('Predicted')
    ax.set_title(title, fontsize=12)
    plt.tight_layout()
    save_fig(filename)

print("\n-- Generating figures --")
plot_cm(dt_m['CM'],  'Decision Tree – Confusion Matrix', 'fig10_cm_dt.png')
plot_cm(knn_m['CM'], 'KNN – Confusion Matrix',           'fig11_cm_knn.png', cmap='Oranges')

# ── Fig 12: ROC Curve comparison ────────────────────────────
def roc_curve_data(y_true, y_prob, n_thresh=100):
    tprs, fprs = [], []
    for t in np.linspace(0, 1, n_thresh):
        pred = (y_prob >= t).astype(int)
        cm = confusion_matrix(y_true, pred)
        TN, FP, FN, TP = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
        tprs.append(TP / (TP + FN) if (TP + FN) > 0 else 0)
        fprs.append(FP / (FP + TN) if (FP + TN) > 0 else 0)
    return np.array(fprs[::-1]), np.array(tprs[::-1])

fig, ax = plt.subplots(figsize=(6, 5))
for name, y_prob, auc, color in [
    ('Decision Tree', dt_prob,  dt_m['AUC'],  '#e74c3c'),
    ('KNN',           knn_prob, knn_m['AUC'], '#2980b9'),
]:
    fprs, tprs = roc_curve_data(yte, y_prob)
    ax.plot(fprs, tprs, color=color, lw=2, label=f'{name} (AUC = {auc:.3f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve Comparison', fontsize=13)
ax.legend(loc='lower right')
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
save_fig('fig12_roc_curve.png')

# ── Fig 13: Feature Importance (Decision Tree) ──────────────
top_n = 15
imp_series = pd.Series(importances, index=feat_names).sort_values(ascending=True).tail(top_n)

short = {
    'White or Red Patches in Mouth': 'White/Red Patches',
    'Family History of Cancer':       'Family History',
    'Compromised Immune System':      'Immune System',
    'Chronic Sun Exposure':           'Sun Exposure',
    'Unexplained Bleeding':           'Unexpl. Bleeding',
    'Difficulty Swallowing':          'Diff. Swallowing',
    'Poor Oral Hygiene':              'Poor Oral Hygiene',
    'Alcohol Consumption':            'Alcohol',
    'Betel Quid Use':                 'Betel Quid',
    'Diet (Fruits & Vegetables Intake)': 'Diet Quality',
}
imp_series.index = [short.get(i, i) for i in imp_series.index]

fig, ax = plt.subplots(figsize=(8, 6))
colors_imp = ['#e74c3c' if v == imp_series.max() else '#3498db' for v in imp_series.values]
ax.barh(imp_series.index, imp_series.values, color=colors_imp, alpha=0.85, edgecolor='white')
ax.set_xlabel('Feature Importance (Gini-based, normalised)')
ax.set_title(f'Decision Tree – Top {top_n} Feature Importances', fontsize=13)
for i, v in enumerate(imp_series.values):
    ax.text(v + 0.002, i, f'{v:.3f}', va='center', fontsize=8)
ax.set_xlim(0, imp_series.max() * 1.2)
plt.tight_layout()
save_fig('fig13_feature_importance.png')

# ── Fig 14: Metrics comparison bar chart ────────────────────
metric_names = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
dt_vals  = [dt_m[m]  for m in metric_names]
knn_vals = [knn_m[m] for m in metric_names]

x = np.arange(len(metric_names))
fig, ax = plt.subplots(figsize=(9, 5))
bars1 = ax.bar(x - 0.2, dt_vals,  0.38, label='Decision Tree', color='#e74c3c', alpha=0.85)
bars2 = ax.bar(x + 0.2, knn_vals, 0.38, label='KNN',           color='#2980b9', alpha=0.85)
for bar in list(bars1) + list(bars2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f'{bar.get_height():.3f}', ha='center', fontsize=8)
ax.axhline(0.5, color='gray', linestyle='--', linewidth=0.8, label='Baseline (50%)')
ax.set_xticks(x); ax.set_xticklabels(metric_names)
ax.set_ylabel('Score'); ax.set_ylim(0, 1.05)
ax.set_title('Performance Metrics – Decision Tree vs. KNN', fontsize=13)
ax.legend()
plt.tight_layout()
save_fig('fig14_metrics_comparison.png')

# ══════════════════════════════════════════════════════════════
# 6. SAVE RESULTS SUMMARY
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("RESULTS SUMMARY")
print("=" * 60)
header = f"{'Metric':<12} {'Decision Tree':>15} {'KNN':>10}"
print(header)
print("-" * len(header))
for m in metric_names:
    print(f"{m:<12} {dt_m[m]:>15.4f} {knn_m[m]:>10.4f}")

cm_dt  = dt_m['CM']
cm_knn = knn_m['CM']
print(f"\nDecision Tree CM:  TN={cm_dt[0,0]:,}  FP={cm_dt[0,1]:,}  FN={cm_dt[1,0]:,}  TP={cm_dt[1,1]:,}")
print(f"KNN           CM:  TN={cm_knn[0,0]:,}  FP={cm_knn[0,1]:,}  FN={cm_knn[1,0]:,}  TP={cm_knn[1,1]:,}")

top_feat = pd.Series(importances, index=feat_names).sort_values(ascending=False).head(5)
print(f"\nTop-5 DT features:")
for f, v in top_feat.items():
    print(f"  {f}: {v:.4f}")

results = {
    'DT': {**{m: round(dt_m[m], 4) for m in metric_names},
           'TN': int(cm_dt[0,0]), 'FP': int(cm_dt[0,1]),
           'FN': int(cm_dt[1,0]), 'TP': int(cm_dt[1,1])},
    'KNN': {**{m: round(knn_m[m], 4) for m in metric_names},
            'TN': int(cm_knn[0,0]), 'FP': int(cm_knn[0,1]),
            'FN': int(cm_knn[1,0]), 'TP': int(cm_knn[1,1])},
    'top_features': top_feat.round(4).to_dict(),
    'K': K,
    'max_depth': MAX_DEPTH,
    'dt_train_size': DT_TRAIN_SIZE,
    'knn_train_size': KNN_TRAIN_SIZE,
    'test_size': len(yte),
}
import json
with open(os.path.join(SAVE_DIR, 'q2_results.json'), 'w') as f:
    json.dump(results, f, indent=2)
print("\n[saved] q2_results.json")
print("✓ All figures saved. Question 2 pipeline complete.")
