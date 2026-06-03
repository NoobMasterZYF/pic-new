import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

OUTPUT_DIR = r'F:\output_farneback'
SAVE_DIR = r'F:\output_farneback\charts'
os.makedirs(SAVE_DIR, exist_ok=True)

CLASSES = ['雷暴', '短时强降水', '大风']


def load_metrics():
    mf = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics_flow_final.csv'))
    mnf = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics_no_flow_final.csv'))
    comp = pd.read_csv(os.path.join(OUTPUT_DIR, 'model_comparison.csv'))
    return mf, mnf, comp


def load_hyperparams():
    hf = pd.read_csv(os.path.join(OUTPUT_DIR, 'hyperparam_results_flow.csv'))
    hnf = pd.read_csv(os.path.join(OUTPUT_DIR, 'hyperparam_results_no_flow.csv'))
    return hf, hnf


def load_errors():
    ef = pd.read_csv(os.path.join(OUTPUT_DIR, 'errors_flow_final.csv'))
    enf = pd.read_csv(os.path.join(OUTPUT_DIR, 'errors_no_flow_final.csv'))
    return ef, enf


def load_loss():
    lf = pd.read_csv(os.path.join(OUTPUT_DIR, 'flow_loss.csv'))
    lnf = pd.read_csv(os.path.join(OUTPUT_DIR, 'no_flow_loss.csv'))
    return lf, lnf


def parse_label_list(s):
    """Parse '[0.0, 1.0, 0.0]' into list of floats."""
    return [float(x.strip()) for x in s.strip('[]').split(',')]


# ============================================================
# 1. Loss Curves
# ============================================================
def plot_loss_curves():
    lf, lnf = load_loss()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, loss_df, title in [
        (axes[0], lf, 'Loss Curve (Farneback Optical Flow)'),
        (axes[1], lnf, 'Loss Curve (Without Optical Flow)')
    ]:
        ax.plot(loss_df['epoch'], loss_df['train_loss'],
                label='Train Loss', marker='o', markersize=4)
        ax.plot(loss_df['epoch'], loss_df['val_loss'],
                label='Val Loss', marker='s', markersize=4)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title(title)
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'loss_curves_comparison.png'), dpi=150)
    plt.close()
    print("Saved: loss_curves_comparison.png")


# ============================================================
# 2. Metrics Over Epochs
# ============================================================
def plot_metrics_over_epochs():
    mf, mnf, _ = load_metrics()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax, df, title in [
        (axes[0, 0], mf, 'Farneback Optical Flow'),
        (axes[0, 1], mnf, 'Without Optical Flow')
    ]:
        ax.plot(df['epoch'], df['accuracy'], label='Accuracy',
                marker='o', markersize=3)
        ax.plot(df['epoch'], df['f1_macro'], label='F1 Macro',
                marker='s', markersize=3)
        ax.plot(df['epoch'], df['roc_auc'], label='ROC AUC',
                marker='^', markersize=3)
        ax.plot(df['epoch'], df['ts'], label='TS',
                marker='d', markersize=3)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Score')
        ax.set_title(f'Metrics Over Epochs ({title})')
        ax.legend(loc='lower right')
        ax.grid(True)

    for ax, df, title in [
        (axes[1, 0], mf, 'Farneback Optical Flow'),
        (axes[1, 1], mnf, 'Without Optical Flow')
    ]:
        ax.plot(df['epoch'], df['pod'], label='POD',
                marker='o', markersize=3)
        ax.plot(df['epoch'], df['far'], label='FAR',
                marker='s', markersize=3)
        ax.plot(df['epoch'], df['csi'], label='CSI',
                marker='^', markersize=3)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Score')
        ax.set_title(f'POD / FAR / CSI Over Epochs ({title})')
        ax.legend(loc='lower right')
        ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'metrics_over_epochs.png'), dpi=150)
    plt.close()
    print("Saved: metrics_over_epochs.png")


# ============================================================
# 3. Model Comparison Bar Chart
# ============================================================
def plot_model_comparison_bar():
    _, _, comp = load_metrics()
    row_flow = comp[comp['Model'] == 'FarnebackFlow'].iloc[0]
    row_noflow = comp[comp['Model'] == 'NoFlow'].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    width = 0.35

    # Panel A: Accuracy, F1, ROC_AUC, TS
    metrics_a = ['Accuracy', 'F1_macro', 'ROC_AUC', 'TS']
    x_a = np.arange(len(metrics_a))
    vf_a = [row_flow[m] for m in metrics_a]
    vn_a = [row_noflow[m] for m in metrics_a]
    axes[0].bar(x_a - width/2, vf_a, width, label='Farneback Flow', color='steelblue')
    axes[0].bar(x_a + width/2, vn_a, width, label='No Flow', color='coral')
    axes[0].set_ylabel('Score')
    axes[0].set_title('Model Comparison: Main Metrics')
    axes[0].set_xticks(x_a)
    axes[0].set_xticklabels(['Accuracy', 'F1 Macro', 'ROC AUC', 'TS'])
    axes[0].legend()
    axes[0].grid(True, axis='y')

    # Panel B: POD, FAR, CSI
    metrics_b = ['POD', 'FAR', 'CSI']
    x_b = np.arange(len(metrics_b))
    vf_b = [row_flow[m] for m in metrics_b]
    vn_b = [row_noflow[m] for m in metrics_b]
    axes[1].bar(x_b - width/2, vf_b, width, label='Farneback Flow', color='steelblue')
    axes[1].bar(x_b + width/2, vn_b, width, label='No Flow', color='coral')
    axes[1].set_ylabel('Score')
    axes[1].set_title('Model Comparison: POD / FAR / CSI')
    axes[1].set_xticks(x_b)
    axes[1].set_xticklabels(metrics_b)
    axes[1].legend()
    axes[1].grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'model_comparison_bar.png'), dpi=150)
    plt.close()
    print("Saved: model_comparison_bar.png")


# ============================================================
# 4. Trial Scatter Plots
# ============================================================
def plot_trial_scatter():
    hf, hnf = load_hyperparams()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].scatter(hf['ts'], hf['f1_macro'], alpha=0.6, c='steelblue')
    axes[0, 0].set_xlabel('TS Score')
    axes[0, 0].set_ylabel('F1 Macro')
    axes[0, 0].set_title('Farneback Flow: TS vs F1 Macro')
    axes[0, 0].grid(True)

    axes[0, 1].scatter(hnf['ts'], hnf['f1_macro'], alpha=0.6, c='coral')
    axes[0, 1].set_xlabel('TS Score')
    axes[0, 1].set_ylabel('F1 Macro')
    axes[0, 1].set_title('No Flow: TS vs F1 Macro')
    axes[0, 1].grid(True)

    axes[1, 0].scatter(hf['lr'], hf['ts'], alpha=0.6, c='steelblue')
    axes[1, 0].set_xlabel('Learning Rate')
    axes[1, 0].set_ylabel('TS Score')
    axes[1, 0].set_title('Farneback Flow: LR vs TS')
    axes[1, 0].set_xscale('log')
    axes[1, 0].grid(True)

    axes[1, 1].scatter(hnf['lr'], hnf['ts'], alpha=0.6, c='coral')
    axes[1, 1].set_xlabel('Learning Rate')
    axes[1, 1].set_ylabel('TS Score')
    axes[1, 1].set_title('No Flow: LR vs TS')
    axes[1, 1].set_xscale('log')
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'trial_scatter_comparison.png'), dpi=150)
    plt.close()
    print("Saved: trial_scatter_comparison.png")


# ============================================================
# 5. Trial TS Distribution
# ============================================================
def plot_trial_ts_distribution():
    hf, hnf = load_hyperparams()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, df, color, title in [
        (axes[0], hf, 'steelblue', 'Farneback Flow: TS Distribution'),
        (axes[1], hnf, 'coral', 'No Flow: TS Distribution')
    ]:
        ax.hist(df['ts'].dropna(), bins=20, color=color, alpha=0.7, edgecolor='black')
        ax.axvline(df['ts'].mean(), color='red', linestyle='--',
                   label=f'Mean: {df["ts"].mean():.4f}')
        ax.set_xlabel('TS Score')
        ax.set_ylabel('Frequency')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'trial_ts_distribution.png'), dpi=150)
    plt.close()
    print("Saved: trial_ts_distribution.png")


# ============================================================
# 6. Best Trial Comparison
# ============================================================
def plot_best_trial_comparison():
    hf, hnf = load_hyperparams()
    best_f = hf.loc[hf['ts'].idxmax()]
    best_nf = hnf.loc[hnf['ts'].idxmax()]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    width = 0.35

    # Panel A
    m1 = ['accuracy', 'f1_macro', 'roc_auc', 'ts']
    x1 = np.arange(len(m1))
    vf1 = [best_f[m] for m in m1]
    vn1 = [best_nf[m] for m in m1]
    axes[0].bar(x1 - width/2, vf1, width, label='Farneback Flow (Best)', color='steelblue')
    axes[0].bar(x1 + width/2, vn1, width, label='No Flow (Best)', color='coral')
    axes[0].set_ylabel('Score')
    axes[0].set_title('Best Trial: Main Metrics')
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(['Accuracy', 'F1 Macro', 'ROC AUC', 'TS'])
    axes[0].legend()
    axes[0].grid(True, axis='y')
    for i in range(4):
        axes[0].text(i - width/2, vf1[i] + 0.01, f'{vf1[i]:.3f}',
                     ha='center', va='bottom', fontsize=8)
        axes[0].text(i + width/2, vn1[i] + 0.01, f'{vn1[i]:.3f}',
                     ha='center', va='bottom', fontsize=8)

    # Panel B
    m2 = ['pod', 'far', 'csi']
    x2 = np.arange(len(m2))
    vf2 = [best_f[m] for m in m2]
    vn2 = [best_nf[m] for m in m2]
    axes[1].bar(x2 - width/2, vf2, width, label='Farneback Flow (Best)', color='steelblue')
    axes[1].bar(x2 + width/2, vn2, width, label='No Flow (Best)', color='coral')
    axes[1].set_ylabel('Score')
    axes[1].set_title('Best Trial: POD / FAR / CSI')
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(['POD', 'FAR', 'CSI'])
    axes[1].legend()
    axes[1].grid(True, axis='y')
    for i in range(3):
        axes[1].text(i - width/2, vf2[i] + 0.01, f'{vf2[i]:.3f}',
                     ha='center', va='bottom', fontsize=8)
        axes[1].text(i + width/2, vn2[i] + 0.01, f'{vn2[i]:.3f}',
                     ha='center', va='bottom', fontsize=8)

    plt.suptitle(
        f"Best Trials — Flow Trial #{int(best_f['trial'])} (TS={best_f['ts']:.4f})  |  "
        f"NoFlow Trial #{int(best_nf['trial'])} (TS={best_nf['ts']:.4f})",
        fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'best_trial_comparison.png'), dpi=150)
    plt.close()
    print("Saved: best_trial_comparison.png")


# ============================================================
# 7. Confusion Matrices (2×3)
# ============================================================
def plot_confusion_matrices():
    ef, enf = load_errors()
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    for row, (errors, model_name) in enumerate([
        (ef, 'Farneback Optical Flow'), (enf, 'Without Optical Flow')
    ]):
        for col, cls_name in enumerate(CLASSES):
            y_true = np.array([parse_label_list(x)[col] for x in errors['label']])
            y_pred = np.array([parse_label_list(x)[col] for x in errors['prediction']])
            cm = confusion_matrix(y_true, y_pred)
            axes[row, col].imshow(cm, interpolation='nearest', cmap='Blues')
            axes[row, col].set_title(f'{model_name} — {cls_name}')
            axes[row, col].set_xticks([0, 1])
            axes[row, col].set_yticks([0, 1])
            axes[row, col].set_xticklabels(['Neg', 'Pos'])
            axes[row, col].set_yticklabels(['Neg', 'Pos'])
            axes[row, col].set_ylabel('True Label')
            axes[row, col].set_xlabel('Predicted Label')
            thresh = cm.max() / 2.
            for i in range(2):
                for j in range(2):
                    axes[row, col].text(j, i, str(cm[i, j]),
                                        ha="center", va="center",
                                        color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'confusion_matrices_all.png'), dpi=150)
    plt.close()
    print("Saved: confusion_matrices_all.png")


# ============================================================
# 8. Per-Class Metrics Bar
# ============================================================
def plot_per_class_metrics():
    ef, enf = load_errors()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (errors, title) in [
        (axes[0], (ef, 'Farneback Optical Flow')),
        (axes[1], (enf, 'Without Optical Flow'))
    ]:
        results = {'Accuracy': [], 'Precision': [], 'Recall': [], 'F1': []}
        for cls_idx in range(3):
            yt = np.array([parse_label_list(x)[cls_idx] for x in errors['label']])
            yp = np.array([parse_label_list(x)[cls_idx] for x in errors['prediction']])
            results['Accuracy'].append(accuracy_score(yt, yp))
            results['Precision'].append(precision_score(yt, yp, zero_division=0))
            results['Recall'].append(recall_score(yt, yp, zero_division=0))
            results['F1'].append(f1_score(yt, yp, zero_division=0))

        x = np.arange(3)
        width = 0.2
        for i, (metric_name, values) in enumerate(results.items()):
            ax.bar(x + i * width, values, width, label=metric_name)
        ax.set_xlabel('Class')
        ax.set_ylabel('Score')
        ax.set_title(f'Per-Class Metrics ({title})')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(CLASSES)
        ax.legend()
        ax.grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'per_class_metrics_bar.png'), dpi=150)
    plt.close()
    print("Saved: per_class_metrics_bar.png")


# ============================================================
# 9. Error Analysis (FN / FP counts)
# ============================================================
def plot_error_analysis():
    ef, enf = load_errors()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (errors, title) in [
        (axes[0], (ef, 'Farneback Optical Flow')),
        (axes[1], (enf, 'Without Optical Flow'))
    ]:
        fn_counts, fp_counts = [], []
        for cls_idx in range(3):
            yt = np.array([parse_label_list(x)[cls_idx] for x in errors['label']])
            yp = np.array([parse_label_list(x)[cls_idx] for x in errors['prediction']])
            fn_counts.append(np.sum((yt == 1) & (yp == 0)))
            fp_counts.append(np.sum((yt == 0) & (yp == 1)))

        x = np.arange(3)
        width = 0.35
        ax.bar(x - width/2, fn_counts, width, label='False Negatives', color='salmon')
        ax.bar(x + width/2, fp_counts, width, label='False Positives', color='skyblue')
        ax.set_xlabel('Class')
        ax.set_ylabel('Count')
        ax.set_title(f'Error Analysis ({title})')
        ax.set_xticks(x)
        ax.set_xticklabels(CLASSES)
        ax.legend()
        ax.grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'error_analysis.png'), dpi=150)
    plt.close()
    print("Saved: error_analysis.png")


# ============================================================
# 10. Sample Distribution (Test Set)
# ============================================================
def plot_sample_distribution():
    ef, _ = load_errors()
    pos = {c: 0 for c in CLASSES}
    neg = {c: 0 for c in CLASSES}
    for lbl_str in ef['label']:
        lbls = parse_label_list(lbl_str)
        for i, c in enumerate(CLASSES):
            if lbls[i] == 1:
                pos[c] += 1
            else:
                neg[c] += 1

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(CLASSES, list(pos.values()), color='steelblue', alpha=0.8)
    axes[0].set_xlabel('Class')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Positive Samples in Test Set')
    axes[0].grid(True, axis='y')

    axes[1].bar(CLASSES, list(neg.values()), color='coral', alpha=0.8)
    axes[1].set_xlabel('Class')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Negative Samples in Test Set')
    axes[1].grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'sample_distribution.png'), dpi=150)
    plt.close()
    print("Saved: sample_distribution.png")


# ============================================================
# 11. Prediction Distribution
# ============================================================
def plot_prediction_distribution():
    ef, enf = load_errors()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    for row, (errors, title) in enumerate([
        (ef, 'Farneback Optical Flow'), (enf, 'Without Optical Flow')
    ]):
        for col, cls_name in enumerate(CLASSES):
            preds = [parse_label_list(x)[col] for x in errors['prediction']]
            axes[row, col].hist(preds, bins=20, alpha=0.7,
                                color='steelblue', edgecolor='black')
            axes[row, col].set_xlabel('Prediction Value')
            axes[row, col].set_ylabel('Frequency')
            axes[row, col].set_title(f'{title} — {cls_name}')
            axes[row, col].grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'prediction_distribution.png'), dpi=150)
    plt.close()
    print("Saved: prediction_distribution.png")


# ============================================================
# 12. Hyperparameter Impact
# ============================================================
def plot_hyperparam_impact():
    hf, hnf = load_hyperparams()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Row 1: LR vs TS
    for ax, df, color, title in [
        (axes[0, 0], hf, 'steelblue', 'Farneback Flow: TS by LR'),
        (axes[0, 1], hnf, 'coral', 'No Flow: TS by LR')
    ]:
        groups = df.groupby('lr')['ts'].agg(['mean', 'std']).reset_index()
        ax.bar(range(len(groups)), groups['mean'], yerr=groups['std'],
               color=color, alpha=0.8, capsize=4)
        ax.set_xlabel('Learning Rate')
        ax.set_ylabel('Mean TS ± Std')
        ax.set_title(title)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f'{x:.0e}' for x in groups['lr']], rotation=45)
        ax.grid(True, axis='y')

    # Row 2: focal_weight vs TS
    for ax, df, color, title in [
        (axes[1, 0], hf, 'steelblue', 'Farneback Flow: TS by Focal Weight'),
        (axes[1, 1], hnf, 'coral', 'No Flow: TS by Focal Weight')
    ]:
        groups = df.groupby('focal_weight')['ts'].agg(['mean', 'std']).reset_index()
        ax.bar(range(len(groups)), groups['mean'], yerr=groups['std'],
               color=color, alpha=0.8, capsize=4)
        ax.set_xlabel('Focal Weight')
        ax.set_ylabel('Mean TS ± Std')
        ax.set_title(title)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f'{x:.2f}' for x in groups['focal_weight']])
        ax.grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'hyperparam_impact.png'), dpi=150)
    plt.close()
    print("Saved: hyperparam_impact.png")


# ============================================================
# 13. All Experiments Summary
# ============================================================
def plot_all_experiments_summary():
    hf, hnf = load_hyperparams()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    fs = hf.sort_values('ts')
    nfs = hnf.sort_values('ts')

    axes[0, 0].scatter(range(len(fs)), fs['ts'].values, c='steelblue', alpha=0.6)
    axes[0, 0].set_xlabel('Trial Rank')
    axes[0, 0].set_ylabel('TS Score')
    axes[0, 0].set_title('Farneback Flow: All Trials (Sorted by TS)')
    axes[0, 0].grid(True)

    axes[0, 1].scatter(range(len(nfs)), nfs['ts'].values, c='coral', alpha=0.6)
    axes[0, 1].set_xlabel('Trial Rank')
    axes[0, 1].set_ylabel('TS Score')
    axes[0, 1].set_title('No Flow: All Trials (Sorted by TS)')
    axes[0, 1].grid(True)

    sc1 = axes[1, 0].scatter(hf['pod'], hf['far'], c=hf['ts'],
                             cmap='coolwarm', alpha=0.6)
    axes[1, 0].set_xlabel('POD')
    axes[1, 0].set_ylabel('FAR')
    axes[1, 0].set_title('Farneback Flow: POD vs FAR')
    axes[1, 0].grid(True)
    plt.colorbar(sc1, ax=axes[1, 0], label='TS')

    sc2 = axes[1, 1].scatter(hnf['pod'], hnf['far'], c=hnf['ts'],
                             cmap='coolwarm', alpha=0.6)
    axes[1, 1].set_xlabel('POD')
    axes[1, 1].set_ylabel('FAR')
    axes[1, 1].set_title('No Flow: POD vs FAR')
    axes[1, 1].grid(True)
    plt.colorbar(sc2, ax=axes[1, 1], label='TS')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'all_experiments_summary.png'), dpi=150)
    plt.close()
    print("Saved: all_experiments_summary.png")


# ============================================================
# 14. Final Summary Dashboard
# ============================================================
def plot_final_summary():
    mf, mnf, comp = load_metrics()
    best_f = mf.loc[mf['ts'].idxmax()]
    best_nf = mnf.loc[mnf['ts'].idxmax()]
    row_flow = comp[comp['Model'] == 'FarnebackFlow'].iloc[0]
    row_noflow = comp[comp['Model'] == 'NoFlow'].iloc[0]

    fig = plt.figure(figsize=(16, 12))

    # 1: TS over epochs
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(mf['epoch'], mf['ts'], label='Farneback Flow', marker='o', markersize=3)
    ax1.plot(mnf['epoch'], mnf['ts'], label='No Flow', marker='s', markersize=3)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('TS Score')
    ax1.set_title('TS Score Over Epochs')
    ax1.legend()
    ax1.grid(True)

    # 2: Final TS bar
    ax2 = plt.subplot(2, 2, 2)
    labels = ['Farneback Flow', 'No Flow']
    ts_vals = [row_flow['TS'], row_noflow['TS']]
    colors = ['steelblue', 'coral']
    bars = ax2.bar(labels, ts_vals, color=colors, alpha=0.8)
    ax2.set_ylabel('TS Score')
    ax2.set_title('Final Best TS Score')
    for bar, val in zip(bars, ts_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f'{val:.4f}', ha='center', fontsize=11)
    ax2.grid(True, axis='y')

    # 3: POD / FAR / CSI
    ax3 = plt.subplot(2, 2, 3)
    x = np.arange(3)
    width = 0.35
    metrics_b = ['POD', 'FAR', 'CSI']
    ax3.bar(x - width/2, [row_flow[m] for m in metrics_b], width,
            label='Farneback Flow', color='steelblue')
    ax3.bar(x + width/2, [row_noflow[m] for m in metrics_b], width,
            label='No Flow', color='coral')
    ax3.set_ylabel('Score')
    ax3.set_title('POD / FAR / CSI Comparison')
    ax3.set_xticks(x)
    ax3.set_xticklabels(metrics_b)
    ax3.legend()
    ax3.grid(True, axis='y')

    # 4: Best epoch TS
    ax4 = plt.subplot(2, 2, 4)
    best_ts = [best_f['ts'], best_nf['ts']]
    best_ep = [best_f['epoch'], best_nf['epoch']]
    ax4.bar(labels, best_ts, color=colors, alpha=0.8)
    ax4.set_ylabel('Best TS Score')
    ax4.set_title('Best TS Per Model (Validation)')
    for i, (ts, ep) in enumerate(zip(best_ts, best_ep)):
        ax4.text(i, ts + 0.005, f'{ts:.4f}\n(Epoch {int(ep)})',
                 ha='center', fontsize=10)
    ax4.grid(True, axis='y')

    plt.suptitle('Weather Nowcast Model — Farneback Optical Flow vs No Flow',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'final_summary.png'), dpi=150)
    plt.close()
    print("Saved: final_summary.png")


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 60)
    print("Farneback Optical Flow — Plot Generation")
    print(f"Input  dir: {OUTPUT_DIR}")
    print(f"Output dir: {SAVE_DIR}")
    print("=" * 60)

    plot_loss_curves()                  # 1
    plot_metrics_over_epochs()          # 2
    plot_model_comparison_bar()         # 3
    plot_trial_scatter()                # 4
    plot_trial_ts_distribution()        # 5
    plot_best_trial_comparison()        # 6
    plot_confusion_matrices()           # 7
    plot_per_class_metrics()            # 8
    plot_error_analysis()               # 9
    plot_sample_distribution()          # 10
    plot_prediction_distribution()      # 11
    plot_hyperparam_impact()            # 12
    plot_all_experiments_summary()      # 13
    plot_final_summary()                # 14

    print("\n" + "=" * 60)
    import glob
    files = sorted(glob.glob(os.path.join(SAVE_DIR, '*.png')))
    print(f"Generated {len(files)} images → {SAVE_DIR}")
    for f in files:
        print(f"  {os.path.basename(f)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
