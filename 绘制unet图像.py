import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
from datetime import datetime

OUTPUT_DIR = r'F:\output_farneback'
OUTPUT_BEST_DIR = r'F:\output_farneback'
SAVE_DIR = r'F:\output_farneback\charts'

os.makedirs(SAVE_DIR, exist_ok=True)

CLASSES = ['雷暴', '短时强降水', '大风']
CLASSES_EN = ['thunderstorm', 'heavy_rain', 'strong_wind']

def load_metrics():
    metrics_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics_flow_final.csv'))
    metrics_no_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'metrics_no_flow_final.csv'))
    comparison = pd.read_csv(os.path.join(OUTPUT_BEST_DIR, 'model_comparison.csv'))
    return metrics_flow, metrics_no_flow, comparison

def plot_loss_curve(metrics_flow, metrics_no_flow):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(metrics_flow['epoch'], metrics_flow['train_loss'], label='Train Loss', marker='o', markersize=3)
    axes[0].plot(metrics_flow['epoch'], metrics_flow['val_loss'], label='Val Loss', marker='s', markersize=3)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Curve (With Optical Flow)')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(metrics_no_flow['epoch'], metrics_no_flow['train_loss'], label='Train Loss', marker='o', markersize=3)
    axes[1].plot(metrics_no_flow['epoch'], metrics_no_flow['val_loss'], label='Val Loss', marker='s', markersize=3)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Loss Curve (Without Optical Flow)')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'loss_curves_comparison.png'), dpi=150)
    plt.close()
    print("Saved: loss_curves_comparison.png")

def plot_metrics_over_epochs(metrics_flow, metrics_no_flow):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax, metrics, title in [(axes[0, 0], metrics_flow, 'With Optical Flow'),
                                 (axes[0, 1], metrics_no_flow, 'Without Optical Flow')]:
        ax.plot(metrics['epoch'], metrics['accuracy'], label='Accuracy', marker='o', markersize=3)
        ax.plot(metrics['epoch'], metrics['f1_macro'], label='F1 Macro', marker='s', markersize=3)
        ax.plot(metrics['epoch'], metrics['roc_auc'], label='ROC AUC', marker='^', markersize=3)
        ax.plot(metrics['epoch'], metrics['ts'], label='TS', marker='d', markersize=3)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Score')
        ax.set_title(f'Metrics Over Epochs ({title})')
        ax.legend(loc='lower right')
        ax.grid(True)

    for ax, metrics, title in [(axes[1, 0], metrics_flow, 'With Optical Flow'),
                                 (axes[1, 1], metrics_no_flow, 'Without Optical Flow')]:
        ax.plot(metrics['epoch'], metrics['pod'], label='POD', marker='o', markersize=3)
        ax.plot(metrics['epoch'], metrics['far'], label='FAR', marker='s', markersize=3)
        ax.plot(metrics['epoch'], metrics['csi'], label='CSI', marker='^', markersize=3)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Score')
        ax.set_title(f'POD/FAR/CSI Over Epochs ({title})')
        ax.legend(loc='lower right')
        ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'metrics_over_epochs.png'), dpi=150)
    plt.close()
    print("Saved: metrics_over_epochs.png")

def plot_model_comparison_bar(comparison):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    metrics_names = ['Accuracy', 'F1_macro', 'ROC_AUC', 'TS']
    x = np.arange(len(metrics_names))
    width = 0.35

    values_flow = [comparison[comparison['Model'] == 'FarnebackFlow'][m].values[0] for m in metrics_names]
    values_no_flow = [comparison[comparison['Model'] == 'NoFlow'][m].values[0] for m in metrics_names]

    axes[0].bar(x - width/2, values_flow, width, label='With Optical Flow', color='steelblue')
    axes[0].bar(x + width/2, values_no_flow, width, label='Without Optical Flow', color='coral')
    axes[0].set_ylabel('Score')
    axes[0].set_title('Model Comparison: Main Metrics')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics_names)
    axes[0].legend()
    axes[0].grid(True, axis='y')

    metrics_names2 = ['POD', 'FAR', 'CSI']
    x2 = np.arange(len(metrics_names2))

    values_flow2 = [comparison[comparison['Model'] == 'FarnebackFlow'][m].values[0] for m in metrics_names2]
    values_no_flow2 = [comparison[comparison['Model'] == 'NoFlow'][m].values[0] for m in metrics_names2]

    axes[1].bar(x2 - width/2, values_flow2, width, label='With Optical Flow', color='steelblue')
    axes[1].bar(x2 + width/2, values_no_flow2, width, label='Without Optical Flow', color='coral')
    axes[1].set_ylabel('Score')
    axes[1].set_title('Model Comparison: POD/FAR/CSI')
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(metrics_names2)
    axes[1].legend()
    axes[1].grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'model_comparison_bar.png'), dpi=150)
    plt.close()
    print("Saved: model_comparison_bar.png")

def plot_trial_comparison():
    results_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'hyperparam_results_flow.csv'))
    results_no_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'hyperparam_results_no_flow.csv'))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].scatter(results_flow['ts'], results_flow['f1_macro'], alpha=0.6, c='steelblue')
    axes[0, 0].set_xlabel('TS Score')
    axes[0, 0].set_ylabel('F1 Macro')
    axes[0, 0].set_title('Flow Model: TS vs F1 Macro')
    axes[0, 0].grid(True)

    axes[0, 1].scatter(results_no_flow['ts'], results_no_flow['f1_macro'], alpha=0.6, c='coral')
    axes[0, 1].set_xlabel('TS Score')
    axes[0, 1].set_ylabel('F1 Macro')
    axes[0, 1].set_title('No Flow Model: TS vs F1 Macro')
    axes[0, 1].grid(True)

    axes[1, 0].scatter(results_flow['lr'], results_flow['ts'], alpha=0.6, c='steelblue')
    axes[1, 0].set_xlabel('Learning Rate')
    axes[1, 0].set_ylabel('TS Score')
    axes[1, 0].set_title('Flow Model: LR vs TS')
    axes[1, 0].set_xscale('log')
    axes[1, 0].grid(True)

    axes[1, 1].scatter(results_no_flow['lr'], results_no_flow['ts'], alpha=0.6, c='coral')
    axes[1, 1].set_xlabel('Learning Rate')
    axes[1, 1].set_ylabel('TS Score')
    axes[1, 1].set_title('No Flow Model: LR vs TS')
    axes[1, 1].set_xscale('log')
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'trial_scatter_comparison.png'), dpi=150)
    plt.close()
    print("Saved: trial_scatter_comparison.png")

def plot_trial_ts_distribution():
    results_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'hyperparam_results_flow.csv'))
    results_no_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'hyperparam_results_no_flow.csv'))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].hist(results_flow['ts'].dropna(), bins=20, color='steelblue', alpha=0.7, edgecolor='black')
    axes[0].axvline(results_flow['ts'].mean(), color='red', linestyle='--', label=f'Mean: {results_flow["ts"].mean():.3f}')
    axes[0].set_xlabel('TS Score')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Flow Model: TS Score Distribution')
    axes[0].legend()
    axes[0].grid(True, axis='y')

    axes[1].hist(results_no_flow['ts'].dropna(), bins=20, color='coral', alpha=0.7, edgecolor='black')
    axes[1].axvline(results_no_flow['ts'].mean(), color='red', linestyle='--', label=f'Mean: {results_no_flow["ts"].mean():.3f}')
    axes[1].set_xlabel('TS Score')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('No Flow Model: TS Score Distribution')
    axes[1].legend()
    axes[1].grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'trial_ts_distribution.png'), dpi=150)
    plt.close()
    print("Saved: trial_ts_distribution.png")

def plot_best_trial_metrics():
    results_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'hyperparam_results_flow.csv'))
    results_no_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'hyperparam_results_no_flow.csv'))

    best_flow = results_flow.loc[results_flow['ts'].idxmax()]
    best_no_flow = results_no_flow.loc[results_no_flow['ts'].idxmax()]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    metrics = ['accuracy', 'f1_macro', 'roc_auc', 'ts']
    x = np.arange(len(metrics))
    width = 0.35

    values_flow = [best_flow[m] for m in metrics]
    values_no_flow = [best_no_flow[m] for m in metrics]

    axes[0].bar(x - width/2, values_flow, width, label='Flow (Best)', color='steelblue')
    axes[0].bar(x + width/2, values_no_flow, width, label='No Flow (Best)', color='coral')
    axes[0].set_ylabel('Score')
    axes[0].set_title('Best Trial: Main Metrics')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(['Accuracy', 'F1 Macro', 'ROC AUC', 'TS'])
    axes[0].legend()
    axes[0].grid(True, axis='y')

    for i, m in enumerate(metrics):
        axes[0].text(i - width/2, values_flow[i] + 0.01, f'{values_flow[i]:.3f}', ha='center', va='bottom', fontsize=8)
        axes[0].text(i + width/2, values_no_flow[i] + 0.01, f'{values_no_flow[i]:.3f}', ha='center', va='bottom', fontsize=8)

    metrics2 = ['pod', 'far', 'csi']
    x2 = np.arange(len(metrics2))

    values_flow2 = [best_flow[m] for m in metrics2]
    values_no_flow2 = [best_no_flow[m] for m in metrics2]

    axes[1].bar(x2 - width/2, values_flow2, width, label='Flow (Best)', color='steelblue')
    axes[1].bar(x2 + width/2, values_no_flow2, width, label='No Flow (Best)', color='coral')
    axes[1].set_ylabel('Score')
    axes[1].set_title('Best Trial: POD/FAR/CSI')
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(['POD', 'FAR', 'CSI'])
    axes[1].legend()
    axes[1].grid(True, axis='y')

    for i, m in enumerate(metrics2):
        axes[1].text(i - width/2, values_flow2[i] + 0.01, f'{values_flow2[i]:.3f}', ha='center', va='bottom', fontsize=8)
        axes[1].text(i + width/2, values_no_flow2[i] + 0.01, f'{values_no_flow2[i]:.3f}', ha='center', va='bottom', fontsize=8)

    plt.suptitle(f"Best Trials Comparison\nFlow Trial #{int(best_flow['trial'])} (TS={best_flow['ts']:.4f}) vs NoFlow Trial #{int(best_no_flow['trial'])} (TS={best_no_flow['ts']:.4f})", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'best_trial_comparison.png'), dpi=150)
    plt.close()
    print("Saved: best_trial_comparison.png")

def plot_confusion_matrices_from_errors():
    errors_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'errors_flow_final.csv'))
    errors_no_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'errors_no_flow_final.csv'))

    from sklearn.metrics import confusion_matrix

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    for row, (errors, model_name) in enumerate([(errors_flow, 'With Optical Flow'), (errors_no_flow, 'Without Optical Flow')]):
        for col, (cls_idx, cls_name) in enumerate(zip([0, 1, 2], CLASSES)):
            y_true = np.array([eval(x)[cls_idx] for x in errors['label']])
            y_pred = np.array([eval(x)[cls_idx] for x in errors['prediction']])

            cm = confusion_matrix(y_true, y_pred)

            im = axes[row, col].imshow(cm, interpolation='nearest', cmap='Blues')
            axes[row, col].set_title(f'{model_name}\n{cls_name}')
            axes[row, col].colorbar = im

            tick_marks = [0, 1]
            axes[row, col].set_xticks(tick_marks)
            axes[row, col].set_yticks(tick_marks)
            axes[row, col].set_xticklabels(['Negative', 'Positive'])
            axes[row, col].set_yticklabels(['Negative', 'Positive'])
            axes[row, col].set_ylabel('True Label')
            axes[row, col].set_xlabel('Predicted Label')

            thresh = cm.max() / 2.
            for i in range(2):
                for j in range(2):
                    axes[row, col].text(j, i, format(cm[i, j], 'd'),
                                       ha="center", va="center",
                                       color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'confusion_matrices_all.png'), dpi=150)
    plt.close()
    print("Saved: confusion_matrices_all.png")

def plot_per_class_metrics_bar():
    errors_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'errors_flow_final.csv'))
    errors_no_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'errors_no_flow_final.csv'))

    from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (errors, model_name) in [(axes[0], (errors_flow, 'With Optical Flow')),
                                      (axes[1], (errors_no_flow, 'Without Optical Flow'))]:
        metrics_per_class = {'Accuracy': [], 'Precision': [], 'Recall': [], 'F1': []}

        for cls_idx in range(3):
            y_true = np.array([eval(x)[cls_idx] for x in errors['label']])
            y_pred = np.array([eval(x)[cls_idx] for x in errors['prediction']])

            metrics_per_class['Accuracy'].append(accuracy_score(y_true, y_pred))
            metrics_per_class['Precision'].append(precision_score(y_true, y_pred, zero_division=0))
            metrics_per_class['Recall'].append(recall_score(y_true, y_pred, zero_division=0))
            metrics_per_class['F1'].append(f1_score(y_true, y_pred, zero_division=0))

        x = np.arange(3)
        width = 0.2

        for i, (metric_name, values) in enumerate(metrics_per_class.items()):
            ax.bar(x + i * width, values, width, label=metric_name)

        ax.set_xlabel('Class')
        ax.set_ylabel('Score')
        ax.set_title(f'Per-Class Metrics ({model_name})')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(CLASSES)
        ax.legend()
        ax.grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'per_class_metrics_bar.png'), dpi=150)
    plt.close()
    print("Saved: per_class_metrics_bar.png")

def plot_error_analysis():
    errors_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'errors_flow_final.csv'))
    errors_no_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'errors_no_flow_final.csv'))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (errors, model_name) in [(axes[0], (errors_flow, 'With Optical Flow')),
                                      (axes[1], (errors_no_flow, 'Without Optical Flow'))]:
        fn_counts = []
        fp_counts = []

        for cls_idx in range(3):
            y_true = np.array([eval(x)[cls_idx] for x in errors['label']])
            y_pred = np.array([eval(x)[cls_idx] for x in errors['prediction']])

            fn = np.sum((y_true == 1) & (y_pred == 0))
            fp = np.sum((y_true == 0) & (y_pred == 1))
            fn_counts.append(fn)
            fp_counts.append(fp)

        x = np.arange(3)
        width = 0.35

        ax.bar(x - width/2, fn_counts, width, label='False Negatives')
        ax.bar(x + width/2, fp_counts, width, label='False Positives')
        ax.set_xlabel('Class')
        ax.set_ylabel('Count')
        ax.set_title(f'Error Analysis ({model_name})')
        ax.set_xticks(x)
        ax.set_xticklabels(CLASSES)
        ax.legend()
        ax.grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'error_analysis.png'), dpi=150)
    plt.close()
    print("Saved: error_analysis.png")

def plot_sample_distribution():
    errors_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'errors_flow_final.csv'))

    pos_counts = {cls: 0 for cls in CLASSES}
    neg_counts = {cls: 0 for cls in CLASSES}

    for label in errors_flow['label']:
        labels = eval(label)
        for i, cls in enumerate(CLASSES):
            if labels[i] == 1:
                pos_counts[cls] += 1
            else:
                neg_counts[cls] += 1

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(CLASSES, list(pos_counts.values()), color='steelblue', alpha=0.8)
    axes[0].set_xlabel('Class')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Positive Sample Distribution')
    axes[0].grid(True, axis='y')

    axes[1].bar(CLASSES, list(neg_counts.values()), color='coral', alpha=0.8)
    axes[1].set_xlabel('Class')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Negative Sample Distribution')
    axes[1].grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'sample_distribution.png'), dpi=150)
    plt.close()
    print("Saved: sample_distribution.png")

def plot_prediction_distribution():
    errors_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'errors_flow_final.csv'))
    errors_no_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'errors_no_flow_final.csv'))

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    for row, (errors, model_name) in enumerate([(errors_flow, 'With Optical Flow'), (errors_no_flow, 'Without Optical Flow')]):
        for col, cls_name in enumerate(CLASSES):
            preds = []
            for pred in errors['prediction']:
                preds.append(eval(pred)[col])

            axes[row, col].hist(preds, bins=20, alpha=0.7, color='steelblue', edgecolor='black')
            axes[row, col].set_xlabel('Prediction Value')
            axes[row, col].set_ylabel('Frequency')
            axes[row, col].set_title(f'{model_name}\n{cls_name}')
            axes[row, col].grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'prediction_distribution.png'), dpi=150)
    plt.close()
    print("Saved: prediction_distribution.png")

def plot_hyperparam_heatmap():
    results_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'hyperparam_results_flow.csv'))
    results_no_flow = pd.read_csv(os.path.join(OUTPUT_DIR, 'hyperparam_results_no_flow.csv'))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    lr_groups = results_flow.groupby('lr')['ts'].mean()
    gamma_groups = results_flow.groupby('gamma')['ts'].mean()

    axes[0].bar(range(len(lr_groups)), lr_groups.values, color='steelblue', alpha=0.8)
    axes[0].set_xlabel('Learning Rate')
    axes[0].set_ylabel('Mean TS Score')
    axes[0].set_title('Flow Model: TS by Learning Rate')
    axes[0].set_xticks(range(len(lr_groups)))
    axes[0].set_xticklabels([f'{x:.4f}' for x in lr_groups.index], rotation=45)
    axes[0].grid(True, axis='y')

    axes[1].bar(range(len(gamma_groups)), gamma_groups.values, color='coral', alpha=0.8)
    axes[1].set_xlabel('Gamma')
    axes[1].set_ylabel('Mean TS Score')
    axes[1].set_title('Flow Model: TS by Gamma')
    axes[1].set_xticks(range(len(gamma_groups)))
    axes[1].set_xticklabels(gamma_groups.index)
    axes[1].grid(True, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'hyperparam_impact.png'), dpi=150)
    plt.close()
    print("Saved: hyperparam_impact.png")

def plot_all_experiments_summary():
    all_exp = pd.read_csv(os.path.join(OUTPUT_DIR, 'all_experiments_results.csv'))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    flow_exp = all_exp[all_exp['trial'] <= 81]
    no_flow_exp = all_exp[all_exp['trial'] > 81]

    axes[0, 0].scatter(range(len(flow_exp)), flow_exp.sort_values('ts')['ts'].values, c='steelblue', alpha=0.6)
    axes[0, 0].set_xlabel('Trial Rank')
    axes[0, 0].set_ylabel('TS Score')
    axes[0, 0].set_title('Flow Model: All Trials (Sorted by TS)')
    axes[0, 0].grid(True)

    axes[0, 1].scatter(range(len(no_flow_exp)), no_flow_exp.sort_values('ts')['ts'].values, c='coral', alpha=0.6)
    axes[0, 1].set_xlabel('Trial Rank')
    axes[0, 1].set_ylabel('TS Score')
    axes[0, 1].set_title('No Flow Model: All Trials (Sorted by TS)')
    axes[0, 1].grid(True)

    axes[1, 0].scatter(flow_exp['pod'], flow_exp['far'], c=flow_exp['ts'], cmap='coolwarm', alpha=0.6)
    axes[1, 0].set_xlabel('POD')
    axes[1, 0].set_ylabel('FAR')
    axes[1, 0].set_title('Flow Model: POD vs FAR')
    axes[1, 0].grid(True)
    plt.colorbar(axes[1, 0].collections[0], ax=axes[1, 0], label='TS')

    axes[1, 1].scatter(no_flow_exp['pod'], no_flow_exp['far'], c=no_flow_exp['ts'], cmap='coolwarm', alpha=0.6)
    axes[1, 1].set_xlabel('POD')
    axes[1, 1].set_ylabel('FAR')
    axes[1, 1].set_title('No Flow Model: POD vs FAR')
    axes[1, 1].grid(True)
    plt.colorbar(axes[1, 1].collections[0], ax=axes[1, 1], label='TS')

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'all_experiments_summary.png'), dpi=150)
    plt.close()
    print("Saved: all_experiments_summary.png")

def plot_final_summary():
    metrics_flow, metrics_no_flow, comparison = load_metrics()

    best_flow = metrics_flow.loc[metrics_flow['ts'].idxmax()]
    best_no_flow = metrics_no_flow.loc[metrics_no_flow['ts'].idxmax()]

    fig = plt.figure(figsize=(16, 12))

    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(metrics_flow['epoch'], metrics_flow['ts'], label='Flow', marker='o', markersize=3)
    ax1.plot(metrics_no_flow['epoch'], metrics_no_flow['ts'], label='No Flow', marker='s', markersize=3)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('TS Score')
    ax1.set_title('TS Score Comparison Over Epochs')
    ax1.legend()
    ax1.grid(True)

    ax2 = plt.subplot(2, 2, 2)
    models = ['With Optical Flow', 'Without Optical Flow']
    ts_values = [comparison[comparison['Model'] == 'FarnebackFlow']['TS'].values[0],
                 comparison[comparison['Model'] == 'NoFlow']['TS'].values[0]]
    colors = ['steelblue', 'coral']
    bars = ax2.bar(models, ts_values, color=colors, alpha=0.8)
    ax2.set_ylabel('TS Score')
    ax2.set_title('Final Model Comparison: TS Score')
    for bar, val in zip(bars, ts_values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{val:.4f}', ha='center', fontsize=10)
    ax2.grid(True, axis='y')

    ax3 = plt.subplot(2, 2, 3)
    x = np.arange(3)
    width = 0.35
    pod_flow = comparison[comparison['Model'] == 'FarnebackFlow']['POD'].values[0]
    pod_no_flow = comparison[comparison['Model'] == 'NoFlow']['POD'].values[0]
    far_flow = comparison[comparison['Model'] == 'FarnebackFlow']['FAR'].values[0]
    far_no_flow = comparison[comparison['Model'] == 'NoFlow']['FAR'].values[0]
    csi_flow = comparison[comparison['Model'] == 'FarnebackFlow']['CSI'].values[0]
    csi_no_flow = comparison[comparison['Model'] == 'NoFlow']['CSI'].values[0]

    ax3.bar(x - width/2, [pod_flow, far_flow, csi_flow], width, label='Flow', color='steelblue')
    ax3.bar(x + width/2, [pod_no_flow, far_no_flow, csi_no_flow], width, label='No Flow', color='coral')
    ax3.set_ylabel('Score')
    ax3.set_title('POD/FAR/CSI Comparison')
    ax3.set_xticks(x)
    ax3.set_xticklabels(['POD', 'FAR', 'CSI'])
    ax3.legend()
    ax3.grid(True, axis='y')

    ax4 = plt.subplot(2, 2, 4)
    best_ts = [best_flow['ts'], best_no_flow['ts']]
    best_epoch = [best_flow['epoch'], best_no_flow['epoch']]
    ax4.bar(models, best_ts, color=colors, alpha=0.8)
    ax4.set_ylabel('Best TS Score')
    ax4.set_title('Best TS Score Achieved')
    for i, (ts, ep) in enumerate(zip(best_ts, best_epoch)):
        ax4.text(i, ts + 0.01, f'{ts:.4f}\n(Epoch {int(ep)})', ha='center', fontsize=9)
    ax4.grid(True, axis='y')

    plt.suptitle('Weather Prediction Model Analysis Summary', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'final_summary.png'), dpi=150)
    plt.close()
    print("Saved: final_summary.png")

def main():
    print("=" * 60)
    print("Starting plot generation...")
    print("=" * 60)

    print("\n[1/14] Loading metrics data...")
    metrics_flow, metrics_no_flow, comparison = load_metrics()

    print("\n[2/14] Generating loss curves comparison...")
    plot_loss_curve(metrics_flow, metrics_no_flow)

    print("\n[3/14] Generating metrics over epochs...")
    plot_metrics_over_epochs(metrics_flow, metrics_no_flow)

    print("\n[4/14] Generating model comparison bar chart...")
    plot_model_comparison_bar(comparison)

    print("\n[5/14] Generating trial scatter comparison...")
    plot_trial_comparison()

    print("\n[6/14] Generating trial TS distribution...")
    plot_trial_ts_distribution()

    print("\n[7/14] Generating best trial comparison...")
    plot_best_trial_metrics()

    print("\n[8/14] Generating confusion matrices...")
    plot_confusion_matrices_from_errors()

    print("\n[9/14] Generating per-class metrics bar...")
    plot_per_class_metrics_bar()

    print("\n[10/14] Generating error analysis...")
    plot_error_analysis()

    print("\n[11/14] Generating sample distribution...")
    plot_sample_distribution()

    print("\n[12/14] Generating prediction distribution...")
    plot_prediction_distribution()

    print("\n[13/14] Generating hyperparameter impact analysis...")
    plot_hyperparam_heatmap()

    print("\n[14/14] Generating final summary...")
    plot_final_summary()

    print("\n" + "=" * 60)
    print("All plots generated successfully!")
    print(f"Saved to: {SAVE_DIR}")
    print("=" * 60)

    import glob
    files = sorted(glob.glob(os.path.join(SAVE_DIR, '*.png')))
    print(f"\nTotal images generated: {len(files)}")
    for f in files:
        print(f"  - {os.path.basename(f)}")

if __name__ == "__main__":
    main()