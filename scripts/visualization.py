"""Visualization utilities for paper-focused result plotting."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging
from sklearn.metrics import roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

# Matplotlib defaults for consistent figure rendering.
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

# Seaborn global style.
sns.set_style("whitegrid")
sns.set_palette("husl")


class VisualizationEngine:
    """Generate compact model-performance plots for publication workflows."""
    
    def __init__(self, output_dir: str, logger: Optional[logging.Logger] = None):
        """Initialize output folders and logger for visualization artifacts."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger or logging.getLogger(__name__)
        
        # Keep output layout simple for paper package.
        self.performance_dir = self.output_dir / "performance"
        self.features_dir = self.output_dir / "features"

        for dir_path in [self.performance_dir, self.features_dir]:
            dir_path.mkdir(exist_ok=True)
    
    def plot_all_recommended_charts(self,
                                   results: Dict[str, Any],
                                   task_name: str = "binary_classification"):
        """
        Plot all recommended charts
        
        Args:
            results: Dictionary containing all model results
            task_name: Task name
        """
        self.logger.info("Plotting recommended charts...")
        
        # 1. Multi-model performance comparison bar chart
        try:
            self.plot_model_performance_comparison(results, task_name)
        except Exception as e:
            self.logger.error(f"Error plotting model performance comparison: {e}")
        
        # 2. ROC curves comparison
        try:
            if any('cv_roc_curves' in v for v in results.values() if isinstance(v, dict)):
                self.plot_roc_curves_comparison(results, task_name)
        except Exception as e:
            self.logger.error(f"Error plotting ROC curves: {e}")
        
        # 4. Feature importance Top 20 bar chart
        try:
            self.plot_feature_importance_top20(results, task_name)
        except Exception as e:
            self.logger.error(f"Error plotting feature importance: {e}")
        
        # 5. Cross-validation performance boxplot
        try:
            self.plot_cv_performance_boxplot(results, task_name)
        except Exception as e:
            self.logger.error(f"Error plotting CV boxplot: {e}")
        
        # Note: paper-public version keeps only core model-comparison charts.
        self.logger.info(f"✓ All basic recommended charts saved to: {self.output_dir}")
    
    def plot_model_performance_comparison(self, results: Dict[str, Any], task_name: str):
        """
        1. Plot multi-model performance comparison bar chart
        Display accuracy, F1, AUC metrics (each as separate chart)
        """
        self.logger.info("Plotting model performance comparison bar charts...")
        
        # Detect task type from first model's results
        task_type = 'binary'  # default
        first_model_results = next(iter(results.values()))
        if isinstance(first_model_results, dict):
            if 'cv_f1_macro_mean' in first_model_results:
                task_type = 'multiclass'
        
        # Extract data
        models = []
        accuracies = []
        f1_scores = []
        aucs = []
        
        for model_name, model_results in results.items():
            if isinstance(model_results, dict):
                models.append(model_name)
                accuracies.append(model_results.get('cv_accuracy_mean', 0))
                
                # Use appropriate F1 metric based on task type
                if task_type == 'multiclass':
                    # For multiclass, use macro F1 (unweighted average)
                    f1_scores.append(model_results.get('cv_f1_macro_mean', 0))
                else:
                    # For binary, use standard F1
                    f1_scores.append(model_results.get('cv_f1_mean', 0))
                
                # AUC is typically only for binary classification
                aucs.append(model_results.get('cv_roc_auc_mean', 0))
        
        x = np.arange(len(models))
        width = 0.6
        
        # 1. Accuracy chart
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.bar(x, accuracies, width, color='steelblue', alpha=0.8)
        ax.set_ylabel('Accuracy', fontsize=12)
        # ax.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.set_ylim([0, 1])
        ax.grid(axis='y', alpha=0.3)
        for i, v in enumerate(accuracies):
            ax.text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom', fontsize=10)
        plt.tight_layout()
        save_path = self.performance_dir / f"{task_name}_accuracy_comparison.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        self.logger.info(f"  ✓ Saved: {save_path.name}")
        
        # 2. F1 Score chart
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.bar(x, f1_scores, width, color='coral', alpha=0.8)
        f1_label = 'F1 Score (Macro)' if task_type == 'multiclass' else 'F1 Score'
        ax.set_ylabel(f1_label, fontsize=12)
        # ax.set_title(f'Model {f1_label} Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.set_ylim([0, 1])
        ax.grid(axis='y', alpha=0.3)
        for i, v in enumerate(f1_scores):
            ax.text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom', fontsize=10)
        plt.tight_layout()
        save_path = self.performance_dir / f"{task_name}_f1_comparison.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        self.logger.info(f"  ✓ Saved: {save_path.name}")
        
        # 3. AUC-ROC chart (only for binary classification)
        if task_type == 'binary' and any(auc > 0 for auc in aucs):
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.bar(x, aucs, width, color='seagreen', alpha=0.8)
            ax.set_ylabel('AUC-ROC', fontsize=12)
            # ax.set_title('Model AUC-ROC Comparison', fontsize=14, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(models, rotation=45, ha='right')
            ax.set_ylim([0, 1])
            ax.grid(axis='y', alpha=0.3)
            for i, v in enumerate(aucs):
                ax.text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom', fontsize=10)
            plt.tight_layout()
            save_path = self.performance_dir / f"{task_name}_auc_comparison.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            self.logger.info(f"  ✓ Saved: {save_path.name}")
        elif task_type == 'multiclass':
            self.logger.info(f"  ⓘ Skipping AUC chart (multiclass task - AUC not typically used)")
    
    def plot_roc_curves_comparison(self, results: Dict[str, Any], task_name: str):
        """
        2. Plot ROC curves comparison
        Display all models' ROC curves (only for binary classification)
        """
        self.logger.info("Plotting ROC curves comparison...")
        
        # Check if this is a multiclass task
        first_model_results = next(iter(results.values()))
        if isinstance(first_model_results, dict):
            if 'cv_f1_macro_mean' in first_model_results:
                self.logger.info(f"  ⓘ Skipping ROC curves (multiclass task - ROC not typically used)")
                return
        
        fig, ax = plt.subplots(figsize=(12, 8))  # Leave room for the right-side legend.
        ax.set_aspect('equal', adjustable='box')  # Keep 1:1 aspect ratio.
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        
        has_roc_data = False
        for idx, (model_name, model_results) in enumerate(results.items()):
            if isinstance(model_results, dict) and 'cv_roc_curves' in model_results:
                has_roc_data = True
                roc_curves = model_results['cv_roc_curves']
                
                # Skip empty per-fold ROC data.
                if not roc_curves or len(roc_curves) == 0:
                    continue
                
                # Calculate mean ROC curve
                mean_fpr = np.linspace(0, 1, 100)
                tprs = []
                
                for fpr, tpr in roc_curves:
                    if len(fpr) > 1 and len(tpr) > 1:  # Ensure enough points are available.
                        tprs.append(np.interp(mean_fpr, fpr, tpr))
                
                if len(tprs) == 0:
                    continue
                
                mean_tpr = np.mean(tprs, axis=0)
                # Skip malformed aggregate values.
                if isinstance(mean_tpr, (int, float, np.floating)):
                    continue
                mean_tpr = np.array(mean_tpr)
                mean_tpr[0] = 0.0
                mean_tpr[-1] = 1.0
                mean_auc = model_results.get('cv_roc_auc_mean', 0)
                std_auc = model_results.get('cv_roc_auc_std', 0)
                
                # Plot mean ROC curve
                ax.plot(mean_fpr, mean_tpr, 
                       color=colors[idx % len(colors)],
                       label=f'{model_name} (AUC = {mean_auc:.4f} ± {std_auc:.4f})',
                       lw=2, alpha=0.8)
                
                # Plot standard deviation range
                std_tpr = np.std(tprs, axis=0)
                tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
                tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
                ax.fill_between(mean_fpr, tprs_lower, tprs_upper, 
                               color=colors[idx % len(colors)], alpha=0.1)
        
        if not has_roc_data:
            self.logger.info(f"  ⓘ No ROC curve data available")
            plt.close()
            return
        
        # Plot diagonal line (random classifier)
        ax.plot([0, 1], [0, 1], 'k--', lw=2, alpha=0.5, label='Random Classifier (AUC = 0.5000)')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.0])  # Keep upper bound consistent at 1.0.
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        # ax.set_title('ROC Curves Comparison', fontsize=14, fontweight='bold')
        # Reserve space for the legend outside the axes.
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), fontsize=8, framealpha=0.9)
        ax.grid(alpha=0.3)
        
        # Leave room at right for external legend.
        plt.subplots_adjust(right=0.65)
        save_path = self.performance_dir / f"{task_name}_roc_curves_comparison.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        self.logger.info(f"  ✓ Saved: {save_path.name}")
    
    
    def plot_feature_importance_top20(self, results: Dict[str, Any], task_name: str):
        """
        4. Plot feature importance Top 20 bar chart
        Display feature importance for RandomForest and other models
        """
        self.logger.info("Plotting feature importance Top 20 bar chart...")
        
        # Find models with feature importance
        models_with_importance = {}
        for model_name, model_results in results.items():
            if isinstance(model_results, dict) and 'feature_importances' in model_results:
                models_with_importance[model_name] = model_results['feature_importances']
        
        if not models_with_importance:
            self.logger.warning("  ⚠ No model contains feature importance information")
            return
        
        n_models = len(models_with_importance)
        fig, axes = plt.subplots(n_models, 1, figsize=(12, 6 * n_models))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, importance_data) in enumerate(models_with_importance.items()):
            # Convert to DataFrame and sort
            df = pd.DataFrame(importance_data)
            df = df.sort_values('importance', ascending=False).head(20)
            
            # Plot horizontal bar chart
            y_pos = np.arange(len(df))
            axes[idx].barh(y_pos, df['importance'], color='steelblue', alpha=0.8)
            axes[idx].set_yticks(y_pos)
            axes[idx].set_yticklabels(df['feature'], fontsize=9)
            axes[idx].invert_yaxis()
            axes[idx].set_xlabel('Importance Score', fontsize=11)
            # axes[idx].set_title(f'{model_name} - Top 20 Important Features', 
            #                    fontsize=13, fontweight='bold')
            axes[idx].grid(axis='x', alpha=0.3)
            
            # Add value labels
            for i, v in enumerate(df['importance']):
                axes[idx].text(v, i, f' {v:.4f}', va='center', fontsize=8)
        
        plt.tight_layout()
        save_path = self.features_dir / f"{task_name}_feature_importance_top20.png"
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        self.logger.info(f"  ✓ Saved: {save_path.name}")
    
    def plot_cv_performance_boxplot(self, results: Dict[str, Any], task_name: str):
        """
        5. Plot cross-validation performance boxplot
        Display 10-fold CV performance distribution and stability
        """
        self.logger.info("Plotting cross-validation performance boxplot...")
        
        # Detect task type
        first_model_results = next(iter(results.values()))
        task_type = 'binary'
        if isinstance(first_model_results, dict):
            if 'cv_f1_macro_mean' in first_model_results:
                task_type = 'multiclass'
        
        # Prepare data
        data_accuracy = []
        data_f1 = []
        data_auc = []
        models = []
        
        for model_name, model_results in results.items():
            if isinstance(model_results, dict):
                if 'cv_accuracy_scores' in model_results:
                    models.append(model_name)
                    data_accuracy.append(model_results['cv_accuracy_scores'])
                    
                    # Use appropriate F1 metric based on task type
                    if task_type == 'multiclass':
                        data_f1.append(model_results.get('cv_f1_macro_scores', []))
                    else:
                        data_f1.append(model_results.get('cv_f1_scores', []))
                    
                    # AUC only for binary
                    data_auc.append(model_results.get('cv_roc_auc_scores', []))
        
        if not models:
            self.logger.warning("  ⚠ No cross-validation score data available")
            return
        
        # 1. Accuracy boxplot
        fig, ax = plt.subplots(figsize=(8, 6))
        bp1 = ax.boxplot(data_accuracy, labels=models, patch_artist=True)
        for patch in bp1['boxes']:
            patch.set_facecolor('steelblue')
            patch.set_alpha(0.7)
        ax.set_ylabel('Accuracy', fontsize=12)
        # ax.set_title('Cross-Validation Accuracy Distribution', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        plt.tight_layout()
        save_path = self.performance_dir / f"{task_name}_cv_accuracy_boxplot.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        self.logger.info(f"  ✓ Saved: {save_path.name}")
        
        # 2. F1 score boxplot
        fig, ax = plt.subplots(figsize=(8, 6))
        bp2 = ax.boxplot(data_f1, labels=models, patch_artist=True)
        for patch in bp2['boxes']:
            patch.set_facecolor('coral')
            patch.set_alpha(0.7)
        f1_label = 'F1 Score (Macro)' if task_type == 'multiclass' else 'F1 Score'
        ax.set_ylabel(f1_label, fontsize=12)
        # ax.set_title(f'Cross-Validation {f1_label} Distribution', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        plt.tight_layout()
        save_path = self.performance_dir / f"{task_name}_cv_f1_boxplot.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        self.logger.info(f"  ✓ Saved: {save_path.name}")
        
        # 3. AUC boxplot (only for binary classification)
        if task_type == 'binary' and any(len(auc_data) > 0 for auc_data in data_auc):
            fig, ax = plt.subplots(figsize=(8, 6))
            bp3 = ax.boxplot(data_auc, labels=models, patch_artist=True)
            for patch in bp3['boxes']:
                patch.set_facecolor('seagreen')
                patch.set_alpha(0.7)
            ax.set_ylabel('AUC-ROC', fontsize=12)
            # ax.set_title('Cross-Validation AUC-ROC Distribution', fontsize=14, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            ax.tick_params(axis='x', rotation=45)
            plt.tight_layout()
            save_path = self.performance_dir / f"{task_name}_cv_auc_boxplot.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            self.logger.info(f"  ✓ Saved: {save_path.name}")
        elif task_type == 'multiclass':
            self.logger.info(f"  ⓘ Skipping AUC boxplot (multiclass task)")
    
if __name__ == "__main__":
    pass
