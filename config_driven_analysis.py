"""Configuration-driven analysis pipeline utility."""

import os
import yaml
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional, Any, Union
import json
from datetime import datetime
import uuid

from sklearn.model_selection import cross_validate, StratifiedKFold, GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    ExtraTreesClassifier, AdaBoostClassifier, BaggingClassifier
)
try:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_HIST_GB = True
except ImportError:
    HAS_HIST_GB = False
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier, PassiveAggressiveClassifier, Perceptron
from sklearn.svm import SVC, LinearSVC, NuSVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB, BernoulliNB, ComplementNB
from sklearn.metrics import (
    confusion_matrix, roc_auc_score,
    roc_curve
)

import matplotlib.pyplot as plt
import pickle
import warnings
warnings.filterwarnings('ignore')


def _log_step_warning(logger: logging.Logger, message: str = "Review intermediate outputs and inputs."):
    """Emit a warning with lightweight caller context for easier debugging."""
    frame = None
    try:
        import inspect
        frame = inspect.currentframe()
        caller = frame.f_back
        caller_name = caller.f_code.co_name if caller is not None else "unknown"
        logger.warning(f"[{caller_name}] {message}")
    finally:
        # Avoid reference cycles in frame objects.
        del frame


def _log_step_error(logger: logging.Logger, message: str = "Check previous logs and input data."):
    """Emit an error with lightweight caller context for easier debugging."""
    frame = None
    try:
        import inspect
        frame = inspect.currentframe()
        caller = frame.f_back
        caller_name = caller.f_code.co_name if caller is not None else "unknown"
        logger.error(f"[{caller_name}] {message}")
    finally:
        del frame

from scripts.visualization import VisualizationEngine

# from xgboost import XGBClassifier
from sklearn.impute import SimpleImputer

from scripts.openface_phase_features_similarity_savgol_region_pupil import extract_global_features

class ConfigLoader:
    """Configuration-driven analysis pipeline utility."""
    
    @staticmethod
    def load_yaml(config_path: str) -> Dict[str, Any]:
        """Configuration-driven analysis pipeline utility."""
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    @staticmethod
    def load_main_config(config_path: str) -> Dict[str, Any]:
        """Configuration-driven analysis pipeline utility."""
        config_dir = Path(config_path).parent
        
        with open(config_path, 'r', encoding='utf-8') as f:
            main_config = yaml.safe_load(f)
        
        if 'config_includes' in main_config:
            includes = main_config['config_includes']  # ， pop
            
            for key, sub_file in includes.items():
                sub_path = config_dir / sub_file
                if sub_path.exists():
                    sub_config = ConfigLoader.load_yaml(sub_path)
                    if key == 'feature_extraction':
                        main_config['feature_extraction'] = ConfigLoader._flatten_feature_extraction(sub_config)
                        main_config['feature_extraction']['_raw'] = sub_config
                    elif key == 'feature_groups':
                        if 'feature_extraction' not in main_config:
                            main_config['feature_extraction'] = {}
                        main_config['feature_extraction']['feature_groups'] = sub_config
                    else:
                        main_config[key] = sub_config
                else:
                    print(f"Warning: Sub-config file not found: {sub_path}")
        
        return main_config
    
    @staticmethod
    def _flatten_feature_extraction(config: dict) -> dict:
        """Configuration-driven analysis pipeline utility."""
        flat = {}
        
        for key in ['default_fps', 'pca_n_components_dynamics', 
                    'activation_threshold_au', 'smile_intensity_threshold_au12',
                    'velocity_threshold_saccade', 'epsilon', 'epsilon_rms']:
            if key in config:
                flat[key] = config[key]

        if 'enable_modality_savgol' in config:
            flat['enable_modality_savgol'] = config['enable_modality_savgol']
        if isinstance(config.get('savgol_modalities'), dict):
            flat['savgol_modalities'] = config['savgol_modalities']
        
        if 'smoothing' in config:
            sm = config['smoothing']
            flat['enable_smoothing'] = sm.get('enabled', False)
            flat['smoothing_method'] = sm.get('method', 'gaussian')
            flat['smooth_window_size'] = sm.get('window_size', 5)
            flat['smooth_polyorder'] = sm.get('polyorder', 2)
            flat['smooth_sigma'] = sm.get('sigma', 1.5)
            if 'targets' in sm:
                flat['enable_smoothing_landmarks'] = sm['targets'].get('landmarks', True)
                flat['enable_smoothing_aus'] = sm['targets'].get('aus', False)
                flat['enable_smoothing_gaze'] = sm['targets'].get('gaze', False)
                flat['enable_smoothing_pose'] = sm['targets'].get('pose', False)
        

        if 'top_k' in config:
            tk = config['top_k']
            flat['top_k_mode'] = tk.get('mode', 'fixed')
            flat['top_k_percentile'] = tk.get('percentile', 5)
            flat['top_k_fixed'] = tk.get('fixed', 25)
            flat['top_k_use_abs'] = tk.get('use_abs', True)

        if 'derivatives' in config:
            dv = config['derivatives']
            flat['derivative_method'] = dv.get('method', 'finite_diff')
            sg = dv.get('savgol', {}) if isinstance(dv.get('savgol', {}), dict) else {}
            flat['derivative_savgol_mode'] = sg.get('mode', 'interp')

            for order_name, order_idx in [('velocity', 1), ('acceleration', 2), ('jerk', 3)]:
                order_cfg = sg.get(order_name, {}) if isinstance(sg.get(order_name, {}), dict) else {}
                flat[f'derivative_savgol_{order_name}_window_length'] = order_cfg.get(
                    'window_length',
                    3 if order_idx in {1, 2} else 5,
                )
                flat[f'derivative_savgol_{order_name}_polyorder'] = order_cfg.get(
                    'polyorder',
                    2 if order_idx in {1, 2} else 4,
                )
        
        return flat
    
    @staticmethod
    def load_task_config(config_dir: str, config_file: str) -> Dict[str, Any]:
        """Configuration-driven analysis pipeline utility."""
        config_path = Path(config_dir) / config_file
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    @staticmethod
    def load_all_configs(config_dir: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Configuration-driven analysis pipeline utility."""
        main_config = ConfigLoader.load_main_config(Path(config_dir) / "main_config.yaml")
        
        task_configs = []
        for task in main_config['tasks']:
            if task['enabled']:
                task_config = ConfigLoader.load_task_config(config_dir, task['config_file'])
                task_config['task_info'] = task
                task_configs.append(task_config)
        
        return main_config, task_configs


class ConfigDrivenDataManager:
    """Configuration-driven analysis pipeline utility."""
    
    def __init__(self, main_config: Dict[str, Any], logger: logging.Logger, tasks_dir: Path = None):
        self.main_config = main_config
        self.data_paths = main_config['data_paths']
        self.logger = logger  #  logger
        self.tasks_dir = tasks_dir  # 
    
    def get_task_output_dir(self, task_name: str) -> Path:
        """Configuration-driven analysis pipeline utility."""
        if self.tasks_dir is None:
            base_out = Path(self.main_config.get('output_paths', {}).get('base_output', './results'))
            task_dir = base_out / task_name
        else:
            task_dir = self.tasks_dir / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        return task_dir
        


    def extract_id_from_filename(self, filename: str) -> Optional[int]:
        """Configuration-driven analysis pipeline utility."""
        try:
            if filename.startswith('0_0_'):
                parts = filename.split('_')
                if len(parts) >= 3:
                    return int(parts[2])
            
            else:
                parts = filename.split('_')
                if len(parts) >= 2:
                    id_part = parts[1]
                    return int(id_part)
                    
        except (ValueError, IndexError):
            pass
        
        return None
    
    def _resolve_task_data_path(self, task_config: Dict[str, Any], key: str) -> Optional[str]:
        """Resolve task-specific data source path, fallback to global data_paths."""
        data_cfg = task_config.get('data', {}) if isinstance(task_config, dict) else {}
        source_cfg = data_cfg.get('source', {}) if isinstance(data_cfg.get('source', {}), dict) else {}
        return source_cfg.get(key) or self.data_paths.get(key)
    
    def load_feature_data(self, data_path: str) -> Dict[str, pd.DataFrame]:
        """Configuration-driven analysis pipeline utility."""
        data_dict = {}
        data_path = Path(data_path)

        csv_files = list(data_path.glob("*.csv"))
        
        for csv_file in csv_files:
            try:
                sample_key = csv_file.stem
                
                df = pd.read_csv(csv_file)
                data_dict[sample_key] = df
                
            except Exception as e:
                _log_step_warning(self.logger)
                continue

        self.logger.debug(f"Loaded {len(data_dict)} CSV files from {data_path}")
        return data_dict
    
    def prepare_task_data(self, task_config: Dict[str, Any]) -> Dict[str, Any]:
        """Configuration-driven analysis pipeline utility."""
        data_config = task_config['data']
        healthy_data_path = self._resolve_task_data_path(task_config, 'healthy_data')
        ill_data_path = self._resolve_task_data_path(task_config, 'ill_data')
        
        filtered_data = {}
        filtered_labels = []
        
        self.logger.info(f"\n{'='*40}")
        
        if data_config['include_healthy']:
            healthy_data = self.load_feature_data(healthy_data_path)
            
            for sample_key, df in healthy_data.items():
                numeric_id = self.extract_id_from_filename(sample_key + '.csv')
                if numeric_id is None:
                    continue
                
                filtered_data[sample_key] = df
                filtered_labels.append({
                    'sample_key': sample_key,
                    'id': numeric_id,
                    'is_healthy': True
                })

        if data_config['include_ill']:
            ill_data = self.load_feature_data(ill_data_path)
            
            for sample_key, df in ill_data.items():
                numeric_id = self.extract_id_from_filename(sample_key + '.csv')
                if numeric_id is None:
                    continue
                filtered_data[sample_key] = df
                filtered_labels.append({
                    'sample_key': sample_key,
                    'id': numeric_id,
                    'is_healthy': False,
                })
        
        self.logger.info(f"{'='*40}\n")
        labels_df_filtered = pd.DataFrame(filtered_labels)
        self.logger.info(
            f"Prepared task data: samples={len(filtered_data)}, labels={len(labels_df_filtered)}, "
            f"include_healthy={bool(data_config['include_healthy'])}, include_ill={bool(data_config['include_ill'])}"
        )

        if labels_df_filtered.empty:
            _log_step_warning(self.logger)
        
        return {
            'feature_data': filtered_data,
            'labels': labels_df_filtered,
            'task_config': task_config
        }


class ConfigDrivenFeatureExtractor:
    """Configuration-driven analysis pipeline utility."""
    
    def __init__(self, main_config: Dict[str, Any], logger: logging.Logger):
        """Configuration-driven analysis pipeline utility."""
        self.main_config = main_config
        self.logger = logger #  logger
        
        self.feature_config = self.main_config['feature_extraction']
        
        self._cache = {}  # 

        
    def extract_features(self, df: pd.DataFrame) -> Optional[Dict[str, float]]:
        """Configuration-driven analysis pipeline utility."""
        time_col = None
        for col in ['timestamp', 'time_sec']: # 
            if col in df.columns:
                time_col = col
                break
        
        timestamps = df[time_col] if time_col else None
        
        if timestamps is not None:
            ts_numeric = pd.to_numeric(timestamps, errors='coerce').dropna()
            if len(ts_numeric) > 1:
                median_diff = ts_numeric.diff().median()
                fps = 1.0 / median_diff if median_diff > 0 else self.feature_config['default_fps']
            else:
                fps = self.feature_config['default_fps']
        else:
            fps = self.feature_config['default_fps']

        try:
            features_dict = extract_global_features(df, fps, self.feature_config)
            return features_dict
            
        except Exception as e:
            _log_step_error(self.logger)
            return None

    def extract_features_for_task(self, task_data: Dict[str, Any]) -> Tuple[np.ndarray, List[str], List[str], List[Dict[str, Any]]]:
        """Configuration-driven analysis pipeline utility."""
        feature_data_dict = task_data['feature_data']
        labels_df = task_data['labels']
        task_config = task_data['task_config']
        
        
        label_dict = {row['sample_key']: row.to_dict() for _, row in labels_df.iterrows()}
        
        features_list = []
        valid_sample_keys = []
        aligned_labels_info = []
        feature_names = []

        from tqdm import tqdm
        cache_hits = 0
        for sample_key, df in tqdm(feature_data_dict.items(), desc=""):
            if sample_key not in label_dict:
                continue
            
            if sample_key in self._cache:
                features_dict = self._cache[sample_key]
                cache_hits += 1
            else:
                features_dict = self.extract_features(df)
                if features_dict:
                    self._cache[sample_key] = features_dict
            
            if features_dict:
                if not feature_names:
                    feature_names = list(features_dict.keys())
                
                try:
                    row_values = [features_dict[name] for name in feature_names]
                    features_list.append(row_values)
                    valid_sample_keys.append(sample_key)
                    aligned_labels_info.append(label_dict[sample_key])
                except KeyError as e:
                    _log_step_warning(self.logger)
                    continue
        

        
        if not features_list:
            _log_step_error(self.logger)
            return np.array([]), [], [], []
        
        features_array = np.array(features_list)
        
        imputer = SimpleImputer(strategy='mean')
        features_array = imputer.fit_transform(features_array)
        
        if self.main_config['global_features'].get('normalize_features', True):
            scaler = StandardScaler()
            features_array = scaler.fit_transform(features_array)
            task_data['scaler'] = scaler # scaler

        self.logger.info(
            f"Feature extraction completed: samples={features_array.shape[0]}, "
            f"features={features_array.shape[1]}, cache_hits={cache_hits}"
        )
        return features_array, valid_sample_keys, feature_names, aligned_labels_info
    
class FeatureSelector:
    """Configuration-driven analysis pipeline utility."""
    def __init__(self, config_dir: str, logger: logging.Logger, tasks_dir: Path = None):
        self.config_dir = Path(config_dir)
        self.logger = logger
        self.tasks_dir = tasks_dir  #  tasks 

    def select_features(self, X: np.ndarray, feature_names: List[str], 
                       selection_config: Dict[str, Any]) -> Tuple[np.ndarray, List[str]]:
        """Configuration-driven analysis pipeline utility."""
        method = selection_config.get('method', 'none')
        
        if method == 'none':
            return X, feature_names
            
        
        target_features = set()
        
        if method in ('file', 'significant'):
            file_path = selection_config.get('path') or selection_config.get('significant_features_path')
            if not file_path:
                _log_step_warning(self.logger)
                return X, feature_names
            
            full_path = None
            
            if Path(file_path).is_absolute():
                if Path(file_path).exists():
                    full_path = Path(file_path)
            
            if full_path is None and self.tasks_dir is not None:
                path_parts = Path(file_path).parts
                if path_parts[0] == 'results':
                    path_parts = path_parts[1:]
                relative_path = Path(*path_parts)
                candidate = self.tasks_dir / relative_path
                if candidate.exists():
                    full_path = candidate
            
            if full_path is None:
                candidate = (self.config_dir / file_path).resolve()
                if candidate.exists():
                    full_path = candidate
            
            if full_path is None:
                project_root = self.config_dir.parent
                candidate = (project_root / file_path).resolve()
                if candidate.exists():
                    full_path = candidate
            
            if full_path is None:
                _log_step_error(self.logger)
                _log_step_error(self.logger)
                return X, feature_names
                
            try:
                with open(full_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        target_features = set(data)
                    else:
                        target_features = set(data.get('features', []))
            except Exception as e:
                _log_step_error(self.logger)
                return X, feature_names

        elif method == 'list':
            target_features = set(selection_config.get('features', []))
            
        else:
            _log_step_warning(self.logger)
            return X, feature_names

        if not target_features:
            _log_step_warning(self.logger)
            return X, feature_names

        selected_indices = []
        selected_names = []
        
        for i, name in enumerate(feature_names):
            if name in target_features:
                selected_indices.append(i)
                selected_names.append(name)
        
        if not selected_indices:
            _log_step_error(self.logger)
            return X, feature_names
            
        X_selected = X[:, selected_indices]
        
        return X_selected, selected_names
    
class ConfigDrivenAnalysisEngine:
    """Configuration-driven analysis pipeline utility."""
    
    def __init__(self, config_dir: str):
        self.config_dir = config_dir
        self.main_config, self.task_configs = ConfigLoader.load_all_configs(config_dir)
        
        self.run_id = str(uuid.uuid4())[:8]
        self.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self._setup_run_directory()
        
        self.logger = self._setup_logger()
        
        self.data_manager = ConfigDrivenDataManager(self.main_config, self.logger, self.tasks_dir)
        self.feature_extractor = ConfigDrivenFeatureExtractor(self.main_config, self.logger)
        self.feature_selector = FeatureSelector(config_dir, self.logger, self.tasks_dir)
        
        self.stat_engine = None
        
        self.results = {}
        self.models = {}
    
    def _setup_logger(self) -> logging.Logger:
        """Configuration-driven analysis pipeline utility."""
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
            
        logging.basicConfig(
            level=getattr(logging, self.main_config['logging']['level']),
            format=self.main_config['logging']['format'],
            handlers=[
                logging.FileHandler(self.logs_dir / "analysis.log", encoding='utf-8'),
                logging.StreamHandler() if self.main_config['logging']['console_logging'] else logging.NullHandler()
            ]
        )
        return logging.getLogger(__name__)
    
    def _setup_run_directory(self):
        """Configuration-driven analysis pipeline utility."""
        import shutil
        
        base_output = Path(self.main_config['output_paths']['base_output'])
        self.run_dir = base_output / f"run_{self.run_timestamp}_{self.run_id}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        self.config_snapshot_dir = self.run_dir / "config_snapshot"
        self.plots_dir = self.run_dir / "plots"
        self.models_dir = self.run_dir / "models"
        self.logs_dir = self.run_dir / "logs"
        self.tasks_dir = self.run_dir / "tasks"
        
        for subdir in [self.config_snapshot_dir, self.plots_dir, self.models_dir, 
                       self.logs_dir, self.tasks_dir]:
            subdir.mkdir(exist_ok=True)
        
        self._save_config_snapshot()
        
        self._save_run_info()
    
    def _save_config_snapshot(self):
        """Configuration-driven analysis pipeline utility."""
        import shutil
        
        config_dir = Path(self.config_dir)
        
        main_config_file = config_dir / "main_config.yaml"
        if main_config_file.exists():
            shutil.copy2(main_config_file, self.config_snapshot_dir / "main_config.yaml")
        
        config_includes = self.main_config.get('config_includes', {})
        for include_name, include_file in config_includes.items():
            include_path = config_dir / include_file
            if include_path.exists():
                shutil.copy2(include_path, self.config_snapshot_dir / include_file)
        
        used_task_files = set()
        for task_config in self.task_configs:
            task_name = task_config['name']
            for task_def in self.main_config.get('tasks', []):
                if task_def.get('name') == task_name and task_def.get('enabled', True):
                    config_file = task_def.get('config_file')
                    if config_file:
                        used_task_files.add(config_file)
        
        for task_file in used_task_files:
            task_path = config_dir / task_file
            if task_path.exists():
                shutil.copy2(task_path, self.config_snapshot_dir / task_file)
    
    def _save_run_info(self):
        """Configuration-driven analysis pipeline utility."""
        run_info = {
            'run_id': self.run_id,
            'timestamp': self.run_timestamp,
            'datetime': datetime.now().isoformat(),
            
            'directory_structure': {
                'config_snapshot': '',
                'plots': '',
                'models': '',
                'logs': '',
                'tasks': '',
            },
            
            'tasks': [],
            
            'data_summary': {
                'healthy_path': self.main_config.get('data_paths', {}).get('healthy_data', ''),
                'ill_path': self.main_config.get('data_paths', {}).get('ill_data', ''),
            },
            
            'feature_extraction': {
                'top_k_enabled': self.main_config.get('feature_extraction', {}).get('top_k_mode', '') != '',
                'smoothing_enabled': self.main_config.get('feature_extraction', {}).get('enable_smoothing', True),
            }
        }
        
        for task_config in self.task_configs:
            task_info = {
                'name': task_config['name'],
                'type': task_config['task_type'],
                'description': task_config.get('task_info', {}).get('description', ''),
                'priority': task_config.get('task_info', {}).get('priority', 99),
            }
            
            run_info['tasks'].append(task_info)
        
        run_info_file = self.run_dir / "run_info.yaml"
        with open(run_info_file, 'w', encoding='utf-8') as f:
            yaml.dump(run_info, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    
    def get_task_output_dir(self, task_name: str) -> Path:
        """Configuration-driven analysis pipeline utility."""
        task_dir = self.tasks_dir / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        return task_dir

    def _create_model(self, model_config: Dict[str, Any]):
        """Configuration-driven analysis pipeline utility."""
        model_type = model_config['type']
        model_params = model_config.get('params', {}).copy()
        
        if model_type == 'XGBClassifier' and 'class_weight' in model_params:
            model_params.pop('class_weight')
        
        if model_type == 'LogisticRegression':
            return LogisticRegression(**model_params)
        elif model_type == 'LinearDiscriminantAnalysis':
            return LinearDiscriminantAnalysis(**model_params)
        elif model_type == 'RidgeClassifier':
            return RidgeClassifier(**model_params)
        elif model_type == 'SGDClassifier':
            # Fix loss parameter for sklearn version compatibility
            if 'loss' in model_params and model_params['loss'] == 'log_loss':
                import sklearn
                if sklearn.__version__ < '1.1':
                    model_params['loss'] = 'log'  # Old name for logistic loss
            return SGDClassifier(**model_params)
        elif model_type == 'PassiveAggressiveClassifier':
            return PassiveAggressiveClassifier(**model_params)
        elif model_type == 'Perceptron':
            return Perceptron(**model_params)

        elif model_type == 'SVC':
            return SVC(**model_params)
        elif model_type == 'LinearSVC':
            return LinearSVC(**model_params)
        elif model_type == 'NuSVC':
            return NuSVC(**model_params)
            
        elif model_type == 'QuadraticDiscriminantAnalysis':
            return QuadraticDiscriminantAnalysis(**model_params)
            
        elif model_type == 'KNeighborsClassifier':
            return KNeighborsClassifier(**model_params)
        elif model_type == 'NearestCentroid':
            return NearestCentroid(**model_params)
            
        elif model_type == 'DecisionTreeClassifier':
            return DecisionTreeClassifier(**model_params)

        elif model_type == 'RandomForestClassifier':
            return RandomForestClassifier(**model_params)
        elif model_type == 'ExtraTreesClassifier':
            return ExtraTreesClassifier(**model_params)
        elif model_type == 'BaggingClassifier':
            return BaggingClassifier(**model_params)

        elif model_type == 'AdaBoostClassifier':
            return AdaBoostClassifier(**model_params)
        elif model_type == 'GradientBoostingClassifier':
            return GradientBoostingClassifier(**model_params)
        elif model_type == 'HistGradientBoostingClassifier':
            if HAS_HIST_GB:
                return HistGradientBoostingClassifier(**model_params)
            else:
                _log_step_warning(self.logger)
                # Convert HistGradientBoosting params to GradientBoosting compatible params
                gb_params = model_params.copy()
                if 'max_iter' in gb_params:
                    gb_params['n_estimators'] = gb_params.pop('max_iter')
                return GradientBoostingClassifier(**gb_params)
        elif model_type == 'XGBClassifier':
            from xgboost import XGBClassifier
            return XGBClassifier(**model_params)
        elif model_type == 'LGBMClassifier':
            from lightgbm import LGBMClassifier
            return LGBMClassifier(**model_params)
        elif model_type == 'CatBoostClassifier':
            try:
                from catboost import CatBoostClassifier
                return CatBoostClassifier(**model_params)
            except ImportError:
                raise ImportError("CatBoost is not installed. Install with: pip install catboost")

        elif model_type == 'MLPClassifier':
            return MLPClassifier(**model_params)

        elif model_type == 'GaussianNB':
            return GaussianNB(**model_params)
        elif model_type == 'BernoulliNB':
            return BernoulliNB(**model_params)
        elif model_type == 'ComplementNB':
            # ComplementNB requires non-negative values, wrap in Pipeline with MinMaxScaler
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import MinMaxScaler
            return Pipeline([
                ('scaler', MinMaxScaler()),  # Scale to [0, 1] to ensure non-negative
                ('clf', ComplementNB(**model_params))
            ])
            
        else:
            raise ValueError("Invalid configuration or input data.")
    
    
    # =========================================================================
    # =========================================================================
    
    def _build_label_vector(self, task_type: str, X: np.ndarray, sample_keys: List[str], 
                           aligned_labels_info: List[Dict], task_config: Dict) -> Tuple:
        """Configuration-driven analysis pipeline utility."""
        if task_type == 'binary_classification':
            return self._build_binary_labels(X, sample_keys, aligned_labels_info, task_config)
        elif task_type == 'subject_identification':
            return self._build_subject_identification_labels(X, sample_keys, aligned_labels_info, task_config)
        else:
            raise ValueError("Invalid configuration or input data.")

    def _build_binary_labels(self, X, sample_keys, aligned_labels_info, task_config):
        """Configuration-driven analysis pipeline utility."""
        y = []
        valid_indices = []
        patient_ids = []
        
        
        for i, info in enumerate(aligned_labels_info):
            is_healthy = info.get('is_healthy', False)
            
            if is_healthy:
                label = 0
            else:
                label = 1
            
            y.append(label)
            valid_indices.append(i)
            patient_ids.append(info['id'])
            
        if not valid_indices:
            raise ValueError("Invalid configuration or input data.")
            
        return X[valid_indices], np.array(y), [sample_keys[i] for i in valid_indices], \
               [aligned_labels_info[i] for i in valid_indices], np.array(patient_ids)

    def _build_subject_identification_labels(self, X, sample_keys, aligned_labels_info, task_config):
        """Configuration-driven analysis pipeline utility."""
        from sklearn.preprocessing import LabelEncoder
        
        y = []
        valid_indices = []
        patient_ids = []
        subject_ids_raw = []
        
        min_samples = task_config.get('data', {}).get('filters', {}).get('min_samples_per_subject', 1)
        
        for i, info in enumerate(aligned_labels_info):
            subject_id = info.get('id')
            if subject_id is not None and not pd.isna(subject_id):
                subject_ids_raw.append(subject_id)
                valid_indices.append(i)
        
        if not valid_indices:
            raise ValueError("Invalid configuration or input data.")
        
        from collections import Counter
        subject_counts = Counter(subject_ids_raw)
        
        valid_subjects = {sid for sid, count in subject_counts.items() if count >= min_samples}
        
        final_indices = []
        final_subject_ids = []
        for idx, sid in zip(valid_indices, subject_ids_raw):
            if sid in valid_subjects:
                final_indices.append(idx)
                final_subject_ids.append(sid)
        
        if not final_indices:
            raise ValueError("Invalid configuration or input data.")
        
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(final_subject_ids)
        
        self._subject_label_encoder = label_encoder
        self._subject_id_mapping = {i: sid for i, sid in enumerate(label_encoder.classes_)}
        
        n_subjects = len(label_encoder.classes_)
        n_samples = len(final_indices)
        self.logger.info(f"Subject-identification labels built: subjects={n_subjects}, samples={n_samples}")
        
        
        patient_ids = np.array(final_subject_ids)
        
        test_set_config = task_config.get('data', {}).get('test_set', {})
        if test_set_config.get('enabled', False):
            self._load_test_set_for_subject_identification(
                test_set_config, 
                label_encoder,
                X.shape[1]  # 
            )
        else:
            self._test_features = None
            self._test_labels = None
        
        return X[final_indices], np.array(y), [sample_keys[i] for i in final_indices], \
               [aligned_labels_info[i] for i in final_indices], patient_ids
    
    def _load_test_set_for_subject_identification(self, test_set_config, label_encoder, n_features):
        """Configuration-driven analysis pipeline utility."""
        import os
        
        healthy_path = test_set_config.get('healthy_path', '')
        ill_path = test_set_config.get('ill_path', '')
        
        base_dir = self.main_config.get('paths', {}).get('base_dir', os.getcwd())
        if not os.path.isabs(healthy_path):
            healthy_path = os.path.join(base_dir, healthy_path)
        if not os.path.isabs(ill_path):
            ill_path = os.path.join(base_dir, ill_path)
        
        
        test_features = []
        test_subject_ids = []
        
        valid_subject_ids = set(str(sid) for sid in label_encoder.classes_)
        
        matched_healthy = 0
        matched_ill = 0
        
        if healthy_path and os.path.exists(healthy_path):
            for filename in os.listdir(healthy_path):
                if filename.endswith('.csv'):
                    parts = filename.replace('.csv', '').split('_')
                    if len(parts) >= 3:
                        subject_id = parts[2]  # ID ()
                        
                        if subject_id in valid_subject_ids:
                            file_path = os.path.join(healthy_path, filename)
                            features = self._extract_features_from_single_file(file_path, n_features)
                            if features is not None:
                                test_features.append(features)
                                test_subject_ids.append(subject_id)
                                matched_healthy += 1
        
        if ill_path and os.path.exists(ill_path):
            for filename in os.listdir(ill_path):
                if filename.endswith('.csv'):
                    parts = filename.replace('.csv', '').split('_')
                    if len(parts) >= 2:
                        subject_id = parts[1]  # ID token (keep original leading zeros)
                        
                        if subject_id in valid_subject_ids:
                            file_path = os.path.join(ill_path, filename)
                            features = self._extract_features_from_single_file(file_path, n_features)
                            if features is not None:
                                test_features.append(features)
                                test_subject_ids.append(subject_id)
                                matched_ill += 1
        
        
        if test_features:
            self._test_features = np.array(test_features)
            
            sample_class = label_encoder.classes_[0]
            if isinstance(sample_class, (int, np.integer)):
                test_subject_ids_typed = [int(sid) for sid in test_subject_ids]
            else:
                test_subject_ids_typed = test_subject_ids
            
            self._test_labels = label_encoder.transform(test_subject_ids_typed)
            
            n_test_subjects = len(set(test_subject_ids))
            self.logger.info(
                f"Loaded subject-identification test set: samples={len(test_features)}, "
                f"subjects={n_test_subjects}, healthy_matches={matched_healthy}, ill_matches={matched_ill}"
            )
        else:
            _log_step_warning(self.logger)
            self._test_features = None
            self._test_labels = None
    
    def _extract_features_from_single_file(self, file_path, expected_n_features):
        """Configuration-driven analysis pipeline utility."""
        try:
            df = pd.read_csv(file_path)
            
            if hasattr(self, 'feature_extractor') and self.feature_extractor is not None:
                features_dict = self.feature_extractor.extract_features(df)
                if features_dict is not None:
                    if hasattr(self, '_feature_names_order'):
                        features = [features_dict.get(name, np.nan) for name in self._feature_names_order]
                    else:
                        features = list(features_dict.values())
                    
                    if len(features) == expected_n_features:
                        return np.array(features)
                    else:
                        _log_step_warning(
                            self.logger,
                            f"Feature count mismatch for {file_path}: got {len(features)}, expected {expected_n_features}"
                        )
            return None
        except Exception as e:
            _log_step_warning(self.logger, f"Failed to parse test file: {file_path}")
            return None


    def run_task_generic(self, task_config: Dict[str, Any]) -> Dict[str, Any]:
        """Configuration-driven analysis pipeline utility."""
        task_name = task_config.get('name', 'unknown')
        task_type = task_config.get('task_type', 'binary_classification')
        
        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"Starting task: {task_name} ({task_type})")
        self.logger.info(f"{'='*80}")
        
        try:
            task_data = self.data_manager.prepare_task_data(task_config)
            
            features, sample_keys, feature_names, aligned_labels_info = self.feature_extractor.extract_features_for_task(task_data)
            
            if len(features) == 0:
                _log_step_warning(self.logger)
                return {}

            return self._run_ml_task(
                task_config, task_name, task_type, features, feature_names, sample_keys, aligned_labels_info
            )

        except Exception as e:
            _log_step_error(self.logger)
            import traceback
            self.logger.error(traceback.format_exc())
            return {}


    def _parse_models_config(self, models_config):
        """Configuration-driven analysis pipeline utility."""
        if models_config is None:
            return [], {}
        
        if isinstance(models_config, list):
            return models_config, {}
        
        elif isinstance(models_config, dict):
            model_configs_list = []
            model_groups_dict = {}
            
            for group_name, group_models in models_config.items():
                if isinstance(group_models, list):
                    model_names_in_group = []
                    for model_config in group_models:
                        model_configs_list.append(model_config)
                        model_name = model_config.get('name', model_config.get('type', 'model'))
                        model_names_in_group.append(model_name)
                    model_groups_dict[group_name] = model_names_in_group
                else:
                    _log_step_warning(self.logger)

            self.logger.debug(
                f"Parsed {len(model_configs_list)} models across {len(model_groups_dict)} groups"
            )
            return model_configs_list, model_groups_dict
        
        else:
            _log_step_warning(self.logger)
            return [], {}

    def _run_ml_task(self, task_config, task_name, task_type, features, feature_names, sample_keys, aligned_labels_info):
        """Configuration-driven analysis pipeline utility."""
        X = features
        
        if 'feature_selection' in task_config:
            X, feature_names = self.feature_selector.select_features(
                X, feature_names, task_config['feature_selection']
            )
            if X.shape[1] == 0:
                _log_step_error(self.logger)
                return {}
        
        self._feature_names_order = feature_names
        
        try:
            X, y, sample_keys, aligned_labels_info, patient_ids = self._build_label_vector(
                task_type, X, sample_keys, aligned_labels_info, task_config
            )
        except ValueError as e:
            self.logger.warning(str(e))
            return {}
        
        if 'training' not in task_config:
            raise ValueError("Invalid configuration or input data.")
        training_config = task_config['training']
        
        if 'cv_folds' not in training_config:
            raise ValueError("Invalid configuration or input data.")
        cv_folds = training_config['cv_folds']
        self.logger.info(f"Training setup: samples={len(y)}, features={X.shape[1]}, cv_folds={cv_folds}")
        
        if task_type == 'subject_identification':
            use_group_cv = False
            cv_splitter = None  # 
        else:
            unique_ids = np.unique(patient_ids[~pd.isna(patient_ids)])
            use_group_cv = len(unique_ids) >= cv_folds and not pd.isna(patient_ids).any()
            
            if use_group_cv:
                cv_splitter = GroupKFold(n_splits=cv_folds)
            else:
                if training_config.get('stratify', False):
                    cv_splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=training_config.get('random_state', 42))
                else:
                    from sklearn.model_selection import KFold
                    cv_splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=training_config.get('random_state', 42))
        
        results = {}
        
        model_configs_list, model_groups = self._parse_models_config(task_config.get('models'))
        self.logger.info(f"Training {len(model_configs_list)} models for task {task_name}")
        
        for model_config in model_configs_list:
            model_name = model_config.get('name', model_config.get('type', 'model'))
            
            try:
                model = self._create_model(model_config)
                
                if task_type == 'binary_classification':
                    results[model_name] = self._train_binary_model(
                        model, X, y, patient_ids, cv_splitter, use_group_cv, feature_names
                    )
                elif task_type == 'subject_identification':
                    results[model_name] = self._train_subject_identification_model(model, X, y, patient_ids, cv_splitter, use_group_cv, task_config)
                else:
                    _log_step_warning(self.logger)
                    continue
                    
            except Exception as e:
                _log_step_error(self.logger)
                import traceback
                self.logger.error(traceback.format_exc())
                continue
        
        viz_config = dict(task_config.get('visualization', {}))
        output_cfg = dict(task_config.get('output', {}))
        global_output_cfg = dict(self.main_config.get('output_controls', {}))

        # Paper package default: disable non-essential plotting unless explicitly enabled.
        if 'generate_visualizations' in global_output_cfg and 'generate_plots' not in viz_config:
            viz_config['generate_plots'] = bool(global_output_cfg.get('generate_visualizations'))
        if 'generate_plots' in output_cfg and 'generate_plots' not in viz_config:
            viz_config['generate_plots'] = bool(output_cfg.get('generate_plots'))
        if 'paper_minimal_outputs' in global_output_cfg and 'paper_minimal_outputs' not in viz_config:
            viz_config['paper_minimal_outputs'] = bool(global_output_cfg.get('paper_minimal_outputs'))
        if 'generate_enhanced_analysis' in global_output_cfg and 'generate_enhanced_analysis' not in viz_config:
            viz_config['generate_enhanced_analysis'] = bool(global_output_cfg.get('generate_enhanced_analysis'))

        if model_groups and 'model_groups' not in viz_config:
            viz_config['model_groups'] = model_groups
        self._generate_ml_visualizations(results, X, y, feature_names, task_name, task_type, viz_config)
        
        return results
        
    def _generate_ml_visualizations(self, results, X, y, feature_names, task_name, task_type='binary_classification', viz_config=None):
        if viz_config is None:
            viz_config = {}

        task2_required_grouped_roc = (
            task_type == 'binary_classification'
            and task_name == 'task2_binary_young'
            and bool(viz_config.get('grouped_roc', False))
        )

        task4_required_subject_figs = (
            task_type == 'subject_identification'
            and task_name == 'task4_subject_identification'
        )

        task_plots_dir = self.plots_dir / task_name
        task_plots_dir.mkdir(parents=True, exist_ok=True)

        if task2_required_grouped_roc:
            self._plot_task2_group_and_representative_roc(results, task_name, task_plots_dir, viz_config)

        # Paper-required exception: keep task4 subject-identification summary figures
        # even when global plot generation is minimized.
        if task4_required_subject_figs and (
            not bool(viz_config.get('generate_plots', True))
            or bool(viz_config.get('paper_minimal_outputs', False))
        ):
            self._visualize_subject_identification(
                results,
                X,
                y,
                feature_names,
                task_name,
                task_plots_dir,
                include_confusion=False,
            )
            self.logger.info("Paper-minimal mode: kept task4 subject-identification performance/summary figures.")
            return

        if not bool(viz_config.get('generate_plots', True)) and not task2_required_grouped_roc:
            self.logger.info("Skipping visualization generation (generate_plots=false).")
            return

        if bool(viz_config.get('paper_minimal_outputs', False)):
            if task2_required_grouped_roc:
                self.logger.info("Paper-minimal mode: kept task2 grouped/representative ROC plots only.")
            else:
                self.logger.info("Skipping visualization generation in paper-minimal mode.")
            return

        try:
            viz_engine = VisualizationEngine(output_dir=str(task_plots_dir), logger=self.logger)
            
            if task_type == 'subject_identification':
                self._visualize_subject_identification(results, X, y, feature_names, task_name, task_plots_dir)
            else:
                viz_engine.plot_all_recommended_charts(results=results, task_name=task_name)
            
            if bool(viz_config.get('generate_enhanced_analysis', True)):
                self._generate_enhanced_visualizations(results, task_name, task_type, task_plots_dir, viz_config, X, y, feature_names)
            else:
                self.logger.info("Skipping enhanced visualization/feature analysis exports.")
            
        except Exception as e:
            _log_step_error(self.logger)
            import traceback
            self.logger.error(traceback.format_exc())

    def _generate_enhanced_visualizations(self, results, task_name, task_type, output_dir, viz_config=None, X=None, y=None, feature_names=None):
        """Paper-public package: enhanced visualization exports are intentionally disabled."""
        self.logger.info("Skipping enhanced visualization and feature-analysis exports in paper-public mode.")
        return

    def _plot_task2_group_and_representative_roc(self, results, task_name, output_dir, viz_config):
        """Generate task2 grouped ROC figures via the same external function as the non-PICF pipeline."""
        try:
            import importlib.util

            project_root = Path(__file__).resolve().parent.parent
            ext_viz_path = project_root / "scripts" / "visualization.py"
            if not ext_viz_path.exists():
                _log_step_warning(self.logger, f"External visualization module not found: {ext_viz_path}")
                return

            spec = importlib.util.spec_from_file_location("external_visualization_module", ext_viz_path)
            if spec is None or spec.loader is None:
                _log_step_warning(self.logger, "Failed to load external visualization module spec.")
                return

            ext_viz = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ext_viz)

            generate_grouped_roc_visualizations = getattr(ext_viz, "generate_grouped_roc_visualizations", None)
            plot_roc_curves_enhanced = getattr(ext_viz, "plot_roc_curves_enhanced", None)
            if generate_grouped_roc_visualizations is None or plot_roc_curves_enhanced is None:
                _log_step_warning(self.logger, "Required external ROC functions were not found.")
                return

            model_groups = viz_config.get('model_groups', None)
            representative_models = viz_config.get('representative_models', None)

            # Use the same output path and function to keep figures identical.
            generate_grouped_roc_visualizations(
                results,
                str(output_dir),
                task_name,
                model_groups,
                representative_models,
            )

            roc_path = output_dir / f"{task_name}_roc_curves_enhanced.png"
            plot_roc_curves_enhanced(
                results,
                str(roc_path),
                title=f"ROC Curves Comparison - {task_name}",
            )
            self.logger.info("  ✓ Saved grouped ROC figures using external reference implementation")

        except Exception:
            _log_step_error(self.logger)
            import traceback
            self.logger.error(traceback.format_exc())
            return


    def _visualize_subject_identification(self, results, X, y, feature_names, task_name, output_dir, include_confusion=True):
        """Configuration-driven analysis pipeline utility."""
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix

        model_names = []
        accuracies = []
        f1_scores = []
        top3_accs = []
        top5_accs = []
        
        for model_name, result in results.items():
            if isinstance(result, dict):
                model_names.append(model_name)
                accuracies.append(result.get('cv_accuracy_mean', 0))
                f1_scores.append(result.get('cv_f1_weighted_mean', 0))
                top3_accs.append(result.get('top_3_accuracy', 0))
                top5_accs.append(result.get('top_5_accuracy', 0))

        if not model_names:
            _log_step_warning(self.logger)
            return

        best_model = max(
            results.items(),
            key=lambda item: item[1].get('cv_accuracy_mean', 0) if isinstance(item[1], dict) else 0
        )
        best_model_name, best_result = best_model

        n_classes = int(best_result.get('n_classes', len(np.unique(y)) if y is not None else 0))
        train_n_samples = int(best_result.get('n_samples', len(y) if y is not None else 0))
        test_n_samples = best_result.get('n_test_samples', None)
        evaluation_method = best_result.get('evaluation_method', 'unknown')

        train_samples_per_subject = (train_n_samples / n_classes) if n_classes else 0.0

        test_subjects = None
        if best_result.get('y_true') is not None:
            try:
                test_subjects = int(len(np.unique(best_result.get('y_true'))))
            except Exception:
                test_subjects = None

        if test_subjects is not None and test_subjects > 0 and test_n_samples is not None:
            test_samples_per_subject = test_n_samples / test_subjects
        else:
            test_samples_per_subject = None

        x = np.arange(len(model_names))
        width = 0.2

        fig_perf, ax1 = plt.subplots(figsize=(16, 6))
        ax1.bar(x - width * 1.5, accuracies, width, label='Top-1 Acc', color='steelblue', alpha=0.8)
        ax1.bar(x - width * 0.5, f1_scores, width, label='F1 (weighted)', color='coral', alpha=0.8)
        if any(top3_accs):
            ax1.bar(x + width * 0.5, top3_accs, width, label='Top-3 Acc', color='seagreen', alpha=0.8)
        if any(top5_accs):
            ax1.bar(x + width * 1.5, top5_accs, width, label='Top-5 Acc', color='mediumpurple', alpha=0.8)

        ax1.set_xlabel('')
        ax1.set_ylabel('Score', fontsize=19)
        ax1.set_xticks(x)
        ax1.set_xticklabels(model_names, rotation=45, ha='right', fontsize=15)
        ax1.tick_params(axis='y', labelsize=17)
        ax1.legend(loc='upper right', fontsize=16)

        # Use a narrow 0.2 y-range window around observed scores to avoid excess blank space.
        perf_values = np.asarray(accuracies + f1_scores + top3_accs + top5_accs, dtype=float)
        perf_values = perf_values[np.isfinite(perf_values)]
        if perf_values.size > 0:
            low = float(np.min(perf_values))
            high = float(np.max(perf_values))
            if (high - low) < 0.2:
                y_min = max(0.0, high - 0.2)
            else:
                y_min = max(0.0, low)
            y_max = min(1.0, y_min + 0.2)
            if high > y_max:
                y_min = max(0.0, high - 0.2)
                y_max = min(1.0, y_min + 0.2)
            ax1.set_ylim(y_min, y_max)
        else:
            ax1.set_ylim(0.0, 1.0)

        fig_perf.tight_layout(pad=0.8)
        fig_perf.savefig(output_dir / f'{task_name}_performance.png', dpi=150, bbox_inches='tight')
        plt.close(fig_perf)
        self.logger.info(f"  ✓ Saved: {task_name}_performance.png")

        fig_summary, ax_summary = plt.subplots(figsize=(9, 6))
        stats_text = "Subject Identification Summary\n"
        stats_text += f"{'=' * 34}\n"
        stats_text += f"Evaluation: {evaluation_method}\n\n"
        stats_text += "[Train Set]\n"
        stats_text += f"Subjects: {n_classes}\n"
        stats_text += f"Samples: {train_n_samples}\n"
        stats_text += f"Samples per Subject: {train_samples_per_subject:.2f}\n\n"

        if test_n_samples is not None:
            stats_text += "[Test Set]\n"
            if test_subjects is not None:
                stats_text += f"Subjects: {test_subjects}\n"
            stats_text += f"Samples: {int(test_n_samples)}\n"
            if test_samples_per_subject is not None:
                stats_text += f"Samples per Subject: {test_samples_per_subject:.2f}\n"
            stats_text += "\n"

        stats_text += f"Best: {best_model_name}\n"
        stats_text += f"Top-1 Accuracy: {best_result.get('cv_accuracy_mean', 0):.3f}\n"
        stats_text += f"F1 (weighted): {best_result.get('cv_f1_weighted_mean', 0):.3f}\n"
        if 'top_3_accuracy' in best_result:
            stats_text += f"Top-3 Accuracy: {best_result.get('top_3_accuracy', 0):.3f}\n"
        if 'top_5_accuracy' in best_result:
            stats_text += f"Top-5 Accuracy: {best_result.get('top_5_accuracy', 0):.3f}\n"

        ax_summary.text(
            0.5,
            0.5,
            stats_text,
            transform=ax_summary.transAxes,
            fontsize=15,
            verticalalignment='center',
            horizontalalignment='center',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        )
        ax_summary.axis('off')

        fig_summary.tight_layout(pad=0.8)
        fig_summary.savefig(output_dir / f'{task_name}_summary.png', dpi=150, bbox_inches='tight')
        plt.close(fig_summary)
        self.logger.info(f"  ✓ Saved: {task_name}_summary.png")

        if include_confusion and n_classes <= 20 and best_result.get('y_true') is not None and best_result.get('y_pred') is not None:
            y_true = best_result['y_true']
            y_pred = best_result['y_pred']
            cm = confusion_matrix(y_true, y_pred)

            fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
            im = ax_cm.imshow(cm, cmap='Blues')
            ax_cm.set_xlabel('Predicted Subject', fontsize=16)
            ax_cm.set_ylabel('True Subject', fontsize=16)
            ax_cm.set_title(f'Confusion Matrix ({best_model_name})', fontsize=16)
            ax_cm.tick_params(axis='both', labelsize=13)
            plt.colorbar(im, ax=ax_cm)

            fig_cm.tight_layout(pad=0.8)
            fig_cm.savefig(output_dir / f'{task_name}_confusion_matrix_best.png', dpi=150, bbox_inches='tight')
            plt.close(fig_cm)
            self.logger.info(f"  ✓ Saved: {task_name}_confusion_matrix_best.png")

    # =========================================================================
    # =========================================================================
    def _train_binary_model(self, model, X, y, groups, cv, use_group_cv, feature_names):
        """Configuration-driven analysis pipeline utility."""
        from sklearn.base import clone
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        from sklearn.metrics import make_scorer, recall_score
        scoring = {
            'accuracy': 'accuracy',
            'precision': 'precision',
            'recall': 'recall',
            'specificity': make_scorer(recall_score, pos_label=0, zero_division=0),
            'f1': 'f1',
            'roc_auc': 'roc_auc'
        }
        if use_group_cv:
            cv_results = cross_validate(model, X_scaled, y, groups=groups, cv=cv, 
                                      scoring=scoring,
                                      return_train_score=True)  # ，
            y_pred = cross_val_predict(model, X_scaled, y, groups=groups, cv=cv)
            y_prob = cross_val_predict(model, X_scaled, y, groups=groups, cv=cv, method='predict_proba')[:, 1] if hasattr(model, "predict_proba") else None
        else:
            cv_results = cross_validate(model, X_scaled, y, cv=cv, 
                                      scoring=scoring,
                                      return_train_score=True)  # ，
            y_pred = cross_val_predict(model, X_scaled, y, cv=cv)
            y_prob = cross_val_predict(model, X_scaled, y, cv=cv, method='predict_proba')[:, 1] if hasattr(model, "predict_proba") else None

        cv_roc_curves = []  # [(fpr, tpr), ...]
        cv_fold_metrics = {f'test_{s}': [] for s in scoring.keys()}  # 
        
        try:
            if use_group_cv:
                cv_splits = list(cv.split(X_scaled, y, groups))
            else:
                cv_splits = list(cv.split(X_scaled, y))
            
            for fold_idx, (train_idx, test_idx) in enumerate(cv_splits):
                X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                fold_model = clone(model)
                fold_model.fit(X_train, y_train)
                
                if hasattr(fold_model, "predict_proba"):
                    y_prob_fold = fold_model.predict_proba(X_test)[:, 1]
                    fpr, tpr, _ = roc_curve(y_test, y_prob_fold)
                    cv_roc_curves.append((fpr.tolist(), tpr.tolist()))
                    
        except Exception as e:
            _log_step_warning(self.logger)

        model.fit(X_scaled, y)
        
        feature_importance_df = None
        try:
            importances = None
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
            elif hasattr(model, 'coef_'):
                importances = np.abs(model.coef_[0])
            
            if importances is not None:
                feature_importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'importance': importances
                }).sort_values('importance', ascending=False)
        except Exception as e:
            _log_step_warning(self.logger)

        metrics_summary = {}
        for score_name in scoring:
            test_key = f"test_{score_name}"
            train_key = f"train_{score_name}"
            if test_key in cv_results:
                metric_key = score_name
                cv_mean = np.mean(cv_results[test_key])
                cv_std = np.std(cv_results[test_key])
                metrics_summary[f"cv_{metric_key}_mean"] = cv_mean
                metrics_summary[f"cv_{metric_key}_std"] = cv_std
                metrics_summary[f"cv_{metric_key}_scores"] = cv_results[test_key].tolist()
                
                if train_key in cv_results:
                    train_mean = np.mean(cv_results[train_key])
                    train_std = np.std(cv_results[train_key])
                    metrics_summary[f"train_{metric_key}_mean"] = train_mean
                    metrics_summary[f"train_{metric_key}_std"] = train_std
                    metrics_summary[f"train_{metric_key}_scores"] = cv_results[train_key].tolist()
                    
                    overfit_gap = train_mean - cv_mean
                    metrics_summary[f"overfit_gap_{metric_key}"] = overfit_gap
                    
                    if cv_mean > 0.001:  # 
                        overfit_ratio = train_mean / cv_mean
                    else:
                        overfit_ratio = 1.0
                    metrics_summary[f"overfit_ratio_{metric_key}"] = overfit_ratio
                    
                    fold_gaps = (np.array(cv_results[train_key]) - np.array(cv_results[test_key])).tolist()
                    metrics_summary[f"overfit_gap_{metric_key}_per_fold"] = fold_gaps
                    metrics_summary[f"overfit_gap_{metric_key}_std"] = np.std(fold_gaps)

        return {
            'task_type': 'binary_classification', # [] 
            'cv_results': cv_results,
            'cv_roc_curves': cv_roc_curves,  # [] ROC
            'y_true': y,
            'y_pred': y_pred,
            'y_prob': y_prob,
            'feature_importance': feature_importance_df, #  DataFrame
            **metrics_summary # 
        }

    def _train_subject_identification_model(self, model, X, y, groups, cv, use_group_cv, task_config):
        """Configuration-driven analysis pipeline utility."""
        from sklearn.model_selection import KFold
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        from collections import Counter
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        n_classes = len(np.unique(y))
        n_samples = len(y)
        
        class_counts = Counter(y)
        min_class_count = min(class_counts.values())
        
        
        test_set_config = task_config.get('data', {}).get('test_set', {})
        has_test_set = test_set_config.get('enabled', False) and hasattr(self, '_test_features')
        
        if has_test_set and self._test_features is not None:
            
            X_test = self._test_features
            y_test = self._test_labels
            
            X_test_scaled = scaler.transform(X_test)
            
            
            model_clone = model.__class__(**model.get_params())
            model_clone.fit(X_scaled, y)
            
            y_pred = model_clone.predict(X_test_scaled)
            
            cv_results = {
                'test_accuracy': [accuracy_score(y_test, y_pred)],
                'test_f1_weighted': [f1_score(y_test, y_pred, average='weighted', zero_division=0)],
                'test_precision_weighted': [precision_score(y_test, y_pred, average='weighted', zero_division=0)],
                'test_recall_weighted': [recall_score(y_test, y_pred, average='weighted', zero_division=0)]
            }
            
            y_proba_all = None
            if hasattr(model_clone, 'predict_proba'):
                try:
                    y_proba_all = model_clone.predict_proba(X_test_scaled)
                except:
                    pass
            
            evaluation_method = 'independent_test_set'
            y_for_metrics = y_test
            n_test_samples = len(y_test)
            
        elif min_class_count == 1:
            
            model_clone = model.__class__(**model.get_params())
            model_clone.fit(X_scaled, y)
            y_pred = model_clone.predict(X_scaled)
            
            cv_results = {
                'test_accuracy': [accuracy_score(y, y_pred)],
                'test_f1_weighted': [f1_score(y, y_pred, average='weighted', zero_division=0)],
                'test_precision_weighted': [precision_score(y, y_pred, average='weighted', zero_division=0)],
                'test_recall_weighted': [recall_score(y, y_pred, average='weighted', zero_division=0)]
            }
            
            y_proba_all = None
            if hasattr(model_clone, 'predict_proba'):
                try:
                    y_proba_all = model_clone.predict_proba(X_scaled)
                except:
                    pass
            
            evaluation_method = 'resubstitution'
            y_for_metrics = y
            n_test_samples = n_samples
            
        else:
            cv_folds = min(task_config.get('training', {}).get('cv_folds', 5), n_samples)
            cv_splitter = KFold(n_splits=cv_folds, shuffle=True, 
                               random_state=task_config.get('training', {}).get('random_state', 42))
            
            from sklearn.model_selection import cross_validate, cross_val_predict
            scoring = ['accuracy', 'f1_weighted', 'precision_weighted', 'recall_weighted']
            
            try:
                cv_results = cross_validate(model, X_scaled, y, cv=cv_splitter, scoring=scoring)
                y_pred = cross_val_predict(model, X_scaled, y, cv=cv_splitter)
                y_proba_all = None
            except Exception as e:
                _log_step_warning(self.logger)
                model_clone = model.__class__(**model.get_params())
                model_clone.fit(X_scaled, y)
                y_pred = model_clone.predict(X_scaled)
                
                cv_results = {
                    'test_accuracy': [accuracy_score(y, y_pred)],
                    'test_f1_weighted': [f1_score(y, y_pred, average='weighted', zero_division=0)]
                }
                y_proba_all = None
            
            evaluation_method = 'cross_validation'
            y_for_metrics = y
            n_test_samples = n_samples
            
        metrics_summary = {}
        for score_name in ['accuracy', 'f1_weighted', 'precision_weighted', 'recall_weighted']:
            test_key = f"test_{score_name}"
            if test_key in cv_results:
                metrics_summary[f"cv_{score_name}_mean"] = float(np.mean(cv_results[test_key]))
                metrics_summary[f"cv_{score_name}_std"] = float(np.std(cv_results[test_key]))
        
        metrics_summary['n_classes'] = int(n_classes)
        metrics_summary['n_samples'] = int(n_samples)
        metrics_summary['n_test_samples'] = int(n_test_samples)
        metrics_summary['samples_per_class'] = float(n_samples / n_classes)
        metrics_summary['evaluation_method'] = evaluation_method
        self.logger.info(
            f"Subject-identification evaluation: method={evaluation_method}, "
            f"train_samples={n_samples}, eval_samples={n_test_samples}, classes={n_classes}"
        )
        
        if y_proba_all is not None:
            try:
                n_test_classes = len(np.unique(y_for_metrics))
                for k in [3, 5]:
                    if k <= n_test_classes:
                        top_k_preds = np.argsort(y_proba_all, axis=1)[:, -k:]
                        top_k_correct = np.array([y_for_metrics[i] in top_k_preds[i] for i in range(len(y_for_metrics))])
                        metrics_summary[f'top_{k}_accuracy'] = float(np.mean(top_k_correct))
            except Exception as e:
                _log_step_warning(self.logger)

        return {
            'task_type': 'subject_identification',
            'cv_results': cv_results,
            'y_true': y_for_metrics,
            'y_pred': y_pred,
            'n_classes': n_classes,
            'subject_id_mapping': getattr(self, '_subject_id_mapping', {}),
            **metrics_summary
        }

    def save_results(self):
        """Configuration-driven analysis pipeline utility."""
        
        results_summary = {}
        for task_name, task_results in self.results.items():
            results_summary[task_name] = {}
            if isinstance(task_results, dict):
                for model_name, model_results in task_results.items():
                    if isinstance(model_results, dict):
                        summary = {}
                        for key in ['cv_accuracy_mean', 'cv_accuracy_std', 
                                   'cv_f1_mean', 'cv_f1_std', 
                                   'cv_f1_weighted_mean', 'cv_f1_weighted_std',
                                   'cv_roc_auc_mean', 'cv_roc_auc_std',
                                   'cv_precision_mean', 'cv_precision_std',
                                   'cv_recall_mean', 'cv_recall_std',
                                   'cv_specificity_mean', 'cv_specificity_std']:
                            if key in model_results:
                                summary[key] = float(model_results[key])
                        if summary:  # summary
                            results_summary[task_name][model_name] = summary
        
        summary_file = self.run_dir / "results_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(results_summary, f, indent=2, ensure_ascii=False)
        
        models_file = self.models_dir / f"models.pkl"
        with open(models_file, 'wb') as f:
            pickle.dump(self.results, f)

        self.logger.info(f"Saved results summary to {summary_file}")
        self.logger.info(f"Saved serialized models to {models_file}")
    
    def run_comprehensive_analysis(self):
        """Configuration-driven analysis pipeline utility."""
        try:
            sorted_tasks = sorted(self.task_configs, key=lambda x: x['task_info']['priority'])
            self.logger.info(f"Running comprehensive analysis for {len(sorted_tasks)} enabled tasks")
            
            for task_config in sorted_tasks:
                task_name = task_config['name']
                task_type = task_config['task_type']
                
                self.logger.info(f"\n{'='*100}")
                self.logger.info(f"{'='*100}")
                
                try:
                    task_results = self.run_task_generic(task_config)
                    
                    self.results[task_name] = task_results
                    self.logger.info(f"Task completed: {task_name} (models={len(task_results) if isinstance(task_results, dict) else 0})")
                    
                except Exception as e:
                    _log_step_error(self.logger)
                    import traceback
                    self.logger.error(traceback.format_exc())
                    continue
            
            self.save_results()
            
            self.print_summary()
            self.logger.info(f"Run completed successfully. Output directory: {self.run_dir}")
            
        except Exception as e:
            _log_step_error(self.logger)
            import traceback
            self.logger.error(traceback.format_exc())
            raise
    
    def print_summary(self):
        """Configuration-driven analysis pipeline utility."""
        print("\\n" + "="*100)
        print("Results summary")
        print("="*100)
        
        for task_name, task_results in self.results.items():
            print(f"\\n【{task_name}】")
            
            if isinstance(task_results, dict):
                for model_name, model_results in task_results.items():
                    if isinstance(model_results, dict):
                        metrics_str = []
                        
                        task_type = model_results.get('task_type', '')
                        
                        if task_type == 'binary_classification':
                            if 'cv_accuracy_mean' in model_results:
                                metrics_str.append(f": {model_results['cv_accuracy_mean']:.4f}±{model_results['cv_accuracy_std']:.4f}")
                            if 'cv_f1_mean' in model_results:
                                metrics_str.append(f"F1: {model_results['cv_f1_mean']:.4f}±{model_results['cv_f1_std']:.4f}")
                            if 'cv_roc_auc_mean' in model_results:
                                metrics_str.append(f"AUC: {model_results['cv_roc_auc_mean']:.4f}±{model_results['cv_roc_auc_std']:.4f}")
                                
                        elif task_type == 'subject_identification':
                            if 'cv_accuracy_mean' in model_results:
                                metrics_str.append(f": {model_results['cv_accuracy_mean']:.4f}")
                            if 'cv_f1_weighted_mean' in model_results:
                                metrics_str.append(f"F1: {model_results['cv_f1_weighted_mean']:.4f}")
                            if 'top_3_accuracy' in model_results:
                                metrics_str.append(f"Top3: {model_results['top_3_accuracy']:.4f}")
                            if 'top_5_accuracy' in model_results:
                                metrics_str.append(f"Top5: {model_results['top_5_accuracy']:.4f}")
                            if 'n_classes' in model_results:
                                metrics_str.append(f": {model_results['n_classes']}")
                                
                        metrics_display = ", ".join(metrics_str) if metrics_str else ""
                        print(f"    {model_name}: {metrics_display}")
        
        print("\\n" + "="*100)


def main():
    """Configuration-driven analysis pipeline utility."""
    import argparse
    
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--config-dir", type=str, default="./configs",
                       help=" (: ./configs)")
    args = parser.parse_args()
    
    config_dir = args.config_dir
    
    engine = ConfigDrivenAnalysisEngine(config_dir)
    
    engine.run_comprehensive_analysis()


if __name__ == "__main__":
    main()
