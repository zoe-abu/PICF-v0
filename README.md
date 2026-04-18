# Active Probing of Facial Psychomotor Dynamics: A Psychopathology-Informed Computational Framework for MDD

This repository provides the  implementation used to reproduce the paper experiments:

1. Task 2:  MDD discrimination (`task2_binary_young`)
2. Task 4: subject identification (`task4_subject_identification`)
3. stream ablation (`Full`, `-Ocu`, `-Mor`, `-Aff`, `Ocu`, `Mor`, `Aff`)

## Basic Environment

```bash
conda activate clip
cd PICF
```

## Data Organization

- `datas/public_release/task2/train/healthy_info`
- `datas/public_release/task2/train/ill_info`
- `datas/public_release/task4/train/healthy_info`
- `datas/public_release/task4/train/ill_info`
- `datas/public_release/task4/test/healthy_info`
- `datas/public_release/task4/test/ill_info`

##  Experiments

### Main experiments (Task 2 + Task 4)

```bash
python config_driven_analysis.py --config-dir configs
```

Outputs:

- `results/experiments_results/run_*/`

### Stream ablation (Task 2, summary tables)

```bash
python run_system_ablation.py \
	--project-dir . \
	--config-dir configs \
	--task-name task2_binary_young
```

Outputs:

- `stream_ablation_summary.csv`
- `stream_ablation_group_mean_metrics.csv`
- `stream_ablation_meta.json`

### Stream ablation (Task 2, heatmap figures)

```bash
python run_system_ablation.py \
	--project-dir . \
	--config-dir configs \
	--task-name task2_binary_young \
	--full-outputs \
	--output-dir results/feature_utility/stream_ablation
```

Additional outputs with `--full-outputs`:

- `stream_ablation_model_metrics.csv`
- `delta_heatmaps_per_model/*.png`

## Configuration

- `configs/main_config.yaml`
- `configs/task2_binary_young.yaml`
- `configs/task4_subject_identification.yaml`
