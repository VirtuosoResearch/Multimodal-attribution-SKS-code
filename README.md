# Structured Kernel Surrogate Models for Multimodal Attribution

This repository contains the code for the paper "Structured Kernel Surrogate Models for Multimodal Attribution".

![Overview of Structured Kernel Surrogate Modeling](src/sks_overview.png)

We study cross-sample modality attribution. How a modality in one training sample affects the learning outcome on other multimodal samples. Our method, Structured Kernel Surrogate (SKS), uses kernel ridge regression with a structured RBF kernel to model nonlinear interactions across both samples and modalities. 

The repository includes experiments on MMTraCE and MultiBench, covering image, graph, text, audio, and tabular data.

## Setup
The Python version in our experiments is `3.10`. We also provide the package requirements in `requirements.txt`.

```bash
conda create -n sks python=3.10 -y
conda activate sks
pip install -r requirements.txt
```

MMTraCE dataset can be find [here](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/YDP6KQ).

## Evaluate attribution and selection

The evaluation has three steps: K-means sample groups, SKS surrogate attribution, and training after selection.

### 1. K-means sample groups

We first preprocess the data by partitioning the training samples into groups using K-means. These groups are the basic units used to sample training subsets and compute group-level attribution scores. The resulting payload records the sample indices of every group in `group_partition.group_indices`. 

MMTraCE:

```bash
python -m src.mmtrace.lds_real_train_gnn \
  --model traffic_pair_gnn_mlp \
  --datasets traffic_accident \
  --seeds 0 \
  --device cuda:0 \
  --feature-device cuda:0 \
  --num-groups 15 \
  --num-subset-samples 100 \
  --data-keep-rate 0.60 \
  --modality-keep-rate 0.60 \
  --train-repeat-seeds 0 \
  --max-test-loss-samples 1000 \
  --traffic-state-name DE \
  --traffic-data-dir /path/to/Satellite-images-for-accident-analysis/data \
  --traffic-embeddings-dir /path/to/Satellite-images-for-accident-analysis/embeddings \
  --traffic-vision-feature-type vit_image \
  --traffic-gnn-layers 2 \
  --traffic-classifier-layers 2 \
  --run-name traffic_de_gnnmlp_vit_grid_v2_group15_subset100_data060_mod060 \
  --result-dir src/mmtrace/subset_results/attribution/traffic_de_gnnmlp_vit_grid_v2_group15_subset100_data060_mod060
```

MultiBench:

```bash
python -m src.attribution.sample_groups \
  --dataset avmnist \
  --seed 0 \
  --num-groups 25 \
  --group-method kmeans \
  --full-modality x \
  --output src/attribution/results/groups/avmnist_seed0.json
```

### 2. SKS surrogate attribution

Then, we fit the SKS kernel surrogate to the losses of models trained on different sample and modality subsets, estimate each group's contribution, and export group-level attribution scores for downstream selection.

MMTraCE:

```bash
python -m src.mmtrace.evaluate_kernel_attribution_gnn \
  --result-dir src/mmtrace/subset_results/attribution/traffic_de_gnnmlp_vit_grid_v2_group15_subset100_data060_mod060 \
  --datasets traffic_accident \
  --seeds 0 \
  --input-unit group \
  --target-metric test_loss \
  --search-hyperparams \
  --search-strategy validation \
  --train-fraction 0.7 \
  --validation-fraction 0.2 \
  --output-json src/mmtrace/results/attribution_traffic_de_gnnmlp_vit_grid_v2_group15_subset100_data060_mod060.json \
  --output-md src/mmtrace/results/attribution_traffic_de_gnnmlp_vit_grid_v2_group15_subset100_data060_mod060.md
```

MultiBench:

```bash
python -m src.attribution.sks_attribution \
  --input src/attribution/results/lds_real_train/avmnist/avmnist_seed0.json \
  --output src/attribution/results/sks_scores/avmnist_seed0.json \
  --rho 0.5 \
  --ridge-lambda 1e-3 \
  --gamma-scale 1.0 \
  --train-fraction 1.0 \
  --seed 0 \
  --top-k 20
```

### 3. Attribution-score selection and training

Finally, we rank the sample groups by their attribution scores, retain the groups allowed by the data budget, retrain the multimodal model on the selected data, and evaluate it against the full-data baseline.

MMTraCE:

```bash
python -m src.mmtrace.downstream_structured_rbf_graph \
  --result-dir src/mmtrace/subset_results/selection \
  --run-name traffic_de_gnnmlp_vit_grid_v2_group15_subset100_data060_mod060 \
  --dataset traffic_accident \
  --seed 0 \
  --device cuda:0 \
  --keep-graph-group-ratio 0.30 \
  --ridge-lambda 1e-4 \
  --gamma-scale 1.0 \
  --structured-shared-weight 0.0 \
  --surrogate-train-fraction 1.0 \
  --surrogate-split-seed 0 \
  --train-seed 0 \
  --run-full-baseline \
  --output-json src/mmtrace/results/selection_traffic_de_gnnmlp_vit_grid_v2_group15_subset100_data060_mod060_keepg030_s0_ts0.json \
  --output-md src/mmtrace/results/selection_traffic_de_gnnmlp_vit_grid_v2_group15_subset100_data060_mod060_keepg030_s0_ts0.md
```

MultiBench:

```bash
python -m src.attribution.score_to_dataselection \
  --score-file src/attribution/results/sks_scores/avmnist_seed0.json \
  --group-payload src/attribution/results/lds_real_train/avmnist/avmnist_seed0.json \
  --score-key modality_group_scores.y \
  --direction largest \
  --budget 0.2 \
  --seed 1 \
  --output src/attribution/results/dataselection/sks/avmnist/seed1.json

python -m src.MultiBench.experiment \
  --datasets avmnist \
  --seeds 1 \
  --model concat_mlp \
  --selection-method index \
  --index-file src/attribution/results/dataselection/sks/avmnist/seed1.json \
  --budget 0.2 \
  --main-modality x \
  --device cuda:0 \
  --epochs 30 \
  --batch-size 256 \
  --lr 5e-4 \
  --output-dir src/MultiBench/results/sks_budget
```

## Citation

If you find this repository useful or use it in your research, please cite our work:

```bibtex
@inproceedings{zhang2026structured,
  title={Structured Kernel Surrogate Models for Multimodal Attribution},
  author={Zhang, Ziniu and Zhang, Zhenshuo and Lu, Jianglin and Xiong, Ruoxuan and Fu, Yun and Zhang, Hongyang R.},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```
