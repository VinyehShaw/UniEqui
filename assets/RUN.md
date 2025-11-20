# Training and Evaluation

We provide bash scripts in [scripts/](../scripts) for **vMFCoOp** as well as compared prompt learning and few-shot adaptation baselines.
Make sure to place the datasets under the `data/` directory (or specify your custom `<data_dir>`) and run all commands from the root directory `UniEqui/`.

---

## vMFCoOp

### (1) Few-Shot Classification

Default training configurations are provided in `configs/trainers/vMFCoOp/few_shot/`. Hyperparameters (such as `N_PROMPTS`, learning rate, and loss balancing weights) can be customized in the corresponding YAML file or via command-line overrides.

```bash
# Supported benchmark datasets:
# [btmri, busi, chmnist, covid, ctkidney, dermamnist, kneexray, kvasir, lungcolon, octmnist, retina]

# Train and evaluate across 3 seeds in the K-shot setting (K in {1, 2, 4, 8, 16})
CUDA_VISIBLE_DEVICES=<GPU_ID> bash scripts/vmfcoop/few_shot.sh <data_dir> <dataset> <shots>

# Example: BTMRI with 16 shots on GPU 0
CUDA_VISIBLE_DEVICES=0 bash scripts/vmfcoop/few_shot.sh data btmri 16
```

#### Averaging Results Over 3 Seeds
Once training and evaluation finish, the `output/` directory will have the following layout:

```text
output
|–– btmri/
|   |–– shots_16/
|   |   |–– vMFCoOp/
|   |   |   |–– nctx4_cscFalse_ctpend/
|   |   |   |   |–– seed1/
|   |   |   |   |–– seed2/
|   |   |   |   |–– seed3/
```

Compute the averaged accuracy across seeds with `parse_test_res.py`:

```bash
python src/utils/parse_test_res.py output/btmri/shots_16/vMFCoOp/nctx4_cscFalse_ctpend --test-log
```

---

### (2) Base-to-Novel Class Generalization

Default configurations for base-to-novel generalization are located in `configs/trainers/vMFCoOp/base_to_novel/`.

```bash
# Supported datasets:
# [btmri, chmnist, covid, ctkidney, dermamnist, kneexray, kvasir, lungcolon, octmnist, retina]

# Train on base classes (16 shots) and evaluate zero-shot transfer on novel classes across 3 seeds
CUDA_VISIBLE_DEVICES=<GPU_ID> bash scripts/vmfcoop/base2new.sh <data_dir> <dataset>

# Example: BTMRI on GPU 0
CUDA_VISIBLE_DEVICES=0 bash scripts/vmfcoop/base2new.sh data btmri
```

#### Averaging Results Over 3 Seeds
After completion, results are stored under `output/base2new/`:

```text
output
|–– base2new/
|   |–– train_base/
|   |   |–– btmri/
|   |   |   |–– shots_16/
|   |   |   |   |–– vMFCoOp/
|   |   |   |   |   |–– nctx4_cscFalse_ctpend/
|   |   |   |   |   |   |–– seed9418/
|   |   |   |   |   |   |–– seed88/
|   |   |   |   |   |   |–– seed42/
|   |–– test_new/
|   |   |–– btmri/
|   |   |   |–– shots_16/
|   |   |   |   |–– vMFCoOp/
|   |   |   |   |   |–– nctx4_cscFalse_ctpend/
|   |   |   |   |   |   |–– seed9418/
|   |   |   |   |   |   |–– seed88/
|   |   |   |   |   |   |–– seed42/
```

Run `parse_test_res.py` to summarize base and novel class accuracies:

```bash
# Base classes
python src/utils/parse_test_res.py output/base2new/train_base/btmri/shots_16/vMFCoOp/nctx4_cscFalse_ctpend

# Novel classes
python src/utils/parse_test_res.py output/base2new/test_new/btmri/shots_16/vMFCoOp/nctx4_cscFalse_ctpend --test-log
```

---

### (3) Evaluating Trained Checkpoints

To run evaluation directly on saved checkpoints:

```bash
# Few-shot evaluation
CUDA_VISIBLE_DEVICES=0 bash scripts/vmfcoop/eval_fewshot.sh data btmri 16

# Base-to-novel evaluation
CUDA_VISIBLE_DEVICES=0 bash scripts/vmfcoop/eval_base2new.sh data btmri
```

---

## Baseline Methods

For reproducing baseline comparisons, corresponding configurations and execution scripts are organized under `configs/trainers/` and `scripts/`:

```text
configs/trainers/
|–– vMFCoOp/
|–– BiomedCoOp/
|–– CLIP_Adapter/
|–– CoCoOp/
|–– CoOp/
|–– KgCoOp/
|–– LP/
|–– LP2/
|–– ProGrad/
|–– TiP_Adapter/
|–– Zeroshot/
```

```text
scripts/
|–– vmfcoop/
|–– biomedcoop/
|–– clip_adapter/
|–– cocoop/
|–– coop/
|–– kgcoop/
|–– linear_probe/
|–– linear_probe2/
|–– prograd/
|–– tip_adapter/
|–– zeroshot/
```
