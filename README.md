# [AAAI 2026 Oral] *vMFCoOp*: Towards Equilibrium on a Unified Hyperspherical Manifold for Prompting Biomedical VLMs

[![AAAI 2026 Oral](https://img.shields.io/badge/AAAI%202026-Oral-red.svg)](https://doi.org/10.1609/aaai.v40i11.37839)
[![arXiv](https://img.shields.io/badge/arXiv-2511.09540-b31b1b.svg)](https://arxiv.org/abs/2511.09540)

---

## Overview

![vMFCoOp Framework Overview](assets/overview.png)

> **Abstract:** Recent advances in context optimization (CoOp) guided by large language model (LLM)–distilled medical semantic priors offer a scalable alternative to manual prompt engineering and full fine-tuning for adapting biomedical CLIP-based vision-language models (VLMs). However, prompt learning in this context is challenged by semantic misalignment between LLMs and CLIP variants due to divergent training corpora and model architectures; it further lacks scalability across continuously evolving families of foundation models. More critically, pairwise multimodal alignment via conventional Euclidean-space optimization lacks the capacity to model unified representations or apply localized geometric constraints, which tends to amplify modality gaps in complex biomedical imaging and destabilize few-shot adaptation.  
> In this work, we propose **vMFCoOp**, a framework that inversely estimates **von Mises–Fisher (vMF) distributions** on a shared **Hyperspherical Manifold**, aligning semantic biases between arbitrary LLMs and CLIP backbones via **Unified Semantic Anchors** to achieve robust biomedical prompting and superior few-shot classification. Grounded in three complementary constraints ($\mathcal{L}_{\boldsymbol{SCE}}$, $\mathcal{L}_{\mathit{\boldsymbol{anc}}}$, and $\mathcal{L}_{\mathit{\boldsymbol{sc}}}$), vMFCoOp demonstrates consistent improvements across 14 medical datasets, 12 medical imaging modalities, and 13 anatomical regions, outperforming state-of-the-art methods in accuracy, generalization, and clinical applicability.

---

## Method Highlights

- **Hyperspherical Equilibrium**: Replaces unconstrained Euclidean optimization with directional representation learning on the unit hypersphere $\mathcal{S}^{D-1}$.
- **Inverse vMF Distribution Estimation**: Computes directional mean and concentration parameters to formulate closed-form Unified Semantic Anchors $u_i$, bridging disparate LLM prototype distributions and CLIP anchor embeddings.
- **Tri-Constraint Spherical Optimization**:
  - $\mathcal{L}_{\boldsymbol{SCE}}$: Symmetric cross-entropy to handle clinical label ambiguity.
  - $\mathcal{L}_{\mathit{\boldsymbol{anc}}}$: Hyperspherical semantic anchor pulling learnable prompt features toward consensus class centers.
  - $\mathcal{L}_{\mathit{\boldsymbol{sc}}}$: Spherical contrastive loss with concentration annealing ($\kappa$) to maintain sharp inter-class decision boundaries.

---

## Results
Results reported below show accuracy for few-shot scenarios as well as base and novel classes across biomedical recognition datasets averaged over 3 seeds.

### Few-shot Evaluation
| **Method** | $K=1$ | $K=2$ | $K=4$ | $K=8$ | $K=16$ |
|---|:---:|:---:|:---:|:---:|:---:|
| [CLIP-Adapter](https://arxiv.org/abs/2110.04544) | 43.52 | 43.27 | 45.66 | 44.98 | 47.25 |
| [Tip-Adapter](https://arxiv.org/abs/2111.03930) | 47.58 | 51.88 | 59.04 | 61.37 | 66.29 |
| [Tip-Adapter-F](https://arxiv.org/abs/2111.03930) | 49.82 | 53.34 | 59.21 | 60.35 | 64.27 |
| [Standard LP](https://arxiv.org/abs/2103.00020) | 49.38 | 52.85 | 58.78 | 60.88 | 65.75 |
| [LP++](https://arxiv.org/abs/2404.02285) | 49.39 | 58.62 | 62.39 | 64.37 | 69.40 |
| [CoOp](https://arxiv.org/abs/2109.01134) | 47.63 | 49.88 | 54.05 | 60.32 | 68.43 |
| [CoCoOp](https://arxiv.org/abs/2203.05557) | 49.43 | 50.77 | 54.69 | 61.08 | 65.09 |
| [KgCoOp](https://arxiv.org/abs/2303.13283) | 52.46 | 54.78 | 58.35 | 60.78 | 60.95 |
| [ProGrad](https://arxiv.org/abs/2205.14865) | 54.97 | 56.27 | 63.28 | 68.87 | 70.33 |
| [BiomedCoOp](https://arxiv.org/abs/2411.15232) | 55.08 | 57.98 | 63.65 | 71.29 | 73.63 |
| [**vMFCoOp (Ours)**](https://doi.org/10.1609/aaai.v40i11.37839) | **57.25** | **58.88** | **68.29** | **72.07** | **75.45** |

### Base-to-Novel Generalization
| Method | Base Acc. | Novel Acc. | HM |
|---|:---:|:---:|:---:|
| [BiomedCLIP](https://arxiv.org/abs/2303.00915) | 45.64 | 64.66 | 53.51 |
| [CoCoOp](https://arxiv.org/abs/2203.05557) | 67.94 | 65.57 | 66.73 |
| [BiomedCoOp](https://arxiv.org/abs/2411.15232) | 73.26 | 71.91 | 72.58 |
| [**vMFCoOp (Ours)**](https://doi.org/10.1609/aaai.v40i11.37839) | **78.02** | **76.70** | **77.35** |

---

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/VinyehShaw/UniEqui.git
cd UniEqui

# Install dependencies and local packages
pip install -r requirements.txt
pip install -e Dassl.pytorch/
pip install -e .
```

### 2. Data Preparation
Follow [assets/DATASETS.md](assets/DATASETS.md) to download and extract dataset splits into the `data/` folder (e.g. `data/btmri/`, `data/covid/`, `data/ctkidney/`, etc.).

### 3. Training

#### Few-shot Classification
To train **vMFCoOp** on a dataset with $K$ shots (e.g., `btmri`, 16 shots):
```bash
bash scripts/vmfcoop/few_shot.sh data btmri 16
```

#### Base-to-Novel Generalization
To train on base classes and evaluate on novel classes:
```bash
bash scripts/vmfcoop/base2new.sh data btmri
```

### 4. Evaluation
To evaluate a trained checkpoint:
```bash
bash scripts/vmfcoop/eval_fewshot.sh data btmri 16
```

---

## Citation

```bibtex
@inproceedings{shao2026vmfcoop,
  title     = {vMFCoOp: Towards Equilibrium on a Unified Hyperspherical Manifold for Prompting Biomedical VLMs},
  author    = {Shao, Minye and Guo, Sihan and Li, Xinrun and Miao, Xingyu and Duan, Haoran and Long, Yang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {40},
  number    = {11},
  pages     = {8851--8859},
  year      = {2026},
  doi       = {10.1609/aaai.v40i11.37839}
}
```

<sub style="color: gray;">We follow <a href="https://github.com/HealthX-Lab/BiomedCoOp" style="color: gray;">BiomedCoOp</a> and <a href="https://github.com/KaiyangZhou/Dassl.pytorch" style="color: gray;">Dassl.pytorch</a>, and thank the authors for their open-source contributions.</sub>
