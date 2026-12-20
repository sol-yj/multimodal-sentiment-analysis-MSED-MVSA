# Multimodal Sentiment, Emotion, and Desire Analysis on MVSA & MSED

[简体中文](README.zh-CN.md) · [Data Preparation](data_process.ipynb) · [Model Training](training.ipynb) · [Visual Diagnostics](visualization.ipynb)

This PyTorch repository investigates cross-modal affective classification from paired social media imagery and text across two benchmarks: **MVSA (Single & Multiple)** and **MSED**.

To balance engineering throughput with interpretability, the pipeline decouples frozen convolutional feature extraction into serialized **HDF5** stores before sequence modeling. Architecturally, inspired by dual-semantic visual modeling ([Xu & Mao, 2017](#references)), the **MVSA** experiments dynamically weight environmental scene context (Places365) against object-level concepts (ImageNet) via per-image visual attention. Meanwhile, the **MSED** model jointly predicts *sentiment*, *emotion*, and *desire* by combining projected text and image representations in a shared latent space using a learned pair of global modality weights.

*Project Evolution:* Initiated in October 2025 with a first end-to-end prototype completed in January 2026, this repository reflects the late-2026 refactored release (`v1.0.0`) incorporating class-balanced loss weighting, dual-backbone Grad-CAM / token saliency attribution, and cross-split data forensics.

> **Why Macro-F1 Matters Under Class Imbalance:** On `MVSA-Multiple`, a naive majority-class classifier (always predicting *Positive*) achieves **66.47% accuracy** but only **26.62% Macro-F1** on the validation split. Incorporating inverse square-root class weighting and visual fusion reaches **66.18% accuracy** while nearly doubling **Macro-F1 to 53.00%**, exposing substantial gains on minority (*Neutral* and *Negative*) classes that raw accuracy obscures.

---

## 📊 Empirical Results

All metrics below are reproducible single-run results (`seed = 2026`). Checkpoints are selected strictly by peak validation/development **Sentiment Macro-F1**.

| Dataset | Task | Split | Samples | Selected Epoch | Accuracy | Macro-F1 |
|---|---|---|---:|---:|---:|---:|
| **MVSA-Single** | Sentiment | Validation | 452 | 10 | 66.81% | **57.92%** |
| **MVSA-Multiple** | Sentiment | Validation | 1,703 | 5 | 66.18% | **53.00%** |
| **MSED** | Sentiment | Test | 2,042 | 10 | 81.64% | **81.27%** |
| **MSED** | Emotion | Test | 2,042 | 10 | 77.03% | **74.51%** |
| **MSED** | Desire | Test | 2,042 | 10 | 75.12% | **70.34%** |

* **Evaluation Protocol:** `MVSA` uses a stratified `90/10` train–validation split after cross-modal label conflict filtering (with validation guiding early checkpoint selection). `MSED` uses the official `6,127 / 1,021 / 2,042` (`train / dev / test`) splits; the Epoch 10 checkpoint achieved **80.40%** dev Sentiment Macro-F1 and is evaluated once across all three test heads.

![Sentiment confusion matrices across MVSA validation splits and MSED test split](imgs/sentiment_confusion.png)

**Error Structure:** Ambiguous *Neutral* posts remain the primary bottleneck on `MVSA-Multiple` (155 of 441 neutral posts are correctly identified, while 252 drift toward the dominant *Positive* prior). Conversely, on `MSED`, joint multi-task supervision yields clean diagonal separation across all three affective dimensions:

![MSED multi-task test performance across Sentiment, Emotion, and Desire](imgs/msed_task_performance.png)

---

## 🧠 Architecture & Cross-Modal Mechanics

Both architectures encode text using 200-dimensional pre-trained **GloVe** embeddings fed into a **Bidirectional LSTM** with packed variable-length sequences (`pack_padded_sequence`) to prevent padding leakage. Visual backbones (`ResNet-50` and `VGG-16`) remain frozen during Stage-I HDF5 caching to eliminate redundant forward-pass I/O bottlenecks.

| Component | MVSA-Single & MVSA-Multiple | MSED Multi-Task Framework |
|---|---|---|
| **Visual Signals** | Places365 `ResNet-50` scene probabilities + ImageNet `VGG-16` object probabilities | ImageNet `ResNet-50` semantic class probabilities |
| **Fusion Mechanism** | Per-image visual attention dynamically balances scene vs. object branches prior to text concatenation | Global learnable softmax-gated weights combine projected text and visual embeddings in a shared latent space |
| **Prediction Heads** | 3-way sentiment classification | Parallel task heads for *Sentiment*, *Emotion*, and *Desire* |
| **Optimization** | Inverse square-root class weights $\big(w_c \propto n_c^{-1/2}\big)$, Adam, early stopping | Inverse-frequency class weights $\big(w_c \propto n_c^{-1}\big)$, AdamW, Cosine Annealing |

### 1. Visual Branch Attention & Token/Pixel Attribution (`MVSA`)

Note that `MVSA` attention weights govern the **intra-visual trade-off between scene context and object cues** rather than cross-modal token alignment. To audit individual predictions end-to-end, [`visualization.ipynb`](visualization.ipynb) pairs **Grad-CAM** spatial heatmaps across both CNN encoders with textual $\text{Gradient} \times \text{Input}$ token saliency scores:

![Scene vs. object visual attention distributions on MVSA validation splits](imgs/mvsa_attention_distribution.png)

![Grad-CAM visual heatmaps and Gradient x Input lexical attribution on MVSA-Single](imgs/mvsa_single_attribution.png)

### 2. Latent Manifold Geometry & Training Dynamics (`MSED` vs. `MVSA`)

Projecting `MSED` fused representations via **t-SNE** demonstrates well-separated topological clusters across train, dev, and test splits, while multi-task loss converges smoothly without late-epoch divergence—contrasting sharply with the post-peak validation Macro-F1 decay observed on smaller, noisier `MVSA` splits:

![t-SNE projection of MSED fused multimodal representations](imgs/msed_tsne.png)

![Training convergence and validation Macro-F1 trajectories](imgs/training_convergence.png)

---

## 🔍 Data Forensics & Next Experiments

Rather than treating benchmark datasets as clean ground truth, a separate audit of raw social media pairs and post-peak validation decay (`MVSA-Multiple` peaks at Epoch 5 before declining) surfaced three concrete data-centric bottlenecks. While the reported `MVSA` baselines above retain the standard row-level stratified split for comparability, our audit identified:

1. **Duplicate Pair Leakage in Public MVSA Copies:** Repeated image–text pairs appear across rows—occasionally carrying conflicting crowd-sourced annotations—under standard row-level stratified splitting.
2. **Lexical Collapse from Aggressive Sanitization:** Stripping URLs, mentions, emojis, and `#` formatting occasionally maps distinct short tweets onto identical post-cleaning token sequences, eroding fine-grained affective triggers.
3. **Corrupted Raw Assets:** Two unreadable image files in `MVSA-Multiple` required zero-tensor (black image) fallback placeholders during HDF5 serialization to preserve index alignment.

**Planned Ablations:**
* **Group-Aware Splitting:** Deduplicate and group identical image–text pairs *prior* to stratified splitting on `MVSA`, reporting group-isolated benchmarks alongside standard row-split baselines.
* **Non-Destructive Social Media Normalization:** Isolate CamelCase hashtag segmentation (e.g., `#BestDayEver` $\rightarrow$ `best day ever`) and semantic emoji retention against duplicate sample re-weighting.
* **Sample-Specific Modality Gating (`MSED`):** Benchmark the current global modality weights against an input-conditioned gating network that dynamically adjusts text vs. visual contributions per post.

---

## ⚙️ Reproducibility & Execution

The training logs record the following verified environment across all three datasets:

| Component | Version |
|---|---|
| Python | `3.12.3` |
| PyTorch | `2.9.1+cu130` |
| CUDA (PyTorch build) | `13.0` |
| NumPy | `2.1.3` |
| scikit-learn | `1.8.0` |
| h5py | `3.15.1` |

Install hardware-appropriate `torch` and `torchvision` builds first, followed by scientific and serialization dependencies:

```bash
python -m pip install jupyterlab ipykernel numpy pandas h5py pillow tqdm scikit-learn matplotlib seaborn
```

### Directory Layout & External Assets

Download [MVSA](https://mcrlab.net/research/mvsa-sentiment-analysis-on-multi-view-social-data/), [MSED](https://github.com/MSEDdataset/MSED), [GloVe 6B (200d)](https://github.com/stanfordnlp/GloVe), and [Places365 ResNet-50 weights](https://github.com/CSAILVision/places365), structured as follows:

```text
multimodal-sentiment-analysis-MSED-MVSA/
├── README.md
├── README.zh-CN.md
├── data_process.ipynb
├── training.ipynb
├── visualization.ipynb
├── data/                                # Required raw inputs
│   ├── MVSA_single/
│   │   ├── S_labelResultAll.txt
│   │   └── data/                        # Paired .jpg and .txt files
│   ├── MVSA_multiple/
│   │   ├── M_labelResultAll.txt
│   │   └── data/                        # Paired .jpg and .txt files
│   ├── MSED/
│   │   ├── train/                       # train.csv and images/
│   │   ├── dev/                         # dev.csv and images/
│   │   └── test/                        # test.csv and images/
│   └── glove.6B.200d.txt
├── imgs/                                # Generated empirical & diagnostic figures
├── process_documents/
│   ├── h5/                              # Generated by data_process.ipynb
│   │   ├── MSED_all.h5
│   │   ├── MSVA_single_4511.h5
│   │   └── MSVA_multiple_224_17024.h5
│   ├── weights/
│   │   ├── resnet50_places365.pth       # Required pretrained Places365 weights
│   │   ├── msed_multitask_model.pth     # Generated checkpoint
│   │   ├── msva_single_with_attention_model.pth
│   │   └── msva_multiple_with_attention_model.pth
│   └── msed_fused_features.npz          # Generated by training.ipynb
└── training_logs/                       # Generated training histories
    ├── msed_history.json
    ├── mvsa_single_history.json
    └── mvsa_multiple_history.json
```

**Required Inputs & Path Mapping:** Before running the notebooks, extract the three datasets and `glove.6B.200d.txt` under `data/`, and place the pretrained Places365 checkpoint under `process_documents/weights/`. Rename downloaded files where necessary to match the paths expected by the pipeline:

| Source | Default Downloaded Filename | Expected Local Path |
|---|---|---|
| MVSA-Single | `labelResultAll.txt` | `data/MVSA_single/S_labelResultAll.txt` |
| MVSA-Multiple | `labelResultAll.txt` | `data/MVSA_multiple/M_labelResultAll.txt` |
| Places365 ResNet-50 | `resnet50_places365.pth.tar` | `process_documents/weights/resnet50_places365.pth` |

*(Note: All HDF5 caches, trained model checkpoints, `.npz` embeddings, JSON histories, and diagnostic plots are generated automatically by the notebooks and do not need to be prepared in advance.)*

### Pipeline Order

Launch Jupyter in the repository root and execute top-to-bottom:

1. [**`data_process.ipynb`**](data_process.ipynb) — Aligns image–text stems recursively, resolves multi-annotator conflicts on `MVSA`, and caches frozen CNN visual distributions into `process_documents/h5/`.
2. [**`training.ipynb`**](training.ipynb) — Trains `MVSA` and `MSED` models, persists peak Macro-F1 checkpoints under `process_documents/weights/`, logs JSON histories to `training_logs/`, and exports `MSED` fused embeddings.
3. [**`visualization.ipynb`**](visualization.ipynb) — Verifies logged metrics and generates all confusion matrices, learning curves, attention distributions, and Grad-CAM / token saliency diagnostics in [`imgs/`](imgs/).

---

## 📚 References

* **Dual-Semantic Multimodal Architecture:** Xu, N., & Mao, W. (2017). *MultiSentiNet: A Deep Semantic Network for Multimodal Sentiment Analysis*. In Proceedings of the 2017 ACM on Conference on Information and Knowledge Management (CIKM '17), pp. 2399–2402.
* **Multimodal Contrastive & Transformer Context:** Dao, P. Q., Roantree, M., & Ngo, V. M. (2025). *An Enhanced Dual Transformer Contrastive Network for Multimodal Sentiment Analysis*. arXiv preprint arXiv:2510.23617.
* **Benchmark Datasets:**
  * *MVSA:* Niu, T., Zhu, S., Pang, L., & El Saddik, A. (2016). *Sentiment Analysis on Multi-View Social Data*. In MultiMedia Modeling (MMM), pp. 15–27.
  * *MSED:* Jia, A., He, Y., Zhang, Y., et al. (2022). *Beyond Emotion: A Multi-Modal Dataset for Human Desire Understanding*. In Proceedings of NAACL-HLT 2022, pp. 1512–1522.