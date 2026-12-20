# 基于 MVSA 与 MSED 的多模态情感、情绪及欲望联合分析

[English](README.md) · [数据预处理](data_process.ipynb) · [模型训练](training.ipynb) · [可视化诊断](visualization.ipynb)

本仓库基于 PyTorch 构建跨模态情感与多维情绪分类管线，在 **MVSA（Single 与 Multiple）** 及 **MSED** 两大图文配对社交媒体基准数据集上开展系统实验与可解释性诊断。

为兼顾训练吞吐效率与模型可解释性，管线将冻结卷积骨干的视觉特征提取解耦并序列化至 **HDF5** 存储，再接入序列建模。在架构设计上，受双语义视觉建模启发（[Xu & Mao, 2017](#参考文献)），**MVSA** 实验通过样本级视觉注意力动态权衡环境场景语义（Places365）与物体概念线索（ImageNet）；**MSED** 多任务模型则将文本与图像表征投影至共享隐空间，通过一组全局可学习的模态权重完成融合，并联合预测 **情感极性（Sentiment）**、**细粒度情绪（Emotion）** 与 **动机欲望（Desire）**。

*项目演进说明：* 本研究于 2025 年 10 月启动并于 2026 年 1 月完成首版端到端原型；当前仓库为 2026 年末重构开源的 `v1.0.0` 版本，系统引入了类别平衡损失加权、双骨干 Grad-CAM 与词级显著性归因以及跨划分数据取证分析。

> **类别不平衡下为何必须关注 Macro-F1：** 在 `MVSA-Multiple` 验证集上，始终预测多数类（*Positive*）的朴素基线即可获得 **66.47% 的准确率（Accuracy）**，但其 **Macro-F1 仅为 26.62%**。引入平方根倒数类别加权与视觉融合后，模型在保持 **66.18% 准确率** 的同时将 **Macro-F1 近乎翻倍提升至 53.00%**，真实揭示了单一准确率所掩盖的少数类（*Neutral* 与 *Negative*）识别增益。

---

## 📊 实证结果

以下所有指标均为固定随机种子（`seed = 2026`）下的单次可复现结果。模型检查点（Checkpoint）严格依据验证集/开发集上的峰值 **情感（Sentiment）Macro-F1** 进行选取。

| 数据集 | 预测任务 | 评估划分 | 样本量 | 选定轮次 (Epoch) | 准确率 (Accuracy) | 宏平均 F1 (Macro-F1) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **MVSA-Single** | Sentiment（情感） | Validation | 452 | 10 | 66.81% | **57.92%** |
| **MVSA-Multiple** | Sentiment（情感） | Validation | 1,703 | 5 | 66.18% | **53.00%** |
| **MSED** | Sentiment（情感） | Test | 2,042 | 10 | 81.64% | **81.27%** |
| **MSED** | Emotion（情绪） | Test | 2,042 | 10 | 77.03% | **74.51%** |
| **MSED** | Desire（欲望） | Test | 2,042 | 10 | 75.12% | **70.34%** |

* **评估协议说明：** `MVSA` 在剔除跨模态极端冲突标签后采用 `90/10` 分层训练–验证划分（由验证集指导早停与检查点选取）。`MSED` 严格遵循官方提供的 `6,127 / 1,021 / 2,042`（`train / dev / test`）标准划分；第 10 轮检查点在开发集上取得 **80.40%** 的情感 Macro-F1，随后在测试集的三个任务头上统一完成单次评估。

![MVSA 验证集与 MSED 测试集的情感分类混淆矩阵](imgs/sentiment_confusion.png)

**误差结构分析：** 语义模糊的 *Neutral（中性）* 帖子仍是 `MVSA-Multiple` 的主要识别瓶颈（441 条中性样本中正确识别 155 条，另有 252 条向占主导先验的 *Positive* 偏移）。相比之下，在 `MSED` 上，多任务联合监督信号使三个情感维度均呈现出清晰的对角线判别边界：

![MSED 测试集在情感、情绪与欲望三个子任务上的分类表现](imgs/msed_task_performance.png)

---

## 🧠 模型架构与跨模态机制

两套模型均采用 200 维预训练 **GloVe** 词向量初始化文本序列，并通过结合变长序列打包（`pack_padded_sequence`）的 **双向 LSTM（BiLSTM）** 编码上下文，彻底隔绝填充符（Padding）对句表征的干扰。视觉骨干网络（`ResNet-50` 与 `VGG-16`）在第一阶段 HDF5 预提取过程中保持参数冻结，以消除训练循环中冗余的图像前向计算与 I/O 瓶颈。

| 核心组件 | MVSA-Single & MVSA-Multiple | MSED 多任务联合框架 |
| --- | --- | --- |
| **视觉特征信号** | Places365 `ResNet-50` 场景概率分布 + ImageNet `VGG-16` 物体概率分布 | ImageNet `ResNet-50` 语义类别概率分布 |
| **跨模态融合机制** | 单图级视觉注意力动态权衡场景与物体双分支，随后与文本表征拼接 | 全局可学习的 Softmax 门控权重在共享隐空间中加权融合投影后的图文特征 |
| **预测输出头** | 3 分类情感极性预测 | 并行预测 *Sentiment*、*Emotion* 与 *Desire* 的独立分类头 |
| **优化与平衡策略** | 逆平方根类别权重 $\big(w_c \propto n_c^{-1/2}\big)$、Adam、早停机制 | 逆频次类别权重 $\big(w_c \propto n_c^{-1}\big)$、AdamW、余弦退火学习率调度 |

### 1. 视觉双分支注意力与词/像素级归因（`MVSA`）

需特别指出的是，`MVSA` 中的注意力权重刻画的是 **视觉分支内部“场景上下文”与“物体线索”之间的动态权衡**，而非跨模态词元对齐。为端到端审计单样本决策依据，[`visualization.ipynb`](visualization.ipynb) 将两路 CNN 编码器的 **Grad-CAM** 空间激活热力图与文本侧的 $\text{Gradient} \times \text{Input}$ 词元显著性得分进行了联合可视化：

![MVSA 验证集上的场景与物体注意力权重分布](imgs/mvsa_attention_distribution.png)

![MVSA-Single 样本的 Grad-CAM 视觉热力图与文本词元归因示例](imgs/mvsa_single_attribution.png)

### 2. 隐空间流形几何与收敛动力学（`MSED` vs. `MVSA`）

对 `MSED` 融合表征进行 **t-SNE** 降维投影可见，训练、开发与测试集样本在情感与情绪视角下均形成了拓扑边界清晰的聚类结构，且多任务损失平滑收敛、无后期发散迹象——这与样本量较小且标注噪声更高的 `MVSA` 在达峰后出现的验证集 Macro-F1 回落形成了鲜明对比：

![MSED 多模态融合表征的 t-SNE 流形投影](imgs/msed_tsne.png)

![各数据集训练收敛轨迹与验证集 Macro-F1 动态演化对比](imgs/training_convergence.png)

---

## 🔍 数据取证审计与后续消融计划

本工作并未将公开基准数据集简单视作绝对干净的真值（Ground Truth），而是针对原始社媒图文对及验证集达峰后的性能衰减现象（如 `MVSA-Multiple` 在第 5 轮达峰后回落）开展了独立的数据取证审计。尽管上文报告的 `MVSA` 基线为保持历史可比性仍沿用了标准的行级分层划分，但审计定位了三项核心数据侧瓶颈：

1. **公开 MVSA 副本中的跨划分重复样本泄露：** 在标准行级分层抽样下，原始数据集中存在重复出现的图文对分布于不同行中，且部分重复样本携带相互冲突的众包标注。
2. **激进文本清洗引发的词序列坍缩：** 批量剔除 URL、用户提及（`@mention`）、Emoji 表情与 `#` 标签符号后，部分原本语义相异的短推文会被映射为完全相同的词元序列，削弱了细粒度情绪触发线索。
3. **原始图像资产损坏：** `MVSA-Multiple` 中存在两张损坏无法解码的图像文件，在 HDF5 序列化阶段采用全零张量（纯黑占位图）回退填充以严格维持索引对齐。

**后续消融实验计划：**

* **分组感知防泄露划分（Group-Aware Splitting）：** 在分层抽样前先对 `MVSA` 中的重复图文对进行哈希去重与分组聚合，将分组隔离评估结果与传统行级划分基线并列报告。
* **非破坏性社媒文本规范化：** 独立测试驼峰式话题标签切分（如 `#BestDayEver` $\rightarrow$ `best day ever`）与情绪 Emoji 语义保留策略，并与重复样本重加权进行正交消融对比。
* **样本自适应模态门控（`MSED`）：** 将当前的全局共享模态权重与基于输入动态调节图文贡献比例的样本级门控网络（Sample-Specific Gating）进行基准对比。

---

## ⚙️ 环境配置与复现指南

训练日志记录的三个数据集统一验证运行环境如下：

| 核心组件 | 版本号 |
| --- | --- |
| Python | `3.12.3` |
| PyTorch | `2.9.1+cu130` |
| CUDA (PyTorch 构建版本) | `13.0` |
| NumPy | `2.1.3` |
| scikit-learn | `1.8.0` |
| h5py | `3.15.1` |

请先根据本地硬件安装匹配的 `torch` 与 `torchvision`，随后在同一环境中安装科学计算与序列化依赖：

```bash
python -m pip install jupyterlab ipykernel numpy pandas h5py pillow tqdm scikit-learn matplotlib seaborn
```

### 目录结构与外部资产准备

请下载 [MVSA](https://mcrlab.net/research/mvsa-sentiment-analysis-on-multi-view-social-data/)、[MSED](https://github.com/MSEDdataset/MSED)、[GloVe 6B (200d)](https://github.com/stanfordnlp/GloVe) 词向量以及 [Places365 ResNet-50 预训练权重](https://github.com/CSAILVision/places365)，并按如下目录树组织文件：

```text
multimodal-sentiment-analysis-MSED-MVSA/
├── README.md
├── README.zh-CN.md
├── data_process.ipynb
├── training.ipynb
├── visualization.ipynb
├── data/                                # 必需的原始输入数据
│   ├── MVSA_single/
│   │   ├── S_labelResultAll.txt
│   │   └── data/                        # 配对的 .jpg 与同名 .txt 文件
│   ├── MVSA_multiple/
│   │   ├── M_labelResultAll.txt
│   │   └── data/                        # 配对的 .jpg 与同名 .txt 文件
│   ├── MSED/
│   │   ├── train/                       # train.csv 及 images/ 目录
│   │   ├── dev/                         # dev.csv 及 images/ 目录
│   │   └── test/                        # test.csv 及 images/ 目录
│   └── glove.6B.200d.txt
├── imgs/                                # 自动生成的实证与诊断图表
├── process_documents/
│   ├── h5/                              # 由 data_process.ipynb 生成
│   │   ├── MSED_all.h5
│   │   ├── MSVA_single_4511.h5
│   │   └── MSVA_multiple_224_17024.h5
│   ├── weights/
│   │   ├── resnet50_places365.pth       # 必需的 Places365 预训练权重
│   │   ├── msed_multitask_model.pth     # 训练生成的模型检查点
│   │   ├── msva_single_with_attention_model.pth
│   │   └── msva_multiple_with_attention_model.pth
│   └── msed_fused_features.npz          # 由 training.ipynb 导出的融合特征
└── training_logs/                       # 自动记录的训练历史 JSON
    ├── msed_history.json
    ├── mvsa_single_history.json
    └── mvsa_multiple_history.json
```

**必需输入与文件名映射：** 运行 Notebook 前，请将三个数据集与解压后的 `glove.6B.200d.txt` 置于 `data/` 下，并将 Places365 预训练权重放入 `process_documents/weights/`。若下载的原始文件名如下表所示，请按流水线预期路径重命名：

| 数据/权重来源 | 默认下载文件名 | 流水线预期本地路径 |
| --- | --- | --- |
| MVSA-Single | `labelResultAll.txt` | `data/MVSA_single/S_labelResultAll.txt` |
| MVSA-Multiple | `labelResultAll.txt` | `data/MVSA_multiple/M_labelResultAll.txt` |
| Places365 ResNet-50 | `resnet50_places365.pth.tar` | `process_documents/weights/resnet50_places365.pth` |

*（注：所有 HDF5 特征缓存、训练所得的模型权重检查点、`.npz` 嵌入归档、JSON 训练日志及可视化图表均由脚本自动生成，无需提前准备。）*

### 运行顺序

在仓库根目录启动 Jupyter，按以下顺序自上而下依次执行：

1. [**`data_process.ipynb`**](data_process.ipynb) — 递归对齐同名图文文件，处理 `MVSA` 多标注者冲突规则，并将冻结 CNN 提取的视觉特征分布缓存至 `process_documents/h5/`。
2. [**`training.ipynb`**](training.ipynb) — 训练 `MVSA` 与 `MSED` 模型，保存验证集峰值 Macro-F1 检查点至 `process_documents/weights/`，向 `training_logs/` 写入训练日志并导出 `MSED` 融合表征。
3. [**`visualization.ipynb`**](visualization.ipynb) — 校验日志指标并在 [`imgs/`](imgs/) 目录下生成全部混淆矩阵、收敛曲线、注意力分布及 Grad-CAM / 词元显著性归因图谱。

---

## 📚 参考文献

* **双语义多模态架构：** Xu, N., & Mao, W. (2017). *MultiSentiNet: A Deep Semantic Network for Multimodal Sentiment Analysis*. In Proceedings of the 2017 ACM on Conference on Information and Knowledge Management (CIKM '17), pp. 2399–2402.
* **多模态对比学习与 Transformer 前沿背景：** Dao, P. Q., Roantree, M., & Ngo, V. M. (2025). *An Enhanced Dual Transformer Contrastive Network for Multimodal Sentiment Analysis*. arXiv preprint arXiv:2510.23617.
* **基准数据集：**
  * *MVSA:* Niu, T., Zhu, S., Pang, L., & El Saddik, A. (2016). *Sentiment Analysis on Multi-View Social Data*. In MultiMedia Modeling (MMM), pp. 15–27.
  * *MSED:* Jia, A., He, Y., Zhang, Y., et al. (2022). *Beyond Emotion: A Multi-Modal Dataset for Human Desire Understanding*. In Proceedings of NAACL-HLT 2022, pp. 1512–1522.