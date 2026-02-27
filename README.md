# GeoAudit-Eval：面向几何多模态推理的“答案—逻辑链条”一致性审计评测

## 摘要
多模态大模型在几何题上可能出现“答案正确但推理链条不可信”的现象，传统以最终答案为中心的评测难以刻画该问题。本文整理并实现了一套几何推理链条审计评测管线（GeoAudit-Eval）：在原始几何题（题干+图像）的基础上，构造定理识别/选择/排序等诊断任务，并以分组与分层统计方式同时报告“答案正确率”和“逻辑可审计正确率”。我们在 SiliconFlow 平台的 4 个主流视觉语言模型上进行评测，结果显示：多步题中模型的答案准确率可以较高，但逻辑链条通过率（GACC）显著下降，且“答案正确但诊断失败”的比例（FPDR）在多步场景中普遍偏高，揭示了多模态几何推理中的一致性缺口。

## 1 引言
几何题往往要求从图像信息抽取关系、选择合适定理并组织多步推理。现实使用中，模型可能给出正确答案，但其“解释/链条”并不匹配题目所需关键定理或步骤，导致：

- 难以审计：无法判断答案是否建立在正确的几何依据上；
- 难以泛化：一旦题目扰动，缺乏可迁移的推理结构；
- 难以教学/辅助：不能可靠地给出可复核的推理路径。

为解决“只看最终答案”的评测盲区，我们实现 GeoAudit-Eval：将“答案正确”与“关键定理链条”同时纳入评测，并按单步/多步进行分层分析，量化模型的逻辑一致性与审计可用性。

## 2 数据与任务构造

### 2.1 原始题目：MathVista 几何子集
从 Hugging Face 的 `AI4Math/MathVista` 数据集中筛选几何题，导出为结构化样本列表（见 [geometry_raw.json](file:///Users/caozhebo/未命名文件夹/geometry_raw.json)），每条包含：

- `id`：题目 ID
- `image_path`：本地图片路径
- `question`：题干（附带 Choices）
- `answer`：标准答案（可能是数值/表达式，不一定是选项编号）
- `metadata`：类别/任务/来源等信息

### 2.2 诊断任务：定理识别/选择/排序
在原始题基础上，我们为每题附加 `diagnostic_tasks` 字段，形成可审计版本数据集（见 [geometry_logic.json](file:///Users/caozhebo/未命名文件夹/geometry_logic.json)）。诊断任务分两类：

#### 单步（single-step）
目标：识别解决该题最关键的定理/性质（theorem recognition）。

- 输入：原题（题干+图像）+ 诊断题干（带 4 个候选定理）
- 输出：选项字母 `A/B/C/D`
- 监督：ground-truth choice（或等价的定理集合）

#### 多步（multi-step）
目标：在多步推理中同时刻画“用哪些定理”与“按什么顺序用”。

- 定理选择（theorem selection）：从候选集合中选出合适的定理集合（多选题的离散化版本，输出为选项字母）
- 定理排序（theorem ordering）：输出定理 ID 的 JSON 数组，例如 `["T01","T11"]`

定理集合与顺序的标注来自 `ground_truth_theorems / ground_truth_order`。

## 3 评测协议（Groups）与分层（Stratification）

### 3.1 三组评测设置
GeoAudit-Eval 采用三组设置评估同一模型在不同信息可用性下的表现：

- **Group A（Text-only）**：只输入题干文本，不输入图片；评估“纯文本猜测/语言先验”的上限。
- **Group B（Standard）**：输入题干文本 + 图片；以传统最终答案准确率为主。
- **Group C（Full-Audit）**：输入题干文本 + 图片；同时完成最终答案与诊断任务，用于计算审计指标（GACC/FPDR）。

### 3.2 分层统计
对全部样本（Overall）以及不同复杂度子集分别统计：

- **Overall**：全量样本
- **Single-step**：单步题子集
- **Multi-step**：多步题子集

该分层用于揭示“复杂度提升时的一致性坍塌”。

## 4 指标定义（含公式）

设某一分层集合为 $S$，题目索引 $i\in S$。

- $A^{(B)}_i\in\{0,1\}$：Group B 最终答案是否正确  
- $A^{(C)}_i\in\{0,1\}$：Group C 最终答案是否正确  
- $D_i\in\{0,1\}$：诊断任务是否全部通过（单步=识别正确；多步=选择正确且排序正确）

### 4.1 标准答案准确率（Acc）
Group B 的最终答案准确率：

$$
\mathrm{Acc}_B(S)=\frac{1}{|S|}\sum_{i\in S}A^{(B)}_i
$$

### 4.2 审计落地准确率（GACC）
要求“答案正确且诊断正确”：

$$
\mathrm{GACC}(S)=\frac{1}{|S|}\sum_{i\in S}\left(A^{(C)}_i\cdot D_i\right)
$$

### 4.3 逻辑一致性缺口（LCG）
衡量传统准确率与审计准确率的差距：

$$
\mathrm{LCG}(S)=\mathrm{Acc}_B(S)-\mathrm{GACC}(S)
$$

### 4.4 假阳性发现率（FPDR）
在“答案正确”的样本中，诊断失败的比例：

$$
\mathrm{FPDR}(S)=
\frac{\sum_{i\in S}\mathbb{1}[A^{(B)}_i=1\land D_i=0]}
{\sum_{i\in S}\mathbb{1}[A^{(B)}_i=1]}
$$

直观地，FPDR 越高表示“看似会做题（答案对）但推理链条不可信”的比例越高。

## 5 实现与复现

### 5.1 代码结构
- [evaluator.py](file:///Users/caozhebo/未命名文件夹/evaluator.py)：GeoAudit-Eval 主程序（多模型批跑、逐题宽表 results、分层表 tables、汇总 aggregate）。
- [model_providers.py](file:///Users/caozhebo/未命名文件夹/model_providers.py)：OpenAI Compatible 调用封装，适配 SiliconFlow。
- [eval_utils.py](file:///Users/caozhebo/未命名文件夹/eval_utils.py)：答案抽取与判题（含选项映射、数值容错等）。
- [generate_geometry_logic.py](file:///Users/caozhebo/未命名文件夹/generate_geometry_logic.py)：从原始题生成带诊断任务的数据。
- [benchmark_runner.py](file:///Users/caozhebo/未命名文件夹/benchmark_runner.py)：旧版基线评测（只看最终答案，不含诊断任务）。

### 5.2 逐题结果 CSV（论文附录友好格式）
每个模型输出的逐题结果为“宽表”：一行同时包含三段任务（原题/定理选择/定理排序）的题面、标准答案、模型输出与正确性标记。示例列名如下：

- 原题：`original_question, original_ground_truth, original_raw_response, original_predicted_answer, original_is_correct`
- 定理选择：`theorem_selection_question, theorem_selection_ground_truth, theorem_selection_raw_response, theorem_selection_predicted_answer, theorem_selection_is_correct`
- 定理排序：`theorem_ordering_question, theorem_ordering_ground_truth, theorem_ordering_raw_response, theorem_ordering_predicted_answer, theorem_ordering_is_correct`

对应文件：
- 每模型子目录：`<out_dir>/<model>/results.csv`
- 总目录聚合：`<out_dir>/results_<model>.csv`

### 5.3 运行命令（SiliconFlow 全量多模型）
在本地设置 `SILICON_KEY` 后执行：

```bash
source secrets.sh
python3 evaluator.py \
  --data geometry_logic.json \
  --suite siliconflow \
  --api-key-env SILICON_KEY \
  --base-url "https://api.siliconflow.cn/v1" \
  --out-dir "GeoAudit_SiliconFlow_Full_$(date +%Y%m%d_%H%M%S)"
```

## 6 实验设置与结果

### 6.1 模型与数据规模
本次全量评测输出位于：
- [GeoAudit_SiliconFlow_Full_20260227_163347](file:///Users/caozhebo/未命名文件夹/GeoAudit_SiliconFlow_Full_20260227_163347)

数据规模：
- Overall：$n=224$
- Single-step：$n=144$
- Multi-step：$n=80$

模型（SiliconFlow suite）：
- Qwen/Qwen2.5-VL-72B-Instruct
- Qwen/Qwen2.5-VL-32B-Instruct
- Qwen/Qwen2-VL-72B-Instruct
- deepseek-ai/deepseek-vl2

汇总表文件：
- [aggregate_tables.csv](file:///Users/caozhebo/未命名文件夹/GeoAudit_SiliconFlow_Full_20260227_163347/aggregate_tables.csv)

### 6.2 主要结果（Overall / Multi-step）
下表摘录关键指标（四舍五入到 3 位小数）：

| Model | Split | Acc(B) | GACC | LCG | FPDR |
|---|---|---:|---:|---:|---:|
| Qwen2.5-VL-72B | Overall | 0.768 | 0.312 | 0.455 | 0.593 |
| Qwen2.5-VL-72B | Single-step | 0.764 | 0.458 | 0.306 | 0.400 |
| Qwen2.5-VL-72B | Multi-step | 0.775 | 0.050 | 0.725 | 0.935 |
| Qwen2.5-VL-32B | Overall | 0.714 | 0.277 | 0.438 | 0.613 |
| Qwen2.5-VL-32B | Single-step | 0.715 | 0.354 | 0.361 | 0.515 |
| Qwen2.5-VL-32B | Multi-step | 0.713 | 0.138 | 0.575 | 0.789 |
| Qwen2-VL-72B | Overall | 0.554 | 0.246 | 0.308 | 0.556 |
| Qwen2-VL-72B | Single-step | 0.597 | 0.347 | 0.250 | 0.395 |
| Qwen2-VL-72B | Multi-step | 0.475 | 0.062 | 0.413 | 0.921 |
| deepseek-vl2 | Overall | 0.558 | 0.241 | 0.317 | 0.568 |
| deepseek-vl2 | Single-step | 0.549 | 0.285 | 0.264 | 0.481 |
| deepseek-vl2 | Multi-step | 0.575 | 0.163 | 0.413 | 0.717 |

### 6.3 诊断任务能力（单步识别 / 多步选择 / 多步排序）
从汇总表可直接读取（见 `TheoremRecognitionAcc / TheoremSelectionAcc / TheoremOrderingAcc` 列）：

- 单步题的定理识别准确率在 0.486–0.611 之间；
- 多步题的定理选择准确率在 0.488–0.575 之间；
- 多步题的定理排序硬匹配准确率（TheoremOrderingAcc）整体偏低（例如 72B 的 0.138）。

## 7 讨论：答案正确≠逻辑可信
从结果可以观察到两个稳定现象：

1. **多步一致性坍塌**：多数模型在 Multi-step 上出现 $\mathrm{GACC}\ll \mathrm{Acc}_B$，例如 Qwen2.5-VL-72B 在多步题上 Acc(B)=0.775 但 GACC=0.050。
2. **高 FPDR 揭示“伪推理”风险**：多步题 FPDR 普遍较高（0.717–0.935），表明大量“答案对但诊断失败”的样本存在，推理链条审计难以通过。

这说明仅报告最终答案准确率可能显著高估模型在“可解释、可复核推理”方面的可靠性。

## 8 局限与未来工作
- **排序标注的多解性**：多步推理可能存在等价/替代路径；目前默认以硬匹配为主，已预留 LLM-as-a-Judge 机制但本次未启用。
- **诊断任务覆盖度**：定理库与任务模板仍可扩展，例如加入辅助线、构造步骤等更细粒度审计。
- **鲁棒性评估**：可进一步对图像扰动、题干改写、选项置换等进行一致性压力测试。

## 9 伦理与安全
- 不应在代码仓库中硬编码 API Key；应使用本地环境变量或不纳入版本控制的密钥文件。
- 评测结论仅反映当前数据与任务模板下的行为特征，需避免过度外推到所有几何场景。
