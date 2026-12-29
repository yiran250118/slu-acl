# 基于单一冻结大语言模型的互补输出分解：面向联合多意图口语理解（中文翻译版）

> **英文原标题**：*Complementary Output Factorizations on a Single Frozen LLM for Joint Multi-Intent Spoken Language Understanding*
> **目标会议 / Track**：ACL 2026（Machine Learning for NLP）
> **对应英文源稿**：[main.tex](file:///d:/code/skh-model1/课题/multi-intent-slu/paper/paper2_comppoe_slu/main.tex) 与 [appendix.tex](file:///d:/code/skh-model1/课题/multi-intent-slu/paper/paper2_comppoe_slu/appendix.tex)

---

## 摘要（Abstract）

口语对话助手经常需要理解在单句中同时包含多个用户请求与细粒度实体槽位的复杂话语。现有的多意图口语理解（SLU）系统明显分化为两种范式：并行判别式标注器在熟悉句式上词对齐精准，但在表述发生分布偏移时性能大幅下降；而自回归大语言模型解析器对新颖表述的泛化能力强得多，却容易在复杂话轮上过早停止生成，并偶尔输出格式非法的结构。为了在不使显存翻倍的前提下弥合这一鸿沟，我们提出了 **CompPoE**，在单个冻结的 7B–8B 语言模型上挂载两个相互隔离的秩 16（rank-16）LoRA 适配器：一个并行双读回声（Two-Read Echo）BIO-CRF 标注器，以及一个按需由字节级自动机兜底的自回归槽位优先（slots-first）JSON 解析器。当两视图意见不一致时，无参数的边际专家乘积（Margin Product-of-Experts，Margin PoE）负责在二者间仲裁，并在表述偏移场景下可选地结合盲子集共识验证（blind subset consensus verification）。在 Llama-3.1-8B 和 Qwen2.5-7B 上，将这两种异构输出分解配对能够显著降低错误相关性（大幅低于同等参数容量的同构集成），并在 NLU++ 全部五折上高出同构集成 1.36 个百分点、在 MixSNIPS Dev 上高出 1.59 个百分点、在 BlendSNIPS 上最高高出 2.67 个百分点。总体而言，CompPoE 相比更强的单一视图在五折 NLU++ 上将联合准确率提升 2.7 个百分点，在 MixSNIPS 上提升 2.5 至 3.0 个百分点，同时在三意图 BlendATIS 偏移测试中最高挽回 18.9 个百分点。我们进一步分解了多样性转化为净收益的条件，证明了二元分歧下线性池化与对数几率池化（log-odds pooling）之间的精确等价与饱和条件，并刻画了子集验证在何种区间内能够最小化偏移遗憾（shift regret）。

---

## 1 引言（Introduction）

> **图 1（Figure 1）说明**：任务示例与双分解互补性。(a) 包含重复提及“la”的多意图查询示例。(b) 在同一个冻结 LLM 上，并行标注避免了三意图和空意图话轮上的序列过早停止，而自回归解析擅长联合槽位–意图跨度建模；CompPoE 通过 Margin PoE 与可选子集共识将二者融合。

口语对话助手在日常交互中经常遇到将多个请求打包在同一句话中的表达，例如图 1a 中的 *“list airports in la and list la”*（列出洛杉矶的机场并列出洛杉矶）。联合多意图口语理解（SLU）必须同时识别句子中的所有目标意图，并为每个实体标注精确的词跨度（Qin et al., 2020; Casanueva et al., 2022）。由于遗漏任一意图或偏移单个槽位边界都可能触发错误的下游操作，该任务主要以句子级整体准确率（Overall Accuracy，OA）作为核心指标，要求意图集合与所有词槽位同时完全匹配。

当前的多意图 SLU 系统清晰地分为两类具有相反失效模式的家族。并行判别式编码器同步预测每个词的标签与全部意图，在熟悉的训练模式上准确率很高（Qin et al., 2020, 2021; Pham et al., 2023; Zhang et al., 2025），但当用户表述发生分布外（OOD）偏移时，准确率会骤降 30 到 50 个百分点（Yoon et al., 2024）。相比之下，自回归语言模型解析器对新颖表述与嵌套跨度的泛化能力显著更强（Song et al., 2024; Yin et al., 2025a; Li and Zhu, 2026），但从左到右逐词生成的特性使其在三意图混合句中容易过早停止、在空意图话轮上过度预测，或生成结构非法的槽位跨度。

这种架构分化引出了结构化预测中一个更具普适性的机器学习问题：当预训练权重和适配器参数预算固定在单个冻结语言模型上时，将两种异构输出分解配对能否产生真正互补的错误？以及这种多样性究竟在什么条件下能转化为更高的准确率？我们证明，在完全相同的冻结主干之上组合并行序列标注与自回归 JSON 解析，比容量对齐的同构集成更大幅度地降低了错误一致性，同时将总推理显存保持在单个 7B–8B 模型的水平。

我们通过 CompPoE 在 Llama-3.1-8B 和 Qwen2.5-7B 上使用两个相互隔离的秩 16 LoRA 适配器（仅需约 1% 可训练参数和 17.9 GiB 推理显存）实例化并系统分析了这一设计：

1. **单一冻结 LLM 上的双输出视图**：View D 将双读回声重复机制（Two-Read Echo，Springer et al., 2025）适配到具有精确联合似然的并行 BIO-CRF 标注器；View G 生成规范的槽位优先 JSON，并仅在贪心输出非法时调用字节级自动机，从而与合法 BIO 标签序列建立一一对应（双射）。
2. **收益分解与池化理论分析**：精确的“挽救–推翻–重组”分解解释了为何互补性在 NLU++ 和 MixSNIPS 上带来显著净收益，而在 MixATIS 上需要依靠跨视图重组才能转正。我们还证明，候选归一化线性池化与 Margin PoE 在数学上完全等价，而未归一化线性池化在显式边际分离界下必然退化为置信度选择。
3. **多场景评估与表述偏移验证**：在五折 62 类对话行为的 NLU++、MixSNIPS、MixATIS、未见双子句保留集以及 BlendX 表述偏移混合集上，Margin PoE 在 NLU++ 的每一折和每一个意图数量分桶以及 MixSNIPS 上均提升了准确率，并超越了同容量同构集成。在表述偏移场景下，可选的盲子集共识验证能以最低的最坏情况偏移遗憾找回被遗漏的意图。

---

## 2 相关工作（Related Work）

**联合多意图口语理解（Joint Multi-Intent SLU）。** 在单意图联合模型的基础上（Goo et al., 2018; Qin et al., 2019），基于编码器的多意图系统在 MixATIS 和 MixSNIPS（Hemphill et al., 1990; Coucke et al., 2018）上采用了自适应图网络（Qin et al., 2020, 2021; Xing and Tsang, 2022; Duan et al., 2026）、显式槽位意图映射（Cai et al., 2022; Chen et al., 2022）、协同注意力（Pham et al., 2023; Yin et al., 2024; Zhang et al., 2025）、子句切分（Huang et al., 2022; Jiang et al., 2023）或双向 LLM 意图编码器（Yin et al., 2025b）。生成式 LLM 解析器（Song et al., 2024; Wang et al., 2025; Yin et al., 2025a; Li and Zhu, 2026）在词汇泛化方面表现更佳，但仍易受到序列漏报和标签抑制的影响（Yoon et al., 2024; Ma et al., 2025）。

**双向适配、约束解码与集成融合（Bidirectional Adaptation, Constrained Decoding, and Ensemble Fusion）。** Echo Embeddings（Springer et al., 2025）无需破坏因果注意力掩码（BehnamGhader et al., 2024）即可在因果 LLM 中恢复双向上下文。与全程开启的语法约束解码（Willard and Louf, 2023; Dong et al., 2024）不同，我们的惰性前缀自动机仅在语法解析出错时触发（MixSNIPS 1.2%、NLU++ 2.9%、MixATIS 9.7–11.0%）。经典集成理论指出错误多样性（如 Cohen's $\kappa$ 与双错率）与个体准确率之间存在非平凡的交互（Kuncheva and Whitaker, 2003），而概率组合理论对比了线性意见池与对数意见池（Genest and Zidek, 1986; Hinton, 2002）。我们将这些原则与概率校准（Guo et al., 2017）和判别式重排（Holtzman et al., 2021; Min et al., 2022）结合，研究单一冻结 LLM 上的双分解互补性，并证明在不可比概率空间下联系线性池化、置信度选择与对数几率池化的精确等价与饱和分离条件。

---

## 3 方法：单主干 CompPoE（Method: Single-Backbone CompPoE）

> **图 2（Figure 2）说明**：CompPoE 在三意图 BlendATIS 查询上的架构总览（示例经过简写，完整话语见附录 C）。(a–b) 单个冻结 LLM（Llama-3.1-8B 或 Qwen2.5-7B，17.9 GiB bf16）承载两个相互隔离的秩 16 适配器：View D（双读回声 BIO-CRF）和 View G（槽位优先 JSON）。(c) 惰性字节级自动机保证语法合法且词对齐的槽位跨度；View D 预测出全部三个意图，而 View G 漏掉了 `quantity`。(d) 两视图一致时立即退出；一般分歧由无参数 Margin PoE 仲裁，表述偏移下的真子集分歧（$I_G \subsetneq I_D$）则可选调用盲精确 $|I_D|$ 共识验证或更快的 Prefix-KV 打分，未通过共识时回退到 PoE。

### 3.1 单主干双适配器隔离（Single-Backbone Dual-Adapter Isolation）

给定包含 $N$ 个词的话语 $x = (w_1, \dots, w_N)$、意图集合 $\mathcal{I}$ 以及定义 $2|\mathcal{T}|+1$ 个合法 BIO 标签 $\mathcal{S}$ 的槽位类型集 $\mathcal{T}$，联合多意图 SLU 需预测 $y = (I, S)$，其中 $I \subseteq \mathcal{I}$ 且 $S \in \mathcal{S}^N$。CompPoE（图 2）以 bfloat16 冻结预训练 LLM 权重 $W_0$，并在全部注意力与 MLP 投影层上挂载两个相互隔离的秩 16 LoRA 适配器（Hu et al., 2022）——LoRA-D 与 LoRA-G，在 Llama 上共 83.9M 参数、在 Qwen2.5 上共 80.7M 参数，外加 0.36–0.70M 的 BIO-CRF 输出头。在单模型显存（17.9 GiB）内切换 PEFT 适配器仅需 21.6 ms，同时保护 View G 免受跨任务梯度干扰（见 5.1 节）。

### 3.2 View D：双读回声 BIO-CRF 标注器（Two-Read Echo BIO-CRF Tagger）

为了在不修改预训练因果注意力掩码的前提下提供双向上下文（Springer et al., 2025），View D 将话语重复输入两遍，中间插入按确定性哈希轮转的意图列表（我们在 5.1 节中也做了移除该列表的消融实验），使第二遍阅读（Read 2）中的每个词元都能注意到第一遍阅读（Read 1）的完整句子。令 $\mathbf{h}_i^{(2)} \in \mathbb{R}^d$ 表示词 $w_i$ 在 Read 2 中末尾子词的隐状态，$\bar{\mathbf{h}} = \frac{1}{N}\sum_{i=1}^N \mathbf{h}_i^{(2)}$ 为平均池化表示。线性头将 $\bar{\mathbf{h}}$ 映射为各意图的对数几率 $z_c$，并将 $\mathbf{h}_i^{(2)}$ 映射为 BIO 标签发射分数。基于并行分解 $P_D(I, S \mid x) = P_D(S \mid x)\prod_{c \in \mathcal{I}} p_D(I_c \mid x)$，View D 可给出精确归一化的对数概率：

$$\ell_D(S \mid x) = \operatorname{score}_{\text{CRF}}(S; x) - \log Z(x), \quad \ell_D(I \mid x) = \sum_{c \in \mathcal{I}} \log p_D(I_c \mid x) \qquad (1)$$

其中当 $c \in I$ 时 $p_D(I_c \mid x) = \sigma(z_c)$，否则为 $1 - \sigma(z_c)$；带 BIO 掩码的线性链条件随机场（Lafferty et al., 2001）强制保证合法标签转移。训练阶段在不使用任何数据增强的情况下最小化精确联合负对数似然 $-\ell_D(S^\star \mid x) - \ell_D(I^\star \mid x)$。推理时，$S_D$ 通过 BIO 维特比算法解码，$I_D = \{c : \sigma(z_c) > 0.5\}$（MixATIS/MixSNIPS 允许回退到 top-1，NLU++ 允许空集）。

### 3.3 View G：槽位优先惰性约束 JSON 解析器（Slots-First Lazy-Constrained JSON Parser）

View G 通过规范的槽位优先 JSON 以自回归方式建模跨度与意图之间的依赖：`"slots"` 按从左到右顺序列出互不重叠的 `[text, occ, entity, role]` 四元组（从 1 开始计数的出现序号 `occ` 用于消歧像“la”这样的重复提及），随后输出按字母排序的 `"intents"`。高速批量贪心解码会直接接受语法合法的输出（MixSNIPS 98.8%、NLU++ 97.1%、MixATIS 89.0–90.3%）；仅当输出格式非法时，才启用字节级前缀自动机重新解码，严格强制词对齐子串、合法出现序号、跨度互不重叠、合法标签体系以及有限步终止（附录 A）。这在固定分词下建立了规范槽位序列化与合法 BIO 序列之间的一一双射。

### 3.4 跨分解仲裁与子集共识验证（Cross-Factorization Reconciliation and Subset Consensus）

槽位（$u \in \{S_D, S_G\}$）与意图（$u \in \{I_D, I_G\}$）共用同一套解耦仲裁协议：

**快速退出与等权 Margin PoE。** 当两视图一致（$u_D = u_G$）时直接退出，交叉打分开销为零。意见分歧时，View D 通过式 (1) 闭式计算 $\ell_D(u_G \mid x)$，View G 执行一次批量教师强制前向传播——槽位直接打分 $\ell_G(S \mid x)$，意图则计算基于两套槽位平均的对数似然 $\ell_G(I \mid x) = \frac{1}{2}[\log P_G(I \mid x, S_D) + \log P_G(I \mid x, S_G)]$。等权专家乘积（Hinton, 2002）选择：

$$\hat{u}_{\text{PoE}} = \arg\max_{u \in \{u_D, u_G\}} \big[\ell_D(u \mid x) + \ell_G(u \mid x)\big] \qquad (2)$$

这等价于当且仅当 $\Delta_D = \ell_D(u_D) - \ell_D(u_G) > \Delta_G = \ell_G(u_G) - \ell_G(u_D)$ 时选择 $u_D$。

**命题 1（等价性与饱和条件）。** View D（伯努利/CRF）与 View G（词元序列概率）位于不可比的概率空间。记专家 $e$ 的自身得分为 $A_e = \exp \ell_e(u_e)$，其在候选对 $\{u_D, u_G\}$ 上的配对总质量为 $Z_e^{\text{pair}} = \exp \ell_e(u_D) + \exp \ell_e(u_G)$，完全平局时默认选 View G。

- **(1) 候选归一化线性池化** 定义 $q_e(u_D) = \exp \ell_e(u_D) / Z_e^{\text{pair}} = \sigma(\ell_e(u_D) - \ell_e(u_G))$。在等权二元分歧上，它选择 $u_D$ 当且仅当：
  $$\tfrac{1}{2}[q_D(u_D) + q_G(u_D)] > \tfrac{1}{2} \iff \sigma(\Delta_D) > \sigma(\Delta_G) \iff \Delta_D > \Delta_G \qquad (3)$$
  这与等权 Margin PoE（式 2）**数学上完全等价**，自动消去了 $Z_D^{\text{pair}}$ 与 $Z_G^{\text{pair}}$（注：该等价性特指等权二元分歧，一般不适用于 $\lambda \neq 1$ 或 $\ge 3$ 个候选的情形）。

- **(2) 未归一化线性池化** 最大化 $\frac{1}{2}[\exp \ell_D(u) + \exp \ell_G(u)]$，它选择 $u_D$ 当且仅当：
  $$Z_D^{\text{pair}} \tanh(\Delta_D / 2) > Z_G^{\text{pair}} \tanh(\Delta_G / 2) \iff A_D(1 - e^{-\Delta_D}) > A_G(1 - e^{-\Delta_G}) \qquad (4)$$
  只要双方边际都较尖锐（$\Delta_D, \Delta_G \ge m > 0$）且 $\max(A_D, A_G)/\min(A_D, A_G) > (1 - e^{-m})^{-1}$（在 $m=4$ 时仅需 $>1.019$，即 1.9% 的差距），因子 $(1 - e^{-\Delta_e}) \in [1 - e^{-m}, 1)$ 就无法逆转 $A_D$ 与 $A_G$ 的大小关系，因而式 (4) 必然与基于置信度的选择（$\arg\max_e A_e$）一致。在我们归档的 14 组交叉打分分歧测试中（表 8），该充分条件覆盖了 587/1,821（32.2%）的全部纠纷与 587/672（87.4%）的尖锐（$\Delta \ge 4$）纠纷，一致率达到 **100.0%**；其余落在界外的尖锐纠纷也有 82/85（96.5%）保持一致（见 5.1 节）。

**可选盲子集共识验证（Optional Blind Subset Consensus Verification）。** 在 OOD 表述偏移下，View G 在 $K=3$ 话语上经常过早停止，形成真子集 $I_G \subsetneq I_D$；此时闭合括号 `]` 的极高置信度会虚高 $\Delta_G$，进而在式 (2) 中压倒 View D。相反，若在真子集情形下无条件接受 View D（Subset Always-D），则会在域内和密集对话中放大 View D 的误报。作为一种无需阈值的折中方案，CompPoE (Full) 在 $I_G \subsetneq I_D$ 时可选执行盲精确 $|I_D|$ 共识验证：固定 $S_G$，让 View G 在意图数组前缀自动机约束下（仅允许合法标签、不可重复、且在输出满 $|I_D|$ 个标签前禁止闭合括号；附录 A）重新解码得到 $I_G^{(|I_D|)}$，仅当两者完全一致时采纳 $I_D$，否则回退至 $\hat{I}_{\text{PoE}}$：

$$\hat{I} = \begin{cases} I_D & \text{if } I_G \subsetneq I_D \text{ and } I_G^{(|I_D|)} = I_D, \\ \hat{I}_{\text{PoE}} & \text{otherwise.} \end{cases} \qquad (5)$$

更快的 **Prefix-KV** 变体则固定 $S_G$ 与 $I_G$，在一次共享前缀 KV 缓存前向传播中并行打分所有未出现候选意图（单次触发加速 4.3–4.6 倍）。

---

## 4 实验（Experiments）

### 4.1 基准数据集与基线（Benchmarks and Baselines）

我们在 Llama-3.1-8B-Instruct 与 Qwen2.5-7B-Instruct 两个主干上，采用完全统一且无数据增强的 Two-Read Echo BIO-CRF 配置，在四种场景下展开评估（划分细节与协议见附录 A）：

1. **NLU++**（Casanueva et al., 2022）：真实的 62 意图银行/酒店对话基准，包含空意图（$K=0$）话轮，采用 5 折交叉验证汇总的样本外评估（$n=3,077$ 条词对齐话轮）；
2. **MixSNIPS 与 MixATIS**（Qin et al., 2020; Yin et al., 2025a）：汇报整体准确率（OA）、槽位 F1（SF1）和意图准确率（IA）；
3. **未见双子句保留集（Unseen Two-Clause Holdouts）**：将与训练集完全不相交的单意图测试子句两两配对（SNIPS $n=333$，ATIS $n=210$；Chen et al., 2019），用于联合槽位+意图的 OOD 评测；
4. **BlendX**（Yoon et al., 2024）：面向表述偏移的多意图混合评测，覆盖全部（All）、零重叠（Zero-Overlap，ZO）及词表内 $K=3$ 子集（仅含意图标签，无标准槽位）。

对比基线包括已发表的编码器与全参微调 LLM、RoBERTa-base（Liu et al., 2019）、容量对齐的 ECLM-8B（$r=32$ LoRA；Yin et al., 2025a）、仅生成器重排（Rerank-G）、置信度选择（Self-Conf）、验证集校准 PoE（Dev-Cal）、线性概率池化（Linear Pooling/MoE）、同构双模型集成（$2\times$D、$2\times$G）以及共享 $r=32$ LoRA。显著性采用精确双侧 McNemar 检验（McNemar, 1947）；多样性指标包括 Cohen's $\kappa$（Cohen, 1960）、Oracle 并集上限与双错率。

### 4.2 NLU++ 真实多意图对话表现

**表 1：NLU++ 真实多意图对话结果（5 折 CV，$n=3,077$，$\uparrow$）**

| 系统（$n=3,077$） | OA | SF1 | IA | 多意图 OA (Mul) | 空话轮 IA ($K=0$) | $\kappa\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| RoBERTa-base | 69.97 | 83.95 | 78.13 | 65.79 | 91.69 | -- |
| ECLM-8B ($r=32$) | 70.75 | **85.06** | 78.65 | 66.93 | 93.35 | -- |
| *Llama-3.1-8B（统一 BIO-CRF）* | | | | | | |
| View D (Echo BIO-CRF) | 65.06 | 80.84 | 74.94 | 60.37 | 91.97 | .530 |
| View G (JSON) | 69.87 | 84.43 | 77.90 | 66.34 | 90.03 | .530 |
| Forced-$\|I_D\|$ | 63.86 | **84.78** | 71.14 | 58.68 | 91.97 | .530 |
| Linear Pooling (MoE) | 72.41 | 84.38 | **81.02** | 68.92 | **94.18** | .530 |
| CompPoE (Margin PoE) | **72.60** | **84.78** | **81.02** | **69.32** | **94.18** | .530 |
| CompPoE (+常开验证) | 72.18 | **84.78** | 80.53 | 68.82 | **94.18** | .530 |
| *Qwen2.5-7B（统一 BIO-CRF）* | | | | | | |
| View D (Echo BIO-CRF) | 65.49 | 79.59 | 75.53 | 61.21 | 93.07 | .511 |
| View G (JSON) | 68.70 | **84.84** | 76.28 | 64.64 | 88.64 | .511 |
| Linear Pooling (MoE) | 70.82 | 84.28 | 79.30 | 66.73 | **93.91** | .511 |
| CompPoE (Margin PoE) | **71.37** | 84.64 | **79.53** | **67.53** | 93.63 | .511 |
| CompPoE (+常开验证) | 71.21 | 84.64 | 79.36 | 67.28 | 93.63 | .511 |

在真实的 62 类对话行为基准 NLU++ 上（表 1），View D 与 View G 展现出极强的预测互补性：两视图一致性中等（$\kappa \approx 0.51\text{–}0.53$），Oracle 并集高达 77.8–77.9%，双错率仅 22.1–22.2%。利用 Margin PoE 融合后，Llama-3.1-8B 的联合准确率相比更强的 View G 提升 2.73 个百分点至 72.60%（捕获了 34.4% 的 Oracle 提升空间，$p \le 2.5 \times 10^{-6}$）；Qwen2.5-7B 提升 2.67 个百分点至 71.37%（捕获 29.0% 提升空间，$p \le 5.7 \times 10^{-6}$）。尤为关键的是，这一增益在两个主干上的**全部 5/5 折以及从 $K=0$ 到 $K \ge 4$ 的每一个意图数量分桶**上均稳定成立（表 10–11），且在 5/5（Llama）与 4/5（Qwen2.5）折上超越 RoBERTa-base，在 4/5 与 3/5 折上超越同容量 Llama ECLM-8B。Margin PoE 还将意图数平均绝对误差（MAE）降至 0.169（对比 View D 的 0.245 与 View G 的 0.188），在意图 Set F1 上与线性池化打平（93.35%），并在 OA 上略胜一筹（Llama 上 $p=0.56$）。

相比之下，在 NLU++ 上无条件开启子集验证会使准确率略微下降 0.16–0.42 个百分点，但仍远高于未验证的 Subset Always-D（70.7–71.0%）。附录 C 的错误分析证实，在密集的域内对话中，真子集分歧往往源于 View D 在 $K \in \{1, 2\}$ 话轮上过度预测共现对话行为，而非 OOD 过早停止。

### 4.3 MixSNIPS 与 MixATIS 域内表现

**表 2：MixSNIPS 与 MixATIS 域内评测结果（$\uparrow$）**

| 系统 | MixSNIPS Dev OA | Test OA | SF1 | IA | MixATIS Dev OA | Test OA | SF1 | IA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *已发表的编码器、Seq2Seq 与全参微调 LLM 基线* | | | | | | | | |
| MISCA (Pham et al., 2023) | 79.34 | 86.22 | 96.80 | 98.50 | 83.00 | 59.06 | 90.10 | 82.25 |
| LCAN (Zhang et al., 2025) | -- | 85.3 | 96.9 | **98.7** | -- | **59.5** | **92.4** | 81.3 |
| PromptSLU (Song et al., 2024) | -- | 84.8 | 96.5 | 97.5 | -- | 57.2 | 89.6 | **85.8** |
| LSE-NLU (Wang et al., 2025) | -- | 84.5 | 96.3 | 97.9 | -- | 58.2 | 90.1 | 85.3 |
| GEMIS (BART-L; Li & Zhu, 2026) | -- | **87.4** | **97.4** | 98.1 | -- | 53.4 | 89.2 | 81.4 |
| ECLM (Llama-3.1-8B 全参微调) | -- | 86.5 | 97.0 | 97.0 | -- | 56.2 | 90.2 | 80.7 |
| *Llama-3.1-8B-Instruct（83.9M LoRA，统一 BIO-CRF）* | | | | | | | | |
| ECLM-8B ($r=32$ LoRA) | 82.07 | 85.63 | 97.11 | **96.91** | 74.70 | 53.26 | 89.63 | 80.43 |
| View D (Echo BIO-CRF) | 83.48 | 82.99 | 96.79 | 95.54 | 80.90 | 48.43 | 88.64 | 76.33 |
| View G (Slots-First JSON) | 83.80 | 84.04 | 96.50 | 96.82 | 84.45 | 59.54 | **91.40** | **84.54** |
| Linear Pooling (MoE) | 85.71 | 85.90 | 97.29 | 96.04 | **88.01** | **60.14** | 91.35 | 84.18 |
| CompPoE (无验证 / Margin PoE) | **86.08** | **86.49** | **97.35** | 96.82 | 87.48 | 59.90 | 91.08 | 84.18 |
| CompPoE (Full) | **86.08** | 86.31 | **97.35** | 96.63 | 87.35 | 59.90 | 91.08 | 84.06 |
| *Qwen2.5-7B-Instruct（80.7M LoRA，统一 BIO-CRF）* | | | | | | | | |
| View D (Echo BIO-CRF) | 83.89 | 83.77 | 96.85 | 95.95 | 71.81 | 50.24 | 89.61 | 76.45 |
| View G (Slots-First JSON) | 82.26 | 83.67 | 96.29 | 96.45 | **87.22** | **57.00** | **90.80** | **83.45** |
| Linear Pooling (MoE) | 85.26 | 86.08 | **97.21** | 96.63 | 86.56 | **57.00** | 90.75 | 82.73 |
| CompPoE (无验证 / Margin PoE) | **85.76** | **86.72** | 97.19 | **97.27** | 86.56 | 56.52 | 90.75 | 82.73 |
| CompPoE (Full) | **85.76** | 86.54 | 97.19 | 96.91 | 86.17 | 56.16 | 90.75 | 82.25 |

表 2 总结了域内表现。在 MixSNIPS 上，Margin PoE（无验证）在两个主干上均显著超越双单视图——Llama 达到 86.49% Test OA（高于 View G 2.45 个百分点；配对归档 $p=4.5 \times 10^{-5}$），Qwen2.5 达到 86.72%（高于更强的 View D 2.95 个百分点，$p=4.2 \times 10^{-13}$），且在两个主干上都显著优于线性池化（$p=0.024$），以约 1% 的可训练参数追平了全参微调的 ECLM。CompPoE (Full) 紧随其后（Llama 86.31%，Qwen2.5 86.54%；见表 12）。

而在 MixATIS 上，View G 与 View D 之间存在巨大落差（Llama 差距 11.1 个百分点，Qwen2.5 差距 6.8 个百分点），并叠加了测试集中 13.0% 的未见词表意图 `atis_day_name`。Llama CompPoE (Full) 达到 59.90% Test OA，领先同容量 ECLM-8B 达 6.6 个百分点，与 View G 或线性池化无显著差异；Qwen2.5 Margin PoE 则略低于单独的 View G（56.52% 对比 57.00%）。第 5.1 节将这一反差直接归因于不对称的独有胜场供给与仲裁逆差——唯有跨视图重组才使 Llama 净收益转正。在两个域内基准上，子集验证最多仅触发 1.3% 的样本。

### 4.4 BlendX 与未见双子句保留集上的分布外泛化

**表 3：未见双子句保留集（联合 OA %）与 BlendX 表述偏移多意图准确率（All / ZO / 词表内 $K=3$）**

| 系统 | SNIPS Unseen | BlendSNIPS All | ZO | $K=3$ | ATIS Unseen | BlendATIS All | ZO | $K=3$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MISCA (RoBERTa-base) | 82.88 | 58.28 | 39.76 | -- | 71.43 | 40.89 | 21.06 | -- |
| *Llama-3.1-8B-Instruct（83.9M LoRA）* | | | | | | | | |
| ECLM-8B ($r=32$ LoRA) | 83.18 | 89.37 | 85.69 | -- | 63.33 | 58.40 | 46.41 | -- |
| View D (Echo BIO-CRF) | 83.48 | 91.55 | 89.09 | 81.01 | 65.24 | 73.87 | 69.48 | 68.11 |
| View G (Slots-First JSON) | 84.08 | 92.31 | 89.81 | 83.97 | 70.95 | 70.67 | 62.80 | 53.51 |
| Linear Pooling (MoE) | 84.98 | 93.58 | 91.65 | 83.97 | 70.95 | 74.58 | 68.35 | 64.32 |
| Linear Pooling + 式 (5) 验证 | 84.98 | 93.88 | 92.09 | 85.19 | **71.43** | **77.24** | **72.13** | **73.51** |
| CompPoE (无验证) | **85.59** | 93.88 | 91.98 | 85.19 | 68.57 | 73.51 | 66.83 | 58.38 |
| CompPoE (Full) | **85.59** | **94.30** | **92.65** | **86.59** | 69.05 | 76.98 | 71.75 | 72.43 |
| *Qwen2.5-7B-Instruct（80.7M LoRA）* | | | | | | | | |
| View D (Echo BIO-CRF) | 82.58 | 92.85 | 90.81 | 86.06 | 66.19 | 74.49 | 70.62 | **69.73** |
| View G (Slots-First JSON) | 81.68 | 92.05 | 89.70 | 84.15 | 70.95 | 70.58 | 62.67 | 52.43 |
| Linear Pooling (MoE) | 84.98 | 94.15 | 92.82 | 87.11 | **71.90** | 73.60 | 68.85 | 63.24 |
| Linear Pooling + 式 (5) 验证 | 84.98 | 94.57 | 93.49 | 89.37 | **71.90** | **75.29** | **71.50** | 68.65 |
| CompPoE (无验证) | 85.89 | 94.00 | 92.59 | 87.11 | 70.95 | 73.51 | 68.35 | 61.08 |
| CompPoE (Full) | **86.19** | **94.68** | **93.71** | **90.42** | 70.95 | 75.02 | 71.25 | 67.03 |

在表述偏移场景下（表 3），编码器基线 MISCA 在 BlendATIS ZO 骤降至 21.1%、在 BlendSNIPS ZO 降至 39.8%；ECLM-8B 在 BlendATIS ZO 也跌至 46.4%。子句重叠审计证实了真实的表述新颖性：BlendATIS ZO 中仅有 12.7%、BlendSNIPS ZO 中仅有 9.1% 的话语与训练集共享 $\ge 4$ 词的连续子句（BlendATIS ZO 中含 13.7% 未见意图组合；MixSNIPS 已覆盖全部 63 种组合，因此 BlendSNIPS 检验的是表述与数量偏移而非未见标签集）。单独的 View G 在 BlendATIS $K=3$ 上因序列过早停止而跌至 52.4–53.5%，而并行 View D 仍保持 68.1–69.7%。

引入盲子集共识验证（式 5）后，以 81–98% 的共识精确率挽回了大部分缺口：Llama CompPoE (Full) 在 BlendATIS $K=3$ 跃升至 72.43%（高出 View G 18.9 个百分点），在 BlendATIS ZO 达到 71.75%（相对 View D $p=0.0133$，相对无验证 PoE $p=3.8 \times 10^{-11}$），同时在 BlendSNIPS ZO 上达到 92.65%（Llama）和 93.71%（Qwen2.5）。值得注意的是，式 (5) 验证同样可以无缝叠加到线性池化上，在 BlendATIS 上与 CompPoE (Full) 表现相当（$p \ge 0.45$），而在 BlendSNIPS 上 CompPoE 领先（Llama $p \le 0.039$ 及 Qwen2.5 $K=3$）。在联合槽位+意图的未见双子句保留集上，CompPoE 在 MixSNIPS 两个主干上均居首位（Llama 85.59%、Qwen2.5 86.19%，高出最优单视图 1.51 和 3.61 个百分点），并在 MixATIS 上紧贴 View G。

---

## 5 互补性何时生效：机理与工作区间（When Complementarity Works: Mechanism and Regimes）

### 5.1 收益分解、池化坍缩与容量对照实验

**表 4：配对 Llama-3.1-8B BIO-CRF 归档上的不同仲裁规则对比**（$^\dagger$ 表示 Margin PoE 显著优于该零参数基线，$p \le 0.043$）

| 基准测试（Llama-3.1-8B BIO-CRF） | Rerank-G | Self-Conf | Dev-Cal | Lin. Pool | Margin PoE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| NLU++ 5 折 OOF ($n=3,077$) | 70.82$^\dagger$ | 71.60$^\dagger$ | -- | 72.41 | **72.60** |
| MixSNIPS Test ($n=2,199$) | 84.27$^\dagger$ | 85.86$^\dagger$ | 86.27 | 85.90$^\dagger$ | **86.45** |
| BlendSNIPS All (IA, $n=2,615$) | 92.16$^\dagger$ | 93.46$^\dagger$ | 92.62 | 93.65 | **94.00** |
| MixATIS Test ($n=828$) | 59.54 | 59.90 | 58.82 | **60.02** | 59.90 |
| BlendATIS All (IA, $n=1,125$) | 70.22$^\dagger$ | 74.40 | 70.93 | **74.49** | 73.51 |

**表 5：跨全部三个基准的容量对齐对照实验（83.9M LoRA，Llama-3.1-8B BIO-CRF；同构 $2\times$D/$2\times$G 配对随机种子 42 与 123 并用 Margin PoE 融合）**

| 对照组（83.9M LoRA） | Dev | Test | Unseen | Blend All | $\kappa\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *(a) MixATIS 同构 vs. 异构（Llama-3.1-8B）* | | | | | |
| $2\times$View D（同构） | 81.69 | 50.72 | 65.24 | 73.69 | .896 |
| $2\times$View G（同构） | 86.03 | 59.54 | 70.95 | 71.38 | .861 |
| Shared $r=32$（共享适配器，Full） | 85.11 | 57.13 | **71.90** | 76.09 | .721 |
| Isolated $2\times r=16$（隔离，PoE） | **87.48** | **59.90** | 68.57 | 73.51 | **.655** |
| Isolated $2\times r=16$（隔离，Full） | 87.35 | **59.90** | 69.05 | **76.98** | **.655** |
| *(b) MixSNIPS 同构 vs. 异构（Llama-3.1-8B）* | | | | | |
| $2\times$View D（同构） | 84.03 | 84.49 | 84.38 | 92.24 | .669 |
| $2\times$View G（同构） | 84.44 | 85.68 | 84.08 | 92.54 | .698 |
| Isolated $2\times r=16$（隔离，PoE） | **86.03**$^\ddagger$ | **86.54**$^\dagger$ | **85.59** | 93.84$^\ddagger$ | **.478** |
| Isolated $2\times r=16$（隔离，Full） | **86.03**$^\ddagger$ | 86.36$^\dagger$ | **85.59** | **94.26**$^\ddagger$ | **.478** |
| *(c) NLU++ 对照实验* | **OA** | **SF1** | **IA** | **View 1/2** | **$\kappa\downarrow$** |
| *完整 5 折 CV（$n=3,077$，隔离 D+G 5/5 折全胜）* | | | | | |
| $2\times$View G（同构） | 71.24 | **84.97** | 79.01 | 69.8/70.0 | .766 |
| Isolated $2\times r=16$（隔离，PoE） | **72.60**$^*$ | 84.78 | **81.02** | 65.1/69.9 | **.530** |
| *Fold 0 隔离对照（$n=611$）* | | | | | |
| $2\times$View D（同构） | 64.48 | 80.49 | 73.16 | 62.7/63.8 | .715 |
| Shared $r=32$（共享适配器，D+G） | **70.21** | 82.02 | **78.07** | 66.8/59.6 | **.510** |
| Isolated $2\times r=16$（隔离，PoE） | 69.72 | **83.85** | **78.07** | 62.7/69.2 | .528 |

**互补性何时转化为准确率？** 将相对 View G 的精确整数 OA 变化分解为 $\Delta_{\text{OA}} = (N_{\text{rescued}} - N_{\text{broken}} + N_{\text{recombined}}) / N$（三项互不相交：成功挽救的 D 独赢样本、被推翻的 G 独赢样本，以及两视图均不完美但通过跨视图组合槽位与意图修复成功的样本），揭示了双因素机理：

- **MixATIS（$n=828$）**：View D 独赢仅有 25 条，而 View G 独赢多达 117 条。Margin PoE 虽然挽救了 24/25（96.0%），却也推翻了 29/117（24.8%）的 View G 胜场，导致 $-5$ 条（$-0.60$ 个百分点）的仲裁逆差。跨视图重组额外贡献了 $+8$ 条（$+0.97$ 个百分点）胜场，最终净增 $+3$ 条（$+0.36$ 个百分点）——表明当独赢供给极度稀缺时，单靠高挽救精度不足以抵消仲裁损耗，必须依靠跨视图重组。
- **NLU++ 与 MixSNIPS**：View D 提供了充足的独赢样本池：NLU++ 上有 244 条（挽救 187 条即 76.6%，392 条中推翻 115 条即 29.3%，外加 12 条重组，净增 $+84$ 条即 $+2.73$ 个百分点）；MixSNIPS 归档上有 119 条（挽救 109 条即 91.6%，142 条中推翻 56 条即 39.4%，净增 $+53$ 条即 $+2.41$ 个百分点），因此对称仲裁带来了大幅净提升。

**仲裁规则与饱和分离现象。** 表 4 在配对 Llama BIO-CRF 归档上比较了不同仲裁规则。Margin PoE 在 4/5 个划分上显著优于仅生成器重排（$p \le 1.1 \times 10^{-3}$），在 NLU++、MixSNIPS 与 BlendSNIPS 上显著优于置信度选择（$p \le 0.041$）；而验证集调权（Dev-Cal）过拟合了域内尺度，在 OOD 偏移下掉点 1.38–2.58 个百分点，在 MixATIS Test 上也掉了 1.08 个百分点。

对命题 1 的实证检验进一步厘清了线性池化与 Margin PoE 的关系：候选归一化线性池化与 Margin PoE 完全一致（0.00% 差距）；而在归档的 14 组纠纷集合上（表 8），未归一化线性池化在满足理论界的纠纷中与 Self-Conf 一致率为 587/587（100.0%），界外尖锐纠纷一致率为 82/85（96.5%），总体一致率 96.6%。在表 4 中，线性池化在 4/5 个划分上与 Self-Conf 的差距都在 0.19 个百分点以内，仅在低边际纠纷占主导的 NLU++ 上高出 0.81 个百分点。因此，Margin PoE 与线性池化在不同区间各有优势：$\tanh(\Delta/2) \approx 1$ 的饱和效应在 BlendATIS OOD 上抑制了 View G 过早停止的虚高边际（有利于线性池化），而消去不可比尺度则使 Margin PoE 在 MixSNIPS 与 NLU++ 上占优。

**架构、提示对称性与容量对照。** 附录表 7 在 MixATIS 上验证了各项设计选择：双读回声大幅优于单读因果（Dev 高 21.2 个百分点、Unseen 高 9.1 个百分点）；移除 View D 的意图列表后互补性依然保持（Test 60.14%、BlendATIS IV 83.50%），而在 View G 中加入该列表后 $K=3$ 漏报率仍有 95.5%；槽位优先 JSON 将 Unseen OA 提升 5.2 个百分点且 Unseen 修复次数降至 1/3（7 次对比 21 次），仅在 Test OA 上比意图优先（60.39%）低 0.85 个百分点。

表 5 将三个基准上的 LoRA 参数预算统一锁定在 83.9M（配对 McNemar 检验见表 13）。在主要域内与 BlendX 划分上，异构 D+G 相比双随机种子同构集成将 $\kappa$ 降低了 0.11 到 0.24（在 BlendX 和 5 折 NLU++ 上降低了 0.19–0.24；MixSNIPS Unseen 上与 $2\times$D 基本持平）。在 5 折 NLU++（$n=3,077$）上，将准确率低 4.8 个百分点的 View D 与 View G 配对，把双错率从 25.2% 降至 22.2%，并在**全部 5/5 折**上击败同构 $2\times$View G（总计高 1.36 个百分点，未校正 $p=0.0239$；多意图 OA 高 2.0 个百分点，$K=0$ 空话轮 IA 高 3.3 个百分点）。在 MixSNIPS 上，纯隔离 PoE 在 Dev（$p \le 1.7 \times 10^{-3}$）与 BlendSNIPS All/ZO（$p \le 1.6 \times 10^{-3}$；Full 版 $p \le 1.1 \times 10^{-5}$）上同时显著击败 $2\times$D 与 $2\times$G，在 Test 上显著击败 $2\times$D（$p=1.4 \times 10^{-6}$；相对 $2\times$G 方向性领先 0.86 个百分点，$p=0.121$）。在 MixATIS 上，纯隔离 PoE 领先 Dev/Test，BlendATIS 相对 $2\times$D 的优势依赖式 (5) 验证（Full 76.98% 对比 73.69%），而 $2\times$G 与 Shared 领先 Unseen。对比共享 $r=32$ 适配器，隔离 $2\times r=16$ 在 MixATIS Test 上领先 2.77 个百分点；在 NLU++ Fold 0 上，共享 $r=32$ 虽在 OA 上略高（70.21% 对比 69.72%），却是以拉高 View D（+4.1 个百分点）但大幅损伤 View G（$-9.7$ 个百分点）为代价，导致 Slot F1 下降 1.83 个百分点、Oracle 并集上限从 76.6% 降至 74.6%。

### 5.2 工作区间与延迟特性（Operating Regimes and Latency）

> **图 3（Figure 3）说明**：工作区间与权重敏感性。(a) 混合 ID/OOD 流量曲线（Qwen2.5 MixSNIPS Test + BlendSNIPS ZO）：OOD 占比低于 24.3% 时 Margin PoE 领先，24.3–31.6% 区间 CompPoE (Full) 领先且最坏情况遗憾最低（0.39 个百分点），高于 31.6% 时 Subset Always-D 领先但以域内与 NLU++ 掉点为代价。(b) 权重扫描 $\ell_D + \lambda \ell_G$：等权 $\lambda=1$ 在 MixSNIPS/BlendSNIPS 上处于峰值，并在 MixATIS 域内与 BlendATIS OOD 间取得平衡。

**验证权衡与最坏情况遗憾。** 图 3a 与表 9 量化了子集验证的适用区间。在 Qwen2.5 MixSNIPS Test 与 BlendSNIPS ZO 构成的线性混合流量 $A_s(q) = (1-q)A_s^{\text{ID}} + q A_s^{\text{OOD}}$ 上，CompPoE (Full) 在 OOD 比例 $q \approx 24.3\%$ 时反超 Margin PoE，而 Subset Always-D 在 $q \approx 31.6\%$ 以上领先。在所有被评估的固定策略 $\mathcal{P}$ 上计算最坏情况遗憾 $R_s = \max_{q \in [0, 1]}[\max_{j \in \mathcal{P}} A_j(q) - A_s(q)]$，CompPoE (Full) 取得最低遗憾（**0.39 个百分点**，对比 Subset Always-D 的 0.54、Linear MoE 的 1.28 与 Margin PoE 的 1.51）。未验证的 Subset Always-D 在 NLU++ 上掉点 1.59 个百分点、在域内集掉点 0.72 个百分点，而 Margin PoE 在 BlendATIS ZO 上落后其 6.6 个百分点。精确 $K$ 验证（式 5）将 NLU++/域内掉点控制在 $\le 0.42$ 个百分点，而快 4.3–4.6 倍的 Prefix-KV（每次触发 218–234 ms）在 Llama NLU++ 上折损 1.00 个百分点，同时在 BlendATIS $K=3$ 上仍保持高于 PoE 14.6 个百分点的增益。

**权重敏感性与服务边界。** 扫描 $\ell_D + \lambda \ell_G$（图 3b）表明，$\lambda=2$ 能提升由 View G 主导的 NLU++（+0.46–0.68 个百分点）与 MixATIS Test（+1.21 个百分点），却会损害 BlendATIS OOD（$\lambda=2$ 时 $-0.80$ 个百分点，$\lambda=4$ 时 $-1.78$ 个百分点）与 MixSNIPS；无参等权 $\lambda=1$ 无需调参即在 MixSNIPS/BlendSNIPS 达到峰值。双秩 16 推理仅占用 17.9 GiB 显存（单张 24 GB GPU 即可部署），在单卡 A100-40GB 上批量端到端延迟为 MixSNIPS 0.39 秒/句、MixATIS 1.04 秒/句（表 6），定位为高精度批处理 SLU，而非 50 ms 以内的实时语音流式场景（单句在线 View G 延迟 4.32 秒）。

---

## 6 结论（Conclusion）

在单个冻结的 7B–8B 语言模型（17.9 GiB 显存）上配对两个隔离的秩 16 适配器——双读回声 BIO-CRF 并行标注与惰性约束槽位优先 JSON 解析——能够显著降低错误一致性，在 5 折 NLU++、MixSNIPS Dev 与 BlendX OOD 上超越容量对齐的同构集成，并在 Llama-3.1-8B 与 Qwen2.5-7B 两个主干上全面提升 NLU++ 每一折、每一个意图数量分桶以及 MixSNIPS 的联合 SLU 准确率。精确收益分解解释了多样性转化为准确率的机理，命题 1 刻画了二元分歧下线性池化与对数几率池化的关系，而工作区间分析明确了盲子集共识在何时能最小化分布偏移遗憾。

---

## 局限性（Limitations）

1. **主实验单种子、因素归因与对照范围。** 尽管 NLU++ 运行了完整的 5 折交叉验证（$n=3,077$）且容量对齐的同构对照已在 Llama-3.1-8B 上覆盖全部三个基准（表 5：NLU++ 5 折 $2\times$View G；MixSNIPS 与 MixATIS 的 $2\times$D 与 $2\times$G），但 MixATIS 与 MixSNIPS 主实验仍使用单种子适配器，NLU++ 的 $2\times$View D 与 Shared $r=32$ 隔离对照仅在 Fold 0 上开展，且容量对照未在 Qwen2.5-7B 上重复。此外，View D 与 View G 除输出分解外，在输入格式、训练目标与解码方式上也存在差异，且未归一化概率尺度受序列化长度影响；进一步解耦各个流水线因素仍是未来重要工作。
2. **服务延迟与自动区间检测。** 自回归 View G 面向高精度批处理 SLU（A100-40GB 上 0.39–1.04 秒/句），不适用于 50 ms 级实时语音流（单句 View G 延迟 4.32 秒，MixATIS 批量延迟受 10–11% 惰性修复率影响）。此外，盲子集验证有助于表述偏移场景，但会轻微影响密集域内 NLU++；设计按样本自动开关验证的偏移检测器仍待探索。
3. **基准与语种范围。** 所有基准均为英文文本转写，BlendX 仅评测多意图 OOD（联合 OOD 通过未见双子句保留集验证），NLU++ 将官方 20 折合并为 5 个互斥测试分区（$n=3,077$ 条词对齐话轮）。将词对齐的双读回声 BIO 标注推广至非空格分词语言或语音识别词格（ASR lattices）需要子词或词格切分机制。

## 伦理考量（Ethical Considerations）

全部实验均采用公开、匿名的对话基准（MixATIS、MixSNIPS、BlendX 与 NLU++）及遵循相应开源许可的预训练语言模型（Llama-3.1-8B-Instruct、Qwen2.5-7B-Instruct），未收集任何私有用户数据或新增人工标注。由于所有评测均基于干净的英文转写，结果未覆盖语音识别噪声、口音差异或非英语场景的性能偏差；同时，鉴于任务型助手的槽位或意图误判可能触发意外下游操作，实际生产部署应对高风险操作引入用户确认机制。

---

## 附录内容导览（Appendix Summary）

- **附录 A（实现细节、基准构建与运行开销）**：
  - **表 6（单卡 A100-40GB 显存与延迟档案）**：双秩 16 推理峰值 17.9 GiB（训练 28.4–31.2 GiB）；批量 View D 16.6 ms/句、View G 275.9 ms/句、PoE 分摊 39.2 ms/句；在线单句 View D 90.0 ms / View G 4.32 s；Prefix-KV 验证每次触发 217.8 ms（SNIPS）/ 234.0 ms（ATIS），较式 (5) 的 1.01 s 提速 4.3–4.6 倍；端到端批量总延迟 0.39 s/句（SNIPS）与 1.04 s/句（ATIS）。
  - **统一训练超参**：全部七个注意力/MLP 投影层挂载秩 16 LoRA（$\alpha=32$，dropout 0.05）；View D 使用 AdamW（学习率 $1\times 10^{-4}$，分类头 $10\times$，批量 48；MixATIS/MixSNIPS 训 2 轮，NLU++ 训 5 轮）；View G 学习率 $2\times 10^{-4}$，批量 32（MixATIS 2 轮、MixSNIPS 1 轮、NLU++ 4 轮）。
  - **表 7（MixATIS 架构与提示对称性消融）**：双读回声 vs. 单读因果（Dev 82.48 vs. 61.26，Unseen 64.29 vs. 55.24）；移除意图列表后的 CompPoE Full（Dev 89.59、Test 60.14、Unseen 70.00、BlendATIS IV 83.50）；槽位优先 vs. 意图优先（Unseen 70.95 vs. 65.71，修复次数 7 vs. 21）。
  - **表 8（命题 1 第 (2) 部分的 14 组全量 1,821 条分歧审计）**：汇总 1,821 条分歧中 Unnormalized Linear Pooling 与 Self-Conf 一致率 96.6%，672 条尖锐分歧一致率 99.6%，587 条满足充分界分歧一致率 **100.0%**。
- **附录 B（验证变体、逐折细分与显著性检验）**：
  - **表 9（验证策略消融）**：对比 PoE、Exact-$K$、Prefix-KV、Canon-KV、$2\to 3$ Always-D 与 Subset Always-D 跨全部 8 个套件的表现，以及图 3a 所绘精确两端点数值。
  - **表 10（NLU++ 按意图数分桶 $K=0, 1, 2, 3, \ge 4$ 表现）**：Margin PoE 在 Llama-3.1-8B 与 Qwen2.5-7B 两个主干的每一个分桶中均同时超越 View D 与 View G。
  - **表 11（NLU++ 5 折逐折明细）**：Llama Margin PoE 在全部 5/5 折上均胜过同容量同构 $2\times$G（汇总胜负 186:144，$p=0.0239$）。
  - **表 12（主实验精确双侧 McNemar 检验与 Holm–Bonferroni 敏感性分析）**：完整列出 18 组主/OOD 对比的精确胜负比与 $p$ 值。
  - **表 13（NLU++ 与 MixSNIPS 容量对照精确双侧 McNemar 与多样性细分）**：完整列出 19 组对照胜负比、Oracle 并集、$\kappa$ 与双错率。
- **附录 C（定性案例与错误方向分析）**：
  - 展示 BlendATIS #257 成功案例（View G 漏报 `atis_quantity`，Prefix-KV 以 0.00 nats 首位达成精确共识）与 BlendATIS #181 残余失败案例（非规范顺序追加导致高频先验 `atis_flight` 以 $-3.93$ 险胜 `atis_distance` 的 $-3.94$）；
  - 汇报 NLU++ 全量 3,077 条话轮上 View G 随 $K$ 变化的过报/漏报方向分布及 View D 在 $K \in \{1, 2\}$ 上的 130 次过报统计。
