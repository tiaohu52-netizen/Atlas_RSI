# 论文复现与能力沉淀指南（`G1.1`–`G6.5`）

本文档定义 Atlas 从早期机器学习到现代 LLM 机理、后训练对齐与可认证界面的 **23 组、25 项独立学术主张（Claims）** 的复现规格、方法入口、三联考场边界、Rust↔Python 双向联动与跨任务组合接口。

把真实模型研究中的论文定律放到虚构模型（模型替身）上复现，核心价值有三点：第一，**用独立已知真值和精确可破坏的前提，将“论文方法写错了 / 假设不满足 / 模型本就没有该现象”彻底分离**，避免直接在黑盒大模型上跑个近似实验却无法证伪；第二，**反过来用真实文献问题驱动虚构模型与 Atlas 工具链的边界扩展**（从布尔商环、有理幂等证书一路扩充到连续仿射包络、梯度正交化、分布擦除与后训练对齐）；第三，虚构模型与真实模型共用同一套 Atlas 契约、组件流水线与 `ATLAS_STORE` 存储，方法在替身上完成三联校准与跨任务组合后，可直接复用到真实模型观测与干预上。

---

## 一、一看就懂：为什么这样组织论文复现？

在 Atlas 里，复现一篇论文不是写一个只能跑单组固定数字的 demo 脚本，而是沉淀成**三件任何人都能直接调用和检查的工程资产**：

1. **可复用算法（`method`）**：接收调用方自己的 `X`、`W`、`tokens`、预算和条件，不做固定夹具硬编码；输入病态或违背论文前提时直接返回 `rejected` / `undetermined` / `needs_backend`，绝不静默补零。
2. **三联对抗考场（`Pos / Neg-Assumption / Placebo`）**：每项主张都在独立构造的解析真值上过三关：
 - **Pos（正例恢复）**：前提成立时，在显式误差容差 `tolerance` 内还原独立真值。
 - **Neg-Assumption（破假设拒收）**：刻意破坏论文的一条必要假设（如秩亏、无正则化、缺参考策略、负缩放、概念特征相关未白化），确认方法诚实拒绝，不能假装 `ready`。
 - **Placebo（安慰剂隔离 V1/V2/V3）**：`V1` 结构零（图不可达/零空间）与 `V2` 权重零要求严格近零；`V3` 低于分辨率的基线须声明有限正容差，区分“合法性”与“实用性”。
3. **跨论文组合流水线（`compose`）**：把论文 A 算出的矩阵、误差界或对齐参数直接送进论文 B 做下一步审计（例如：先用 ROME 改权重，再送进 LEACE 擦除概念或 LLM.int8() 审计离群尾部）。

### 三条最常用调用方式

```sh
# 1. 运行全部 25 项论文三联考场并过 atlas check 核验
# 请求 JSON: {"operation":"worker.paper_gauntlet","inputs":{"request":{"kind":"inline","value":{"schema":"atlas.value.json/1","value":{"action":"run_all"}}}}}
atlas component invoke request.json

# 2. 运行一条跨论文组合流水线（例如 ROME 写入 -> LEACE 概念擦除）
# 请求 JSON: {"operation":"worker.paper_gauntlet.compose","inputs":{"request":{"kind":"inline","value":{"schema":"atlas.value.json/1","value":{"pipeline":"rome_to_leace_erasure"}}}}}
atlas component invoke compose.json

# 3. 在 RSI 闭环中每轮自动轮转调度论文三联考场并回收 ArtifactRef
atlas rsi loop --seed 7 --rounds 4 --auto-lab --lab-op paper
```

---

## 二、统一接口、Rust 联动与适用条件

- **Worker 与目录入口**：`worker.paper_gauntlet`（[python/worker_op_paper_gauntlet.py](../python/worker_op_paper_gauntlet.py)，输出契约 `atlas.specimen_operator_report/1`）及 **9 个 planner-eligible 子模式**：`registry`、`run_triplet`、`fit`、`bias_variance`、`call`、`run_paper`、`run_all`、`compose`、`native_parity`。经由 `atlas_catalog`（支持 `component: "worker"` 与 `operation: "worker.paper_gauntlet.*"` 查询）及 `component compose` / `component plan` 可直接与原生 Rust 组件组合调用。
- **Rust ↔ Python 双向联动链**：
 1. **原生公式编译与流式等价对账（`native_parity`）**：[paper_laws.atlas](../crates/atlas-formula/formulas/specimens/paper_laws.atlas) 将 Chinchilla 幂律项、Double Descent 解析风险、Edge of Stability 临界曲率 `2/eta`、高斯 RDP 散度、Ridge 模态方差、SAE Welch 相干下界、病态 GD 收缩因子 `(kappa-1)/(kappa+1)` 与 DPO Bradley-Terry 概率共 **9 个闭式标量定律**编进 `atlas-formula` 内置公式库；Python 通过 [AtlasContext.evaluate_formula](../atlas_runtime/native_context.py) 经 `atlas component invoke --stream` 调用 `compute.evaluate`（`atlas.computation/2`），验证 Rust 与 Python 数值误差 `< 1e-10`。
 2. **Rust 产物闸规则（`specimen.paper_sound`）**：[crates/atlas-check/src/rules/equivalence.rs](../crates/atlas-check/src/rules/equivalence.rs) 对 `atlas.specimen_operator_report/1`（`family=="paper"`）强制校验 `P0–P4` 层级、`false_positive.count == 0`、`accepted_when_expected_reject == []`、`recovery.tolerance > 0` 及非自指 `ArtifactRef`/`receipt`。
 3. **RSI 闭环主动派单（`--auto-lab --lab-op`）**：[crates/atlas-cli/src/rsi.rs](../crates/atlas-cli/src/rsi.rs) 的 `LabDispatcher` 支持 `--lab-op auto|specimen|paper`（`auto` 在偶数轮、`paper` 在每轮直接经驻留 `WorkerSession` 调起 `worker.paper_gauntlet` `run_paper` 轮转覆盖 `G1.1`–`G6.5` 并过 `atlas check` 自动回收 `ArtifactRef`）。

---

## 三、25 项可调用论文能力与三联考场清单

| 主张 ID | 文献与所用公式 / 算法 | 可调用方法 (`method`) | 适用条件与拒绝边界 (`Neg-Assumption`) | 跨任务 / Atlas 原生联动 |
|---|---|---|---|---|
| **G1.1** | Rosenblatt (1958) Perceptron；Minsky & Papert (1969) *Perceptrons* | `perceptron` | 线性可分满足 Novikoff 界；一阶 XOR 返回 `rejected` 与 `boolean_ideal`/`interactions` 阻碍证书 | `continuous_language`、`interactions`；升阶至 `degree=2` 接 `G2.1` |
| **G1.2** | Hoerl & Kennard (1970) *Ridge Regression* | `ridge_family` | 满列秩可解；秩亏 OLS 返回 `undetermined`，不补零 | `paper_ridge_mode_variance`、`assess_ridge_sampling`；接 `G2.2`/`G3.4` |
| **G2.1** | Vapnik & Chervonenkis (1971)；Valiant (1984) PAC | `vc_pac` | 仅当可实现且 $N \ge m(\epsilon,\delta,d_{VC})$ 才认证 PAC；即使经验误差为 0 若 $N<m$ 返回 `undetermined` | 下游审计升阶维度的样本需求 |
| **G2.2** | Geman, Bienenstock & Doursat (1992) *Bias/Variance* | `bias_variance`, `bias_variance_resampling` | 固定设计零噪声方差为零；随机重采样在 $\sigma=0$ 仍保留非零方差；同源重复阻断 $1/\sqrt{M}$ 收缩 | 消费 `G1.2` 线性设计并审计重采样独立性 |
| **G3.1** | Belkin et al. (2019) *Double Descent* | `double_descent` | 覆盖 $p<n$、$p\approx n$ 峰值与 $p\gg n$ 二次下降；单调 U 曲线假设形式标为 `refuted` | 对齐 `paper_double_descent_*_risk` 原生公式 |
| **G3.2a** | Jacot et al. (2018) *NTK* | `ntk` | 核漂移越界后拒绝 P1 代理并经 `evidence_levels.py` 降级为 P3 提案 | `specimens/evidence_levels.py` 认识论闸门 |
| **G3.2b** | Frankle & Carbin (2019) *Lottery Ticket Hypothesis* | `lottery_ticket` | 被剪权重严格归零；随机重初始化失去稀疏优势返 `rejected` | 掩码零泄漏校验 |
| **G3.3** | Cohen et al. (2021) *Edge of Stability* | `edge_of_stability` | 全批确定性 GD 趋近 `2/eta`；缺 Hessian 报 `needs_backend`，小批 SGD 报 `rejected` | 对齐 `paper_eos_critical_curvature` |
| **G3.4** | Vovk et al. (2005)；Angelopoulos & Bates (2021) *Split Conformal* | `split_conformal` | 重复试验校准边际覆盖与无并列上界；协变量漂移 `rejected`；V3 随机打分分离效用与覆盖 | 消费 `G1.2` 留出残差分布 |
| **G4.1** | Elhage et al. (2022) *Toy Models of Superposition* | `superposition` | 稀疏激活压入瓶颈；稠密相关特征下“正交线性可分” `rejected` | `matrix_rank` 秩阻塞判定；接 `G6.1` |
| **G4.2** | Power et al. (2022) *Grokking* | `grokking` | 模算术记忆→相变；无正则化或纯查表（V3） `rejected`，检验 DFT 与平移等变 | 区分 `P3` 记忆与结构泛化 |
| **G4.3a** | Olsson et al. (2022) *Induction Heads* | `induction_heads` | L0→L1 组合消融即毁新颖 `[A][B]...[A]->B`；暴露 skip-bigram 混淆 | 为因果编辑提供双跳对照组 |
| **G4.3b** | Meng et al. (2022) *ROME* | `rome_edit` | $C^{-1}$ 预处理保证特异性与可逆撤销；$C=I$ 导致邻域漂移超限 `rejected` | 编辑矩阵直供 `G4.4` 与 `G6.5` 审计 |
| **G4.4** | Dettmers et al. (2022) *LLM.int8()* | `llm_int8` | 拒绝平均 MSE 掩盖离群通道导致的尾部/argmax 崩塌（均匀 INT8 `rejected`） | 消费 `G4.3b`/`G5.2` 编辑或低秩权重 |
| **G5.1** | Kaplan et al. (2020)；Hoffmann et al. (2022, Chinchilla) | `scaling_laws` | 固定算力 $C=6ND$ 求 $(N^*,D^*)$；越过不可约熵底线 $E$ 或算力未对齐均 `rejected` | 对齐 `paper_scaling_power_term` 原生公式 |
| **G5.2** | Hu et al. (2021) *LoRA* | `lora_adaptation` | $\Delta W=BA$ 对比 Jacobi/SVD Eckart–Young 秩-$r$ 下界；全秩硬压入 $r$ 触发 `rejected` | 接 `G5.1` 预算与 `G4.4` 量化审计 |
| **G5.3** | Vaswani et al. (2017)；Dao et al. (2022) *FlashAttention* | `flash_attention` | $1/\sqrt{d_k}$ 防熵崩塌 + 分块在线 log-sum-exp 与物化输出等价；缺重缩放或未缩放大 $d_k$ `rejected`；V1 严格因果零泄漏 | 衔接 `attention.atlas` 公式，输出送 `G5.4` |
| **G5.4** | Bartlett et al. (2017)；Miyato et al. (2018) *Spectral Lipschitz & F1 Affine Envelope* | `lipschitz_margin` | 谱范数乘积 + 一阶仿射区间严格包络连续网络微扰（强化 F1 区间认证）；跨离散阶跃边界 `rejected`；V1 零空间微扰零漂移 | 强化 Atlas F1 区间包络与 `G5.3` 下游稳定性审计 |
| **G5.5** | Papyan, Han & Donoho (2020) *Neural Collapse*；Fang et al. (2021) | `neural_collapse` | 计算 $\mathcal{NC}_1$–$\mathcal{NC}_4$ 与 Simplex ETF；少数类坍缩（Minority Collapse）破坏 ETF 触发 `rejected` | 审计 `G5.6` 隐私训练下游表征 |
| **G5.6** | Dwork et al. (2006)；Abadi et al. (2016) *DP-SGD RDP Accountant* | `dp_sgd` | 逐样本梯度裁剪敏感度 $\le C$ + 子采样 Rényi DP 矩会计紧于线性组合；批平均未裁剪或 $\delta=0$ `rejected` | 对齐 `dp.atlas` + `paper_rdp_gaussian_divergence` |
| **G6.1** | Cunningham et al. (2023)；Bricken et al. (2023) *Sparse Autoencoders* | `sae_recovery` | 过完备非负 ISTA + 字典学习在 Welch 相干下界之上恢复单语义原子；欠完备或 $\ell_1=0$ 稠密瓶颈退化为多义叠加 `rejected`；V1 死特征原子精确零归因 | 对齐 `paper_sae_welch_coherence_bound`，解缠 `G4.1` |
| **G6.2** | Ba et al. (2016) *LayerNorm*；Zhang & Sennrich (2019) *RMSNorm* | `rmsnorm_invariance` | 正尺度射线不变性 $\text{RMSNorm}(\alpha x)=\text{RMSNorm}(x)$ 与深层范数有界；负缩放 $\alpha\le 0$ 或去归一化放大 `rejected`；V1 径向缩放精确零偏移 | 对应连续精确等价 `continuous/affine.py` 归一化几何；接 `G6.4` |
| **G6.3** | Gupta et al. (2018) *Shampoo*；Jordan et al. (2024) *Muon* | `muon_orthogonal` | 5 阶 Newton-Schulz 极分解正交更新在病态条件数 $\kappa\gg 1$ 下均衡奇异方向收敛；普通 GD 在小奇异方向停滞 `rejected`；V1 零梯度列精确零更新 | 对齐 `paper_gd_contraction_factor` 与 `atlas-eig` |
| **G6.4** | Rafailov et al. (2023) *Direct Preference Optimization (DPO)* | `dpo_alignment` | Bradley-Terry 隐式奖励闭式重参数化 $r=\beta\log(\pi/\pi_{\text{ref}})$ 恢复偏好间隔；$\beta\le 0$ 或缺 $\pi_{\text{ref}}$ 锚定 `rejected`；V2 零偏好平局对精确零偏移 | 对齐 `paper_dpo_bradley_terry_prob`，输出接 `G6.2` |
| **G6.5** | Belrose et al. (2023) *LEACE Concept Erasure* | `leace_erasure` | 协方差白化斜投影 $W P_\perp W^{-1}$ 精确消除全部线性可探知性（交叉协方差与 $R^2=0$）且 Mahalanobis 失真最小；未白化探针正交投影泄漏相关概念 `rejected`；V1 无关噪声坐标零失真 | 消费 `G4.3b` ROME 编辑后隐状态并做概念擦除审计 |

---

## 四、9 条跨任务组合流水线（`action="compose"`）

1. **`ridge_to_bv_and_conformal`（`G1.2 -> G2.2 -> G3.4`）**：Ridge 拟合 $\to$ 偏方差审计 $\to$ Split Conformal 校准留出残差区间。
2. **`xor_lift_to_pac`（`G1.1 -> G2.1`）**：一阶 XOR 遭代数拒收 $\to$ 升二阶分离 $\to$ VC/PAC 样本充足性审计。
3. **`rome_edit_to_int8_audit`（`G4.3b -> G4.4`）**：ROME 预处理编辑 + 撤销验证 $\to$ 离群通道混合精度保真审计。
4. **`chinchilla_to_lora_budget`（`G5.1 -> G5.2 -> G4.4`）**：Chinchilla 算力最优配额 $\to$ 低秩 LoRA 拟合与 Eckart–Young 校核 $\to$ 混合精度尾部审计。
5. **`flash_attn_to_lipschitz_audit`（`G5.3 -> G5.4`）**：缩放分块 FlashAttention 输出 $\to$ F1 仿射区间与谱范数 Lipschitz 敏感度认证。
6. **`dpsgd_to_neural_collapse`（`G5.6 -> G5.5`）**：DP-SGD 逐样本敏感度与 RDP $(\epsilon,\delta)$ 审计 $\to$ 终端表示 Simplex ETF 几何坍缩校验。
7. **`superposition_to_sae_disentangle`（`G4.1 -> G6.1`）**：叠加态压缩几何检验 $\to$ 过完备 L1 稀疏自编码器恢复单语义字典原子。
8. **`rome_to_leace_erasure`（`G4.3b -> G6.5`）**：ROME 协方差预处理写回 $\to$ 经 LEACE 白化斜投影擦除编辑后表征的线性概念残留。
9. **`dpo_to_rmsnorm_stability`（`G6.4 -> G6.2`）**：DPO Bradley-Terry 偏好对齐策略权重 $\to$ RMSNorm 正尺度射线不变性与深层传播稳定审计。
