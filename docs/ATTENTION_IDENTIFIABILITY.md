# 注意力参数、概率和缓存能否从行为中识别

给定注意力层，Atlas 可以判断同一计算允许怎样重写参数，已有缓存能否随参数搬运，以及观察一个头的输出后能否恢复其注意力概率。前两项对同一预训练模型执行真实权重写入，再用各自的缓存计算相同后缀。第三项对读出的键和值做精确有理数运算，可将概率假设交回物理模型做下一次干预。

## 注意力参数承载的关系

按列向量记法，位置 i、j 的键查找分数为 qᵢᵀ Bᵢⱼ kⱼ。标准点积取 B=I，旋转位置编码取 Bᵢⱼ=RᵢᵀRⱼ。将 Q 的仿射输出改成 Aq，将 K 改成 A⁻ᵀk，对所有可取的 q、k 保持分数的充要条件是 AᵀB=BAᵀ。对受限可达向量，这个条件仍充分。观察到一组分数相等不能推出矩阵对所有位置都可交换。V 改成 Cv、相应 O 列块右乘 C⁻¹，保留同一组注意力概率时，残差流收到的写入完全相同。带偏置的 Q、K、V 连同各自偏置一起换基。多个查询共享一个 KV 头时，要使同一变换对每个查询都成立，相应的伙伴也须一起变换。解读一条坐标时可以陈述它与哪一组键或者残差写入共同实现了什么。[QK 与 OV 的电路分解](https://transformer-circuits.pub/2021/framework/) · [注意力参数的对称性及旋转限制](https://proceedings.mlr.press/v282/wang26a.html) · [RoPE 的位置乘积](https://arxiv.org/abs/2104.09864)

Atlas 在二维标本上枚举了元素取 −2 至 2 的全部 625 个矩阵。496 个可逆。在普通点积下这 496 个全数通过。增加相对四分之一转只保留 24 个。再增加沿两轴不等的双线性形式则只保留 4 个。三种交换矩阵线性空间的精确维数分别为 4、2、1。虚构模型给出哪些基向量对能区分剩下的候选。只问同一位置时，旋转标本上的 496 个都符合观察。随后两次跨位置查询分别排除 432 和 40 个，剩下的 24 个在全部基向量上相同。穷举的范围是这组二维有限矩阵，充要条件针对所声明的双线性分数。[协议与可重放的反例](../fixtures/specimen_lab/attention-coordinate-protocol.json) · [精确与物理结果](../fixtures/specimen_lab/evidence/attention-coordinates.json)

## 搬运参数、编辑与已经生成的 KV

物理研究覆盖 TinyStories-1M 的分开线性投影、Pythia-14m 的融合 QKV 与部分旋转、SmolLM2-135M 的分组查询与旋转。每个模型只选第 0 层的第一个 KV 头及相应查询。四份原文分别来自故事、手册、数学 Python 与唐诗。每份取 24 个原始 token 做机制检验，前 20 个构建缓存，后 4 个以外部输入推进。在 QK 的一个旋转平面及 VO 的一对坐标上，同时执行四分之一转，同时测量一次原有 V 坐标的已知编辑。负对照包括只改一端、在新坐标继续写旧地址、反射旋转平面的一轴，以及在分组查询中只搬一个查询伙伴。

| CPU 原生计算，四份前缀上的最大绝对 logit 差 | TinyStories | Pythia | SmolLM2 |
| --- | ---: | ---: | ---: |
| 四分之一转后与父态比较 | 0.0000945 | 0.15625 | 0 |
| 让同一物理编辑随坐标搬运，与原编辑态比较 | 0.0000761 | 0.16309 | 0 |
| 新坐标上沿用旧的编辑地址，与原编辑态比较 | 5.35966 | 6.71875 | 3.8125 |
| 父态缓存直接拿给新权重，与重新预填比较 | 1.35051 | 0.75977 | 0.49219 |
| 按新坐标搬运旧缓存，与重新预填比较 | 0.0000629 | 0.15625 | 0 |

旋转平面只反射一轴，在 TinyStories 的普通点积上得到了相同的分数。在 Pythia 和 SmolLM2 的原生计算上，全词表最大差分别为 4.80859 和 1.53125 logit。SmolLM2 只搬组内一个查询时最大差为 1.03125。Pythia 将既有 FP16 权重与已经在原储存精度写过的编辑精确提升到 FP32 后，合法四分之一转的最大差降到 0.01061。它的第 0 层已搬运 KV 与重新预填精确相同，差异出现在后层。FP32 数值差仍可经模型深度扩大。SmolLM2 的原生 BF16 四分之一转在这批输入上数值相同，FP32 最大差反而为 0.0000801。[逐模型与精度结果](../fixtures/specimen_lab/evidence/attention-coordinates.json)

根据 Pythia 的反例，虚构模型从二维 8 个带符号置换中找出既与旋转可交换、又不改变各乘积累加顺序的非平凡候选。唯一留下的矩阵在整个平面同时取负。冻结后，三个模型分别在另四份不同文档的 16 个 token 上验证。模型只装载一次。每条试验比较原权重和原编辑、换坐标后的同一编辑、搬运的 KV，以及新权重重新预填的 KV。前缀有 12 个 token，后缀 4 个。

| 新前缀上的最大绝对 logit 差 | TinyStories | Pythia | SmolLM2 |
| --- | ---: | ---: | ---: |
| 只取负，整个词表及坐标一致的编辑 | 0 | 0 | 0 |
| 同步搬运缓存后，与重新预填比较 | 0 | 0 | 0 |
| 继续使用尚未搬运的父态缓存 | 1.62531 | 2.78125 | 0.41113 |
| 继续写旧编辑地址 | 9.35968 | 11.07813 | 2.875 |
| 相同新前缀，四分之一转与父态比较 | 0.000062 | 0.27344 | 0 |

12 个检查点－文档组合的全部已观测缓存坐标也数值相同。这里测的是原生 CPU 的最大绝对误差，零表示逐元素数值相等，未区分浮点正负零的编码。它给出了有条件的既有缓存复用途径。此调查未计时，且不授权将无关权重编辑的旧缓存继续用于新模型。[递归候选、分隔文档与冻结预测](../fixtures/specimen_lab/attention-numerics-protocol.json) · [独立前缀验证](../fixtures/specimen_lab/evidence/attention-numerics.json)

## 从头写出的向量能恢复多少注意力

固定某个查询实际可见的 n 个键 K 和值 V。观察头输出 m=pᵀV，先将候选 p 限定为概率行。任意两种相同写出满足 (p−p′)ᵀ[1,V]=0。其零空间维数精确为 n−rank([1,V])。Atlas 对储存的二进制浮点值作精确有理运算。求出非零依赖后，将其正负部分分别归一化，再各与均匀分布等权混合，就得到两个严格正的分布，TV 精确为 1/2，产生逐坐标相同的头输出。[概率零空间的研究](https://arxiv.org/abs/1908.04211)

接着再问固定 K 的 softmax 是否能达到这些概率。这里允许选择一个自由的实值查询，温度缩放吸收到查询中。

- 若 rank([1,K])=n，则任何严格正的概率行都能通过解 Kq+c1=log p 得到。此时上面的歧义见证确实可达。
- 若每个键坐标都是值的仿射函数，同一值均值推出同一键均值。对 p=softmax(Kq)、p′=softmax(Kq′)，两个方向 KL 之和为 (q−q′)ᵀKᵀ(p−p′)。同键均值使它等于零，于是两个分布相同。即使存在大量仿射概率歧义，限制到查询可达分布后仍可唯一。
- 两个条件均不成立时保留未判定。给定有限查询，还能尝试构造精确相撞的两个分布。例如 K=(−1,0,1)，V=(1,0,1)，取 q=±log 2。注意力行分别为 (4,2,1)/7 与 (1,2,4)/7，TV 为 3/7，写出的值同为 5/7。把 V 换成 K 后，第二条给出所有实值查询上的唯一性证明。

在三个检查点的真实缓存中，对第 0 层第一个 KV 头读取同一组四份文档。每份前缀共 72 个 token，考察普通因果注意力的前 8、24、72 个可见位置。Pythia 和 SmolLM2 的故事、手册在 8 个位置时都有固定 K 可达的歧义。代码和唐诗在 8 个位置时，值的仿射独立性已经保证唯一。到 24 个位置，这两模型的四种材料全都存在严格正、TV 为 1/2、同一头写出的固定 K 可达概率对。TinyStories 在 72 个位置上已有 67 维仿射零空间，是否存在固定 K 可达的不同概率对仍未由这两个条件判定。72 个位置的 Pythia、SmolLM2 也保留未判定。结论绑定到实际读到的可见行、层和头。全词表输出允许更多不可识别性，自然语料能否诱发这两种查询又需要相应输入或上游干预的证据。[逐文档精确秩与整数见证](../fixtures/specimen_lab/evidence/attention-identifiability.json)

另行装载三个检查点，每次读回与首轮摘要相同的原始 K/V 行。独立验证器对整数矩阵做精确秩计算，并将每个零向量乘回原始值矩阵。36 个面板的 108 项秩计算、32 份整系数歧义见证均通过，其中 12 个面板满足固定键的满分数秩条件。原始数据只有 155 KB，可以直接复核这些结论。[可独立运算的缓存行](../fixtures/specimen_lab/evidence/attention-visible-rows.json) · [独立验证记录](../fixtures/specimen_lab/evidence/attention-rank-verification.json)

## 在同一真实前缀改变 Q 并读取实际注意力

在 Pythia 的 24 个位置已有固定键可达的歧义。Atlas 接着在每篇材料重新预填前 23 个词，给同一实例的第 24 个词选出一对实际 V 完全相同而注意力概率不同的位置，按原概率差最大的配对交换概率。这样构造的目标混合在给定 V 上具有相同的均值。对这一批实际存储的 K 和实测旋转算子，Atlas 解出产生互换分数的查询位移。若线性层输入是 h，则理想更新为 ΔW=Δq hᵀ/‖h‖²。程序将它写入原 FP16 的 Q 投影行，再以同一份前缀缓存实际推进一词。逐元素舍入可改变存储增量的精确秩。第 0 层单独切到能够读出注意力的 eager 实现，其余层保留原计算。每次都核对输入 h 和整组 K、V 逐值相同，并在撤回后重放原注意力和全词表。

| 首层第一查询头，第 24 个词 | 所求概率交换 TV | 实物观察 TV | 头写出最大绝对差 | 全词表最大 logit 差 |
| --- | ---: | ---: | ---: | ---: |
| 故事 | 0.13337 | 0.14455 | 0.007080 | 0.06250 |
| 技术手册 | 0.01558 | 0.01688 | 0.000549 | 0.03125 |
| 数学 Python | 0.01200 | 0.01341 | 0.000793 | 0.03906 |
| 唐诗 | 0.02329 | 0.02439 | 0.000732 | 0.03906 |

四份文档的目标概率与实际概率的 L1 差介于 0.00228 和 0.02236。实数可达证书给出精确相等的输出，FP16 物理干预提供了可复验的近似和误差。在所有层都切换 eager 的初次运行中，原边界的严格复现检查失败。缩小观测内核的改动后四份原边界全部通过。实验回答的是施加 Q 权重干预后的可达性。[冻结干预](../fixtures/specimen_lab/attention-query-protocol.json) · [实际注意力、投影误差与前向收据](../fixtures/specimen_lab/evidence/attention-query-witness.json)

## 复算

`atlas worker --request-file <请求.json> --device cpu` 使用操作名 `attention_coordinates`。给 `forms`、`entries`、`budget` 可在指定系数范围枚举精确矩阵。给 `keys`、`values` 可直接算固定键值的可识别条件。可选 `base_two_queries` 对整数二进对数作精确碰撞检验。给 `model`、`bindings`、`transforms`、`edit`、`documents` 可实写仿射层。绑定接受模块路径、权重的物理输出轴、行或列以及可选的权重和偏置属性。融合矩阵、转置存储、自定义属性名和多个共享 KV 的查询伙伴均可按坐标表达。可选缓存绑定由请求提供。给 `value_observation` 可把真实缓存交给精确运算。每次实物研究在恢复父态后核验储存指纹，撤销失败的 Worker 会卸载该实例。

```text
python -B -m examples.attention_coordinates run fixtures/specimen_lab/attention-coordinate-protocol.json <模型目录> <atlas可执行文件> <工作目录>
python -B -m examples.attention_coordinates run fixtures/specimen_lab/attention-numerics-protocol.json <模型目录> <atlas可执行文件> <独立文档工作目录>
python -B -m examples.attention_identifiability run fixtures/specimen_lab/attention-identifiability-protocol.json <模型目录> <atlas可执行文件> <值矩阵工作目录>
python -B -m examples.attention_query_witness run fixtures/specimen_lab/attention-query-protocol.json <模型目录> <atlas可执行文件> <实际查询工作目录>
python -B -m examples.verify_attention_identifiability verify fixtures/specimen_lab/attention-identifiability-protocol.json fixtures/specimen_lab/evidence/attention-identifiability.json fixtures/specimen_lab/evidence/attention-visible-rows.json <核验结果.json>
```

