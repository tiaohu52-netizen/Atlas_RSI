# Atlas 的语义候选比较

输入为调用方明确提供的标签、候选分数和测量出处。本 crate 检查候选与测量身份，
计算候选覆盖、熵、排序，以及不同输入间的可比变化。结果支持的是给定标签和观测条件下的比较。

类型在 [src/lib.rs](src/lib.rs) 中定义。用 `atlas component catalog` 和
`atlas schema --list` 查看本次运行加载的操作与类型。
