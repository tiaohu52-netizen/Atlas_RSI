# Atlas 组件目录与执行

本 crate 将各组件的计算登记到一个目录。每项操作声明输入类型、输出类型和执行条件。
`atlas component catalog` 列出实际加载的操作。`component invoke` 调用单项操作，
`component compose` 执行声明的组合。

`capability plan` 和 `cooperate` 使用同一目录查找输入来源和计算路径。求值时，共享计划
会复用同一份输入上的相同步骤。外部测量由后端提供，已有读数可从会话或存储中读取。

用户可通过 `ATLAS_MATH_METHODS` 加载已声明的公式方法，通过 `ATLAS_COMPOSITIONS` 加载
组合定义。请求与结果格式见[协议](../../PROTOCOL.md)。
