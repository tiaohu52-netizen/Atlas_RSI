# Atlas Python 运行时

本包提供模型适配器、探针与嵌入式观测节点。公开命令入口是 Rust 的 `atlas`；
模型相关命令通过 `atlas model …` 调用此运行时，也可以通过 `atlas_runtime.api` 使用。

执行模型需要安装 `pyproject.toml` 中声明的依赖，并提供相应的模型权重、数据和运行设备。
命令和各组件的职责见[项目总索引](../WORKSPACE_INDEX.md)，请求和响应见[协议](../PROTOCOL.md)。
