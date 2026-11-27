# 外部训练执行器

这里的脚本加载模型、执行训练或干预，再把指定观测交给 Atlas。运行时的依赖方向为
`external/executors → atlas_runtime`。Rust CLI 和 Python worker 提供测量与求值，训练循环在此运行。

标本训练和生成的调用方法见[标本实验](../../docs/SPECIMEN_LAB.md)。
训练前参照及训练过程的审计方式见[训练参照](../../docs/TRAINING_REFERENCE.md)。
