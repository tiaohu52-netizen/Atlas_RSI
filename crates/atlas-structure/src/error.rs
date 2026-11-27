//! 显式错误。
//!
//! **这里只放「文档本身不成立」的情况**：id 重复、输入悬空、有环、模式自相矛盾。
//! 结构信息读不出来（没声明形状、没声明单位、找不到某原语的节点）一律走
//! [`crate::MissingStructure`]，不是错误——设计 §2.5 明确写的是「识别不了时记 `missing`
//! （并给出缺什么结构信息）」，把它变成运行失败就等于「读不出来的模型不许进入」，
//! 违反 ATLAS.md 判据 1。

/// 本 crate 的错误集合。
#[derive(Debug, thiserror::Error)]
pub enum StructureError {
    /// 空 id 无法寻址。
    #[error("节点 id 为空")]
    EmptyNodeId,
    /// id 重复会让「同一个对象」有两种地址。
    #[error("节点 id 重复：{0}")]
    DuplicateNode(String),
    /// 输入指向不存在的节点。
    #[error("节点 {node} 的输入 {input} 不在图中")]
    UnknownInput {
        /// 引用方节点。
        node: String,
        /// 被引用的名字。
        input: String,
    },
    /// 自环。
    #[error("节点 {0} 以自己的输出为输入")]
    SelfInput(String),
    /// 环：谁产生谁不可判定，不静默断环。
    #[error("数据流存在环，环上节点：{0}")]
    Cyclic(String),
    /// 空模式没有可匹配的结构。
    #[error("模式 {0} 没有任何节点")]
    PatternEmpty(String),
    /// 模式里的边或谓词引用了未声明的变量。
    #[error("模式 {id} 引用了未声明的节点变量 {var}")]
    PatternUnknownVar {
        /// 模式 id。
        id: String,
        /// 变量名。
        var: String,
    },
    /// 模式变量重复。
    #[error("模式 {0} 的节点变量重复：{1}")]
    DuplicatePatternVar(String, String),
    /// 模式 id 重复会让标注结果无法追溯到定义。
    #[error("模式 id 重复：{0}")]
    DuplicatePattern(String),
    /// 一条属性谓词必须至少给一个条件，否则它是恒真的装饰。
    #[error("模式 {0} 的属性谓词没有任何条件（key={1}）")]
    PatternPredicateEmpty(String, String),
    /// `kind` 列表为空同理是恒真装饰。
    #[error("模式 {0} 的节点 {1} 没有声明任何原语")]
    PatternKindEmpty(String, String),
    /// 路径传递边的中转名单里有空原语名：那等于允许路径穿过一种不存在的节点，
    /// 会让本该挡住的边莫名放行。
    #[error("模式 {0} 的边 {1} 的中转名单里有空原语名")]
    PatternViaEmpty(String, String),
    /// 请求引用了不存在的分发模式：拼错必须是错误，静默忽略会假装模式集没变。
    #[error("分发模式里没有 `{0}`；现有 {1}")]
    UnknownShippedPattern(String, String),
    /// 分发数据本身不合法（随二进制打包时由测试守住）。
    #[error("分发模式数据无法解析：{0}")]
    PatternData(String),
    /// 端口 schema 漂移。
    #[error("schema 不符：期望 {expected}，得到 {found}")]
    SchemaMismatch {
        /// 期望值。
        expected: String,
        /// 实际值。
        found: String,
    },
    /// 覆盖比例越界（只在构造标注时防御内部错误）。
    #[error("覆盖比例必须在 [0,1]，得到 {0}")]
    BadRatio(f64),
}
