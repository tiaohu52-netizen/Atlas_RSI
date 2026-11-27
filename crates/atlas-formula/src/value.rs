//! 求值层的值：标量、匿名数组/矩阵，以及带**命名轴**的张量载荷。
//!
//! 维度是声明带来的事实（切片 / bundle 的 `shape`），不是从数据长度反推的猜测：
//! 逐行、逐列、按轴归约都读它，因此高秩载荷永远不会被静默展平或重塑。

use crate::ast::Rank;


/// 公式求值时的值：标量、一维数组、秩 2 载荷，或带命名轴的秩 ≥ 1 / 秩 ≥ 3 张量。
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// 标量（秩 0）。
    Scalar(f64),
    /// 一维数值数组（秩 1，匿名轴）。
    Vector(Vec<f64>),
    /// 秩 2：行主序数据 + 声明的两条维度（`rows × cols`，`data.len() == rows * cols`）。
    ///
    /// 维度是**声明**带来的事实（切片的 `shape`），不是从数据长度反推的猜测：
    /// 逐行 / 逐列 / 按轴归约都读它，因此秩 2 载荷永远不会被静默展平。
    Matrix {
        /// 行数（axis=0 的长度）。
        rows: usize,
        /// 列数（axis=1 的长度）。
        cols: usize,
        /// 行主序元素。
        data: Vec<f64>,
    },
    /// 张量：秩 ≥ 3，或秩 1 / 2 但带**命名轴**（`Vector` / `Matrix` 表达不了名字）。
    ///
    /// 匿名轴用 [`Axis::name`] = `None` 表示。行主序布局与 `Matrix` 同一口径。
    Tensor(Tensor),
}

/// 一条声明的轴：可选的名字 + 长度。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Axis {
    /// 轴名；`None` 是匿名轴，永不参与名字查找。
    pub name: Option<String>,
    /// 这一维的长度（≥ 0）。
    pub len: usize,
}

impl Axis {
    /// 匿名轴。
    pub fn anonymous(len: usize) -> Self {
        Self { name: None, len }
    }

    /// 命名轴。
    pub fn named(name: impl Into<String>, len: usize) -> Self {
        Self {
            name: Some(name.into()),
            len,
        }
    }
}

/// 行主序张量载荷：轴声明 + 元素（`data.len() == axes 长度乘积`）。
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Tensor {
    /// 声明的轴（顺序即数据布局顺序）。
    pub axes: Vec<Axis>,
    /// 行主序元素。
    pub data: Vec<f64>,
}

impl Tensor {
    /// 由轴构造匿名张量；调用方保证 `data.len()` 与轴长度乘积一致
    /// （不一致是声明与载荷矛盾，报错，不截断也不补齐）。
    pub fn new(axes: Vec<Axis>, data: Vec<f64>) -> Self {
        Self { axes, data }
    }

    /// 各轴的长度。
    pub fn shape(&self) -> Vec<usize> {
        self.axes.iter().map(|axis| axis.len).collect()
    }

    /// 是否存在命名轴。
    pub fn has_names(&self) -> bool {
        self.axes.iter().any(|axis| axis.name.is_some())
    }

    /// 行主序元素总数（按声明轴计算，与 `data.len()` 核对）。
    pub fn element_count(&self) -> Option<usize> {
        self.axes.iter().try_fold(1usize, |acc, axis| acc.checked_mul(axis.len))
    }

    /// 由维数得到秩；与 [`Rank::from_arity`] 同一口径。
    pub fn rank(&self) -> Rank {
        Rank::from_arity(self.axes.len()).unwrap_or(Rank::Scalar)
    }
}

impl Value {
    /// 标签（用于错误信息）。
    pub fn label(&self) -> &'static str {
        match self {
            Self::Scalar(_) => "标量",
            Self::Vector(_) => "数组",
            Self::Matrix { .. } => "秩 2 矩阵",
            Self::Tensor(_) => "张量",
        }
    }

    /// 这一份值的秩。
    pub fn rank(&self) -> Rank {
        match self {
            Self::Scalar(_) => Rank::Scalar,
            Self::Vector(_) => Rank::Vector,
            Self::Matrix { .. } => Rank::Matrix,
            Self::Tensor(tensor) => tensor.rank(),
        }
    }

    /// 报错用的秩描述（含「秩 0 / 1 / 2 / 秩 n 张量」字样）。
    pub fn rank_label(&self) -> String {
        self.rank().label()
    }

    /// 行主序元素（标量视为单元素）。
    pub fn elements(&self) -> &[f64] {
        match self {
            Self::Scalar(value) => std::slice::from_ref(value),
            Self::Vector(values) => values,
            Self::Matrix { data, .. } => data,
            Self::Tensor(tensor) => &tensor.data,
        }
    }

    /// 元素总数。
    pub fn count(&self) -> usize {
        self.elements().len()
    }

    /// 秩 2 匿名载荷的两条维度；不是匿名秩 2 时 `None`。
    ///
    /// 带命名轴的秩 2 值是 [`Value::Tensor`]，这里看得到 `None`——用 [`Value::shape`]
    /// 读它的轴（新 API 有意分开：旧调用点拿到 `None` 说明「不是它们认识的匿名矩阵」）。
    pub fn dims(&self) -> Option<(usize, usize)> {
        match self {
            Self::Matrix { rows, cols, .. } => Some((*rows, *cols)),
            _ => None,
        }
    }

    /// 声明的轴与各轴长度；标量 / `Vector` / 匿名 `Matrix` 给出匿名轴视图，
    /// 让调用点能区分「秩 2 匿名」与「秩 2 命名」两种载荷。
    pub fn shape(&self) -> (Vec<Axis>, Vec<usize>) {
        match self {
            Self::Scalar(_) => (Vec::new(), Vec::new()),
            Self::Vector(values) => (
                vec![Axis::anonymous(values.len())],
                vec![values.len()],
            ),
            Self::Matrix { rows, cols, .. } => {
                (vec![Axis::anonymous(*rows), Axis::anonymous(*cols)], vec![*rows, *cols])
            }
            Self::Tensor(tensor) => (tensor.axes.clone(), tensor.shape()),
        }
    }

    /// 统一成张量视图：`Scalar` → 0 轴、`Vector` / `Matrix` → 匿名轴张量。
    ///
    /// 内核内部的形状数学全部走这个视图，保证「按轴」的语义对四种载荷同一条实现；
    /// 匿名轴的求和顺序与旧的逐元素实现逐位一致（行主序、外层在前）。
    pub(crate) fn to_tensor(&self) -> Tensor {
        match self {
            Self::Scalar(value) => Tensor {
                axes: Vec::new(),
                data: vec![*value],
            },
            Self::Vector(values) => Tensor {
                axes: vec![Axis::anonymous(values.len())],
                data: values.clone(),
            },
            Self::Matrix { rows, cols, data } => Tensor {
                axes: vec![Axis::anonymous(*rows), Axis::anonymous(*cols)],
                data: data.clone(),
            },
            Self::Tensor(tensor) => tensor.clone(),
        }
    }

    /// 把内核结果降回旧形态：轴数 ≤ 2 且全部匿名时还原 `Scalar` / `Vector` / `Matrix`
    /// （外部消费者只认识这三种载荷，且旧函数从不返回张量）；
    /// 带命名轴或秩 ≥ 3 的结果保持 [`Value::Tensor`]。
    pub(crate) fn demote(tensor: Tensor) -> Self {
        let named = tensor.has_names();
        match (named, tensor.axes.len()) {
            (true, _) | (_, 3..) => Self::Tensor(tensor),
            // 0 条轴的张量按构造必有恰好一个元素（轴长度乘积 = 1），没有缺元素可言。
            (_, 0) => Self::Scalar(
                tensor
                    .data
                    .first()
                    .copied()
                    .expect("零轴张量按构造只有一个元素；出现空载荷是内核内部错误"),
            ),
            (_, 1) => Self::Vector(tensor.data),
            (_, 2) => Self::Matrix {
                rows: tensor.axes[0].len,
                cols: tensor.axes[1].len,
                data: tensor.data,
            },
        }
    }
}
