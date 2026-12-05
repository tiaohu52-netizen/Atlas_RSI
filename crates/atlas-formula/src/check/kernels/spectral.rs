//! 谱与轴内核的类型规则（`check/kernels.rs` 中「谱 / 按轴归约」这一族）。
//!
//! 每个原语只看秩与命名轴，输出是一条匿名轴上的谱或元素单位的平方：这是内核对
//! 单位多态的陈述，不是估计量白名单。

use super::*;

pub(super) fn spectral(
    name: &str,
    slots: &[Slot],
    ast_args: &[Expr],
    subst: &mut Subst,
    context: &str,
) -> Result<Inferred, FormulaError> {
    match name {
        // 轴内核只吃秩 2：逐行、逐列、按栈轴的均值 / 方差都要知道两条声明的维度。
        // 实对称矩阵的特征值：输入是矩阵，输出是**一条匿名轴上的谱**。
        // 维度就是元素单位（特征值与矩阵元素同量纲：Gram 的元素是 `u^2`，它的谱也是 `u^2`），
        // 不在这里为某个具体量写死名字；方阵与对称性是运行时事实，求值端点名拒。
        // 降序排一条载荷（`sort_desc`）：秩 1 进、秩 1 出，长度与单位都不变。
        // 为什么要它：`spectral_gap` / `top2_share` 这类量要的是**有序谱的第 k 个**，
        // 而 `max` 只给最大者、`argmax` 只给位置。用「把最大值置零再取 max」绕过会在
        // 重根（λ1 = λ2 ⇒ 真间隙是 0）上给出错误的间隙，所以排序本身必须是语言里的事实。
        // 秩 ≥ 2 拒：沿哪条轴排是新的口径，还没定（不是「顺手支持一下」）。
        "sort_desc" => {
            if slots.len() != 1 {
                return Err(arity_error(context, name, 1, slots.len()));
            }
            let value = slots[0].value(context, name, 0)?;
            require_rank(context, name, Rank::Vector, value)?;
            Ok(Inferred {
                dim: value.dim.clone(),
                rank: Rank::Vector,
                unit: nominal_of(value, subst),
                axes: value.axes.clone(),
            })
        }
        "eigvalsh" => {
            if slots.len() != 1 {
                return Err(arity_error(context, name, 1, slots.len()));
            }
            let value = slots[0].value(context, name, 0)?;
            require_rank(context, name, Rank::Matrix, value)?;
            Ok(Inferred {
                dim: value.dim.clone(),
                rank: Rank::Vector,
                unit: nominal_of(value, subst),
                axes: vec![String::new()],
            })
        }
        // `svdvals`：任意 m×n 矩阵 → 降序奇异值向量。与 `eigvalsh` 同一条秩规则，
        // 但**不要求对称**——奇异值对任意实矩阵有定义；单位同矩阵元素单位
        // （奇异值与元素同量纲），轴是新声明的匿名轴。
        "svdvals" => {
            if slots.len() != 1 {
                return Err(arity_error(context, name, 1, slots.len()));
            }
            let value = slots[0].value(context, name, 0)?;
            require_rank(context, name, Rank::Matrix, value)?;
            Ok(Inferred {
                dim: value.dim.clone(),
                rank: Rank::Vector,
                unit: nominal_of(value, subst),
                axes: vec![String::new()],
            })
        }
        "row_span_residual" => {
            if slots.len() != 3 {
                return Err(arity_error(context, name, 3, slots.len()));
            }
            let span = slots[0].value(context, name, 0)?;
            let queries = slots[1].value(context, name, 1)?;
            let cutoff = slots[2].value(context, name, 2)?;
            require_rank(context, name, Rank::Matrix, span)?;
            require_rank(context, name, Rank::Matrix, queries)?;
            require_rank(context, name, Rank::Scalar, cutoff)?;
            require_dimensionless(context, name, cutoff, subst)?;
            if !axes_compatible(&span.axes[1..], &queries.axes[1..]) {
                return Err(rank_error(context, name, span, queries, "两组行的特征轴必须一致"));
            }
            Ok(queries.clone())
        }
        "norm_rows" | "norm_cols" | "mean_axis0" => {
            if slots.len() != 1 {
                return Err(arity_error(context, name, 1, slots.len()));
            }
            let value = slots[0].value(context, name, 0)?;
            require_rank(context, name, Rank::Matrix, value)?;
            Ok(Inferred {
                dim: value.dim.clone(),
                rank: Rank::Vector,
                unit: nominal_of(value, subst),
                axes: vec![String::new()],
            })
        }
        // 逐位置**方差**：维度上就是元素单位的平方，与 `dot -> u*v` 同一条代数，
        // 不在 Rust 里为某个量写死「variance」这个名字。
        "var_axis0" => {
            if slots.len() != 2 {
                return Err(arity_error(context, name, 2, slots.len()));
            }
            let value = slots[0].value(context, name, 0)?;
            require_rank(context, name, Rank::Matrix, value)?;
            let ddof = slots[1].value(context, name, 1)?;
            if ddof.rank != Rank::Scalar {
                return Err(FormulaError::new(
                    "unit",
                    usize::MAX,
                    format!(
                        "公式 `{context}` 的 `var_axis0` ddof 需要标量，收到{}",
                        ddof.rank.label()
                    ),
                ));
            }
            let Some(ddof) = ast_args.get(1).and_then(literal_number) else {
                return Err(FormulaError::new(
                    "unit",
                    usize::MAX,
                    format!(
                        "公式 `{context}` 的 `var_axis0` ddof 必须是字面常数（0=总体方差，1=样本方差）；\
                         口径必须写在公式数据里，不能运行时猜"
                    ),
                ));
            };
            if !ddof.is_finite() || ddof < 0.0 || ddof.fract() != 0.0 {
                return Err(FormulaError::new(
                    "unit",
                    usize::MAX,
                    format!("公式 `{context}` 的 `var_axis0` ddof 必须是有限非负整数，收到 {ddof}"),
                ));
            }
            let dim = normalize(&value.dim, subst);
            Ok(Inferred {
                dim: dim.mul(&dim),
                rank: Rank::Vector,
                unit: None,
                axes: vec![String::new()],
            })
        }
        other => unreachable!("`spectral` 只接谱 / 轴族原语，收到 `{other}`"),
    }
}
