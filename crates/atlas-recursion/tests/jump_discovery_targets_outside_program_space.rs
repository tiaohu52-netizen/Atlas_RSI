//! 跳跃任务面上的发现靶子必须落在程序空间之外（novelty 守卫）。
//!
//! `rsi/tasks.rs` 立了守卫：靶子族（`DISCOVERY_KINDS`）的种植真值必须落在**现有程序
//! 空间之外**——真值被程序空间解出就换格点重种，直到落在外面为止。守卫的判据是
//! 「这一族的 kinds 整片等于 `DISCOVERY_KINDS`」。
//!
//! 跳跃面（`rsi/jump.rs`）传进去的是**混合切片**（`TASK_KINDS ++ DISCOVERY_KINDS`），
//! 整片相等永远不成立 ⇒ 跳跃面上的 4 个发现靶子全部走 `planted`、没有走
//! `plant_target` ⇒「靶子真值落在程序空间之外」这条不变量在跳跃面上失效：
//! 靶子会**被随带程序解出**，于是它不再是待发现的债（`debt_burned` 少算），
//! 「跳」也就不再是跳。
//!
//! 改前实测（`atlas rsi jump --seed S --difficulty 3 --dev 24 --sealed 40`）：
//! 封存面 40 题里有 20 个标准任务（8 种轮转，每 8 个 4 标准 4 靶子），
//! 但种子 1 / 14 / 15 的 `baseline_solvable` 是 **21**、种子 16 是 **22**：
//! 多出来的就是本该落在程序空间之外、却落在里面的靶子。这四个种子就是复现口。
//!
//! 这个测试守住修复后的不变量：跳跃封存面上**只有**标准种类的任务能被随带程序
//! 解出，发现靶子一个都不行；每一个发现靶子都是待燃烧的债。

use atlas_recursion::rsi::env::RsiSplitSizes;
use atlas_recursion::rsi::jump::{run_jump, RsiJumpRequest};

/// 复现缺陷用的种子：改前它们的跳跃封存面上有发现靶子被随带程序解出。
const SEEDS: [u64; 4] = [1, 14, 15, 16];
const DIFFICULTY: u32 = 3;
const DEV: usize = 24;
const SEALED: usize = 40;
/// 跳跃面的 kinds 是 `TASK_KINDS ++ DISCOVERY_KINDS`（8 种），按任务下标轮转：
/// 每 8 个任务里 4 个是标准种类、4 个是发现靶子。
const KINDS: usize = 8;
const STANDARD_PER_BLOCK: usize = 4;

fn standard_tasks(total: usize) -> usize {
    (0..total).filter(|index| index % KINDS < STANDARD_PER_BLOCK).count()
}

#[test]
fn jump_discovery_targets_are_outside_the_baseline_program_space() {
    for seed in SEEDS {
        let request = RsiJumpRequest {
            seed,
            difficulty: DIFFICULTY,
            split: RsiSplitSizes { train: 40, dev: DEV, sealed: SEALED },
            discovery_seed: 0x00AB_CDEF_0123_4567,
        };
        let jump = run_jump(&request).expect("跳跃必须跑得起来");
        let standard = standard_tasks(jump.surface_tasks);
        assert_eq!(jump.surface_tasks, SEALED, "封存面任务数变了：判定口径要一起重算");
        assert_eq!(
            jump.baseline_solvable, standard,
            "种子 {seed}：发现靶子被随带程序解出了——baseline_solvable 只能是 {standard} 个标准任务\n\
             （多出来的就是本该落在程序空间之外、却落在里面的靶子）"
        );
        assert_eq!(jump.baseline_unsolvable, SEALED - standard);
        assert_eq!(
            jump.debt_burned, SEALED - standard,
            "种子 {seed}：每个发现靶子都必须是待燃烧的债（被随带程序解出的靶子不是债）"
        );
    }
}
