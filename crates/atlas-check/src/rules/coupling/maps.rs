use super::*;

pub(super) fn maps_violations(maps: &CouplingMaps) -> Vec<String> {
    let mut out = Vec::new();
    for (name, value) in [("model", &maps.model), ("basis", &maps.basis)] {
        if value.trim().is_empty() {
            out.push(format!(
                "{name} 为空：算子导出必须说明属于哪次测量与哪个坐标系"
            ));
        }
    }
    if maps.maps.is_empty() {
        out.push("maps 为空：求解域至少有一个 (layer,tap,block) 格点".to_string());
    }
    let mut keys = BTreeSet::new();
    for (index, map) in maps.maps.iter().enumerate() {
        let at = format!("maps[{index}]");
        if !keys.insert((map.small_layer, map.big_tap, map.block.clone())) {
            out.push(format!(
                "{at} 的 (small_layer={}, big_tap={}, block={:?}) 重复",
                map.small_layer, map.big_tap, map.block
            ));
        }
        if map.dim_b == 0 || map.dim_g == 0 {
            out.push(format!(
                "{at} 的 dim_b={} / dim_g={}：降维基维数必须为正",
                map.dim_b, map.dim_g
            ));
            continue;
        }
        let expected = map.dim_b.saturating_mul(map.dim_g);
        if map.operator.len() != expected {
            out.push(format!(
                "{at}.operator 长度 {} 与 dim_b×dim_g={expected} 不一致",
                map.operator.len()
            ));
        }
        if map.operator.iter().any(|value| !value.is_finite()) {
            out.push(format!("{at}.operator 含非有限值：算子必须可执行"));
        }
    }
    out
}

