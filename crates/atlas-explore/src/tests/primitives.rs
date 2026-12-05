//! 干预原语校验：未知原语、缺失消融目标、不支持的位宽都必须被拒绝。

use crate::{ExploreError, Primitive, PrimitiveKind, TargetCatalog, SUPPORTED_BITS};

// -----------------------------------------------------------------------
// 负例 2：未知原语报错（EXPLORE §3 验收 5）
// -----------------------------------------------------------------------

#[test]
fn unknown_primitive_is_refused() {
    let error = PrimitiveKind::from_name("frobnicate").expect_err("未知原语必须报错");
    let message = error.to_string();
    assert!(message.contains("未知原语"), "错误信息要说明：{message}");
    assert!(
        message.contains("mount") && message.contains("quantize"),
        "错误信息要列出可用原语：{message}"
    );
    assert!(matches!(error, ExploreError::UnknownPrimitive { .. }));
}

// -----------------------------------------------------------------------
// 负例 3：消融不存在的头报错（EXPLORE §3 验收 5）
// -----------------------------------------------------------------------

#[test]
fn ablate_missing_head_is_refused() {
    let catalog = TargetCatalog::new(
        vec!["L0".to_string(), "L1".to_string()],
        vec!["L0H0".to_string(), "L0H1".to_string()],
        vec!["mlp.0".to_string()],
    );
    let primitive = Primitive::ablate("heads.L0H9");
    let error = primitive
        .validate(&catalog)
        .expect_err("消融不存在的头必须报错");
    let message = error.to_string();
    assert!(
        message.contains("消融目标不存在"),
        "错误信息要说明：{message}"
    );
    assert!(
        message.contains("L0H0"),
        "错误信息要给出已知目标：{message}"
    );
    assert!(matches!(error, ExploreError::AblateTargetMissing { .. }));
}

#[test]
fn ablate_existing_head_is_accepted() {
    let catalog = TargetCatalog::new(
        vec!["L0".to_string()],
        vec!["L0H0".to_string(), "L0H1".to_string()],
        vec![],
    );
    Primitive::ablate("heads.L0H0")
        .validate(&catalog)
        .expect("存在的头应通过");
    Primitive::ablate("heads.L0H0_L0H1")
        .validate(&catalog)
        .expect("区间内的头都存在，应通过");
}

#[test]
fn ablate_range_with_missing_member_is_refused() {
    let catalog = TargetCatalog::new(vec!["L0".to_string()], vec!["L0H0".to_string()], vec![]);
    // L0H1 不存在 ⇒ 整个区间不合法（不能只消融「存在的那一半」）。
    assert!(matches!(
        Primitive::ablate("heads.L0H0_L0H1").validate(&catalog),
        Err(ExploreError::AblateTargetMissing { .. })
    ));
}

// -----------------------------------------------------------------------
// 负例 4：不支持的位宽报错（EXPLORE §3 验收 5）
// -----------------------------------------------------------------------

#[test]
fn unsupported_bits_is_refused() {
    let error = Primitive::quantize(5, None).expect_err("位宽 5 必须拒绝");
    let message = error.to_string();
    assert!(
        message.contains("不支持的位宽：5"),
        "错误信息要说明：{message}"
    );
    assert!(
        message.contains("8/6/4/3/2"),
        "错误信息要列出支持集：{message}"
    );
    assert!(matches!(error, ExploreError::UnsupportedBits { bits: 5 }));
    // 构造器会拦 ⇒ 直接构出来的也必须被 validate 拦下。
    let raw = Primitive::Quantize {
        bits: 5,
        scheme: None,
    };
    assert!(matches!(
        raw.validate(&TargetCatalog::default()),
        Err(ExploreError::UnsupportedBits { bits: 5 })
    ));
}

#[test]
fn supported_bits_are_accepted() {
    for bits in SUPPORTED_BITS {
        Primitive::quantize(bits, None).expect("支持集内的位宽应通过");
    }
}

#[test]
fn unsupported_bits_names_the_missing_decoder_not_an_undefined_width() {
    // 5 bit 是可定义的位宽；Atlas 只是没有它的解包口径。诚实说法是「缺后端」，
    // 不是「这个位宽不存在」。
    let error = Primitive::quantize(5, None).expect_err("5 bit 不在已实现的打包口径里，必须拒绝");
    let message = error.to_string();
    assert!(
        message.contains("需要后端"),
        "位宽拒绝要说清缺的是解码后端：{message}"
    );
    assert!(
        !message.contains("无定义") && !message.contains("不可能"),
        "不得把未实现写成做不到：{message}"
    );
}

