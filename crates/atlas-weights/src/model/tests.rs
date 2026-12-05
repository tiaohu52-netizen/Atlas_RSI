use std::collections::BTreeMap;

use atlas_core::tensor::TensorRef;
use atlas_store::Store;
use serde_json::Value;

use super::*;
use crate::edit::{PreservationConstraint, RankOneTerm, WeightEdit};

#[test]
fn model_edit_rejects_a_tensor_reference_from_another_parent_version() {
    let root = std::env::temp_dir().join(format!("atlas-versioned-target-{}", std::process::id()));
    let store = Store::open(&root).unwrap();
    let current = write_tensor(
        &store,
        "w",
        "fixture/w",
        vec![1, 2],
        WeightDtype::F32,
        &[1.0, 2.0],
    )
    .unwrap();
    let mut version = ModelVersion {
        schema: SCHEMA_MODEL_VERSION.into(),
        backend: "fixture".into(),
        configuration: serde_json::json!({"label": "original"}),
        tensors: BTreeMap::from([("w".into(), current)]),
        parent: None,
        edit: None,
    };
    let stale_parent = version.save(&store).unwrap();
    version.configuration = serde_json::json!({"label": "revised"});
    let current_parent = version.save(&store).unwrap();
    assert_ne!(current_parent, stale_parent);

    let request = ModelEditRequest {
        schema: SCHEMA_MODEL_EDIT_REQUEST.into(),
        id: "version-bound-edit".into(),
        edits: vec![WeightEdit {
            id: "shift".into(),
            target: "w".into(),
            alpha: 1.0,
            terms: vec![RankOneTerm {
                coefficient: 1.0,
                u: vec![1.0],
                v: vec![0.0, 1.0],
            }],
            actor: None,
            reason: None,
        }],
        preservation: Vec::new(),
        drift_tolerance: 0.0,
        numeric_tolerance: 1e-12,
    };
    let current_address = address_tensor(
        &store,
        &current_parent,
        &ModelTensorAddressRequest {
            schema: SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST.into(),
            key: "w".into(),
        },
    )
    .unwrap();
    let stale_address = address_tensor(
        &store,
        &stale_parent,
        &ModelTensorAddressRequest {
            schema: SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST.into(),
            key: "w".into(),
        },
    )
    .unwrap();
    assert_eq!(stale_address.tensor, current_address.tensor);
    let result = edit_model(&store, &current_parent, &current_address, &request, None).unwrap();
    assert_eq!(result.target, current_address);
    let stored: ModelEditProgram = store.get_json(&result.edit.program).unwrap();
    assert_eq!(stored.target, current_address);
    verify_edit(&store, &result).unwrap();
    assert!(matches!(
        edit_model(&store, &current_parent, &stale_address, &request, None),
        Err(ModelError::Invalid(_))
    ));

    for change in [
        (|tensor: &mut TensorRef| tensor.digest = "different-digest".into()) as fn(&mut TensorRef),
        |tensor| tensor.dtype = "bf16".into(),
        |tensor| tensor.shape = vec![2, 1],
        |tensor| tensor.frame = "different-frame".into(),
    ] {
        let mut changed_address = current_address.clone();
        change(&mut changed_address.tensor);
        assert!(matches!(
            edit_model(&store, &current_parent, &changed_address, &request, None),
            Err(ModelError::Invalid(_))
        ));
    }

    let mut changed_receipt = result;
    changed_receipt.target = stale_address;
    assert!(matches!(
        verify_edit(&store, &changed_receipt),
        Err(ModelError::Invalid(_))
    ));

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn candidate_records_the_drift_of_the_stored_f32_update() {
    let root = std::env::temp_dir().join(format!("atlas-stored-edit-{}", std::process::id()));
    let store = Store::open(&root).unwrap();
    let values = [-0.026109371334314346, -0.03414464741945267];
    let tensor = write_tensor(
        &store,
        "w",
        "fixture/w",
        vec![1, 2],
        WeightDtype::F32,
        &values,
    )
    .unwrap();
    let parent = ModelVersion {
        schema: SCHEMA_MODEL_VERSION.into(),
        backend: "fixture".into(),
        configuration: Value::Null,
        tensors: BTreeMap::from([("w".into(), tensor.clone())]),
        parent: None,
        edit: None,
    }
    .save(&store)
    .unwrap();
    let request = ModelEditRequest {
        schema: SCHEMA_MODEL_EDIT_REQUEST.into(),
        id: "f32-rounding".into(),
        edits: vec![WeightEdit {
            id: "shift".into(),
            target: "w".into(),
            alpha: 0.5,
            terms: vec![RankOneTerm {
                coefficient: 1.0,
                u: vec![1.0],
                v: vec![0.0, 1.0],
            }],
            actor: None,
            reason: None,
        }],
        preservation: vec![PreservationConstraint {
            id: "sum".into(),
            target: "w".into(),
            rows: vec![1.0, 1.0],
            row_count: 1,
            row_width: 2,
            provenance: None,
        }],
        drift_tolerance: 1e-9,
        numeric_tolerance: 1e-12,
    };
    let target = address_tensor(
        &store,
        &parent,
        &ModelTensorAddressRequest {
            schema: SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST.into(),
            key: "w".into(),
        },
    )
    .unwrap();
    let result = edit_model(&store, &parent, &target, &request, None).unwrap();
    assert!(result.edit.projected_within_tolerance);
    assert!(!result.edit.within_tolerance);
    assert_eq!(result.edit.protected_rows[0].value, [1.1175870895385742e-8]);
    assert_eq!(result.edit.before, tensor.digest);
    let child = ModelVersion::load(&store, &result.model).unwrap();
    assert_eq!(child.parent.as_ref(), Some(&parent));
    assert_eq!(result.edit.after, child.tensors["w"].digest);
    verify_edit(&store, &result).unwrap();
    let mut forged = result.clone();
    forged.edit.within_tolerance = true;
    assert!(verify_edit(&store, &forged).is_err());
    assert_eq!(
        ModelVersion::load(&store, &parent).unwrap().tensors["w"],
        tensor
    );
    assert_eq!(
        edit_model(&store, &parent, &target, &request, None)
            .unwrap()
            .model,
        result.model
    );
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn scaling_a_stored_edit_derives_a_replayable_candidate() {
    let root = std::env::temp_dir().join(format!("atlas-scale-edit-{}", std::process::id()));
    let store = Store::open(&root).unwrap();
    let tensor = write_tensor(
        &store,
        "w",
        "fixture/w",
        vec![1, 2],
        WeightDtype::F32,
        &[-0.026109371334314346, -0.03414464741945267],
    )
    .unwrap();
    let parent = ModelVersion {
        schema: SCHEMA_MODEL_VERSION.into(),
        backend: "fixture".into(),
        configuration: Value::Null,
        tensors: BTreeMap::from([("w".into(), tensor.clone())]),
        parent: None,
        edit: None,
    }
    .save(&store)
    .unwrap();
    let request = ModelEditRequest {
        schema: SCHEMA_MODEL_EDIT_REQUEST.into(),
        id: "half-step".into(),
        edits: vec![WeightEdit {
            id: "shift".into(),
            target: "w".into(),
            alpha: 0.5,
            terms: vec![RankOneTerm {
                coefficient: 1.0,
                u: vec![1.0],
                v: vec![0.0, 1.0],
            }],
            actor: None,
            reason: None,
        }],
        preservation: vec![PreservationConstraint {
            id: "sum".into(),
            target: "w".into(),
            rows: vec![1.0, 1.0],
            row_count: 1,
            row_width: 2,
            provenance: None,
        }],
        drift_tolerance: 1e-9,
        numeric_tolerance: 1e-12,
    };
    let target = address_tensor(
        &store,
        &parent,
        &ModelTensorAddressRequest {
            schema: SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST.into(),
            key: "w".into(),
        },
    )
    .unwrap();
    let applied = edit_model(&store, &parent, &target, &request, None).unwrap();

    let scale = |factor: f64| {
        scale_edit(
            &store,
            &ModelScaleEditRequest {
                schema: SCHEMA_MODEL_SCALE_EDIT_REQUEST.into(),
                id: "scaled-step".into(),
                source: applied.model.clone(),
                factor,
            },
        )
        .unwrap()
    };
    let doubled = scale(2.0);
    assert_eq!(doubled.parent, parent);
    assert_eq!(doubled.target, target);
    assert_eq!(doubled.edit.before, applied.edit.before);
    // F64 理想漂移精确翻倍；落盘漂移按实际字节测量，F32 舍入使其非线性。
    // 这里只断言编辑确实被施加且大于单步，不把舍入误差伪装成线性。
    assert!(
        doubled.edit.delta_frobenius > applied.edit.delta_frobenius
            && doubled.edit.delta_frobenius < 2.1 * applied.edit.delta_frobenius,
        "缩放后存储漂移应增大且保持同量级：{:?} vs {:?}",
        doubled.edit.delta_frobenius,
        applied.edit.delta_frobenius
    );
    verify_edit(&store, &doubled).unwrap();

    let doubled_again = scale_edit(
        &store,
        &ModelScaleEditRequest {
            schema: SCHEMA_MODEL_SCALE_EDIT_REQUEST.into(),
            id: "scaled-step".into(),
            source: doubled.model.clone(),
            factor: 0.5,
        },
    )
    .unwrap();
    // 对缩放后的候选再缩回：α 累计恢复 0.5，落盘字节应与首个候选完全一致。
    // 版本摘要不同是正确行为——清单携带程序 id，不同的程序引用即使字节相同也是不同版本。
    assert_eq!(doubled_again.edit.after, applied.edit.after);
    assert_eq!(
        doubled_again.edit.delta_frobenius,
        applied.edit.delta_frobenius
    );
    assert_ne!(doubled_again.model, applied.model);

    let nulled = scale(0.0);
    assert!(nulled.edit.within_tolerance);
    assert_eq!(nulled.edit.delta_frobenius, 0.0);
    assert_ne!(nulled.model, applied.model);

    let plain = ModelVersion {
        schema: SCHEMA_MODEL_VERSION.into(),
        backend: "fixture".into(),
        configuration: Value::Null,
        tensors: BTreeMap::from([("w".into(), tensor)]),
        parent: Some(parent.clone()),
        edit: None,
    }
    .save(&store)
    .unwrap();
    let error = scale_edit(
        &store,
        &ModelScaleEditRequest {
            schema: SCHEMA_MODEL_SCALE_EDIT_REQUEST.into(),
            id: "scaled-step".into(),
            source: plain,
            factor: 2.0,
        },
    )
    .unwrap_err();
    assert!(matches!(error, ModelError::Invalid(_)), "{error}");

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn mutating_a_stored_edit_follows_declared_directives() {
    let root = std::env::temp_dir().join(format!("atlas-mutate-edit-{}", std::process::id()));
    let store = Store::open(&root).unwrap();
    let tensor = write_tensor(
        &store,
        "w",
        "fixture/w",
        vec![1, 2],
        WeightDtype::F32,
        &[-0.026109371334314346, -0.03414464741945267],
    )
    .unwrap();
    let parent = ModelVersion {
        schema: SCHEMA_MODEL_VERSION.into(),
        backend: "fixture".into(),
        configuration: Value::Null,
        tensors: BTreeMap::from([("w".into(), tensor.clone())]),
        parent: None,
        edit: None,
    }
    .save(&store)
    .unwrap();
    let request = ModelEditRequest {
        schema: SCHEMA_MODEL_EDIT_REQUEST.into(),
        id: "base-edit".into(),
        edits: vec![WeightEdit {
            id: "shift".into(),
            target: "w".into(),
            alpha: 0.5,
            terms: vec![RankOneTerm {
                coefficient: 1.0,
                u: vec![1.0],
                v: vec![0.0, 1.0],
            }],
            actor: None,
            reason: None,
        }],
        preservation: vec![PreservationConstraint {
            id: "sum".into(),
            target: "w".into(),
            rows: vec![1.0, 1.0],
            row_count: 1,
            row_width: 2,
            provenance: None,
        }],
        drift_tolerance: 1.0,
        numeric_tolerance: 1e-12,
    };
    let target = address_tensor(
        &store,
        &parent,
        &ModelTensorAddressRequest {
            schema: SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST.into(),
            key: "w".into(),
        },
    )
    .unwrap();
    let applied = edit_model(&store, &parent, &target, &request, None).unwrap();

    let mutate = |id: &str, mutations: Vec<ModelMutationDirective>| {
        mutate_edit(
            &store,
            &ModelMutateRequest {
                schema: SCHEMA_MODEL_MUTATE_REQUEST.into(),
                id: id.into(),
                source: applied.model.clone(),
                mutations,
            },
        )
    };

    // 空指令透传：落盘字节与原候选一致。
    let passthrough = mutate("passthrough", Vec::new()).unwrap();
    assert_eq!(passthrough.edit.after, applied.edit.after);
    assert_ne!(passthrough.model, applied.model);

    // 追加秩一项：保留行由闭式投影保护。原方向 v=[0,1] 与追加方向 v=[1,0]
    // 对保留行 [1,1] 的正交化结果方向相反；系数 3 使合成方向大于原幅度。
    let widened = mutate(
        "widened",
        vec![ModelMutationDirective {
            edit_id: "shift".into(),
            alpha_scale: None,
            term_additions: vec![RankOneTerm {
                coefficient: 3.0,
                u: vec![1.0],
                v: vec![1.0, 0.0],
            }],
        }],
    )
    .unwrap();
    assert_eq!(widened.parent, parent);
    assert_eq!(widened.edit.before, applied.edit.before);
    assert!(widened.edit.delta_frobenius > applied.edit.delta_frobenius);
    assert!(
        widened.edit.protected_rows[0].value[0] <= request.drift_tolerance,
        "投影必须保护保留行：{:?}",
        widened.edit.protected_rows[0].value
    );
    verify_edit(&store, &widened).unwrap();

    // 系数 1 时两投影方向精确相消：证书必须如实记 ΔW=0，不粉饰。
    let cancelled = mutate(
        "cancelled",
        vec![ModelMutationDirective {
            edit_id: "shift".into(),
            alpha_scale: None,
            term_additions: vec![RankOneTerm {
                coefficient: 1.0,
                u: vec![1.0],
                v: vec![1.0, 0.0],
            }],
        }],
    )
    .unwrap();
    assert_eq!(cancelled.edit.delta_frobenius, 0.0);
    assert!(cancelled.edit.within_tolerance);
    verify_edit(&store, &cancelled).unwrap();

    // α 归零是合法零候选。
    let zeroed = mutate(
        "zeroed",
        vec![ModelMutationDirective {
            edit_id: "shift".into(),
            alpha_scale: Some(0.0),
            term_additions: Vec::new(),
        }],
    )
    .unwrap();
    assert!(zeroed.edit.within_tolerance);
    assert_eq!(zeroed.edit.delta_frobenius, 0.0);

    // 未知的 edit id 必须报错，不静默忽略。
    let unknown = mutate(
        "unknown",
        vec![ModelMutationDirective {
            edit_id: "no-such-edit".into(),
            alpha_scale: None,
            term_additions: Vec::new(),
        }],
    )
    .unwrap_err();
    assert!(matches!(unknown, ModelError::Invalid(_)), "{unknown}");

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn crossover_recombines_sibling_edits_at_a_declared_cut() {
    let root = std::env::temp_dir().join(format!("atlas-crossover-edit-{}", std::process::id()));
    let store = Store::open(&root).unwrap();
    let tensor = write_tensor(
        &store,
        "w",
        "fixture/w",
        vec![1, 2],
        WeightDtype::F32,
        &[-0.026109371334314346, -0.03414464741945267],
    )
    .unwrap();
    let parent = ModelVersion {
        schema: SCHEMA_MODEL_VERSION.into(),
        backend: "fixture".into(),
        configuration: Value::Null,
        tensors: BTreeMap::from([("w".into(), tensor.clone())]),
        parent: None,
        edit: None,
    }
    .save(&store)
    .unwrap();
    let target = address_tensor(
        &store,
        &parent,
        &ModelTensorAddressRequest {
            schema: SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST.into(),
            key: "w".into(),
        },
    )
    .unwrap();
    let edit_request = |id: &str, edits: Vec<WeightEdit>| ModelEditRequest {
        schema: SCHEMA_MODEL_EDIT_REQUEST.into(),
        id: id.into(),
        edits,
        preservation: vec![PreservationConstraint {
            id: "sum".into(),
            target: "w".into(),
            rows: vec![1.0, 1.0],
            row_count: 1,
            row_width: 2,
            provenance: None,
        }],
        drift_tolerance: 1.0,
        numeric_tolerance: 1e-12,
    };
    let edit = |id: &str, alpha: f64| WeightEdit {
        id: format!("step-{id}"),
        target: "w".into(),
        alpha,
        terms: vec![RankOneTerm {
            coefficient: 1.0,
            u: vec![1.0],
            v: vec![0.0, 1.0],
        }],
        actor: None,
        reason: None,
    };
    let child_a = edit_model(
        &store,
        &parent,
        &target,
        &edit_request("single", vec![edit("a", 0.5)]),
        None,
    )
    .unwrap();
    let child_b = edit_model(
        &store,
        &parent,
        &target,
        &edit_request("sequential", vec![edit("b1", 1.0), edit("b2", -0.25)]),
        None,
    )
    .unwrap();

    let crossover = |first: &ModelRef, second: &ModelRef, count: usize| {
        crossover_edit(
            &store,
            &ModelCrossoverRequest {
                schema: SCHEMA_MODEL_CROSSOVER_REQUEST.into(),
                id: "offspring".into(),
                first: first.clone(),
                second: second.clone(),
                first_count: count,
            },
        )
    };

    // 断点 1：继承 A 的首段，接上 B 的尾段（B 的第二步编辑）。
    let offspring = crossover(&child_a.model, &child_b.model, 1).unwrap();
    assert_eq!(offspring.parent, parent);
    assert_eq!(offspring.target, target);
    verify_edit(&store, &offspring).unwrap();

    // 断点 0： offspring 完全继承 B 的编辑序列，落盘字节与 childB 一致。
    let from_b = crossover(&child_a.model, &child_b.model, 0).unwrap();
    assert_eq!(from_b.edit.after, child_b.edit.after);

    // 断点越界必须报错，不静默截断。
    let over = crossover(&child_a.model, &child_b.model, 2).unwrap_err();
    assert!(matches!(over, ModelError::Invalid(_)), "{over}");

    // 来自不同父版本的来源必须报错。
    let other_parent = ModelVersion {
        schema: SCHEMA_MODEL_VERSION.into(),
        backend: "fixture".into(),
        configuration: serde_json::json!({"lineage": "other"}),
        tensors: BTreeMap::from([("w".into(), tensor)]),
        parent: None,
        edit: None,
    }
    .save(&store)
    .unwrap();
    let other_target = address_tensor(
        &store,
        &other_parent,
        &ModelTensorAddressRequest {
            schema: SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST.into(),
            key: "w".into(),
        },
    )
    .unwrap();
    let child_c = edit_model(
        &store,
        &other_parent,
        &other_target,
        &edit_request("stray", vec![edit("c", 0.5)]),
        None,
    )
    .unwrap();
    let mismatch = crossover(&child_a.model, &child_c.model, 0).unwrap_err();
    assert!(matches!(mismatch, ModelError::Invalid(_)), "{mismatch}");

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn lineage_walks_the_chain_from_root_to_leaf() {
    let root = std::env::temp_dir().join(format!("atlas-lineage-{}", std::process::id()));
    let store = Store::open(&root).unwrap();
    let tensor = write_tensor(
        &store,
        "w",
        "fixture/w",
        vec![1, 2],
        WeightDtype::F32,
        &[1.0, 2.0],
    )
    .unwrap();
    let parent = ModelVersion {
        schema: SCHEMA_MODEL_VERSION.into(),
        backend: "fixture".into(),
        configuration: Value::Null,
        tensors: BTreeMap::from([("w".into(), tensor)]),
        parent: None,
        edit: None,
    }
    .save(&store)
    .unwrap();
    let request = ModelEditRequest {
        schema: SCHEMA_MODEL_EDIT_REQUEST.into(),
        id: "step".into(),
        edits: vec![WeightEdit {
            id: "shift".into(),
            target: "w".into(),
            alpha: 0.5,
            terms: vec![RankOneTerm {
                coefficient: 1.0,
                u: vec![1.0],
                v: vec![0.0, 1.0],
            }],
            actor: None,
            reason: None,
        }],
        preservation: Vec::new(),
        drift_tolerance: 1.0,
        numeric_tolerance: 1e-12,
    };
    let target = address_tensor(
        &store,
        &parent,
        &ModelTensorAddressRequest {
            schema: SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST.into(),
            key: "w".into(),
        },
    )
    .unwrap();
    let child = edit_model(&store, &parent, &target, &request, None).unwrap();
    let grandchild = scale_edit(
        &store,
        &ModelScaleEditRequest {
            schema: SCHEMA_MODEL_SCALE_EDIT_REQUEST.into(),
            id: "step".into(),
            source: child.model.clone(),
            factor: 3.0,
        },
    )
    .unwrap();

    // 派生候选是种子的兄弟：scale_edit 对父版本重放种子程序，所以
    // apply-against 链深恒为 2；世代历史由 search 报告与任务记录承载，
    // 父链记录的是"这次编辑实际改了谁"。
    let lineage = model_lineage(&store, &grandchild.model).unwrap();
    assert_eq!(lineage.value.len(), 2);
    assert_eq!(lineage.value[0].parent, None);
    assert_eq!(lineage.value[1].parent.as_ref(), Some(&parent));
    assert_eq!(
        lineage.value[1].edit.as_ref().unwrap().delta_frobenius,
        grandchild.edit.delta_frobenius
    );
    assert_ne!(grandchild.edit.delta_frobenius, child.edit.delta_frobenius);

    let child_lineage = model_lineage(&store, &child.model).unwrap();
    assert_eq!(child_lineage.value.len(), 2);
    assert_eq!(child_lineage.value[1].edit.as_ref().unwrap().delta_frobenius, child.edit.delta_frobenius);

    let root_lineage = model_lineage(&store, &parent).unwrap();
    assert_eq!(root_lineage.value.len(), 1);
    assert_eq!(root_lineage.value[0].parent, None);

    std::fs::remove_dir_all(root).unwrap();
}
