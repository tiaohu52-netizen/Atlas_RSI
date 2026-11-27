use super::*;
fn map(values: &[f64]) -> TensorMap {
    BTreeMap::from([("arbitrary/key".into(), DenseTensor { shape: vec![values.len()], values: values.to_vec() })])
}
fn task(id: &str, values: &[f64]) -> TaskVector { TaskVector { id: id.into(), tensors: map(values) } }

#[test]
fn computes_task_delta_and_weighted_average() {
    let base=map(&[1.0,2.0]);
    let vectors=build_task_vectors(&base,&[NamedTensorMap{id:"x".into(),tensors:map(&[3.0,0.0])}]).unwrap();
    assert_eq!(vectors[0].tensors["arbitrary/key"].values, vec![2.0,-2.0]);
    let merged=weighted_soup(&[WeightedTask{task:task("a",&[2.0,4.0]),weight:1.0},WeightedTask{task:task("b",&[4.0,0.0]),weight:3.0}]).unwrap();
    assert_eq!(merged.tensors.unwrap()["arbitrary/key"].values,vec![3.5,1.0]);
}
#[test]
fn ties_drops_minority_sign_and_dare_repeats_by_seed() {
    let ties=ties_dense(&[task("a",&[3.0,-1.0]),task("b",&[2.0,1.0]),task("c",&[-1.0,1.0])],1.0).unwrap();
    assert_eq!(ties.tensors.unwrap()["arbitrary/key"].values,vec![2.5,1.0]);
    let input=task("a",&[1.0;16]);
    assert_eq!(dare(&input,0.5,7).unwrap(),dare(&input,0.5,7).unwrap());
    assert_eq!(dare(&input,0.0,7).unwrap().tensors.unwrap(),input.tensors);
    assert_eq!(dare(&input,1.0,7).unwrap().status,MergeStatus::DropAll);
}
#[test]
fn metrics_and_invalid_shapes_are_explicit() {
    let metrics=task_vector_metrics(&[task("a",&[1.0,1.0]),task("b",&[-1.0,-1.0])]).unwrap();
    assert_eq!(metrics.sign_agreement.value,Some(0.0));
    assert_eq!(metrics.cosine_similarity.value,Some(-1.0));
    assert_eq!(metrics.interference.value,Some(2.0));
    assert!(validate_tensor_maps(&[&map(&[1.0]),&map(&[1.0,2.0])]).is_err());
    assert_eq!(weighted_soup(&[]).unwrap().status,MergeStatus::EmptyInput);
}
