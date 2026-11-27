use std::process::Command;

fn atlas(args: &[&str]) -> serde_json::Value {
    let output = Command::new(env!("CARGO_BIN_EXE_atlas"))
        .args(args)
        .output()
        .expect("run atlas");
    assert!(output.status.success(), "stderr: {}", String::from_utf8_lossy(&output.stderr));
    serde_json::from_slice(&output.stdout).expect("valid JSON")
}

#[test]
fn component_index_is_populated_and_matches_catalog() {
    let catalog = atlas(&["component", "catalog", "--json"]);
    let index = atlas(&["component", "index", "--json"]);
    let catalog_components = catalog["components"].as_array().expect("catalog components");
    let index_components = index["components"].as_array().expect("index components");
    assert!(!index_components.is_empty());
    assert_eq!(index_components.len(), catalog_components.len());
    let mut catalog_ids: Vec<_> = catalog_components.iter().map(|item| item["id"].as_str().unwrap()).collect();
    let mut index_ids: Vec<_> = index_components.iter().map(|item| item["id"].as_str().unwrap()).collect();
    catalog_ids.sort_unstable();
    index_ids.sort_unstable();
    assert_eq!(index_ids, catalog_ids);
}
