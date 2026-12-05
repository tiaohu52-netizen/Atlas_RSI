//! The panel declaration of the web component.
//!
//! The declaration comes from the catalog, never from a copy kept here: the
//! host reads `web.panels` out of the registered component and serves the
//! result **as it is**. The asset manifest is the host's own listing, so it
//! is served next to the declaration (on its own route), never inside the
//! contract-identified document.

use atlas_assembly::{Catalog, ResultStatus};
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// The panel declaration this host serves.
pub(crate) struct Panels {
    catalog: OnceLock<Result<Catalog, String>>,
}

impl Panels {
    /// A handle that discovers the catalog on first use.
    pub(crate) fn new() -> Self {
        Self {
            catalog: OnceLock::new(),
        }
    }

    /// The declaration the component makes, served as it is.
    ///
    /// The contract object (`atlas.web_panels/1`) is the component's own
    /// document: the host must not add keys to it, or the served document
    /// stops passing the schema it declares. The asset manifest is served
    /// next to it.
    pub(crate) fn declaration(&self) -> Result<Value, String> {
        let catalog = self
            .catalog
            .get_or_init(|| {
                crate::catalog::discover()
                    .map(|(catalog, _)| catalog)
                    .map_err(|error| error.to_string())
            })
            .as_ref()
            .map_err(|error| format!("web 组件未注册：目录不可用：{error}"))?;
        if catalog.operation("web.panels").is_none() {
            return Err("web 组件未注册：目录里没有 web.panels".into());
        }
        let result = catalog.invoke("web.panels", &BTreeMap::new());
        if result.status != ResultStatus::Ready {
            return Err(format!(
                "web 组件未注册：web.panels 没有返回声明：{:?}",
                result.issues
            ));
        }
        let value = result
            .output
            .map(|output| output.value)
            .unwrap_or(Value::Null);
        Ok(value)
    }
}
