//! The workspace web assets.
//!
//! The assets are compiled into the binary: the host never reads them from
//! disk, and a request may only name an asset in the manifest. A name that
//! could point anywhere else is refused before any lookup happens, so no
//! request can reach the filesystem.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// One embedded asset.
pub(crate) struct Asset {
    /// File name as served under `/assets/`.
    pub name: &'static str,
    /// Content type served with the bytes.
    pub content_type: &'static str,
    /// The bytes themselves.
    pub bytes: &'static [u8],
}

/// The workspace page.
pub(crate) const INDEX_HTML: &str = include_str!("../../../web/assets/index.html");
/// The page script: no inline script, no external dependency.
pub(crate) const APP_JS: &str = include_str!("../../../web/assets/app.js");
/// The page stylesheet: no inline style, no external dependency.
pub(crate) const APP_CSS: &str = include_str!("../../../web/assets/app.css");
/// Content type of the workspace page.
pub(crate) const INDEX_CONTENT_TYPE: &str = "text/html; charset=utf-8";

/// Every asset this host serves.
const ASSETS: &[Asset] = &[
    Asset {
        name: "index.html",
        content_type: INDEX_CONTENT_TYPE,
        bytes: INDEX_HTML.as_bytes(),
    },
    Asset {
        name: "app.js",
        content_type: "text/javascript; charset=utf-8",
        bytes: APP_JS.as_bytes(),
    },
    Asset {
        name: "app.css",
        content_type: "text/css; charset=utf-8",
        bytes: APP_CSS.as_bytes(),
    },
];

/// The asset manifest served next to the panel declaration.
pub(crate) fn manifest() -> Vec<Value> {
    ASSETS
        .iter()
        .map(|asset| {
            json!({
                "name": asset.name,
                "content_type": asset.content_type,
                "sha256": digest_hex(asset.bytes),
                "bytes": asset.bytes.len(),
            })
        })
        .collect()
}

/// The digest of one asset, as lowercase hex.
pub(crate) fn digest_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Look up one asset by name.
pub(crate) fn lookup(name: &str) -> Option<&'static Asset> {
    if !is_safe_name(name) {
        return None;
    }
    ASSETS.iter().find(|asset| asset.name == name)
}

/// Look up the asset a request path points at.
pub(crate) fn asset_path(path: &str) -> Option<&'static Asset> {
    let name = path.strip_prefix("/assets/")?;
    lookup(name)
}

/// Whether a name may be looked up at all.
fn is_safe_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('%')
        && !name.contains(':')
        && !name.starts_with('.')
}
