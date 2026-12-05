//! On-disk layout for hand-calc loops.
//!
//! Every artifact lives under `$ATLAS_WORK/handcalc/<loop_id>/` — outside the
//! release tree. `$ATLAS_WORK` must be set: falling back to the current
//! directory would drop runtime state into the source tree.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::de::DeserializeOwned;
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::HandcalcError;

/// Sub-directory that holds every hand-calc loop.
pub const HANDCALC_DIR: &str = "handcalc";

/// Resolve the work root from an environment value.
///
/// An empty or missing value is an error on purpose: the loop must never land
/// in the current directory or inside the release tree.
pub fn resolve_work_root(env_value: Option<&str>) -> Result<PathBuf, HandcalcError> {
    let raw = env_value.unwrap_or_default().trim();
    if raw.is_empty() {
        return Err(HandcalcError::Usage(
            "ATLAS_WORK 未设置：手算 loop 必须落在工作区目录树外，不能回落到当前目录或发布树内".into(),
        ));
    }
    Ok(PathBuf::from(raw))
}

/// A loop id is usable as one directory name: ASCII letters, digits, `.`, `-`, `_`.
pub fn is_safe_id(id: &str) -> bool {
    !id.is_empty()
        && id != "."
        && id != ".."
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_')
}

/// Root of all hand-calc loops.
#[derive(Debug, Clone)]
pub struct HandcalcStore {
    work_root: PathBuf,
}

impl HandcalcStore {
    /// Store rooted at an explicit work directory.
    pub fn at(work_root: impl Into<PathBuf>) -> Self {
        Self {
            work_root: work_root.into(),
        }
    }

    /// Store rooted at `$ATLAS_WORK`.
    pub fn from_env() -> Result<Self, HandcalcError> {
        let raw = std::env::var("ATLAS_WORK").ok();
        Ok(Self::at(resolve_work_root(raw.as_deref())?))
    }

    /// The work root every loop is written under.
    pub fn work_root(&self) -> &Path {
        &self.work_root
    }

    /// Directory holding every loop.
    pub fn loops_root(&self) -> PathBuf {
        self.work_root.join(HANDCALC_DIR)
    }

    /// Directory of one loop.
    pub fn loop_dir(&self, loop_id: &str) -> Result<PathBuf, HandcalcError> {
        if !is_safe_id(loop_id) {
            return Err(HandcalcError::Usage(format!(
                "loop id `{loop_id}` 只能含 ASCII 字母、数字、`.`、`-`、`_`"
            )));
        }
        Ok(self.loops_root().join(loop_id))
    }

    /// Ids of every loop on disk, sorted.
    pub fn loop_ids(&self) -> Result<Vec<String>, HandcalcError> {
        let root = self.loops_root();
        if !root.exists() {
            return Ok(Vec::new());
        }
        let mut ids = Vec::new();
        for entry in fs::read_dir(&root)? {
            let entry = entry?;
            if entry.file_type().map(|kind| kind.is_dir()).unwrap_or(false) {
                ids.push(entry.file_name().to_string_lossy().to_string());
            }
        }
        ids.sort();
        Ok(ids)
    }
}

/// Canonical JSON: object keys sorted, array order kept.
///
/// `serde_json::Value` objects are ordered maps, so serializing a `Value` is
/// already canonical. Every digest in this crate is taken over that form.
pub fn canonical_json<T: Serialize>(value: &T) -> String {
    match serde_json::to_value(value) {
        Ok(value) => serde_json::to_string(&value).unwrap_or_default(),
        Err(_) => String::new(),
    }
}

/// `sha256:<hex>` over raw bytes.
pub fn digest_bytes(bytes: &[u8]) -> String {
    format!("sha256:{}", hex::encode(Sha256::digest(bytes)))
}

/// `sha256:<hex>` over the canonical JSON of a value.
pub fn digest_value<T: Serialize>(value: &T) -> String {
    digest_bytes(canonical_json(value).as_bytes())
}

/// Write canonical JSON to a path and return the digest of the written bytes.
pub fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<String, HandcalcError> {
    let bytes = canonical_json(value).into_bytes();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, &bytes)?;
    Ok(digest_bytes(&bytes))
}

/// Read raw bytes.
pub fn read_bytes(path: &Path) -> Result<Vec<u8>, HandcalcError> {
    Ok(fs::read(path)?)
}

/// Read and parse a JSON file.
pub fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, HandcalcError> {
    let bytes = fs::read(path)?;
    serde_json::from_slice(&bytes).map_err(|error| {
        HandcalcError::Invalid(format!(
            "{} 不符合契约：{error}",
            path.file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_default()
        ))
    })
}

/// Files inside a directory, as `(file name, path)`, sorted by name.
pub fn list_files(dir: &Path) -> Result<Vec<(String, PathBuf)>, HandcalcError> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if !entry.file_type().map(|kind| kind.is_file()).unwrap_or(false) {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        files.push((name, entry.path()));
    }
    files.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(files)
}

/// Current UTC time as an ISO-8601 timestamp.
///
/// A clock before the Unix epoch is an explicit error, never a silent zero.
pub fn now_timestamp() -> Result<String, HandcalcError> {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| {
            HandcalcError::Usage(format!("取系统时间失败（时钟早于 Unix 纪元）：{error}"))
        })?
        .as_secs();
    Ok(format_epoch(seconds))
}

/// Format an epoch second count as `YYYY-MM-DDTHH:MM:SSZ`.
pub fn format_epoch(seconds: u64) -> String {
    let days = (seconds / 86_400) as i64;
    let rest = seconds % 86_400;
    let hour = rest / 3_600;
    let minute = (rest % 3_600) / 60;
    let second = rest % 60;
    // Howard Hinnant's civil-from-days algorithm.
    let shifted = days + 719_468;
    let era = if shifted >= 0 {
        shifted
    } else {
        shifted - 146_096
    } / 146_097;
    let day_of_era = (shifted - era * 146_097) as u64;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era as i64 + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let mp = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { year + 1 } else { year };
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}
