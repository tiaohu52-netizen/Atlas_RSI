//! 权重编辑与寻址清单的检查规则。
//!
//! 两条规则都**重算**，不信任产物里的手填字段：
//! - `weights.edit_sound`：从产物内嵌的 `source_request` 重放编辑程序，
//!   核对摘要、证书、逆程序与 authority=proposal；
//! - `weights.address_sound`：从内嵌请求重算清单，核对逐行登记与计数。

use serde_json::Value;

use crate::report::{violation, Violation};

pub(crate) const ID_WEIGHTS_EDIT_SOUND: &str = "weights.edit_sound";
pub(crate) const TH_WEIGHTS_EDIT_SOUND: &str =
    "authority 必须为 proposal（0 个执行字段）；result_digest/parent_digest/证书/逆程序必须与 source_request 重算一致（差 = 0）；逐编辑漂移必须 ≤ 声明容差";
pub(crate) const FIX_WEIGHTS_EDIT_SOUND: &str =
    "重跑 `weights.edit`；摘要、证书与逆程序由重算生成，不要手改；写回工件是调用方动作，产物里不得出现 executed 权限";

pub(crate) fn check_weights_edit_sound(value: &Value) -> Vec<Violation> {
    let result: atlas_weights::WeightEditResult = match serde_json::from_value(value.clone()) {
        Ok(result) => result,
        Err(error) => {
            return vec![violation(
                ID_WEIGHTS_EDIT_SOUND,
                TH_WEIGHTS_EDIT_SOUND,
                FIX_WEIGHTS_EDIT_SOUND,
                &format!("无法按 atlas.weight_edit_result/1 解析：{error}"),
            )]
        }
    };
    atlas_weights::edit_result_violations(&result.source_request, &result)
        .into_iter()
        .map(|message| {
            violation(ID_WEIGHTS_EDIT_SOUND, TH_WEIGHTS_EDIT_SOUND, FIX_WEIGHTS_EDIT_SOUND, &message)
        })
        .collect()
}

pub(crate) const ID_WEIGHTS_ADDRESS_SOUND: &str = "weights.address_sound";
pub(crate) const TH_WEIGHTS_ADDRESS_SOUND: &str =
    "逐张量登记与 3 项计数必须与 source_request 重算一致（差 = 0）；缺真值记 undetermined、缺证书记 missing，不得补默认";
pub(crate) const FIX_WEIGHTS_ADDRESS_SOUND: &str =
    "重跑 `weights.address`；登记与计数由重算生成，不要手改；语义确认需要 L2 测量，不在本清单权限内";

pub(crate) fn check_weights_address_sound(value: &Value) -> Vec<Violation> {
    let book: atlas_weights::WeightAddressBook = match serde_json::from_value(value.clone()) {
        Ok(book) => book,
        Err(error) => {
            return vec![violation(
                ID_WEIGHTS_ADDRESS_SOUND,
                TH_WEIGHTS_ADDRESS_SOUND,
                FIX_WEIGHTS_ADDRESS_SOUND,
                &format!("无法按 atlas.weight_address_book/1 解析：{error}"),
            )]
        }
    };
    atlas_weights::address_book_violations(&book.source_request, &book)
        .into_iter()
        .map(|message| {
            violation(ID_WEIGHTS_ADDRESS_SOUND, TH_WEIGHTS_ADDRESS_SOUND, FIX_WEIGHTS_ADDRESS_SOUND, &message)
        })
        .collect()
}

#[cfg(test)]
mod tests;