//! Read-only desktop projection of model observations shared with the Atlas host.

use atlas_core::dynamics::DynamicsBatch;
use std::sync::mpsc::Receiver;

#[cfg(any(windows, test))]
mod scene;
#[cfg(any(windows, test))]
mod state;
#[cfg(windows)]
mod windows;

pub enum MonitorUpdate {
    Batch(DynamicsBatch),
    Disconnected(String),
}

/// Present an actionable launch failure even if the graphical launcher has no console.
pub fn show_error(message: &str) {
    #[cfg(windows)]
    windows::show_error(message);
    #[cfg(not(windows))]
    eprintln!("{message}");
}

/// Run the window on the calling thread. Closing it drops the observation receiver.
pub fn run(updates: Receiver<MonitorUpdate>) -> Result<(), String> {
    #[cfg(windows)]
    return windows::run(updates);
    #[cfg(not(windows))]
    {
        drop(updates);
        Err("当前平台缺少原生桌面绘制后端".into())
    }
}
