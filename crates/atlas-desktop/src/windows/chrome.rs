use winapi::shared::windef::{HICON, HWND};
use winapi::um::{dwmapi::DwmSetWindowAttribute, winuser::*};

pub(super) struct WindowChrome(Vec<HICON>);

impl WindowChrome {
    pub fn install(hwnd: HWND) -> Self {
        let mut icons = Vec::new();
        // Values from DWMWINDOWATTRIBUTE on Windows 11. An older DWM keeps its system theme.
        const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
        const DWMWA_CAPTION_COLOR: u32 = 35;
        let enabled = 1i32;
        let caption = super::canvas::rgb(0x162021);
        unsafe {
            DwmSetWindowAttribute(
                hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE,
                &enabled as *const _ as _,
                4,
            );
            DwmSetWindowAttribute(hwnd, DWMWA_CAPTION_COLOR, &caption as *const _ as _, 4);
            for (kind, metric) in [(ICON_SMALL, SM_CXSMICON), (ICON_BIG, SM_CXICON)] {
                let size = GetSystemMetricsForDpi(metric, GetDpiForWindow(hwnd)).max(16);
                if let Some(mut png) = icon_image(size as usize) {
                    let icon = CreateIconFromResourceEx(
                        png.as_mut_ptr(),
                        png.len() as u32,
                        1,
                        0x0003_0000,
                        size,
                        size,
                        0,
                    );
                    if !icon.is_null() {
                        SendMessageW(hwnd, WM_SETICON, kind as usize, icon as isize);
                        icons.push(icon);
                    }
                }
            }
        }
        Self(icons)
    }
}

impl Drop for WindowChrome {
    fn drop(&mut self) {
        for icon in self.0.drain(..) {
            unsafe {
                DestroyIcon(icon);
            }
        }
    }
}

fn icon_image(size: usize) -> Option<Vec<u8>> {
    let file = include_bytes!("../../assets/atlas.ico");
    let count = u16::from_le_bytes(file[4..6].try_into().ok()?) as usize;
    let entry = file
        .get(6..6 + count * 16)?
        .chunks_exact(16)
        .min_by_key(|entry| {
            let w = if entry[0] == 0 {
                256
            } else {
                entry[0] as usize
            };
            (w < size, w.abs_diff(size))
        })?;
    let length = u32::from_le_bytes(entry[8..12].try_into().ok()?) as usize;
    let offset = u32::from_le_bytes(entry[12..16].try_into().ok()?) as usize;
    Some(file.get(offset..offset.checked_add(length)?)?.to_vec())
}
