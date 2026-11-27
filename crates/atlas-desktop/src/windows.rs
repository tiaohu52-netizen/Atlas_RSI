//! Win32 window and input boundary; the visual projection never owns a model.

mod canvas;
mod chrome;

use crate::{
    scene::{self, Action, Scene},
    state::ViewState,
    MonitorUpdate,
};
use std::{
    cell::RefCell,
    io, mem, ptr,
    sync::mpsc::{Receiver, TryRecvError},
};
use winapi::{
    shared::{
        minwindef::{LPARAM, LRESULT, UINT, WPARAM},
        windef::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, HDC, HWND, POINT, RECT},
    },
    um::{libloaderapi::GetModuleHandleW, winbase::*, winuser::*},
};

struct Window {
    state: ViewState,
    updates: Receiver<MonitorUpdate>,
    scene: Scene,
    // Show local presentation feedback without changing the recorded data.
    notice: Option<String>,
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(Some(0)).collect()
}

pub(super) fn show_error(message: &str) {
    unsafe {
        MessageBoxW(
            ptr::null_mut(),
            wide(message).as_ptr(),
            wide("Atlas 模型动态").as_ptr(),
            MB_OK | MB_ICONERROR,
        );
    }
}

pub(super) fn run(updates: Receiver<MonitorUpdate>) -> Result<(), String> {
    let storage = RefCell::new(Window {
        state: ViewState::default(),
        updates,
        scene: Scene::default(),
        notice: None,
    });
    // The address passed to CreateWindowExW is borrowed until the message pump returns.
    // The window never owns or frees it and clears GWLP_USERDATA during WM_NCDESTROY.
    unsafe {
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        let instance = GetModuleHandleW(ptr::null());
        let class = wide("AtlasDynamicsMonitor");
        let wc = WNDCLASSW {
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: instance,
            hIcon: ptr::null_mut(),
            hCursor: LoadCursorW(ptr::null_mut(), IDC_ARROW),
            hbrBackground: ptr::null_mut(),
            lpszMenuName: ptr::null(),
            lpszClassName: class.as_ptr(),
        };
        if RegisterClassW(&wc) == 0 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() != Some(1410) {
                return Err(error.to_string());
            }
        }
        let mut work: RECT = mem::zeroed();
        if SystemParametersInfoW(SPI_GETWORKAREA, 0, &mut work as *mut _ as _, 0) == 0 {
            work.right = GetSystemMetrics(SM_CXSCREEN);
            work.bottom = GetSystemMetrics(SM_CYSCREEN);
        }
        let dpi = GetDpiForSystem().max(96) as f32 / 96.0;
        let avail_w = (work.right - work.left).max(1);
        let avail_h = (work.bottom - work.top).max(1);
        let w = ((1190.0 * dpi) as i32).min(avail_w);
        let h = ((786.0 * dpi) as i32).min(avail_h);
        let hwnd = CreateWindowExW(
            0,
            class.as_ptr(),
            wide("Atlas 模型动态").as_ptr(),
            WS_OVERLAPPEDWINDOW,
            work.left + (avail_w - w) / 2,
            work.top + (avail_h - h) / 2,
            w,
            h,
            ptr::null_mut(),
            ptr::null_mut(),
            instance,
            &storage as *const _ as _,
        );
        if hwnd.is_null() {
            return Err(io::Error::last_os_error().to_string());
        }
        // Poll only the in-process queue. Repaint solely on input, a changed observation or exposure.
        if SetTimer(hwnd, 1, 50, None) == 0 {
            let error = io::Error::last_os_error();
            DestroyWindow(hwnd);
            return Err(error.to_string());
        }
        let _chrome = chrome::WindowChrome::install(hwnd);
        ShowWindow(hwnd, SW_SHOWNORMAL);
        UpdateWindow(hwnd);
        let mut message: MSG = mem::zeroed();
        loop {
            let status = GetMessageW(&mut message, ptr::null_mut(), 0, 0);
            if status == -1 {
                let error = io::Error::last_os_error();
                DestroyWindow(hwnd);
                return Err(error.to_string());
            }
            if status == 0 {
                break;
            }
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        if IsWindow(hwnd) != 0 {
            DestroyWindow(hwnd);
        }
    }
    Ok(())
}

fn scale(hwnd: HWND) -> f32 {
    unsafe { GetDpiForWindow(hwnd).max(96) as f32 / 96.0 }
}

fn logical(hwnd: HWND, x: i32, y: i32) -> (i32, i32) {
    let s = scale(hwnd);
    ((x as f32 / s) as i32, (y as f32 / s) as i32)
}

fn point(lp: LPARAM) -> POINT {
    POINT {
        x: (lp as i16) as i32,
        y: ((lp >> 16) as i16) as i32,
    }
}

fn repaint(hwnd: HWND) {
    unsafe {
        InvalidateRect(hwnd, ptr::null(), 0);
    }
}

unsafe extern "system" fn proc(hwnd: HWND, msg: UINT, wp: WPARAM, lp: LPARAM) -> LRESULT {
    if msg == WM_NCCREATE {
        let cs = &*(lp as *const CREATESTRUCTW);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, cs.lpCreateParams as isize);
        return DefWindowProcW(hwnd, msg, wp, lp);
    }
    let saved = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const RefCell<Window>;
    if saved.is_null() {
        return DefWindowProcW(hwnd, msg, wp, lp);
    }
    let app = &*saved;
    match msg {
        WM_PAINT => {
            let mut ps: PAINTSTRUCT = mem::zeroed();
            let dc = BeginPaint(hwnd, &mut ps);
            if !dc.is_null() {
                paint(hwnd, dc, app);
            }
            EndPaint(hwnd, &ps);
            0
        }
        WM_PRINTCLIENT => {
            paint(hwnd, wp as HDC, app);
            0
        }
        WM_ERASEBKGND => 1,
        WM_SIZE => {
            repaint(hwnd);
            0
        }
        WM_TIMER => {
            if let Ok(mut window) = app.try_borrow_mut() {
                let mut changed = false;
                for _ in 0..32 {
                    match window.updates.try_recv() {
                        Ok(update) => {
                            changed |= window.state.update(update);
                        }
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => {
                            changed |= window
                                .state
                                .update(MonitorUpdate::Disconnected("观测通道已关闭".into()));
                            KillTimer(hwnd, 1);
                            break;
                        }
                    }
                }
                if changed {
                    repaint(hwnd);
                }
            }
            0
        }
        WM_DPICHANGED => {
            let r = &*(lp as *const RECT);
            SetWindowPos(
                hwnd,
                ptr::null_mut(),
                r.left,
                r.top,
                r.right - r.left,
                r.bottom - r.top,
                SWP_NOZORDER | SWP_NOACTIVATE,
            );
            repaint(hwnd);
            0
        }
        WM_GETMINMAXINFO => {
            let m = &mut *(lp as *mut MINMAXINFO);
            let dpi = scale(hwnd);
            m.ptMinTrackSize.x = (580.0 * dpi) as i32;
            m.ptMinTrackSize.y = (480.0 * dpi) as i32;
            0
        }
        WM_LBUTTONUP => {
            let pt = point(lp);
            let (x, y) = logical(hwnd, pt.x, pt.y);
            let action = app
                .borrow()
                .scene
                .hits
                .iter()
                .rev()
                .find(|(r, _)| r.contains(x, y))
                .map(|(_, a)| a.clone());
            if let Some(action) = action {
                act(hwnd, app, action);
            }
            0
        }
        WM_MOUSEWHEEL => {
            let mut pt = point(lp);
            ScreenToClient(hwnd, &mut pt);
            let (x, y) = logical(hwnd, pt.x, pt.y);
            let delta = ((wp >> 16) as i16) as i32;
            let step = if delta > 0 { -1 } else { 1 };
            let layers = {
                let w = app.borrow();
                w.scene.layer_limit > 0 && w.scene.heat_area.is_some_and(|r| r.contains(x, y))
            };
            if layers {
                act(hwnd, app, Action::LayerPage(step * 3));
            } else if delta != 0 {
                app.borrow_mut().state.move_cursor(step);
                repaint(hwnd);
            }
            0
        }
        WM_KEYDOWN => {
            match wp as i32 {
                VK_LEFT => app.borrow_mut().state.move_cursor(-1),
                VK_RIGHT => app.borrow_mut().state.move_cursor(1),
                VK_HOME => app.borrow_mut().state.move_cursor(isize::MIN),
                VK_END => app.borrow_mut().state.move_cursor(isize::MAX),
                VK_SPACE => act(hwnd, app, Action::Follow),
                VK_F2 => act(hwnd, app, Action::Sessions),
                VK_PRIOR => act(hwnd, app, Action::LayerPage(-6)),
                VK_NEXT => act(hwnd, app, Action::LayerPage(6)),
                0x49 => act(hwnd, app, Action::Details),
                0x52 => act(hwnd, app, Action::ColorScale),
                0x43 if GetKeyState(VK_CONTROL) < 0 => act(hwnd, app, Action::Copy),
                _ => return DefWindowProcW(hwnd, msg, wp, lp),
            }
            repaint(hwnd);
            0
        }
        WM_DESTROY => {
            KillTimer(hwnd, 1);
            PostQuitMessage(0);
            0
        }
        WM_NCDESTROY => {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            DefWindowProcW(hwnd, msg, wp, lp)
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}

fn paint(hwnd: HWND, dc: HDC, app: &RefCell<Window>) {
    let mut r: RECT = unsafe { mem::zeroed() };
    unsafe {
        GetClientRect(hwnd, &mut r);
    }
    if r.right < 1 || r.bottom < 1 {
        return;
    }
    let Ok(mut window) = app.try_borrow_mut() else {
        return;
    };
    let (width, height) = logical(hwnd, r.right, r.bottom);
    let mut frame = scene::render(width, height, &window.state);
    if let Some(notice) = &window.notice {
        scene::notice(&mut frame, width, height, notice);
    }
    canvas::paint(dc, r.right, r.bottom, scale(hwnd), &frame);
    window.scene = frame;
}

fn act(hwnd: HWND, app: &RefCell<Window>, action: Action) {
    app.borrow_mut().notice = None;
    match action {
        Action::Sessions => sessions(hwnd, app),
        Action::Follow => app.borrow_mut().state.toggle_follow(),
        Action::ColorScale => {
            let mut w = app.borrow_mut();
            w.state.shared_scale = !w.state.shared_scale;
        }
        Action::Details => {
            let mut w = app.borrow_mut();
            w.state.details_open = !w.state.details_open;
        }
        Action::Focus(seq, layer) => app.borrow_mut().state.select_frame(seq, layer),
        Action::Candidate(seq, id) => app.borrow_mut().state.select_candidate(seq, id),
        Action::LayerPage(delta) => {
            let mut w = app.borrow_mut();
            w.state.layer_offset = w
                .state
                .layer_offset
                .saturating_add_signed(delta)
                .min(w.scene.layer_limit);
        }
        Action::Copy => {
            let text = app
                .borrow()
                .state
                .view()
                .selected()
                .and_then(|f| serde_json::to_string_pretty(f).ok());
            if let Some(text) = text {
                app.borrow_mut().notice = Some(
                    if copy(hwnd, &text) {
                        "已复制观测帧 JSON"
                    } else {
                        "剪贴板当前不可用"
                    }
                    .into(),
                );
            }
        }
    }
    repaint(hwnd);
}

fn sessions(hwnd: HWND, app: &RefCell<Window>) {
    let available = app.borrow().state.sessions();
    let active = app.borrow().state.explicit_session().map(str::to_owned);
    unsafe {
        let menu = CreatePopupMenu();
        if menu.is_null() {
            return;
        }
        let checked = |yes: bool| if yes { MF_CHECKED } else { MF_UNCHECKED };
        AppendMenuW(
            menu,
            MF_STRING | checked(active.is_none()),
            1,
            wide("跟随最近活动的会话").as_ptr(),
        );
        for (i, (id, model)) in available.iter().enumerate() {
            let prefix: String = id.chars().take(12).collect();
            let label = format!("{}    {prefix}", scene::model_title(model)).replace('&', "&&");
            AppendMenuW(
                menu,
                MF_STRING | checked(active.as_ref() == Some(id)),
                i + 2,
                wide(&label).as_ptr(),
            );
        }
        let rect = app
            .borrow()
            .scene
            .hits
            .iter()
            .find(|(_, a)| matches!(a, Action::Sessions))
            .map(|(r, _)| *r);
        let dpi = scale(hwnd);
        let mut at = POINT {
            x: rect.map_or(20, |r| (r.x as f32 * dpi) as i32),
            y: rect.map_or(70, |r| (r.bottom() as f32 * dpi) as i32),
        };
        ClientToScreen(hwnd, &mut at);
        // There is no outstanding borrow of Window while TrackPopupMenu pumps messages.
        let picked = TrackPopupMenu(
            menu,
            TPM_RETURNCMD | TPM_NONOTIFY,
            at.x,
            at.y,
            0,
            hwnd,
            ptr::null(),
        ) as usize;
        DestroyMenu(menu);
        if picked == 1 {
            app.borrow_mut().state.select_session(None);
        } else if let Some((id, _)) = picked.checked_sub(2).and_then(|index| available.get(index)) {
            app.borrow_mut().state.select_session(Some(id.clone()));
        }
    }
}

fn copy(hwnd: HWND, text: &str) -> bool {
    let utf16 = wide(text);
    unsafe {
        let block = GlobalAlloc(GMEM_MOVEABLE, utf16.len() * 2);
        if block.is_null() {
            return false;
        }
        let data = GlobalLock(block) as *mut u16;
        if data.is_null() {
            GlobalFree(block);
            return false;
        }
        ptr::copy_nonoverlapping(utf16.as_ptr(), data, utf16.len());
        GlobalUnlock(block);
        if OpenClipboard(hwnd) == 0 {
            GlobalFree(block);
            return false;
        }
        let accepted =
            EmptyClipboard() != 0 && !SetClipboardData(CF_UNICODETEXT, block as _).is_null();
        CloseClipboard();
        if !accepted {
            GlobalFree(block);
        }
        accepted
    }
}
