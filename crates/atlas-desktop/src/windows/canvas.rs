//! The paint rectangle and every selected GDI handle stay on the window thread.

use crate::scene::{Color, Draw, Face, Rect, Scene};
use std::{collections::HashMap, ptr::null_mut};
use winapi::shared::windef::{HDC, HFONT, RECT};
use winapi::um::{wingdi::*, winuser::*};

pub(super) fn rgb(value: Color) -> u32 {
    ((value & 255) << 16) | (value & 0x00ff00) | ((value >> 16) & 255)
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(Some(0)).collect()
}

pub(super) struct Canvas {
    dc: HDC,
    scale: f32,
    fonts: HashMap<(Face, i32), HFONT>,
}

impl Canvas {
    fn px(&self, x: i32) -> i32 {
        (x as f32 * self.scale).round() as i32
    }
    fn native_rect(&self, r: Rect) -> RECT {
        RECT {
            left: self.px(r.x),
            top: self.px(r.y),
            right: self.px(r.right()),
            bottom: self.px(r.bottom()),
        }
    }
    fn font(&mut self, face: Face, size: i32) -> HFONT {
        let height = self.px(size).max(1);
        *self.fonts.entry((face, height)).or_insert_with(|| {
            let (family, weight) = match face {
                Face::Body => ("Microsoft YaHei UI", FW_NORMAL),
                Face::Strong => ("Microsoft YaHei UI", FW_SEMIBOLD),
                Face::Mono => ("Consolas", FW_NORMAL),
                Face::Display => ("Segoe UI", FW_SEMIBOLD),
            };
            unsafe {
                CreateFontW(
                    -height,
                    0,
                    0,
                    0,
                    weight,
                    0,
                    0,
                    0,
                    DEFAULT_CHARSET,
                    OUT_DEFAULT_PRECIS,
                    CLIP_DEFAULT_PRECIS,
                    CLEARTYPE_QUALITY,
                    DEFAULT_PITCH,
                    wide(family).as_ptr(),
                )
            }
        })
    }
    fn draw(&mut self, scene: &Scene) {
        unsafe {
            SetBkMode(self.dc, TRANSPARENT as i32);
            let brush = GetStockObject(DC_BRUSH as i32);
            for draw in &scene.draws {
                match draw {
                    Draw::Fill(r, color) => {
                        SetDCBrushColor(self.dc, rgb(*color));
                        FillRect(self.dc, &self.native_rect(*r), brush as _);
                    }
                    Draw::Dot(r, color) => {
                        let bounds = self.native_rect(*r);
                        let old_pen = SelectObject(self.dc, GetStockObject(NULL_PEN as i32));
                        let old_brush = SelectObject(self.dc, brush);
                        SetDCBrushColor(self.dc, rgb(*color));
                        Ellipse(
                            self.dc,
                            bounds.left,
                            bounds.top,
                            bounds.right,
                            bounds.bottom,
                        );
                        SelectObject(self.dc, old_brush);
                        SelectObject(self.dc, old_pen);
                    }
                    Draw::Line(x1, y1, x2, y2, color, width) => {
                        let pen = CreatePen(PS_SOLID as i32, self.px(*width).max(1), rgb(*color));
                        if pen.is_null() {
                            continue;
                        }
                        let old = SelectObject(self.dc, pen as _);
                        MoveToEx(self.dc, self.px(*x1), self.px(*y1), null_mut());
                        LineTo(self.dc, self.px(*x2), self.px(*y2));
                        SelectObject(self.dc, old);
                        DeleteObject(pen as _);
                    }
                    Draw::Text(r, text, face, size, color, right) => {
                        if r.w <= 0 || r.h <= 0 {
                            continue;
                        }
                        let selected = self.font(*face, *size);
                        if selected.is_null() {
                            continue;
                        }
                        let old = SelectObject(self.dc, selected as _);
                        let mut bounds = self.native_rect(*r);
                        SetTextColor(self.dc, rgb(*color));
                        let flags = DT_NOPREFIX
                            | DT_VCENTER
                            | DT_SINGLELINE
                            | DT_END_ELLIPSIS
                            | if *right { DT_RIGHT } else { DT_LEFT };
                        // The character count stops before the terminator. Ampersands in model
                        // names and paths must not be consumed as menu mnemonics.
                        let text: Vec<u16> = text.encode_utf16().collect();
                        DrawTextW(
                            self.dc,
                            text.as_ptr(),
                            text.len() as i32,
                            &mut bounds,
                            flags,
                        );
                        SelectObject(self.dc, old);
                    }
                }
            }
        }
    }
}

impl Drop for Canvas {
    fn drop(&mut self) {
        for (_, font) in self.fonts.drain() {
            if !font.is_null() {
                unsafe {
                    DeleteObject(font as _);
                }
            }
        }
    }
}

/// Draw into a compatible bitmap before exposing the result to the screen.
pub(super) fn paint(screen: HDC, w: i32, h: i32, scale: f32, scene: &Scene) {
    unsafe {
        let dc = CreateCompatibleDC(screen);
        let bitmap = if dc.is_null() {
            null_mut()
        } else {
            CreateCompatibleBitmap(screen, w, h)
        };
        if !bitmap.is_null() {
            let previous = SelectObject(dc, bitmap as _);
            Canvas {
                dc,
                scale,
                fonts: HashMap::new(),
            }
            .draw(scene);
            BitBlt(screen, 0, 0, w, h, dc, 0, 0, SRCCOPY);
            SelectObject(dc, previous);
            DeleteObject(bitmap as _);
        } else {
            Canvas {
                dc: screen,
                scale,
                fonts: HashMap::new(),
            }
            .draw(scene);
        }
        if !dc.is_null() {
            DeleteDC(dc);
        }
    }
}
