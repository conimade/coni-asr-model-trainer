//! Native Win32 shell window ("NSH"): custom-drawn five-step navigation bar,
//! stage views and footer buttons. No WebView, zero external UI runtime.

#![cfg(windows)]

use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Context, Result};
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{
    BeginPaint, CreateCompatibleBitmap, CreateCompatibleDC, CreateFontW, CreateSolidBrush,
    DeleteDC, DeleteObject, DrawTextW, EndPaint, FillRect, InvalidateRect, SelectObject, SetBkMode, SetTextColor, UpdateWindow,
    BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, DT_CENTER, DT_LEFT, DT_NOPREFIX,
    DT_SINGLELINE, DT_TOP, DT_WORDBREAK, DT_VCENTER, HFONT, HGDIOBJ, PAINTSTRUCT, TRANSPARENT,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetKeyState, VK_CONTROL, VK_SHIFT};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetClientRect, GetMessageW,
    GetWindowLongPtrW, LoadCursorW, PostMessageW, PostQuitMessage,
    RegisterClassExW, SetTimer, SetWindowLongPtrW, ShowWindow, TranslateMessage,
    CREATESTRUCTW, CS_HREDRAW, CS_VREDRAW, CW_USEDEFAULT, GWLP_USERDATA,
    IDC_ARROW, MSG, SW_SHOW, WM_APP, WM_CHAR, WM_CLOSE, WM_CREATE, WM_DESTROY, WM_KEYDOWN,
    WM_LBUTTONDOWN, WM_NCCREATE, WM_PAINT, WM_SIZE, WM_TIMER, WNDCLASSEXW, WS_OVERLAPPEDWINDOW,
    WS_VISIBLE,
};

use super::model::AppModel;

pub const WM_APP_STATE_UPDATED: u32 = WM_APP + 1;
const TIMER_REPAINT: usize = 1;
const TIMER_SMOKE: usize = 2;

fn rgb(r: u8, g: u8, b: u8) -> u32 {
    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16)
}

pub const COL_BG: u32 = 0x00F7F4EF; // #EFF4F7 BGR
pub const COL_CARD: u32 = 0x00FFFFFF;
pub const COL_HEADER: u32 = 0x00332A1F; // dark blue-gray
pub const COL_TEXT: u32 = 0x00202020;
pub const COL_MUTED: u32 = 0x00808080;
pub const COL_PRIMARY: u32 = 0x00C87A1E; // BGR accent orange/blue
pub const COL_PRIMARY_DISABLED: u32 = 0x00C0C0C0;
pub const COL_SUCCESS: u32 = 0x007A9E2E;
pub const COL_DANGER: u32 = 0x003535C0;
pub const COL_BORDER: u32 = 0x00D8D0C8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiAction {
    Prev,
    Next,
    DebugSkip,
    // Stage 1
    ToggleRecord,
    ToggleRecordMode,
    ReRecord,
    NextPrompt,
    ImportFile,
    ImportDemoAudio,
    // Stage 2
    PlayClip,
    ConfirmClip,
    DiscardClip,
    ToggleFilter,
    SelectPrev,
    SelectNext,
    // Stage 3
    StartTraining,
    StopTraining,
    ToggleAutoSleep,
    SetEpochs(u32),
    // Stage 4
    AcceptAb,
    RunAbOnValidation,
    ToggleAbRecord,
    BackToStage1,
    // Stage 5
    ExportPackage,
    OpenExportDir,
    Refresh,
}

#[derive(Clone, Copy)]
struct HitButton {
    rect: RECT,
    action: UiAction,
    enabled: bool,
}

pub fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

pub struct Gdi {
    pub font_small: HFONT,
    pub font_body: HFONT,
    pub font_h2: HFONT,
    pub font_h1: HFONT,
    pub font_mono: HFONT,
}

impl Gdi {
    fn new() -> Self {
        unsafe {
            let make = |height: i32, weight: i32| {
                CreateFontW(
                    height,
                    0,
                    0,
                    0,
                    weight,
                    0,
                    0,
                    0,
                    1, // DEFAULT_CHARSET
                    0,
                    0,
                    0,
                    0,
                    wide("Microsoft YaHei UI").as_ptr(),
                )
            };
            Self {
                font_small: make(-14, 400),
                font_body: make(-17, 400),
                font_h2: make(-22, 600),
                font_h1: make(-32, 700),
                font_mono: make(-15, 400),
            }
        }
    }

    fn destroy(&self) {
        unsafe {
            for f in [
                self.font_small,
                self.font_body,
                self.font_h2,
                self.font_h1,
                self.font_mono,
            ] {
                DeleteObject(f as HGDIOBJ);
            }
        }
    }
}

impl Drop for Gdi {
    fn drop(&mut self) {
        // fonts are destroyed explicitly when window closes
    }
}

pub struct AppRuntime {
    pub model: Arc<Mutex<AppModel>>,
    pub backend: Option<super::backend::BackendHandle>,
    buttons: Vec<HitButton>,
    pub gdi: Gdi,
    pub hwnd: HWND,
    smoke_test: bool,
    pub ui_state: super::ui_state::UiLocalState,
}

impl AppRuntime {
    pub fn add_button(&mut self, x: i32, y: i32, w: i32, h: i32, action: UiAction, enabled: bool) {
        let rect = RECT {
            left: x,
            top: y,
            right: x + w,
            bottom: y + h,
        };
        self.buttons.push(HitButton {
            rect,
            action,
            enabled,
        });
    }

    fn hit(&self, x: i32, y: i32) -> Option<UiAction> {
        self.buttons
            .iter()
            .rev()
            .find(|b| {
                b.enabled
                    && x >= b.rect.left
                    && x < b.rect.right
                    && y >= b.rect.top
                    && y < b.rect.bottom
            })
            .map(|b| b.action)
    }

    pub fn dispatch(&mut self, action: UiAction) {
        super::controller::dispatch(self, action);
    }
}

pub fn run_app() -> Result<()> {
    let smoke_test = std::env::args().any(|a| a == "--smoke-test");
    let project_dir = std::env::args()
        .skip_while(|a| a != "--project-dir")
        .nth(1)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::env::current_dir()
                .unwrap_or_else(|_| std::path::PathBuf::from("."))
                .join("project")
        });

    // Make onnxruntime.dll discoverable before any ONNX session is created.
    let _ = crate::inference::configure_ort_runtime(&project_dir);

    let model = AppModel::load(&project_dir).map_err(|e| anyhow!(e))?;
    let model = Arc::new(Mutex::new(model));
    let backend = super::backend::BackendHandle::spawn(project_dir.clone(), model.clone())
        .context("failed to start background worker")?;

    unsafe {
        let hinstance = GetModuleHandleW(std::ptr::null());
        let class_name = wide("SenseVoiceStudioWindow");
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(wnd_proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinstance,
            hIcon: std::ptr::null_mut(),
            hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
            hbrBackground: std::ptr::null_mut(),
            lpszMenuName: std::ptr::null(),
            lpszClassName: class_name.as_ptr(),
            hIconSm: std::ptr::null_mut(),
        };
        RegisterClassExW(&wc);

        let runtime = Box::new(AppRuntime {
            model: model.clone(),
            backend: Some(backend),
            buttons: Vec::new(),
            gdi: Gdi::new(),
            hwnd: std::ptr::null_mut(),
            smoke_test,
            ui_state: super::ui_state::UiLocalState::default(),
        });
        let runtime_ptr = Box::into_raw(runtime);

        let title = wide("SenseVoice Personal Studio - 个人专属离线语音模型训练工坊");
        let hwnd = CreateWindowExW(
            0,
            class_name.as_ptr(),
            title.as_ptr(),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            1180,
            780,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            hinstance,
            runtime_ptr as *const _,
        );
        if hwnd.is_null() {
            drop(Box::from_raw(runtime_ptr));
            return Err(anyhow!("CreateWindowExW failed"));
        }
        (*runtime_ptr).hwnd = hwnd;
        if let Some(b) = &(*runtime_ptr).backend {
            b.set_hwnd(hwnd as isize);
        }
        ShowWindow(hwnd, SW_SHOW);
        UpdateWindow(hwnd);
        SetTimer(hwnd, TIMER_REPAINT, 50, None);
        if smoke_test {
            SetTimer(hwnd, TIMER_SMOKE, 700, None);
        }

        let mut msg: MSG = std::mem::zeroed();
        loop {
            let ret = GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0);
            if ret <= 0 {
                break;
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        // Clean shutdown: release worker, GDI fonts and layout state.
        let mut rt = Box::from_raw(runtime_ptr);
        rt.gdi.destroy();
        if let Some(handle) = rt.backend.take() {
            handle.shutdown();
        }
    }
    Ok(())
}

unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_NCCREATE => {
            let cs = lparam as *const CREATESTRUCTW;
            if !cs.is_null() {
                let rt = (*cs).lpCreateParams;
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, rt as isize);
            }
            DefWindowProcW(hwnd, msg, wparam, lparam)
        }
        WM_CREATE => 0,
        WM_SIZE => {
            InvalidateRect(hwnd, std::ptr::null(), 1);
            0
        }
        WM_TIMER => {
            if wparam == TIMER_REPAINT {
                InvalidateRect(hwnd, std::ptr::null(), 0);
            } else if wparam == TIMER_SMOKE {
                PostMessageW(hwnd, WM_CLOSE, 0, 0);
            }
            0
        }
        WM_APP_STATE_UPDATED => {
            InvalidateRect(hwnd, std::ptr::null(), 0);
            0
        }
        WM_PAINT => {
            if let Some(rt) = runtime(hwnd) {
                paint_window(hwnd, rt);
            } else {
                let mut ps: PAINTSTRUCT = std::mem::zeroed();
                BeginPaint(hwnd, &mut ps);
                EndPaint(hwnd, &ps);
            }
            0
        }
        WM_LBUTTONDOWN => {
            if let Some(rt) = runtime(hwnd).as_mut() {
                let x = (lparam & 0xFFFF) as i16 as i32;
                let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
                if let Some(action) = rt.hit(x, y) {
                    rt.dispatch(action);
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                }
            }
            0
        }
        WM_KEYDOWN => {
            if let Some(rt) = runtime(hwnd).as_mut() {
                super::controller::handle_key(rt, wparam as u32);
                InvalidateRect(hwnd, std::ptr::null(), 0);
            }
            0
        }
        WM_CHAR => {
            if let Some(rt) = runtime(hwnd).as_mut() {
                let ch = char::from_u32(wparam as u32);
                super::controller::handle_char(rt, wparam as u32, ch);
                InvalidateRect(hwnd, std::ptr::null(), 0);
            }
            0
        }
        WM_CLOSE => {
            DestroyWindow(hwnd);
            0
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

unsafe fn runtime(hwnd: HWND) -> Option<&'static mut AppRuntime> {
    let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut AppRuntime;
    ptr.as_mut()
}

pub fn keys_down() -> (bool, bool) {
    unsafe {
        let ctrl = (GetKeyState(VK_CONTROL as i32) as u16 & 0x8000) != 0;
        let shift = (GetKeyState(VK_SHIFT as i32) as u16 & 0x8000) != 0;
        (ctrl, shift)
    }
}

struct Canvas {
    hdc: windows_sys::Win32::Graphics::Gdi::HDC,
    mem: windows_sys::Win32::Graphics::Gdi::HDC,
    bmp: windows_sys::Win32::Graphics::Gdi::HBITMAP,
    old: HGDIOBJ,
    width: i32,
    height: i32,
}

impl Canvas {
    unsafe fn new(hdc: windows_sys::Win32::Graphics::Gdi::HDC, w: i32, h: i32) -> Self {
        let mem = CreateCompatibleDC(hdc);
        let bmp = CreateCompatibleBitmap(hdc, w.max(1), h.max(1));
        let old = SelectObject(mem, bmp as HGDIOBJ);
        Self {
            hdc,
            mem,
            bmp,
            old,
            width: w,
            height: h,
        }
    }
    unsafe fn finish(self) {
        windows_sys::Win32::Graphics::Gdi::BitBlt(
            self.hdc,
            0,
            0,
            self.width,
            self.height,
            self.mem,
            0,
            0,
            windows_sys::Win32::Graphics::Gdi::SRCCOPY,
        );
        SelectObject(self.mem, self.old);
        DeleteObject(self.bmp as HGDIOBJ);
        DeleteDC(self.mem);
    }
}

unsafe fn paint_window(hwnd: HWND, rt: &mut AppRuntime) {
    let mut ps: PAINTSTRUCT = std::mem::zeroed();
    let hdc = BeginPaint(hwnd, &mut ps);
    let mut client: RECT = std::mem::zeroed();
    GetClientRect(hwnd, &mut client);
    let w = client.right - client.left;
    let h = client.bottom - client.top;
    if w <= 0 || h <= 0 {
        EndPaint(hwnd, &ps);
        return;
    }
    let canvas = Canvas::new(hdc, w, h);
    let mem = canvas.mem;
    rt.buttons.clear();

    fill(mem, 0, 0, w, h, COL_BG);
    // Header
    let header_h = 92;
    fill(mem, 0, 0, w, header_h, COL_HEADER);

    let model_arc = rt.model.clone();
    let model = model_arc.lock().unwrap();
    let stage_idx = model.manifest.stage.index();

    // Top five-step gate nav
    let nav_margin = 24;
    let nav_w = (w - nav_margin * 2) / 5;
    for i in 1..=5 {
        let x = nav_margin + (i as i32 - 1) * nav_w;
        let active = i as usize == stage_idx;
        let done = (i as usize) < stage_idx;
        if active {
            fill(mem, x + 2, 16, nav_w - 4, 60, COL_PRIMARY);
        } else if done {
            fill(mem, x + 2, 16, nav_w - 4, 60, rgb(60, 78, 92));
        } else {
            fill(mem, x + 2, 16, nav_w - 4, 60, rgb(46, 58, 68));
        }
        let titles = ["1 语料积累", "2 切分校对", "3 低负载微调", "4 AB 验收", "5 打包交付"];
        let color = if active || done { rgb(255, 255, 255) } else { rgb(160, 170, 180) };
        text_rect(
            mem,
            &rt.gdi.font_body,
            x + 6,
            16,
            nav_w - 12,
            60,
            titles[i - 1],
            color,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );
    }
    text_rect(
        mem,
        &rt.gdi.font_small,
        24,
        78,
        w - 48,
        16,
        &format!(
            "项目：{}    {}    {}",
            model.manifest.project_name,
            model.manifest.stage.title(),
            model.progress_label()
        ),
        rgb(200, 210, 220),
        DT_LEFT | DT_SINGLELINE,
    );

    // Stage content area
    let content_top = header_h + 20;
    let footer_h = 96;
    let content_h = h - content_top - footer_h;
    match &model.manifest.stage {
        crate::state::WizardStage::DataCollection { .. } => {
            super::view_stage1::draw(rt, mem, w, content_top, content_h, &model);
        }
        crate::state::WizardStage::SegmentAndReview { .. } => {
            super::view_stage2::draw(rt, mem, w, content_top, content_h, &model);
        }
        crate::state::WizardStage::FineTuning { .. } => {
            super::view_stage3::draw(rt, mem, w, content_top, content_h, &model);
        }
        crate::state::WizardStage::AbTesting { .. } => {
            super::view_stage4_5::draw_ab(rt, mem, w, content_top, content_h, &model);
        }
        crate::state::WizardStage::Exported { .. } => {
            super::view_stage4_5::draw_export(rt, mem, w, content_top, content_h, &model);
        }
    }

    // Footer
    let footer_y = h - footer_h;
    fill(mem, 0, footer_y, w, 1, COL_BORDER);
    fill(mem, 0, footer_y, w, footer_h, COL_CARD);
    let status = match &model.error {
        Some(e) => format!("错误：{e}"),
        None => model.status.clone(),
    };
    let status_color = if model.error.is_some() { COL_DANGER } else { COL_MUTED };
    text_rect(
        mem,
        &rt.gdi.font_small,
        24,
        footer_y + 10,
        w - 48,
        22,
        &status,
        status_color,
        DT_LEFT | DT_SINGLELINE,
    );

    let btn_y = footer_y + 42;
    let can_back = model.manifest.stage.can_go_back();
    let can_next = model.manifest.stage.can_proceed();
    // Register + draw buttons
    let mut x = 24;
    draw_button(rt, mem, x, btn_y, 120, 40, "上一步", UiAction::Prev, can_back);
    x = w - 24 - 160;
    let next_label = if stage_idx == 5 { "已完成" } else { "下一步 →" };
    draw_button(rt, mem, x, btn_y, 160, 40, next_label, UiAction::Next, can_next && stage_idx < 5);

    drop(model);
    canvas.finish();
    EndPaint(hwnd, &ps);
}

pub unsafe fn fill(hdc: windows_sys::Win32::Graphics::Gdi::HDC, x: i32, y: i32, w: i32, h: i32, color: u32) {
    if w <= 0 || h <= 0 {
        return;
    }
    let rect = RECT {
        left: x,
        top: y,
        right: x + w,
        bottom: y + h,
    };
    let brush = CreateSolidBrush(color);
    FillRect(hdc, &rect, brush);
    DeleteObject(brush as HGDIOBJ);
}

pub unsafe fn text_rect(
    hdc: windows_sys::Win32::Graphics::Gdi::HDC,
    font: &HFONT,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    s: &str,
    color: u32,
    flags: u32,
) {
    if w <= 0 || h <= 0 {
        return;
    }
    let old = SelectObject(hdc, *font as HGDIOBJ);
    SetBkMode(hdc, TRANSPARENT as i32);
    SetTextColor(hdc, color);
    let mut rect = RECT {
        left: x,
        top: y,
        right: x + w,
        bottom: y + h,
    };
    let mut buf: Vec<u16> = s.encode_utf16().collect();
    DrawTextW(hdc, buf.as_mut_ptr(), buf.len() as i32, &mut rect, flags);
    SelectObject(hdc, old);
}

pub unsafe fn draw_button(
    rt: &mut AppRuntime,
    hdc: windows_sys::Win32::Graphics::Gdi::HDC,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    label: &str,
    action: UiAction,
    enabled: bool,
) {
    rt.add_button(x, y, w, h, action, enabled);
    let bg = if enabled { COL_PRIMARY } else { COL_PRIMARY_DISABLED };
    fill(hdc, x, y, w, h, bg);
    let fg = if enabled { rgb(255, 255, 255) } else { rgb(245, 245, 245) };
    text_rect(
        hdc,
        &rt.gdi.font_body,
        x,
        y,
        w,
        h,
        label,
        fg,
        DT_CENTER | DT_VCENTER | DT_SINGLELINE,
    );
}

pub unsafe fn draw_button_secondary(
    rt: &mut AppRuntime,
    hdc: windows_sys::Win32::Graphics::Gdi::HDC,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    label: &str,
    action: UiAction,
    enabled: bool,
) {
    rt.add_button(x, y, w, h, action, enabled);
    let bg = if enabled { rgb(235, 238, 242) } else { rgb(245, 245, 245) };
    fill(hdc, x, y, w, h, bg);
    let fg = if enabled { COL_TEXT } else { rgb(170, 170, 170) };
    text_rect(
        hdc,
        &rt.gdi.font_body,
        x,
        y,
        w,
        h,
        label,
        fg,
        DT_CENTER | DT_VCENTER | DT_SINGLELINE,
    );
}

#[allow(dead_code)]
pub fn unused_imports_guard() {
    let _ = (
        std::mem::size_of::<BITMAPINFO>(),
        std::mem::size_of::<BITMAPINFOHEADER>(),
        BI_RGB,
        DIB_RGB_COLORS,
        DT_TOP | DT_WORDBREAK | DT_LEFT | DT_NOPREFIX,
        RefCell::new(()),
        WPARAM::default(),
    );
}
