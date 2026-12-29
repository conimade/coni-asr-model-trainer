//! Maps UI actions and keyboard events onto the shared model and worker commands.

use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    VK_BACK, VK_CONTROL, VK_DELETE, VK_END, VK_HOME, VK_LEFT, VK_NEXT, VK_PRIOR, VK_RETURN,
    VK_RIGHT, VK_SPACE, VK_TAB,
};

use super::backend::AppCommand;
use super::shell_window::{keys_down, AppRuntime, UiAction};

pub fn dispatch(rt: &mut AppRuntime, action: UiAction) {
    let mut m = rt.model.lock().unwrap();
    match action {
        UiAction::Prev => {
            let _ = m.prev();
        }
        UiAction::Next => {
            let target_index = m.manifest.stage.index() + 1;
            if m.next() {
                drop(m);
                on_enter_stage(rt, target_index);
                return;
            }
        }
        UiAction::DebugSkip => {
            if m.debug_skip() {
                let target = m.manifest.stage.index();
                drop(m);
                on_enter_stage(rt, target);
                return;
            }
        }
        UiAction::Refresh => {
            drop(m);
            if let Some(b) = &rt.backend {
                b.send(AppCommand::Refresh);
            }
            return;
        }
        _ => {
            m.status = "该操作将在对应阶段可用".into();
        }
    }
}

/// Hook invoked after a stage becomes active (starts background prep work).
pub fn on_enter_stage(rt: &mut AppRuntime, stage_index: usize) {
    let _ = (rt, stage_index);
}

pub fn handle_key(rt: &mut AppRuntime, vk_raw: u32) {
    let vk = vk_raw as u16;
    let (ctrl, shift) = keys_down();
    if ctrl && shift && vk == VK_RIGHT {
        rt.dispatch(UiAction::DebugSkip);
        return;
    }
    let stage = {
        let m = rt.model.lock().unwrap();
        m.manifest.stage.index()
    };
    match stage {
        1 => handle_stage1_key(rt, vk, ctrl, shift),
        2 => handle_stage2_key(rt, vk, ctrl, shift),
        3 => handle_stage3_key(rt, vk, ctrl, shift),
        _ => {}
    }
}

fn handle_stage1_key(rt: &mut AppRuntime, vk: u16, _ctrl: bool, _shift: bool) {
    match vk {
        VK_SPACE => rt.dispatch(UiAction::ToggleRecord),
        _ => {}
    }
}

fn handle_stage2_key(rt: &mut AppRuntime, vk: u16, ctrl: bool, _shift: bool) {
    let _ = (
        rt, vk, ctrl, VK_CONTROL, VK_LEFT, VK_RIGHT, VK_PRIOR, VK_NEXT, VK_HOME, VK_END,
        VK_TAB, VK_RETURN, VK_DELETE, VK_BACK,
    );
}

fn handle_stage3_key(_rt: &mut AppRuntime, _vk: u16, _ctrl: bool, _shift: bool) {}

pub fn handle_char(rt: &mut AppRuntime, raw: u32, ch: Option<char>) {
    let stage = {
        let m = rt.model.lock().unwrap();
        m.manifest.stage.index()
    };
    if stage == 2 {
        let mut m = rt.model.lock().unwrap();
        let ch = ch.unwrap_or('\0');
        if raw == 8 {
            m.edit_backspace();
        } else if raw >= 32 && ch != '\0' {
            m.edit_push_char(ch);
        }
    }
}
