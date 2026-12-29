//! Maps UI actions and keyboard events onto the shared model and worker commands.

use std::path::PathBuf;

use windows_sys::Win32::Media::Audio::{PlaySoundW, SND_ASYNC, SND_FILENAME, SND_NODEFAULT};
use windows_sys::Win32::UI::Controls::Dialogs::{
    GetOpenFileNameW, OFN_FILEMUSTEXIST, OFN_NOCHANGEDIR, OFN_PATHMUSTEXIST, OPENFILENAMEW,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    VK_BACK, VK_CONTROL, VK_DELETE, VK_DOWN, VK_END, VK_HOME, VK_LEFT, VK_NEXT, VK_PRIOR,
    VK_RETURN, VK_RIGHT, VK_SPACE, VK_TAB, VK_UP,
};
use windows_sys::Win32::UI::Shell::ShellExecuteW;

use crate::state::{ClipSource, WizardStage};

use super::backend::AppCommand;
use super::shell_window::{keys_down, wide, AppRuntime, UiAction};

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
            send(rt, AppCommand::Refresh);
            return;
        }
        UiAction::ToggleRecord => {
            if m.is_recording {
                drop(m);
                send(rt, AppCommand::StopRecord);
            } else {
                let free = m.free_record_mode;
                let text = if free {
                    String::new()
                } else {
                    m.prompt_text.clone()
                };
                drop(m);
                let source = if free {
                    ClipSource::FreeRecord
                } else {
                    ClipSource::PromptRead
                };
                send(rt, AppCommand::StartRecord { text, source });
            }
            return;
        }
        UiAction::ToggleRecordMode => {
            if !m.is_recording {
                m.free_record_mode = !m.free_record_mode;
                m.status = if m.free_record_mode {
                    "当前模式：自由录音（自动 VAD 切分，Stage 2 粗标校对）".into()
                } else {
                    "当前模式：提词器跟读（自动标记已确认）".into()
                };
            } else {
                m.status = "录音中不可切换模式".into();
            }
        }
        UiAction::ReRecord => {
            if m.is_recording {
                drop(m);
                send(rt, AppCommand::StopRecord);
            } else {
                m.status = "已准备重录当前句，按空格开始".into();
            }
        }
        UiAction::NextPrompt => {
            if !m.is_recording {
                m.next_prompt();
                m.status = "已切换到下一条提词".into();
            }
        }
        UiAction::ImportFile => {
            drop(m);
            if let Some(path) = pick_audio_file(rt.hwnd) {
                rt.ui_state.last_import_path = Some(path.clone());
                send(rt, AppCommand::ImportFile(path));
            }
            return;
        }
        UiAction::ImportDemoAudio => {
            drop(m);
            send(rt, AppCommand::ImportDemoAudio);
            return;
        }
        UiAction::PlayClip => {
            let path = m
                .selected_clip
                .as_ref()
                .and_then(|id| m.manifest.find_clip(id))
                .map(|c| m.project_dir.join(&c.wav_rel_path));
            drop(m);
            if let Some(path) = path {
                play_sound(&path);
            }
            return;
        }
        UiAction::ConfirmClip => {
            let _ = m.confirm_current_clip();
            return;
        }
        UiAction::DiscardClip => {
            let _ = m.discard_current_clip();
            return;
        }
        UiAction::ToggleFilter => {
            m.only_unverified = !m.only_unverified;
            m.select_next_clip();
        }
        UiAction::SelectPrev => m.step_selection(-1),
        UiAction::SelectNext => m.step_selection(1),
        UiAction::StartTraining => {
            drop(m);
            on_enter_stage(rt, 3);
            send(rt, AppCommand::StartTraining);
            return;
        }
        UiAction::StopTraining => {
            drop(m);
            send(rt, AppCommand::StopTraining);
            return;
        }
        UiAction::ToggleAutoSleep => {
            drop(m);
            send(rt, AppCommand::ToggleAutoSleep);
            return;
        }
        UiAction::SetEpochs(n) => {
            let n = n.clamp(1, 20);
            if m.training.running {
                m.status = "训练进行中，无法修改训练轮数".into();
            } else {
                m.manifest.train_config.num_train_epochs = n;
                m.training.total_epochs = n;
                match &mut m.manifest.stage {
                    WizardStage::FineTuning { total_epochs, .. } => *total_epochs = n,
                    _ => {}
                }
                let _ = m.save();
                m.status = format!("已选择训练 {n} 轮");
            }
        }
        UiAction::RunAbOnValidation => {
            drop(m);
            send(rt, AppCommand::RunAb);
            return;
        }
        UiAction::ToggleAbRecord => {
            drop(m);
            send(rt, AppCommand::ToggleAbRecord);
            return;
        }
        UiAction::AcceptAb => {
            if let WizardStage::AbTesting {
                finetuned_onnx_path,
                ..
            } = &m.manifest.stage
            {
                let path = finetuned_onnx_path.clone();
                m.manifest.stage = WizardStage::AbTesting {
                    finetuned_onnx_path: path,
                    is_accepted: true,
                };
                m.ab.is_accepted = true;
                let _ = m.save();
                m.status = "验收通过，可以进入模型打包交付".into();
            }
        }
        UiAction::BackToStage1 => {
            drop(m);
            send(rt, AppCommand::BackToStage1);
            return;
        }
        UiAction::ExportPackage => {
            drop(m);
            let dir = pick_folder(rt.hwnd).or_else(|| Some(rt.model.lock().unwrap().project_dir.join("deliverable")));
            send(rt, AppCommand::ExportPackage { dir });
            return;
        }
        UiAction::OpenExportDir => {
            let dir = match &m.manifest.stage {
                WizardStage::Exported { export_dir } if !export_dir.is_empty() => {
                    PathBuf::from(export_dir)
                }
                _ => m.project_dir.join("deliverable"),
            };
            drop(m);
            open_folder(&dir);
            return;
        }
    }
}

pub fn send(rt: &AppRuntime, cmd: AppCommand) {
    if let Some(b) = &rt.backend {
        b.send(cmd);
    }
}

/// Hook invoked after a stage becomes active (starts background prep work).
pub fn on_enter_stage(rt: &mut AppRuntime, stage_index: usize) {
    match stage_index {
        2 => send(rt, AppCommand::DraftPendingClips),
        3 => { /* training is started explicitly by the user */ }
        _ => {}
    }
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
        VK_RETURN => rt.dispatch(UiAction::NextPrompt),
        VK_RIGHT => rt.dispatch(UiAction::NextPrompt),
        VK_LEFT => rt.dispatch(UiAction::ReRecord),
        _ => {}
    }
}

fn handle_stage2_key(rt: &mut AppRuntime, vk: u16, ctrl: bool, _shift: bool) {
    match vk {
        VK_TAB => rt.dispatch(UiAction::PlayClip),
        VK_RETURN => rt.dispatch(UiAction::ConfirmClip),
        VK_DELETE if ctrl => rt.dispatch(UiAction::DiscardClip),
        VK_UP | VK_LEFT => rt.dispatch(UiAction::SelectPrev),
        VK_DOWN | VK_RIGHT => rt.dispatch(UiAction::SelectNext),
        VK_PRIOR => {
            rt.model.lock().unwrap().step_selection(-5);
        }
        VK_NEXT => {
            rt.model.lock().unwrap().step_selection(5);
        }
        VK_HOME => {
            let mut m = rt.model.lock().unwrap();
            m.selected_clip = None;
            m.select_next_clip();
        }
        VK_END => {
            let mut m = rt.model.lock().unwrap();
            m.step_selection(100_000);
        }
        _ => {}
    }
}

fn handle_stage3_key(rt: &mut AppRuntime, vk: u16, _ctrl: bool, _shift: bool) {
    if vk == VK_RETURN {
        let running = rt.model.lock().unwrap().training.running;
        if !running {
            rt.dispatch(UiAction::StartTraining);
        }
    }
}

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

/// Play a WAV asynchronously via Win32 PlaySoundW.
pub fn play_sound(path: &std::path::Path) {
    if !path.exists() {
        return;
    }
    let w = wide(&path.to_string_lossy());
    unsafe {
        PlaySoundW(w.as_ptr(), std::ptr::null_mut(), SND_FILENAME | SND_ASYNC | SND_NODEFAULT);
    }
}

/// Native "Open audio file" dialog.
pub fn pick_audio_file(hwnd: windows_sys::Win32::Foundation::HWND) -> Option<PathBuf> {
    unsafe {
        let mut buf = vec![0u16; 32768];
        let filter = wide("音频文件 (*.wav;*.mp3;*.flac;*.m4a;*.ogg)\0*.wav;*.mp3;*.flac;*.m4a;*.ogg\0所有文件\0*.*\0\0");
        let title = wide("选择要导入的音频文件");
        let mut ofn: OPENFILENAMEW = std::mem::zeroed();
        ofn.lStructSize = std::mem::size_of::<OPENFILENAMEW>() as u32;
        ofn.hwndOwner = hwnd;
        ofn.lpstrFilter = filter.as_ptr();
        ofn.nFilterIndex = 1;
        ofn.lpstrFile = buf.as_mut_ptr();
        ofn.nMaxFile = buf.len() as u32;
        ofn.lpstrTitle = title.as_ptr();
        ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
        if GetOpenFileNameW(&mut ofn) == 0 {
            return None;
        }
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        Some(PathBuf::from(String::from_utf16_lossy(&buf[..end])))
    }
}

/// Native folder picker (SHBrowseForFolderW) for the export destination.
pub fn pick_folder(hwnd: windows_sys::Win32::Foundation::HWND) -> Option<PathBuf> {
    use windows_sys::Win32::System::Com::CoTaskMemFree;
    use windows_sys::Win32::UI::Shell::{
        BROWSEINFOW, SHBrowseForFolderW, SHGetPathFromIDListW, BIF_NEWDIALOGSTYLE,
        BIF_RETURNONLYFSDIRS,
    };
    unsafe {
        let title = wide("选择离线模型包输出目录");
        let mut bi: BROWSEINFOW = std::mem::zeroed();
        bi.hwndOwner = hwnd;
        bi.pszDisplayName = std::ptr::null_mut();
        bi.lpszTitle = title.as_ptr();
        bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
        let pidl = SHBrowseForFolderW(&bi);
        if pidl.is_null() {
            return None;
        }
        let mut path_buf = [0u16; 260];
        let ok = SHGetPathFromIDListW(pidl, path_buf.as_mut_ptr());
        CoTaskMemFree(pidl as *mut _);
        if ok == 0 {
            return None;
        }
        let end = path_buf.iter().position(|&c| c == 0).unwrap_or(260);
        Some(PathBuf::from(String::from_utf16_lossy(&path_buf[..end])))
    }
}

/// Open a folder in Windows Explorer.
pub fn open_folder(dir: &std::path::Path) {
    let target = if dir.exists() {
        dir.to_path_buf()
    } else {
        dir.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| dir.to_path_buf())
    };
    let w = wide(&target.to_string_lossy());
    unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            std::ptr::null(),
            w.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            5, // SW_SHOW
        );
    }
}
