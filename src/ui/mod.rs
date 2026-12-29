//! Native UI layer (Win32 NSH shell, stage views, controller and backend).

pub mod backend;
pub mod controller;
pub mod model;
#[cfg(windows)]
pub mod shell_window;
pub mod ui_state;
pub mod view_stage1;
pub mod view_stage2;
pub mod view_stage3;
pub mod view_stage4_5;
