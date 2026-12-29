//! SenseVoice Personal Studio core library.
//!
//! The crate is split into four layers:
//! - [`state`]: five-stage wizard state machine and crash-safe persistence
//! - [`audio`]: capture, resampling, VAD segmentation and file decoding
//! - [`inference`]: SenseVoice ONNX inference and text post-processing
//! - [`trainer`]: dataset export and isolated Python training process control
//! - [`ui`]: Win32 native shell views and application controller (GUI feature)

pub mod audio;
pub mod inference;
pub mod state;
pub mod trainer;
pub mod ui;

pub const APP_VERSION: &str = "1.0.0";
