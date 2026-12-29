//! Local ONNX inference for SenseVoiceSmall and feature extraction.

pub mod fbank;
pub mod sensevoice_ort;
pub mod text_clean;

pub use sensevoice_ort::{
    configure_ort_runtime, greedy_decode, InferenceEngine, SenseVoiceConfig, SenseVoiceEngine,
};
