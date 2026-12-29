//! Audio capture, resampling, decoding and VAD segmentation.

pub mod capture;
pub mod resample;
pub mod vad;
pub mod wav;

pub use capture::{list_input_devices, CapturedAudio, Recorder};
pub use resample::{mixdown, resample_mono_to_16k, resample_to_16k_mono, rms_db, trim_silence};
pub use wav::{decode_file_to_16k_mono, read_wav_mono, write_wav_16k};
