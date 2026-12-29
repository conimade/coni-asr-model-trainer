//! Pure-Rust 80-dim log-Mel Fbank + LFR (m=7, n=6) + CMVN feature frontend
//! compatible with SenseVoiceSmall.

use std::path::Path;

use anyhow::{anyhow, Context, Result};

pub const SAMPLE_RATE: usize = 16_000;
pub const N_MELS: usize = 80;
pub const FRAME_LEN: usize = 400; // 25 ms
pub const FRAME_SHIFT: usize = 160; // 10 ms
pub const N_FFT: usize = 512;
pub const LFR_M: usize = 7;
pub const LFR_N: usize = 6;
pub const FEATURE_DIM: usize = N_MELS * LFR_M; // 560

/// CMVN parameters loaded from `am.mvn`.
#[derive(Debug, Clone)]
pub struct Cmvn {
    pub means: Vec<f32>,
    pub vars: Vec<f32>,
}

impl Cmvn {
    /// Apply per-dimension normalization: `(x + means) * vars`.
    /// `vars` here is the rescale vector stored in `am.mvn`'s `<Rescale>` section.
    pub fn apply(&self, feat: &mut [f32], dim: usize) {
        if self.means.len() < dim || self.vars.len() < dim {
            return;
        }
        for frame in feat.chunks_exact_mut(dim) {
            for i in 0..dim {
                frame[i] = (frame[i] + self.means[i]) * self.vars[i];
            }
        }
    }

    /// Parse FunASR `am.mvn`: two bracketed float blocks following
    /// `<AddShift>` (means) and `<Rescale>` (vars).
    pub fn parse(content: &str) -> Result<Self> {
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut cur: Vec<f32> = Vec::new();
        let mut in_block = false;
        for line in content.lines() {
            for tok in line.split(|c: char| {
                c.is_whitespace() || c == '[' || c == ']' || c == '<' || c == '>' || c == ','
            }) {
                if tok.is_empty() {
                    continue;
                }
                if let Ok(v) = tok.parse::<f32>() {
                    if in_block {
                        cur.push(v);
                    }
                } else if tok == "AddShift" || tok == "Rescale" {
                    // handled by brackets; ignore labels
                }
            }
            if !in_block && line.contains('[') {
                in_block = true;
                cur.clear();
                // values may follow on the same line after '['
                if let Some((_, rest)) = line.split_once('[') {
                    for tok in rest.split(|c: char| c.is_whitespace() || c == ']' || c == ',') {
                        if let Ok(v) = tok.parse::<f32>() {
                            cur.push(v);
                        }
                    }
                    if line.contains(']') {
                        blocks.push(std::mem::take(&mut cur));
                        in_block = false;
                    }
                }
            } else if in_block && line.contains(']') {
                // values before ']' were already parsed above
                blocks.push(std::mem::take(&mut cur));
                in_block = false;
            }
        }
        if blocks.len() < 2 {
            return Err(anyhow!(
                "am.mvn parse failed: expected 2 vector blocks, got {}",
                blocks.len()
            ));
        }
        Ok(Self {
            means: blocks[0].clone(),
            vars: blocks[1].clone(),
        })
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let content =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Self::parse(&content)
    }

    /// Identity fallback when no am.mvn is shipped (still valid features for tests).
    pub fn identity(dim: usize) -> Self {
        Self {
            means: vec![0.0; dim],
            vars: vec![1.0; dim],
        }
    }
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10f32.powf(mel / 2595.0) - 1.0)
}

/// Build an 80-bin mel filterbank with `n_fft/2+1` FFT bins.
pub fn mel_filterbank(low_hz: f32, high_hz: f32) -> Vec<Vec<f32>> {
    let n_bins = N_FFT / 2 + 1;
    let mel_low = hz_to_mel(low_hz);
    let mel_high = hz_to_mel(high_hz);
    let mel_points: Vec<f32> = (0..N_MELS + 2)
        .map(|i| mel_to_hz(mel_low + (mel_high - mel_low) * i as f32 / (N_MELS + 1) as f32))
        .collect();
    let bin_of = |hz: f32| (hz * N_FFT as f32 / SAMPLE_RATE as f32).floor() as i32;
    let mut bank = vec![vec![0f32; n_bins]; N_MELS];
    for (m, filt) in bank.iter_mut().enumerate() {
        let left = mel_points[m];
        let center = mel_points[m + 1];
        let right = mel_points[m + 2];
        for (k, w) in filt.iter_mut().enumerate() {
            let f = k as f32 * SAMPLE_RATE as f32 / N_FFT as f32;
            if f >= left && f <= center && center > left {
                *w = (f - left) / (center - left);
            } else if f > center && f <= right && right > center {
                *w = (right - f) / (right - center);
            }
        }
        let _ = bin_of;
    }
    bank
}

/// In-place radix-2 complex FFT (input lengths must be power of two).
fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * std::f32::consts::PI / len as f32;
        let (wlen_sin, wlen_cos) = ang.sin_cos();
        let mut i = 0;
        while i < n {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            for k in 0..len / 2 {
                let u_r = re[i + k];
                let u_i = im[i + k];
                let v_r = re[i + k + len / 2] * wr - im[i + k + len / 2] * wi;
                let v_i = re[i + k + len / 2] * wi + im[i + k + len / 2] * wr;
                re[i + k] = u_r + v_r;
                im[i + k] = u_i + v_i;
                re[i + k + len / 2] = u_r - v_r;
                im[i + k + len / 2] = u_i - v_i;
                let next_wr = wr * wlen_cos - wi * wlen_sin;
                wi = wr * wlen_sin + wi * wlen_cos;
                wr = next_wr;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Compute 80-dim log-Mel Fbank features (Kaldi-like: pre-emphasis 0.97,
/// Hamming window, 25ms/10ms, 512-point FFT, 20Hz..Nyquist mel banks).
pub fn compute_fbank_80(samples: &[f32]) -> Vec<Vec<f32>> {
    if samples.is_empty() {
        return Vec::new();
    }
    let bank = mel_filterbank(20.0, SAMPLE_RATE as f32 / 2.0);
    // pre-emphasis
    let mut emph = Vec::with_capacity(samples.len());
    emph.push(samples[0]);
    for i in 1..samples.len() {
        emph.push(samples[i] - 0.97 * samples[i - 1]);
    }
    // frame count via snip_edges style
    if emph.len() < FRAME_LEN {
        return Vec::new();
    }
    let n_frames = 1 + (emph.len() - FRAME_LEN) / FRAME_SHIFT;
    let mut feats = Vec::with_capacity(n_frames);
    let window: Vec<f32> = (0..FRAME_LEN)
        .map(|i| 0.54 - 0.46 * (2.0 * std::f32::consts::PI * i as f32 / (FRAME_LEN - 1) as f32).cos())
        .collect();
    let mut re = vec![0f32; N_FFT];
    let mut im = vec![0f32; N_FFT];
    for f in 0..n_frames {
        let start = f * FRAME_SHIFT;
        let frame = &emph[start..start + FRAME_LEN];
        let mean = frame.iter().sum::<f32>() / FRAME_LEN as f32;
        re.iter_mut().for_each(|v| *v = 0.0);
        im.iter_mut().for_each(|v| *v = 0.0);
        for i in 0..FRAME_LEN {
            re[i] = (frame[i] - mean) * window[i];
        }
        fft(&mut re, &mut im);
        let mut power = vec![0f32; N_FFT / 2 + 1];
        for k in 0..power.len() {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }
        let mut log_mel = vec![0f32; N_MELS];
        for (m, filt) in bank.iter().enumerate() {
            let e: f32 = filt.iter().zip(power.iter()).map(|(w, p)| w * p).sum();
            log_mel[m] = e.max(1e-10).ln();
        }
        feats.push(log_mel);
    }
    feats
}

/// Low Frame Rate stacking: LFR(m=7, n=6) -> dim 560, padding the tail with the
/// last frame. Returns (flattened features, output frame count).
pub fn apply_lfr(fbank: &[Vec<f32>], m: usize, n: usize) -> (Vec<f32>, usize) {
    if fbank.is_empty() {
        return (Vec::new(), 0);
    }
    let dim = fbank[0].len();
    let t = fbank.len();
    let left_pad = (m - 1) / 2;
    let out_t = t.div_ceil(n);
    let mut out = Vec::with_capacity(out_t * m * dim);
    for i in 0..out_t {
        let center = i * n;
        for j in 0..m {
            let idx = (center + j).saturating_sub(left_pad).min(t - 1);
            out.extend_from_slice(&fbank[idx]);
        }
    }
    (out, out_t)
}

/// Full SenseVoice frontend: Fbank80 -> LFR(7,6) -> CMVN -> flattened 560-dim.
pub fn extract_features(samples_16k: &[f32], cmvn: Option<&Cmvn>) -> Result<(Vec<f32>, usize)> {
    let fbank = compute_fbank_80(samples_16k);
    if fbank.is_empty() {
        return Err(anyhow!("audio too short for fbank features"));
    }
    let (mut flat, frames) = apply_lfr(&fbank, LFR_M, LFR_N);
    if let Some(c) = cmvn {
        c.apply(&mut flat, FEATURE_DIM);
    }
    Ok((flat, frames))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn sine(freq: f32, secs: f32, amp: f32) -> Vec<f32> {
        let n = (SAMPLE_RATE as f32 * secs) as usize;
        (0..n)
            .map(|i| amp * (2.0 * PI * freq * i as f32 / SAMPLE_RATE as f32).sin())
            .collect()
    }

    #[test]
    fn fbank_shape_and_finite_for_one_second_audio() {
        let audio = sine(440.0, 1.0, 0.5);
        let feats = compute_fbank_80(&audio);
        assert_eq!(feats.len(), 98); // 1 + (16000-400)/160 = 98
        assert!(feats.iter().all(|f| f.len() == 80));
        assert!(feats
            .iter()
            .flat_map(|f| f.iter())
            .all(|v| v.is_finite()));
    }

    #[test]
    fn fbank_energy_peak_lands_in_expected_mel_bins_for_1khz() {
        let audio = sine(1000.0, 0.5, 0.8);
        let feats = compute_fbank_80(&audio);
        let avg: Vec<f32> = (0..80)
            .map(|m| feats.iter().map(|f| f[m]).sum::<f32>() / feats.len() as f32)
            .collect();
        let peak = avg
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        // 1 kHz should fall around the middle of 20..8000 mel scale
        assert!((20..60).contains(&peak), "peak bin={peak}");
    }

    #[test]
    fn fft_matches_dft_on_tiny_signal() {
        let mut re = vec![1.0, 0.0, 0.0, 0.0];
        let mut im = vec![0.0; 4];
        fft(&mut re, &mut im);
        for (k, (&r, &i)) in re.iter().zip(im.iter()).enumerate() {
            let _ = k;
            assert!((r - 1.0).abs() < 1e-5 && i.abs() < 1e-5);
        }
    }

    #[test]
    fn lfr_stacking_shape_and_content() {
        let fbank: Vec<Vec<f32>> = (0..12).map(|i| vec![i as f32; 80]).collect();
        let (flat, frames) = apply_lfr(&fbank, 7, 6);
        assert_eq!(frames, 2);
        assert_eq!(flat.len(), 2 * 7 * 80);
        // first output frame starts centered at index 0 with left pad 3:
        // frames 0,0,0,0,1,2,3
        assert_eq!(flat[0], 0.0);
        // last block of first LFR frame is original frame index 3
        let offset_last = 6 * 80;
        assert_eq!(flat[offset_last], 3.0);
        // second LFR frame center index 6 -> frames 3..=9
        assert_eq!(flat[7 * 80], 3.0);
        assert_eq!(flat[8 * 80], 4.0);
    }

    #[test]
    fn lfr_pads_tail_with_last_frame() {
        let fbank: Vec<Vec<f32>> = (0..8).map(|i| vec![i as f32; 80]).collect();
        let (flat, frames) = apply_lfr(&fbank, 7, 6);
        assert_eq!(frames, 2);
        // second frame starts at center 6 -> indices 3,4,5,6,7,7,7
        assert_eq!(flat[7 * 80], 3.0);
        let last_block = flat[(2 * 7 - 1) * 80];
        assert_eq!(last_block, 7.0);
    }

    #[test]
    fn cmvn_parse_and_apply() {
        let content = "<AddShift> 3\n[\n 1.0 2.0\n]\n<Rescale> 3\n[\n 0.5 0.25\n]\n";
        let cmvn = Cmvn::parse(content).unwrap();
        assert_eq!(cmvn.means, vec![1.0, 2.0]);
        assert_eq!(cmvn.vars, vec![0.5, 0.25]);
        let mut feat = vec![1.0, 2.0, 3.0, 4.0];
        cmvn.apply(&mut feat, 2);
        assert_eq!(feat, vec![1.0, 1.0, 2.0, 1.5]);
    }

    #[test]
    fn cmvn_single_line_bracket_format() {
        let content = "<AddShift> [1.0 2.0]\n<Rescale> [0.5 0.5]\n";
        let cmvn = Cmvn::parse(content).unwrap();
        assert_eq!(cmvn.means, vec![1.0, 2.0]);
        assert_eq!(cmvn.vars, vec![0.5, 0.5]);
    }

    #[test]
    fn extract_features_produces_560_dim_finite_frames() {
        let audio = sine(440.0, 2.0, 0.5);
        let cmvn = Cmvn::identity(FEATURE_DIM);
        let (flat, frames) = extract_features(&audio, Some(&cmvn)).unwrap();
        // fbank frames = 1+(32000-400)/160 = 198; lfr out = ceil(198/6) = 33
        assert_eq!(frames, 33);
        assert_eq!(flat.len(), 33 * 560);
        assert!(flat.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn short_audio_errors_gracefully() {
        assert!(extract_features(&[0.0; 100], None).is_err());
    }
}
