//! Strict pure-Rust PCM16 WAV parser and bounded SRT timeline mixer (no FFmpeg required).

use anyhow::{Result, bail};

pub const MIN_SAMPLE_RATE: u32 = 8_000;
pub const MAX_SAMPLE_RATE: u32 = 192_000;
pub const DEFAULT_MAX_MIX_DURATION_MS: u64 = 2 * 60 * 60 * 1_000; // 2 hours
pub const DEFAULT_MAX_MIX_PCM_BYTES: usize = 256 * 1024 * 1024; // 256 MiB
pub const MCP_MAX_MIX_DURATION_MS: u64 = 30 * 60 * 1_000; // 30 minutes
pub const MCP_MAX_MIX_PCM_BYTES: usize = 64 * 1024 * 1024; // 64 MiB

#[derive(Debug, Clone, Copy)]
pub struct MixBudget {
    pub max_duration_ms: u64,
    pub max_pcm_bytes: usize,
}

impl Default for MixBudget {
    fn default() -> Self {
        Self {
            max_duration_ms: DEFAULT_MAX_MIX_DURATION_MS,
            max_pcm_bytes: DEFAULT_MAX_MIX_PCM_BYTES,
        }
    }
}

impl MixBudget {
    pub fn mcp_default() -> Self {
        Self {
            max_duration_ms: MCP_MAX_MIX_DURATION_MS,
            max_pcm_bytes: MCP_MAX_MIX_PCM_BYTES,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PcmWav {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<i16>,
}

impl PcmWav {
    pub fn frame_count(&self) -> usize {
        if self.channels == 0 {
            return 0;
        }
        self.samples.len() / usize::from(self.channels)
    }

    pub fn duration_ms(&self) -> u64 {
        if self.sample_rate == 0 || self.channels == 0 {
            return 0;
        }
        let frames = self.frame_count() as u64;
        frames.saturating_mul(1_000) / u64::from(self.sample_rate)
    }

    /// Strictly parses an uncompressed 16-bit PCM mono/stereo WAV file.
    /// Rejects truncated chunks, misaligned multi-channel PCM frames, invalid header invariants,
    /// and duplicate `fmt ` or `data` chunks.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            bail!("Invalid WAV file: missing RIFF/WAVE header.");
        }

        let riff_declared = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        let expected_end = 8usize
            .checked_add(riff_declared)
            .ok_or_else(|| anyhow::anyhow!("WAV RIFF chunk size overflow"))?;
        if expected_end > bytes.len() {
            bail!(
                "Truncated WAV file: RIFF header declares {} bytes but file is only {} bytes.",
                expected_end,
                bytes.len()
            );
        }

        let parse_limit = expected_end;
        let mut pos = 12usize;
        let mut fmt_parsed = false;
        let mut audio_format: u16 = 0;
        let mut channels: u16 = 0;
        let mut sample_rate: u32 = 0;
        let mut byte_rate: u32 = 0;
        let mut block_align: u16 = 0;
        let mut bits_per_sample: u16 = 0;
        let mut data_slice: Option<&[u8]> = None;

        while pos < parse_limit {
            if parse_limit - pos < 8 {
                bail!("Truncated WAV chunk header at byte offset {pos}.");
            }
            let chunk_id = &bytes[pos..pos + 4];
            let chunk_size = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize;
            let body_start = pos
                .checked_add(8)
                .ok_or_else(|| anyhow::anyhow!("WAV chunk offset overflow"))?;
            let body_end = body_start
                .checked_add(chunk_size)
                .ok_or_else(|| anyhow::anyhow!("WAV chunk size overflow"))?;
            if body_end > parse_limit {
                bail!(
                    "Truncated WAV chunk '{}' at offset {pos}: declares {chunk_size} bytes beyond file end.",
                    String::from_utf8_lossy(chunk_id)
                );
            }

            if chunk_id == b"fmt " {
                if fmt_parsed {
                    bail!("Invalid WAV file: duplicate 'fmt ' chunk.");
                }
                if chunk_size < 16 {
                    bail!("Corrupted WAV 'fmt ' chunk (size {chunk_size} < 16).");
                }
                let fmt = &bytes[body_start..body_end];
                audio_format = u16::from_le_bytes([fmt[0], fmt[1]]);
                channels = u16::from_le_bytes([fmt[2], fmt[3]]);
                sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
                byte_rate = u32::from_le_bytes([fmt[8], fmt[9], fmt[10], fmt[11]]);
                block_align = u16::from_le_bytes([fmt[12], fmt[13]]);
                bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);
                fmt_parsed = true;
            } else if chunk_id == b"data" {
                if data_slice.is_some() {
                    bail!("Unsupported WAV file: multiple 'data' chunks.");
                }
                data_slice = Some(&bytes[body_start..body_end]);
            }

            let pad = chunk_size % 2;
            pos = body_end
                .checked_add(pad)
                .ok_or_else(|| anyhow::anyhow!("WAV chunk padding offset overflow"))?;
            if pos > parse_limit {
                bail!("Truncated WAV padding byte at offset {body_end}.");
            }
        }

        if !fmt_parsed {
            bail!("WAV file missing 'fmt ' chunk.");
        }
        if audio_format != 1 {
            bail!(
                "Unsupported WAV audio format {audio_format} (only uncompressed PCM format=1 is supported)."
            );
        }
        if channels != 1 && channels != 2 {
            bail!("Unsupported WAV channel count {channels} (only mono=1 or stereo=2 supported).");
        }
        if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&sample_rate) {
            bail!(
                "Unsupported WAV sample rate {sample_rate} Hz (expected {MIN_SAMPLE_RATE}..={MAX_SAMPLE_RATE} Hz)."
            );
        }
        if bits_per_sample != 16 {
            bail!("Unsupported WAV bit depth {bits_per_sample} (only 16-bit PCM is supported).");
        }
        let expected_block_align = channels
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("WAV block_align overflow"))?;
        if block_align != expected_block_align {
            bail!(
                "Invalid WAV block_align {block_align} (expected {expected_block_align} for {channels}-ch PCM16)."
            );
        }
        let expected_byte_rate = sample_rate
            .checked_mul(u32::from(expected_block_align))
            .ok_or_else(|| anyhow::anyhow!("WAV byte_rate overflow"))?;
        if byte_rate != expected_byte_rate {
            bail!(
                "Invalid WAV byte_rate {byte_rate} (expected {expected_byte_rate} for {sample_rate} Hz {channels}-ch PCM16)."
            );
        }

        let raw = data_slice.ok_or_else(|| anyhow::anyhow!("WAV file missing 'data' chunk."))?;
        let frame_bytes = usize::from(expected_block_align);
        if raw.len() < frame_bytes {
            bail!("WAV 'data' chunk is empty or shorter than one PCM frame.");
        }
        if !raw.len().is_multiple_of(frame_bytes) {
            bail!(
                "Corrupted WAV 'data' chunk: {} bytes is not aligned to {frame_bytes}-byte PCM16 frame boundary.",
                raw.len()
            );
        }

        let mut samples = Vec::with_capacity(raw.len() / 2);
        for &[lo, hi] in raw.as_chunks::<2>().0 {
            samples.push(i16::from_le_bytes([lo, hi]));
        }

        Ok(Self {
            sample_rate,
            channels,
            samples,
        })
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        if self.channels != 1 && self.channels != 2 {
            bail!("Unsupported WAV channel count {}.", self.channels);
        }
        if !self
            .samples
            .len()
            .is_multiple_of(usize::from(self.channels))
        {
            bail!("PCM sample buffer is not aligned to channel count.");
        }
        let data_bytes = self
            .samples
            .len()
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("WAV sample byte size overflow"))?;
        let riff_size_usize = 36usize
            .checked_add(data_bytes)
            .ok_or_else(|| anyhow::anyhow!("WAV RIFF size overflow"))?;
        let riff_size = u32::try_from(riff_size_usize)
            .map_err(|_| anyhow::anyhow!("Mixed WAV exceeds 4 GiB RIFF size limit."))?;
        let data_size_u32 = u32::try_from(data_bytes)
            .map_err(|_| anyhow::anyhow!("Mixed WAV data chunk exceeds 4 GiB limit."))?;
        let block_align = self
            .channels
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("WAV block_align overflow"))?;
        let byte_rate = self
            .sample_rate
            .checked_mul(u32::from(block_align))
            .ok_or_else(|| anyhow::anyhow!("WAV byte_rate overflow"))?;

        let mut out = Vec::with_capacity(44 + data_bytes);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&self.channels.to_le_bytes());
        out.extend_from_slice(&self.sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_size_u32.to_le_bytes());
        for &s in &self.samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        Ok(out)
    }

    fn convert_channels(&self, target_channels: u16) -> Result<Vec<i16>> {
        if self.channels == target_channels {
            return Ok(self.samples.clone());
        }
        match (self.channels, target_channels) {
            (1, 2) => {
                let mut stereo = Vec::with_capacity(
                    self.samples
                        .len()
                        .checked_mul(2)
                        .ok_or_else(|| anyhow::anyhow!("Stereo conversion overflow"))?,
                );
                for &s in &self.samples {
                    stereo.push(s);
                    stereo.push(s);
                }
                Ok(stereo)
            }
            (2, 1) => {
                let mut mono = Vec::with_capacity(self.samples.len() / 2);
                for &[left, right] in self.samples.as_chunks::<2>().0 {
                    let avg = (i32::from(left) + i32::from(right)) / 2;
                    mono.push(avg as i16);
                }
                Ok(mono)
            }
            (from, to) => bail!("Cannot convert WAV channels from {from} to {to}."),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TimelineClip {
    pub index: usize,
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    pub wav: PcmWav,
}

#[derive(Debug, Clone)]
pub struct MixStats {
    pub sample_rate: u32,
    pub channels: u16,
    pub total_duration_ms: u64,
    pub clipped_samples: usize,
    pub overflows: Vec<(usize, u64)>,
}

fn ms_to_frames_checked(ms: u64, sample_rate: u32) -> Result<usize> {
    let prod = u128::from(ms)
        .checked_mul(u128::from(sample_rate))
        .ok_or_else(|| anyhow::anyhow!("Timeline frame calculation overflow"))?;
    let frames = prod / 1_000;
    usize::try_from(frames)
        .map_err(|_| anyhow::anyhow!("Timeline frame count exceeds platform address space"))
}

/// Mixes WAV clips onto a single master timeline with strict pre-allocation resource budgeting
/// and order-independent wide `i32` accumulation before clamping to `i16`.
pub fn mix_timeline(
    clips: &[TimelineClip],
    default_gap_ms: u64,
    budget: MixBudget,
) -> Result<(PcmWav, MixStats)> {
    if clips.is_empty() {
        bail!("No audio clips available to mix.");
    }
    let sample_rate = clips[0].wav.sample_rate;
    let channels = clips.iter().map(|c| c.wav.channels).max().unwrap_or(1);
    if channels != 1 && channels != 2 {
        bail!("Unsupported channel count {channels} in timeline mix.");
    }

    for clip in clips {
        if clip.wav.sample_rate != sample_rate {
            bail!(
                "Sample rate mismatch at cue #{:04}: expected {} Hz, got {} Hz.",
                clip.index,
                sample_rate,
                clip.wav.sample_rate
            );
        }
        if !clip
            .wav
            .samples
            .len()
            .is_multiple_of(usize::from(clip.wav.channels))
        {
            bail!(
                "Unaligned PCM sample buffer at cue #{:04} (len={} not divisible by channels={}).",
                clip.index,
                clip.wav.samples.len(),
                clip.wav.channels
            );
        }
    }

    let gap_frames = ms_to_frames_checked(default_gap_ms, sample_rate)?;
    let max_frames_by_duration = ms_to_frames_checked(budget.max_duration_ms, sample_rate)?;

    let mut placements: Vec<(usize, usize, Vec<i16>)> = Vec::with_capacity(clips.len());
    let mut overflows = Vec::new();
    let mut cursor_frames: usize = 0;
    let mut total_frames: usize = 0;

    for clip in clips {
        let converted = clip.wav.convert_channels(channels)?;
        let clip_frames = converted.len() / usize::from(channels);
        let clip_dur_ms = clip.wav.duration_ms();

        let start_frame = if let Some(start_ms) = clip.start_ms {
            if start_ms > budget.max_duration_ms {
                bail!(
                    "Cue #{:04} start time ({start_ms} ms) exceeds maximum allowed mix duration ({} ms).",
                    clip.index,
                    budget.max_duration_ms
                );
            }
            if let Some(end_ms) = clip.end_ms {
                let slot_ms = end_ms.saturating_sub(start_ms);
                if clip_dur_ms > slot_ms {
                    overflows.push((clip.index, clip_dur_ms - slot_ms));
                }
            }
            ms_to_frames_checked(start_ms, sample_rate)?
        } else {
            let s = cursor_frames;
            cursor_frames = cursor_frames
                .checked_add(clip_frames)
                .and_then(|v| v.checked_add(gap_frames))
                .ok_or_else(|| anyhow::anyhow!("Sequential timeline frame count overflow"))?;
            s
        };

        let end_frame = start_frame
            .checked_add(clip_frames)
            .ok_or_else(|| anyhow::anyhow!("Timeline end frame overflow"))?;
        if end_frame > max_frames_by_duration {
            bail!(
                "Mixed timeline exceeds maximum allowed duration of {} ms.",
                budget.max_duration_ms
            );
        }
        if end_frame > total_frames {
            total_frames = end_frame;
        }
        placements.push((clip.index, start_frame, converted));
    }

    let total_samples = total_frames
        .checked_mul(usize::from(channels))
        .ok_or_else(|| anyhow::anyhow!("Mixed PCM sample count overflow"))?;
    let total_pcm_bytes = total_samples
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("Mixed PCM byte count overflow"))?;
    if total_pcm_bytes > budget.max_pcm_bytes {
        bail!(
            "Mixed PCM buffer ({total_pcm_bytes} bytes) exceeds budget limit ({} bytes).",
            budget.max_pcm_bytes
        );
    }

    // Order-independent wide i32 accumulation, then clamp to i16.
    let mut accum = vec![0i32; total_samples];
    for (_, start_frame, samples) in placements {
        let base_idx = start_frame
            .checked_mul(usize::from(channels))
            .ok_or_else(|| anyhow::anyhow!("Sample base index overflow"))?;
        let end_idx = base_idx
            .checked_add(samples.len())
            .ok_or_else(|| anyhow::anyhow!("Sample end index overflow"))?;
        if end_idx > accum.len() {
            bail!(
                "Internal mix bounds check failed ({end_idx} > {}).",
                accum.len()
            );
        }
        for (i, &s) in samples.iter().enumerate() {
            accum[base_idx + i] = accum[base_idx + i].saturating_add(i32::from(s));
        }
    }

    let mut clipped_samples = 0usize;
    let mut master = Vec::with_capacity(total_samples);
    for acc in accum {
        if acc > i32::from(i16::MAX) {
            clipped_samples += 1;
            master.push(i16::MAX);
        } else if acc < i32::from(i16::MIN) {
            clipped_samples += 1;
            master.push(i16::MIN);
        } else {
            master.push(acc as i16);
        }
    }

    let wav = PcmWav {
        sample_rate,
        channels,
        samples: master,
    };
    let stats = MixStats {
        sample_rate,
        channels,
        total_duration_ms: wav.duration_ms(),
        clipped_samples,
        overflows,
    };
    Ok((wav, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tone_wav(sr: u32, ch: u16, ms: u64, val: i16) -> PcmWav {
        let frames = ((ms * u64::from(sr)) / 1000) as usize;
        PcmWav {
            sample_rate: sr,
            channels: ch,
            samples: vec![val; frames * usize::from(ch)],
        }
    }

    #[test]
    fn strict_wav_rejects_truncation_and_unaligned_stereo_frames() {
        let good = make_tone_wav(16_000, 2, 100, 500).encode().unwrap();
        assert!(PcmWav::parse(&good).is_ok());

        // Truncated by 2 bytes -> RIFF size mismatch & unaligned stereo frame
        let truncated = &good[..good.len() - 2];
        assert!(PcmWav::parse(truncated).is_err());

        // Patch RIFF & data chunk sizes to 2 bytes (valid i16, invalid 4-byte stereo frame!)
        let mut misaligned = good[..46].to_vec();
        misaligned[4..8].copy_from_slice(&38u32.to_le_bytes());
        misaligned[40..44].copy_from_slice(&2u32.to_le_bytes());
        assert!(PcmWav::parse(&misaligned).is_err());
    }

    #[test]
    fn order_independent_wide_mixing_and_budget_guard() {
        let c1 = make_tone_wav(16_000, 1, 100, 30_000);
        let c2 = make_tone_wav(16_000, 1, 100, 30_000);
        let c3 = make_tone_wav(16_000, 1, 100, -30_000);

        let (mixed, stats) = mix_timeline(
            &[
                TimelineClip {
                    index: 1,
                    start_ms: Some(0),
                    end_ms: Some(100),
                    wav: c1,
                },
                TimelineClip {
                    index: 2,
                    start_ms: Some(0),
                    end_ms: Some(100),
                    wav: c2,
                },
                TimelineClip {
                    index: 3,
                    start_ms: Some(0),
                    end_ms: Some(100),
                    wav: c3,
                },
            ],
            0,
            MixBudget::default(),
        )
        .unwrap();
        // 30000 + 30000 - 30000 = 30000 (not 2767 from sequential saturating_add!)
        assert_eq!(mixed.samples[0], 30_000);
        assert_eq!(stats.clipped_samples, 0);

        // Pre-allocation budget guard blocks absurd timeline before OOM
        let tiny = make_tone_wav(16_000, 1, 100, 100);
        let err = mix_timeline(
            &[TimelineClip {
                index: 1,
                start_ms: Some(99_999_999),
                end_ms: Some(100_000_000),
                wav: tiny,
            }],
            0,
            MixBudget::mcp_default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("exceeds maximum allowed"));
    }
}
