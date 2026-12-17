//! Pure-Rust PCM16 WAV parser and SRT timeline mixer (zero external FFmpeg required).

use anyhow::{Result, bail};

#[derive(Debug, Clone)]
pub struct PcmWav {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<i16>,
}

impl PcmWav {
    pub fn duration_ms(&self) -> u64 {
        if self.sample_rate == 0 || self.channels == 0 {
            return 0;
        }
        let frames = self.samples.len() as u64 / u64::from(self.channels);
        (frames * 1000) / u64::from(self.sample_rate)
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            bail!("Invalid WAV file: missing RIFF/WAVE header.");
        }

        let mut pos = 12usize;
        let mut audio_format: Option<u16> = None;
        let mut channels: Option<u16> = None;
        let mut sample_rate: Option<u32> = None;
        let mut bits_per_sample: Option<u16> = None;
        let mut data_slice: Option<&[u8]> = None;

        while pos + 8 <= bytes.len() {
            let chunk_id = &bytes[pos..pos + 4];
            let chunk_size = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize;
            let body_start = pos + 8;
            let body_end = body_start.saturating_add(chunk_size).min(bytes.len());

            if chunk_id == b"fmt " {
                if body_end - body_start < 16 {
                    bail!("Corrupted WAV fmt chunk.");
                }
                let fmt = &bytes[body_start..body_end];
                audio_format = Some(u16::from_le_bytes([fmt[0], fmt[1]]));
                channels = Some(u16::from_le_bytes([fmt[2], fmt[3]]));
                sample_rate = Some(u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]));
                bits_per_sample = Some(u16::from_le_bytes([fmt[14], fmt[15]]));
            } else if chunk_id == b"data" {
                data_slice = Some(&bytes[body_start..body_end]);
            }

            // RIFF chunks are word-aligned (padded to even byte boundary).
            let padded = chunk_size + (chunk_size % 2);
            pos = match body_start.checked_add(padded) {
                Some(next) if next > pos => next,
                _ => break,
            };
        }

        let fmt = audio_format.ok_or_else(|| anyhow::anyhow!("WAV missing fmt chunk"))?;
        if fmt != 1 {
            bail!(
                "Unsupported WAV audio format {fmt} (only uncompressed PCM format=1 is supported for --mix)."
            );
        }
        let bits = bits_per_sample.unwrap_or(0);
        if bits != 16 {
            bail!("Unsupported WAV bit depth {bits} (only 16-bit PCM is supported for --mix).");
        }
        let ch = channels.unwrap_or(0);
        let sr = sample_rate.unwrap_or(0);
        if ch == 0 || sr == 0 {
            bail!("Invalid WAV channel count ({ch}) or sample rate ({sr}).");
        }
        let raw = data_slice.ok_or_else(|| anyhow::anyhow!("WAV missing data chunk"))?;
        if raw.is_empty() {
            bail!("WAV data chunk is empty.");
        }

        let mut samples = Vec::with_capacity(raw.len() / 2);
        for &[lo, hi] in raw.as_chunks::<2>().0 {
            samples.push(i16::from_le_bytes([lo, hi]));
        }

        Ok(Self {
            sample_rate: sr,
            channels: ch,
            samples,
        })
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let data_bytes = self.samples.len() * 2;
        if data_bytes > (u32::MAX as usize - 36) {
            bail!("Mixed WAV exceeds 4 GiB RIFF size limit.");
        }
        let byte_rate = self.sample_rate * u32::from(self.channels) * 2;
        let block_align = self.channels * 2;
        let riff_size = (36 + data_bytes) as u32;

        let mut out = Vec::with_capacity(44 + data_bytes);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&self.channels.to_le_bytes());
        out.extend_from_slice(&self.sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data_bytes as u32).to_le_bytes());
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
                let mut stereo = Vec::with_capacity(self.samples.len() * 2);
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
    pub overflows: Vec<(usize, u64)>, // (cue_index, overflow_ms)
}

/// Mixes WAV clips onto a single master timeline.
/// - If clips carry `start_ms` (from SRT), each clip is placed at `start_ms` (overlapping clips mix with saturating addition).
/// - If clips have no timestamps (dialogue script), clips are placed sequentially separated by `default_gap_ms`.
pub fn mix_timeline(clips: &[TimelineClip], default_gap_ms: u64) -> Result<(PcmWav, MixStats)> {
    if clips.is_empty() {
        bail!("No audio clips available to mix.");
    }
    let sample_rate = clips[0].wav.sample_rate;
    let channels = clips.iter().map(|c| c.wav.channels).max().unwrap_or(1);

    for clip in clips {
        if clip.wav.sample_rate != sample_rate {
            bail!(
                "Sample rate mismatch at cue #{:04}: expected {} Hz, got {} Hz.",
                clip.index,
                sample_rate,
                clip.wav.sample_rate
            );
        }
    }

    let mut placements: Vec<(usize, usize, Vec<i16>)> = Vec::with_capacity(clips.len());
    let mut overflows = Vec::new();
    let mut cursor_frames: usize = 0;
    let gap_frames = ((default_gap_ms * u64::from(sample_rate)) / 1000) as usize;
    let mut total_frames: usize = 0;

    for clip in clips {
        let converted = clip.wav.convert_channels(channels)?;
        let clip_frames = converted.len() / usize::from(channels);
        let clip_dur_ms = clip.wav.duration_ms();

        let start_frame = if let Some(start_ms) = clip.start_ms {
            if let Some(end_ms) = clip.end_ms {
                let slot_ms = end_ms.saturating_sub(start_ms);
                if clip_dur_ms > slot_ms {
                    overflows.push((clip.index, clip_dur_ms - slot_ms));
                }
            }
            ((start_ms * u64::from(sample_rate)) / 1000) as usize
        } else {
            let s = cursor_frames;
            cursor_frames = cursor_frames
                .saturating_add(clip_frames)
                .saturating_add(gap_frames);
            s
        };

        let end_frame = start_frame.saturating_add(clip_frames);
        if end_frame > total_frames {
            total_frames = end_frame;
        }
        placements.push((clip.index, start_frame, converted));
    }

    let mut master = vec![0i16; total_frames * usize::from(channels)];
    for (_, start_frame, samples) in placements {
        let base_idx = start_frame * usize::from(channels);
        for (i, &s) in samples.iter().enumerate() {
            let dst = &mut master[base_idx + i];
            *dst = dst.saturating_add(s);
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
    fn wav_roundtrip_and_timeline_mix() {
        let c1 = make_tone_wav(16_000, 1, 500, 1000);
        let bytes = c1.encode().unwrap();
        let parsed = PcmWav::parse(&bytes).unwrap();
        assert_eq!(parsed.sample_rate, 16_000);
        assert_eq!(parsed.channels, 1);
        assert_eq!(parsed.duration_ms(), 500);

        let c2 = make_tone_wav(16_000, 1, 600, 2000);
        let (mixed, stats) = mix_timeline(
            &[
                TimelineClip {
                    index: 1,
                    start_ms: Some(1000),
                    end_ms: Some(1300), // 500ms clip overflows 300ms slot by 200ms
                    wav: parsed,
                },
                TimelineClip {
                    index: 2,
                    start_ms: Some(2000),
                    end_ms: Some(3000),
                    wav: c2,
                },
            ],
            250,
        )
        .unwrap();

        assert_eq!(stats.total_duration_ms, 2600);
        assert_eq!(stats.overflows, vec![(1, 200)]);
        // First 1000ms is silence
        assert_eq!(mixed.samples[0], 0);
        assert_eq!(mixed.samples[16_000], 1000);
        assert_eq!(mixed.samples[32_000], 2000);
    }
}
