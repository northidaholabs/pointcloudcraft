//! Cross-platform H.264 MP4 frame pipe writer (`ffmpeg`) and video parameter validation.

use std::ffi::OsString;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};

pub const DEFAULT_FLYTHROUGH_WIDTH: u32 = 1920;
pub const DEFAULT_FLYTHROUGH_HEIGHT: u32 = 1080;
pub const DEFAULT_FLYTHROUGH_FPS: u32 = 30;
pub const DEFAULT_FLYTHROUGH_CRF: u32 = 18;
pub const MIN_FLYTHROUGH_WIDTH: u32 = 64;
pub const MAX_FLYTHROUGH_WIDTH: u32 = 7680;
pub const MIN_FLYTHROUGH_HEIGHT: u32 = 64;
pub const MAX_FLYTHROUGH_HEIGHT: u32 = 4320;
pub const MIN_FLYTHROUGH_FPS: u32 = 1;
pub const MAX_FLYTHROUGH_FPS: u32 = 120;
pub const ENV_FFMPEG_BIN: &str = "PCC_FFMPEG_BIN";

pub fn validate_flythrough_video_params(
    width: u32,
    height: u32,
    fps: u32,
    crf: u32,
) -> std::result::Result<(), String> {
    if !(MIN_FLYTHROUGH_WIDTH..=MAX_FLYTHROUGH_WIDTH).contains(&width) || !width.is_multiple_of(2) {
        return Err(format!(
            "width must be an even integer in {MIN_FLYTHROUGH_WIDTH}..={MAX_FLYTHROUGH_WIDTH}"
        ));
    }
    if !(MIN_FLYTHROUGH_HEIGHT..=MAX_FLYTHROUGH_HEIGHT).contains(&height)
        || !height.is_multiple_of(2)
    {
        return Err(format!(
            "height must be an even integer in {MIN_FLYTHROUGH_HEIGHT}..={MAX_FLYTHROUGH_HEIGHT}"
        ));
    }
    if !(MIN_FLYTHROUGH_FPS..=MAX_FLYTHROUGH_FPS).contains(&fps) {
        return Err(format!(
            "fps must be in {MIN_FLYTHROUGH_FPS}..={MAX_FLYTHROUGH_FPS}"
        ));
    }
    if crf > 51 {
        return Err("crf must be in 0..=51".into());
    }
    Ok(())
}

pub fn validate_mp4_export_path(path: &Path) -> std::result::Result<PathBuf, String> {
    let raw = path.to_string_lossy();
    if raw.trim().is_empty() || raw.chars().any(char::is_control) {
        return Err("Invalid MP4 export path".into());
    }
    let normalized = match path.extension().and_then(|e| e.to_str()) {
        None => path.with_extension("mp4"),
        Some(ext) if ext.eq_ignore_ascii_case("mp4") => path.to_path_buf(),
        Some(ext) => {
            return Err(format!(
                "Export path extension '.{ext}' does not match required '.mp4'"
            ));
        }
    };
    if let Ok(meta) = std::fs::symlink_metadata(&normalized) {
        if meta.file_type().is_symlink() {
            return Err("Refusing to export MP4 through a symlink".into());
        }
        if meta.is_dir() {
            return Err("MP4 export destination path is a directory".into());
        }
    }
    Ok(normalized)
}

pub fn resolve_ffmpeg_bin() -> OsString {
    std::env::var_os(ENV_FFMPEG_BIN)
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| OsString::from("ffmpeg"))
}

/// Streams raw tightly-packed RGBA8 frames into `ffmpeg` to produce an H.264 `yuv420p` MP4.
/// Writes to a sibling temporary file and atomically renames into `out_path` on `finish()`.
pub struct Mp4FrameWriter {
    child: Child,
    stdin: Option<ChildStdin>,
    out_path: PathBuf,
    tmp_path: PathBuf,
    expected_frame_bytes: usize,
    frames_written: usize,
}

impl Mp4FrameWriter {
    pub fn spawn(
        out_path: &Path,
        width: u32,
        height: u32,
        fps: u32,
        crf: u32,
    ) -> std::result::Result<Self, String> {
        validate_flythrough_video_params(width, height, fps, crf)?;
        let out_path = validate_mp4_export_path(out_path)?;
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create output directory: {e}"))?;
            }
        }
        let stem = out_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("flythrough");
        let tmp_path = out_path.with_file_name(format!(".{stem}.tmp.{}.mp4", std::process::id()));
        drop(std::fs::remove_file(&tmp_path));

        let mut cmd = Command::new(resolve_ffmpeg_bin());
        cmd.args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            &format!("{width}x{height}"),
            "-framerate",
            &fps.to_string(),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "medium",
            "-crf",
            &crf.to_string(),
            "-movflags",
            "+faststart",
        ])
        .arg(&tmp_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }

        let mut child = cmd.spawn().map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                "ffmpeg was not found on PATH. Install ffmpeg or set PCC_FFMPEG_BIN to export MP4 videos.".to_string()
            } else {
                format!("Failed to start ffmpeg: {e}")
            }
        })?;
        let stdin = child.stdin.take();
        let expected_frame_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| "video frame size overflow".to_string())?;
        Ok(Self {
            child,
            stdin,
            out_path,
            tmp_path,
            expected_frame_bytes,
            frames_written: 0,
        })
    }

    pub fn write_rgba_frame(&mut self, rgba: &[u8]) -> std::result::Result<(), String> {
        if rgba.len() != self.expected_frame_bytes {
            return Err(format!(
                "frame size mismatch: expected {} bytes, got {}",
                self.expected_frame_bytes,
                rgba.len()
            ));
        }
        let Some(stdin) = self.stdin.as_mut() else {
            return Err("ffmpeg stdin is already closed".into());
        };
        if let Err(e) = stdin.write_all(rgba) {
            return Err(format!("Failed writing frame to ffmpeg: {e}"));
        }
        self.frames_written += 1;
        Ok(())
    }

    pub fn frames_written(&self) -> usize {
        self.frames_written
    }

    pub fn cancel(mut self) {
        drop(self.stdin.take());
        drop(self.child.kill());
        drop(self.child.wait());
        drop(std::fs::remove_file(&self.tmp_path));
    }

    pub fn finish(mut self) -> std::result::Result<(PathBuf, usize, u64), String> {
        drop(self.stdin.take());
        let mut stderr_buf = String::new();
        if let Some(mut err) = self.child.stderr.take() {
            drop(err.read_to_string(&mut stderr_buf));
        }
        let status = self
            .child
            .wait()
            .map_err(|e| format!("Failed waiting for ffmpeg: {e}"))?;
        if !status.success() {
            drop(std::fs::remove_file(&self.tmp_path));
            let detail = stderr_buf.trim();
            return Err(if detail.is_empty() {
                format!("ffmpeg exited with status {status}")
            } else {
                format!("ffmpeg failed: {detail}")
            });
        }
        if let Err(e) = std::fs::rename(&self.tmp_path, &self.out_path) {
            std::fs::copy(&self.tmp_path, &self.out_path)
                .map_err(|ce| format!("Failed finalizing MP4 ({e}; copy failed: {ce})"))?;
            drop(std::fs::remove_file(&self.tmp_path));
        }
        let bytes = std::fs::metadata(&self.out_path)
            .map(|m| m.len())
            .unwrap_or(0);
        Ok((self.out_path, self.frames_written, bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_validation_and_ffmpeg_roundtrip() {
        assert!(validate_flythrough_video_params(1920, 1080, 30, 18).is_ok());
        assert!(validate_flythrough_video_params(1921, 1080, 30, 18).is_err());
        assert!(validate_flythrough_video_params(1920, 1080, 0, 18).is_err());
        assert!(validate_mp4_export_path(Path::new("/tmp/out.avi")).is_err());
        assert!(validate_mp4_export_path(Path::new("/tmp/out.mp4")).is_ok());

        let probe = Command::new(resolve_ffmpeg_bin())
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        if !probe.is_ok_and(|s| s.success()) {
            return;
        }
        let out = std::env::temp_dir().join(format!("pcc_mp4_test_{}.mp4", std::process::id()));
        drop(std::fs::remove_file(&out));
        let (w, h) = (160u32, 120u32);
        let mut writer = Mp4FrameWriter::spawn(&out, w, h, 24, 23).expect("spawn ffmpeg");
        for frame_idx in 0..6u8 {
            let mut rgba = Vec::with_capacity((w * h * 4) as usize);
            for y in 0..h {
                for x in 0..w {
                    rgba.extend_from_slice(&[
                        frame_idx.wrapping_mul(40),
                        (x as u8).wrapping_add(frame_idx.wrapping_mul(10)),
                        y as u8,
                        255,
                    ]);
                }
            }
            writer.write_rgba_frame(&rgba).expect("write frame");
        }
        let (path, frames, bytes) = writer.finish().expect("finish mp4");
        assert_eq!(frames, 6);
        assert!(bytes > 100);
        let data = std::fs::read(&path).expect("read mp4");
        assert!(data.len() > 12 && &data[4..8] == b"ftyp");
        drop(std::fs::remove_file(&path));
    }
}
