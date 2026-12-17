use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

static COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

pub fn unique_output_filename(prefix: &str, ext: &str) -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{millis}_{seq}.{ext}")
}

pub fn unique_dir_name(prefix: &str) -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{millis}_{seq}")
}

/// RAII guard that removes a temporary file or lock file when dropped unless disarmed.
struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Exclusive lock file inside an output directory preventing concurrent batch dubbing races.
pub struct DirLock {
    _guard: TempFileGuard,
}

impl DirLock {
    pub fn acquire(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("Failed to create directory '{}'", dir.display()))?;
        let lock_path = dir.join(".mimo-voice.lock");
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path);
        match file {
            Ok(mut f) => {
                use std::io::Write;
                let _ = writeln!(f, "pid={}", std::process::id());
                Ok(Self {
                    _guard: TempFileGuard::new(lock_path),
                })
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                bail!(
                    "Output directory '{}' is currently locked by another active mimo-voice job (remove '{}' if stale).",
                    dir.display(),
                    lock_path.display()
                );
            }
            Err(err) => Err(err).with_context(|| {
                format!("Failed to acquire directory lock '{}'", lock_path.display())
            }),
        }
    }
}

/// Normalizes a path for conflict comparison (resolving existing ancestors).
pub fn normalize_for_comparison(path: &Path) -> PathBuf {
    if let Ok(c) = std::fs::canonicalize(path) {
        return PathBuf::from(strip_win_verbatim(&c));
    }
    let mut cur = path;
    let mut tail = Vec::new();
    while !cur.exists() {
        if let Some(name) = cur.file_name() {
            tail.push(name.to_os_string());
        }
        match cur.parent() {
            Some(p) if !p.as_os_str().is_empty() => cur = p,
            _ => break,
        }
    }
    let base = std::fs::canonicalize(cur)
        .map(|c| PathBuf::from(strip_win_verbatim(&c)))
        .unwrap_or_else(|_| cur.to_path_buf());
    let mut full = base;
    for part in tail.into_iter().rev() {
        full.push(part);
    }
    full
}

/// Ensures two file paths do not resolve to the exact same file on disk.
pub fn ensure_distinct_io_paths(a: &Path, b: &Path) -> Result<()> {
    let na = normalize_for_comparison(a);
    let nb = normalize_for_comparison(b);
    let same = if cfg!(windows) {
        na.to_string_lossy()
            .eq_ignore_ascii_case(&nb.to_string_lossy())
    } else {
        na == nb
    };
    if same {
        bail!(
            "Refusing conflicting I/O paths: '{}' and '{}' resolve to the same file.",
            a.display(),
            b.display()
        );
    }
    Ok(())
}

/// Checks whether a file exists without failing open on permission/I/O errors.
pub async fn path_exists_strict(path: &Path) -> Result<bool> {
    tokio::fs::try_exists(path)
        .await
        .with_context(|| format!("Failed to check whether '{}' exists", path.display()))
}

/// Writes `bytes` safely using an exclusively created (`create_new`) temporary sibling file
/// with RAII cleanup on failure or task cancellation.
/// - When `allow_overwrite == false`: fails if `path` exists (fail-closed on I/O errors) and
///   uses `hard_link` + unlink on Unix or strict `create_new` write to prevent concurrent clobber.
/// - When `allow_overwrite == true`: writes to exclusive temp file, flushes, and renames atomically.
pub async fn write_file_atomic(path: &Path, bytes: &[u8], allow_overwrite: bool) -> Result<()> {
    // Reject writing through an existing symlink.
    if let Ok(meta) = tokio::fs::symlink_metadata(path).await
        && meta.file_type().is_symlink()
    {
        bail!("Refusing to write through symlink '{}'.", path.display());
    }

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    tokio::fs::create_dir_all(parent)
        .await
        .with_context(|| format!("Failed to create directory {}", parent.display()))?;

    if !allow_overwrite {
        if path_exists_strict(path).await? {
            bail!(
                "Refusing to overwrite existing file '{}' (pass overwrite=true with server --allow-overwrite to replace it).",
                path.display()
            );
        }
        // Exclusive atomic creation: kernel guarantees no concurrent clobber.
        let mut file = match tokio::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .await
        {
            Ok(f) => f,
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                bail!("Refusing to overwrite existing file '{}'.", path.display());
            }
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("Failed to exclusively create '{}'", path.display()));
            }
        };
        let mut guard = TempFileGuard::new(path.to_path_buf());
        file.write_all(bytes)
            .await
            .with_context(|| format!("Failed to write '{}'", path.display()))?;
        file.flush()
            .await
            .with_context(|| format!("Failed to flush '{}'", path.display()))?;
        guard.disarm();
        return Ok(());
    }

    // Overwrite mode: exclusively create a unique sibling temp file, write+flush, then rename.
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("output");
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(
        ".{file_name}.mimo-tmp-{}-{nanos}-{seq}",
        std::process::id()
    ));

    let mut file = tokio::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .await
        .with_context(|| {
            format!(
                "Failed to exclusively create temporary file '{}'",
                tmp_path.display()
            )
        })?;
    let mut guard = TempFileGuard::new(tmp_path.clone());
    file.write_all(bytes)
        .await
        .with_context(|| format!("Failed to write temporary file '{}'", tmp_path.display()))?;
    file.flush()
        .await
        .with_context(|| format!("Failed to flush temporary file '{}'", tmp_path.display()))?;
    drop(file);

    tokio::fs::rename(&tmp_path, path).await.with_context(|| {
        format!(
            "Failed to atomically replace '{}' from '{}'",
            path.display(),
            tmp_path.display()
        )
    })?;
    guard.disarm();
    Ok(())
}

/// Workspace path boundary for MCP tool calls.
/// Rejects `..`, UNC/verbatim/ADS/drive-relative paths, outside absolute paths, and symlink escapes.
#[derive(Debug, Clone)]
pub struct WorkspaceJail {
    root: PathBuf,
}

impl WorkspaceJail {
    pub fn new(root: PathBuf) -> Result<Self> {
        std::fs::create_dir_all(&root)
            .with_context(|| format!("Failed to initialize MCP workspace {}", root.display()))?;
        let canon = std::fs::canonicalize(&root)
            .with_context(|| format!("Failed to canonicalize MCP workspace {}", root.display()))?;
        Ok(Self { root: canon })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolves an existing regular input file strictly inside the workspace root.
    pub fn resolve_existing_file(&self, raw: &str) -> Result<PathBuf> {
        let candidate = self.join_checked_lexical(raw)?;
        // Reject if the leaf itself is a symlink before canonicalizing.
        let sym_meta = std::fs::symlink_metadata(&candidate).with_context(|| {
            format!(
                "Input file '{}' does not exist inside workspace '{}'",
                raw,
                self.root.display()
            )
        })?;
        if sym_meta.file_type().is_symlink() {
            bail!("Refusing to follow symlink input '{}'.", raw);
        }
        let canon = std::fs::canonicalize(&candidate).with_context(|| {
            format!(
                "Input file '{}' cannot be resolved inside workspace '{}'",
                raw,
                self.root.display()
            )
        })?;
        if !self.contains_canonical(&canon) {
            bail!(
                "Path '{}' escapes MCP workspace '{}'.",
                raw,
                self.root.display()
            );
        }
        let meta = std::fs::metadata(&canon)
            .with_context(|| format!("Failed to stat '{}'", canon.display()))?;
        if !meta.is_file() {
            bail!("Path '{}' is not a regular file.", raw);
        }
        Ok(canon)
    }

    /// Resolves a target output path (file or directory) strictly inside the workspace root,
    /// ensuring no existing component is a symlink escaping the workspace.
    pub fn resolve_output_path(&self, raw: &str) -> Result<PathBuf> {
        let candidate = self.join_checked_lexical(raw)?;

        // Check if the candidate itself already exists as a symlink BEFORE canonicalizing ancestors.
        if let Ok(meta) = std::fs::symlink_metadata(&candidate)
            && meta.file_type().is_symlink()
        {
            bail!("Refusing to write through symlink '{}'.", raw);
        }

        let mut cur = candidate.as_path();
        let mut tail: Vec<std::ffi::OsString> = Vec::new();
        while !cur.exists() {
            if let Some(name) = cur.file_name() {
                tail.push(name.to_os_string());
            }
            match cur.parent() {
                Some(p) if !p.as_os_str().is_empty() => cur = p,
                _ => break,
            }
        }
        let existing_canon = std::fs::canonicalize(cur)
            .with_context(|| format!("Failed to resolve path ancestor '{}'", cur.display()))?;
        if !self.contains_canonical(&existing_canon) {
            bail!(
                "Output path '{}' escapes MCP workspace '{}'.",
                raw,
                self.root.display()
            );
        }

        let mut resolved = existing_canon;
        for part in tail.into_iter().rev() {
            resolved.push(part);
        }

        if let Ok(meta) = std::fs::symlink_metadata(&resolved)
            && meta.file_type().is_symlink()
        {
            bail!("Refusing to write through symlink '{}'.", raw);
        }
        if !self.contains_canonical(&resolved) {
            bail!(
                "Output path '{}' escapes MCP workspace '{}'.",
                raw,
                self.root.display()
            );
        }
        Ok(resolved)
    }

    fn contains_canonical(&self, candidate: &Path) -> bool {
        let root_str = strip_win_verbatim(&self.root);
        let cand_str = strip_win_verbatim(candidate);
        if cfg!(windows) {
            let r = root_str.to_ascii_lowercase();
            let c = cand_str.to_ascii_lowercase();
            Path::new(&c).starts_with(Path::new(&r))
        } else {
            Path::new(&cand_str).starts_with(Path::new(&root_str))
        }
    }

    fn join_checked_lexical(&self, raw: &str) -> Result<PathBuf> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            bail!("Path cannot be empty.");
        }
        if trimmed.contains('\0') {
            bail!("Path contains NUL byte.");
        }
        // Reject Windows UNC, verbatim `\\?\`, device `\\.\`, and NTFS alternate data streams.
        if trimmed.starts_with(r"\\") || trimmed.starts_with("//") {
            bail!("UNC and verbatim/device paths are disallowed in MCP workspace.");
        }
        validate_no_ads_or_drive_relative(trimmed)?;

        let p = Path::new(trimmed);
        let mut acc = if p.is_absolute() {
            PathBuf::new()
        } else {
            self.root.clone()
        };

        for comp in p.components() {
            match comp {
                Component::Prefix(prefix) => acc.push(prefix.as_os_str()),
                Component::RootDir => acc.push(comp.as_os_str()),
                Component::CurDir => {}
                Component::Normal(seg) => {
                    let s = seg.to_string_lossy();
                    if s.contains(':') {
                        bail!("Disallowed colon/ADS segment '{}' in MCP path.", s);
                    }
                    acc.push(seg);
                }
                Component::ParentDir => {
                    bail!(
                        "Path '{}' contains disallowed parent traversal ('..') outside MCP workspace.",
                        raw
                    );
                }
            }
        }

        if p.is_absolute() {
            let root_str = strip_win_verbatim(&self.root);
            let acc_str = strip_win_verbatim(&acc);
            let inside = if cfg!(windows) {
                Path::new(&acc_str.to_ascii_lowercase())
                    .starts_with(Path::new(&root_str.to_ascii_lowercase()))
            } else {
                Path::new(&acc_str).starts_with(Path::new(&root_str))
            };
            if !inside {
                bail!(
                    "Absolute path '{}' is outside MCP workspace '{}'.",
                    raw,
                    self.root.display()
                );
            }
            // Re-anchor cleanly onto canonical root.
            let rel_chars = root_str.len();
            let suffix = acc_str[rel_chars..].trim_start_matches(['\\', '/']);
            return Ok(if suffix.is_empty() {
                self.root.clone()
            } else {
                self.root.join(suffix)
            });
        }
        Ok(acc)
    }
}

fn validate_no_ads_or_drive_relative(raw: &str) -> Result<()> {
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        // Drive-relative path like `C:foo.wav` (missing separator after colon)
        if bytes.len() == 2 || (bytes[2] != b'\\' && bytes[2] != b'/') {
            bail!("Drive-relative Windows path '{raw}' is disallowed in MCP workspace.");
        }
        // Reject any second colon (NTFS alternate data stream like `C:\dir\a.wav:stream`).
        if raw[2..].contains(':') {
            bail!("NTFS alternate data stream path '{raw}' is disallowed in MCP workspace.");
        }
    } else if raw.contains(':') {
        bail!("Path '{raw}' contains disallowed colon / alternate data stream syntax.");
    }
    Ok(())
}

fn strip_win_verbatim(p: &Path) -> String {
    let s = p.to_string_lossy();
    s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_jail_blocks_traversal_unc_ads_and_outside_paths() {
        let dir = tempfile::tempdir().unwrap();
        let jail = WorkspaceJail::new(dir.path().to_path_buf()).unwrap();

        assert!(jail.resolve_output_path("../escape.wav").is_err());
        assert!(jail.resolve_output_path("sub/../../escape.wav").is_err());
        assert!(jail.resolve_output_path(r"\\server\share\a.wav").is_err());
        assert!(jail.resolve_output_path(r"\\?\C:\Windows\a.wav").is_err());
        assert!(jail.resolve_output_path("C:relative.wav").is_err());
        assert!(jail.resolve_output_path("clip.wav:hidden").is_err());

        let other = tempfile::tempdir().unwrap();
        let outside = other.path().join("evil.wav");
        assert!(
            jail.resolve_output_path(&outside.display().to_string())
                .is_err()
        );

        let ok = jail.resolve_output_path("nested/clip.wav").unwrap();
        assert!(ok.starts_with(jail.root()));
    }

    #[tokio::test]
    async fn concurrent_no_overwrite_allows_only_one_winner() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("race.wav");
        let t1 = target.clone();
        let t2 = target.clone();

        let (r1, r2) = tokio::join!(
            write_file_atomic(&t1, b"winner1", false),
            write_file_atomic(&t2, b"winner2", false)
        );
        let ok_count = [r1.is_ok(), r2.is_ok()].into_iter().filter(|&b| b).count();
        assert_eq!(ok_count, 1);

        // Overwrite=true replaces cleanly
        write_file_atomic(&target, b"replaced", true).await.unwrap();
        assert_eq!(tokio::fs::read(&target).await.unwrap(), b"replaced");
    }

    #[test]
    fn dir_lock_prevents_concurrent_access_and_releases_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let lock = DirLock::acquire(dir.path()).unwrap();
        assert!(DirLock::acquire(dir.path()).is_err());
        drop(lock);
        assert!(DirLock::acquire(dir.path()).is_ok());
    }
}
