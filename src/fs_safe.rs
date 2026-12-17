use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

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

/// Ensures two file paths do not resolve to the exact same file on disk.
pub fn ensure_distinct_io_paths(input: &Path, output: &Path) -> Result<()> {
    let in_canon = std::fs::canonicalize(input).unwrap_or_else(|_| input.to_path_buf());
    let out_canon = if output.exists() {
        std::fs::canonicalize(output).unwrap_or_else(|_| output.to_path_buf())
    } else if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty())
        && let Ok(p_canon) = std::fs::canonicalize(parent)
        && let Some(name) = output.file_name()
    {
        p_canon.join(name)
    } else {
        output.to_path_buf()
    };

    if in_canon == out_canon {
        bail!(
            "Refusing to overwrite input file '{}': output path resolves to the same file.",
            input.display()
        );
    }
    Ok(())
}

/// Writes `bytes` atomically via a temporary sibling file and rename.
/// When `allow_overwrite` is `false`, refuses to overwrite an existing file.
pub async fn write_file_atomic(path: &Path, bytes: &[u8], allow_overwrite: bool) -> Result<()> {
    if !allow_overwrite && tokio::fs::try_exists(path).await.unwrap_or(false) {
        bail!(
            "Refusing to overwrite existing file '{}' (pass overwrite=true to replace it).",
            path.display()
        );
    }

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    tokio::fs::create_dir_all(parent)
        .await
        .with_context(|| format!("Failed to create directory {}", parent.display()))?;

    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("output");
    let tmp_path = parent.join(format!(
        ".{file_name}.mimo-tmp-{}-{seq}",
        std::process::id()
    ));

    let write_res = tokio::fs::write(&tmp_path, bytes).await;
    if let Err(err) = write_res {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        return Err(err)
            .with_context(|| format!("Failed to write temporary file {}", tmp_path.display()));
    }

    if !allow_overwrite && tokio::fs::try_exists(path).await.unwrap_or(false) {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        bail!("Refusing to overwrite existing file '{}'.", path.display());
    }

    if let Err(err) = tokio::fs::rename(&tmp_path, path).await {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        return Err(err).with_context(|| {
            format!(
                "Failed to atomically move {} to {}",
                tmp_path.display(),
                path.display()
            )
        });
    }
    Ok(())
}

/// Workspace path jail for MCP tool calls.
/// Prevents absolute escapes, `..` traversal, and symlink escape outside the configured root.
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
        let canon = std::fs::canonicalize(&candidate).with_context(|| {
            format!(
                "Input file '{}' does not exist or cannot be resolved inside workspace '{}'",
                raw,
                self.root.display()
            )
        })?;
        if !canon.starts_with(&self.root) {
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
    /// ensuring no existing ancestor is a symlink escaping the workspace.
    pub fn resolve_output_path(&self, raw: &str) -> Result<PathBuf> {
        let candidate = self.join_checked_lexical(raw)?;

        // Walk up to the deepest existing ancestor and verify its canonical path stays inside root.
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
        if !existing_canon.starts_with(&self.root) {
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

        if resolved.exists() {
            let meta = std::fs::symlink_metadata(&resolved)
                .with_context(|| format!("Failed to inspect '{}'", resolved.display()))?;
            if meta.file_type().is_symlink() {
                bail!("Refusing to write through symlink '{}'.", raw);
            }
        }
        if !resolved.starts_with(&self.root) {
            bail!(
                "Output path '{}' escapes MCP workspace '{}'.",
                raw,
                self.root.display()
            );
        }
        Ok(resolved)
    }

    fn join_checked_lexical(&self, raw: &str) -> Result<PathBuf> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            bail!("Path cannot be empty.");
        }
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
                Component::Normal(seg) => acc.push(seg),
                Component::ParentDir => {
                    bail!(
                        "Path '{}' contains disallowed parent traversal ('..') outside MCP workspace.",
                        raw
                    );
                }
            }
        }

        // For absolute paths, verify prefix containment lexically before canonicalizing.
        if p.is_absolute() {
            let norm_acc = std::fs::canonicalize(&acc).unwrap_or_else(|_| acc.clone());
            // Note: on Windows canonicalize adds `\\?\`; check both canonical and stripped forms.
            let root_str = strip_win_verbatim(&self.root);
            let acc_str = strip_win_verbatim(&norm_acc);
            if !Path::new(&acc_str).starts_with(Path::new(&root_str)) {
                bail!(
                    "Absolute path '{}' is outside MCP workspace '{}'.",
                    raw,
                    self.root.display()
                );
            }
            // Re-anchor under canonical root so starts_with works uniformly on Windows.
            if let Ok(rel) = Path::new(&acc_str).strip_prefix(Path::new(&root_str)) {
                return Ok(self.root.join(rel));
            }
        }
        Ok(acc)
    }
}

fn strip_win_verbatim(p: &Path) -> String {
    let s = p.to_string_lossy();
    s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_jail_blocks_traversal_and_outside_paths() {
        let dir = tempfile::tempdir().unwrap();
        let jail = WorkspaceJail::new(dir.path().to_path_buf()).unwrap();

        assert!(jail.resolve_output_path("../escape.wav").is_err());
        assert!(jail.resolve_output_path("sub/../../escape.wav").is_err());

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
    async fn atomic_write_respects_no_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("out.wav");
        write_file_atomic(&target, b"first", false).await.unwrap();
        assert!(write_file_atomic(&target, b"second", false).await.is_err());
        write_file_atomic(&target, b"second", true).await.unwrap();
        assert_eq!(tokio::fs::read(&target).await.unwrap(), b"second");
    }
}
