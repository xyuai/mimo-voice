use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

pub const BASE_URL_PAYG: &str = "https://api.xiaomimimo.com/v1";
pub const BASE_URL_TOKEN_PLAN_CN: &str = "https://token-plan-cn.xiaomimimo.com/v1";
pub const BASE_URL_TOKEN_PLAN_SGP: &str = "https://token-plan-sgp.xiaomimimo.com/v1";
pub const BASE_URL_TOKEN_PLAN_AMS: &str = "https://token-plan-ams.xiaomimimo.com/v1";

#[derive(Debug, Clone, Default, Deserialize)]
pub struct FileConfig {
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub region: Option<String>,
    pub default_voice: Option<String>,
    pub default_format: Option<String>,
    pub tts_model: Option<String>,
    pub asr_model: Option<String>,
    pub timeout_secs: Option<u64>,
    pub max_retries: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct ResolvedConfig {
    pub api_key: String,
    pub api_key_source: String,
    pub base_url: String,
    pub endpoint_source: String,
    pub config_path: Option<PathBuf>,
    pub config_loaded: bool,
    pub default_voice: String,
    pub default_format: String,
    pub tts_model: Option<String>,
    pub asr_model: Option<String>,
    pub timeout_secs: u64,
    pub max_retries: u32,
    pub force_http1: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ConfigOverrides {
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub region: Option<String>,
    pub timeout_secs: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DoctorReport {
    pub config_path: Option<String>,
    pub config_exists: bool,
    pub api_key_configured: bool,
    pub api_key_source: String,
    pub api_key_masked: Option<String>,
    pub base_url: String,
    pub endpoint_source: String,
    pub default_voice: String,
    pub default_format: String,
    pub timeout_secs: u64,
    pub max_retries: u32,
    pub force_http1: bool,
    pub cwd: String,
    pub cwd_writable: bool,
}

impl FileConfig {
    pub fn default_path() -> Option<PathBuf> {
        if let Ok(explicit) = std::env::var("MIMO_CONFIG") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
        dirs::home_dir().map(|home| home.join(".mimo-voice").join("config.toml"))
    }

    pub fn load_default() -> Result<(Option<PathBuf>, bool, Self)> {
        let Some(path) = Self::default_path() else {
            return Ok((None, false, Self::default()));
        };
        if !path.exists() {
            return Ok((Some(path), false, Self::default()));
        }
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("Failed to read config file {}", path.display()))?;
        let parsed: Self = toml::from_str(&raw)
            .with_context(|| format!("Failed to parse TOML in {}", path.display()))?;
        Ok((Some(path), true, parsed))
    }
}

pub fn normalize_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.ends_with("/v1") || trimmed.ends_with("/beta") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/v1")
    }
}

pub fn region_to_base_url(region: &str) -> Result<&'static str> {
    match region.trim().to_ascii_lowercase().as_str() {
        "cn" | "china" | "token-plan-cn" => Ok(BASE_URL_TOKEN_PLAN_CN),
        "sgp" | "sg" | "singapore" | "token-plan-sgp" => Ok(BASE_URL_TOKEN_PLAN_SGP),
        "ams" | "eu" | "europe" | "amsterdam" | "token-plan-ams" => Ok(BASE_URL_TOKEN_PLAN_AMS),
        "payg" | "pay-as-you-go" | "global" | "api" => Ok(BASE_URL_PAYG),
        other => bail!(
            "Unsupported region/mode '{other}'. Expected one of: cn, sgp, ams, payg (or pass --base-url)."
        ),
    }
}

#[derive(Debug, Clone, Default)]
pub struct EndpointLayer<'a> {
    pub base_url: Option<&'a str>,
    pub region: Option<&'a str>,
}

/// Resolves endpoint with strict layer precedence: CLI > ENV > TOML > API-key auto-detection.
/// Within the same layer, explicit `base_url` takes precedence over `region`.
pub fn resolve_endpoint_layered(
    cli: EndpointLayer<'_>,
    env: EndpointLayer<'_>,
    toml_layer: EndpointLayer<'_>,
    api_key: &str,
) -> Result<(String, String)> {
    let layers = [("cli", cli), ("env", env), ("config.toml", toml_layer)];

    for (source, layer) in layers {
        if let Some(url) = layer.base_url.map(str::trim).filter(|s| !s.is_empty()) {
            return Ok((normalize_base_url(url), format!("{source} base_url")));
        }
        if let Some(reg) = layer.region.map(str::trim).filter(|s| !s.is_empty()) {
            let url = region_to_base_url(reg)?;
            return Ok((url.to_string(), format!("{source} region ({reg})")));
        }
    }

    if api_key.trim().starts_with("tp-") {
        Ok((
            BASE_URL_TOKEN_PLAN_CN.to_string(),
            "auto (tp-* Token Plan key -> cn)".to_string(),
        ))
    } else {
        Ok((
            BASE_URL_PAYG.to_string(),
            "auto (pay-as-you-go default)".to_string(),
        ))
    }
}

fn clean_opt(s: Option<&str>) -> Option<&str> {
    s.map(str::trim).filter(|v| !v.is_empty())
}

fn env_var_non_empty(keys: &[&str]) -> Option<(String, String)> {
    for key in keys {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(((*key).to_string(), trimmed.to_string()));
            }
        }
    }
    None
}

fn force_http1_from_env() -> bool {
    env_var_non_empty(&["MIMO_FORCE_HTTP1", "XIAOMIMIMO_FORCE_HTTP1"])
        .map(|(_, v)| v.to_ascii_lowercase())
        .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "yes" | "on"))
}

pub fn mask_api_key(key: &str) -> String {
    let chars: Vec<char> = key.chars().collect();
    if chars.len() <= 8 {
        return "***".to_string();
    }
    let head: String = chars.iter().take(4).collect();
    let tail: String = chars.iter().rev().take(4).rev().collect();
    format!("{head}...{tail}")
}

pub fn resolve_config(overrides: &ConfigOverrides) -> Result<ResolvedConfig> {
    let (config_path, config_loaded, file_cfg) = FileConfig::load_default()?;
    let env_key = env_var_non_empty(&["MIMO_API_KEY", "XIAOMI_MIMO_API_KEY"]);
    let env_base = env_var_non_empty(&["MIMO_BASE_URL", "XIAOMI_MIMO_BASE_URL"]);
    let env_region = env_var_non_empty(&["MIMO_REGION", "MIMO_MODE", "XIAOMI_MIMO_MODE"]);

    let (api_key, api_key_source) = if let Some(k) = clean_opt(overrides.api_key.as_deref()) {
        (k.to_string(), "cli --api-key".to_string())
    } else if let Some((var, k)) = env_key {
        (k, format!("env {var}"))
    } else if let Some(k) = clean_opt(file_cfg.api_key.as_deref()) {
        (k.to_string(), "config.toml".to_string())
    } else {
        bail!(
            "Missing Xiaomi MiMo API key. Set MIMO_API_KEY (or XIAOMI_MIMO_API_KEY), pass --api-key, or add `api_key` to ~/.mimo-voice/config.toml."
        );
    };

    let (base_url, endpoint_source) = resolve_endpoint_layered(
        EndpointLayer {
            base_url: overrides.base_url.as_deref(),
            region: overrides.region.as_deref(),
        },
        EndpointLayer {
            base_url: env_base.as_ref().map(|(_, v)| v.as_str()),
            region: env_region.as_ref().map(|(_, v)| v.as_str()),
        },
        EndpointLayer {
            base_url: file_cfg.base_url.as_deref(),
            region: file_cfg.region.as_deref(),
        },
        &api_key,
    )?;

    Ok(ResolvedConfig {
        api_key,
        api_key_source,
        base_url,
        endpoint_source,
        config_path,
        config_loaded,
        default_voice: file_cfg
            .default_voice
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| "mimo_default".to_string()),
        default_format: file_cfg
            .default_format
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| "wav".to_string()),
        tts_model: file_cfg.tts_model.filter(|v| !v.trim().is_empty()),
        asr_model: file_cfg.asr_model.filter(|v| !v.trim().is_empty()),
        timeout_secs: overrides
            .timeout_secs
            .or(file_cfg.timeout_secs)
            .unwrap_or(120),
        max_retries: file_cfg.max_retries.unwrap_or(2),
        force_http1: force_http1_from_env(),
    })
}

pub fn resolve_config_optional_key(overrides: &ConfigOverrides) -> Result<Option<ResolvedConfig>> {
    match resolve_config(overrides) {
        Ok(cfg) => Ok(Some(cfg)),
        Err(err) if err.to_string().contains("Missing Xiaomi MiMo API key") => Ok(None),
        Err(err) => Err(err),
    }
}

pub fn run_doctor(overrides: &ConfigOverrides) -> Result<DoctorReport> {
    let (config_path, config_loaded, file_cfg) = FileConfig::load_default()?;
    let env_key = env_var_non_empty(&["MIMO_API_KEY", "XIAOMI_MIMO_API_KEY"]);
    let env_base = env_var_non_empty(&["MIMO_BASE_URL", "XIAOMI_MIMO_BASE_URL"]);
    let env_region = env_var_non_empty(&["MIMO_REGION", "MIMO_MODE", "XIAOMI_MIMO_MODE"]);

    let (api_key_opt, api_key_source) = if let Some(k) = clean_opt(overrides.api_key.as_deref()) {
        (Some(k.to_string()), "cli --api-key".to_string())
    } else if let Some((var, k)) = env_key {
        (Some(k), format!("env {var}"))
    } else if let Some(k) = clean_opt(file_cfg.api_key.as_deref()) {
        (Some(k.to_string()), "config.toml".to_string())
    } else {
        (None, "not configured".to_string())
    };

    let (base_url, endpoint_source) = resolve_endpoint_layered(
        EndpointLayer {
            base_url: overrides.base_url.as_deref(),
            region: overrides.region.as_deref(),
        },
        EndpointLayer {
            base_url: env_base.as_ref().map(|(_, v)| v.as_str()),
            region: env_region.as_ref().map(|(_, v)| v.as_str()),
        },
        EndpointLayer {
            base_url: file_cfg.base_url.as_deref(),
            region: file_cfg.region.as_deref(),
        },
        api_key_opt.as_deref().unwrap_or(""),
    )?;

    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let probe = cwd.join(format!(".mimo-voice-doctor-{}.tmp", std::process::id()));
    let cwd_writable = match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    };

    Ok(DoctorReport {
        config_path: config_path.map(|p| p.display().to_string()),
        config_exists: config_loaded,
        api_key_configured: api_key_opt.is_some(),
        api_key_source,
        api_key_masked: api_key_opt.as_deref().map(mask_api_key),
        base_url,
        endpoint_source,
        default_voice: file_cfg
            .default_voice
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| "mimo_default".to_string()),
        default_format: file_cfg
            .default_format
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| "wav".to_string()),
        timeout_secs: overrides
            .timeout_secs
            .or(file_cfg.timeout_secs)
            .unwrap_or(120),
        max_retries: file_cfg.max_retries.unwrap_or(2),
        force_http1: force_http1_from_env(),
        cwd: cwd.display().to_string(),
        cwd_writable,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_region_overrides_config_toml_base_url() {
        let (url, src) = resolve_endpoint_layered(
            EndpointLayer {
                base_url: None,
                region: Some("payg"),
            },
            EndpointLayer::default(),
            EndpointLayer {
                base_url: Some("https://custom-toml.example/v1"),
                region: Some("cn"),
            },
            "tp-secret123",
        )
        .unwrap();
        assert_eq!(url, BASE_URL_PAYG);
        assert!(src.contains("cli region"));
    }

    #[test]
    fn resolves_auto_endpoints_and_rejects_bad_region() {
        let (u1, _) = resolve_endpoint_layered(
            EndpointLayer::default(),
            EndpointLayer::default(),
            EndpointLayer::default(),
            "tp-123",
        )
        .unwrap();
        assert_eq!(u1, BASE_URL_TOKEN_PLAN_CN);

        let (u2, _) = resolve_endpoint_layered(
            EndpointLayer::default(),
            EndpointLayer::default(),
            EndpointLayer::default(),
            "sk-123",
        )
        .unwrap();
        assert_eq!(u2, BASE_URL_PAYG);

        assert!(
            resolve_endpoint_layered(
                EndpointLayer {
                    base_url: None,
                    region: Some("mars")
                },
                EndpointLayer::default(),
                EndpointLayer::default(),
                "tp-1"
            )
            .is_err()
        );
    }
}
