use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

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
    pub base_url: String,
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

impl FileConfig {
    pub fn default_path() -> Option<PathBuf> {
        dirs::home_dir().map(|home| home.join(".mimo-voice").join("config.toml"))
    }

    pub fn load_default() -> Result<Self> {
        let Some(path) = Self::default_path() else {
            return Ok(Self::default());
        };
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("Failed to read config file {}", path.display()))?;
        let parsed: Self = toml::from_str(&raw)
            .with_context(|| format!("Failed to parse TOML in {}", path.display()))?;
        Ok(parsed)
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

pub fn resolve_base_url(
    explicit_base_url: Option<&str>,
    region: Option<&str>,
    api_key: &str,
) -> Result<String> {
    if let Some(url) = explicit_base_url
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return Ok(normalize_base_url(url));
    }

    if let Some(reg) = region.map(str::trim).filter(|value| !value.is_empty()) {
        let normalized = reg.to_ascii_lowercase();
        let url = match normalized.as_str() {
            "cn" | "china" | "token-plan-cn" => BASE_URL_TOKEN_PLAN_CN,
            "sgp" | "sg" | "singapore" | "token-plan-sgp" => BASE_URL_TOKEN_PLAN_SGP,
            "ams" | "eu" | "europe" | "amsterdam" | "token-plan-ams" => BASE_URL_TOKEN_PLAN_AMS,
            "payg" | "pay-as-you-go" | "global" | "api" => BASE_URL_PAYG,
            other => {
                bail!(
                    "Unsupported region/mode '{other}'. Expected one of: cn, sgp, ams, payg (or pass --base-url)."
                );
            }
        };
        return Ok(url.to_string());
    }

    if api_key.trim().starts_with("tp-") {
        Ok(BASE_URL_TOKEN_PLAN_CN.to_string())
    } else {
        Ok(BASE_URL_PAYG.to_string())
    }
}

fn first_non_empty(candidates: &[Option<&str>]) -> Option<String> {
    candidates
        .iter()
        .flatten()
        .map(|s| s.trim())
        .find(|s| !s.is_empty())
        .map(str::to_string)
}

fn env_var_non_empty(keys: &[&str]) -> Option<String> {
    for key in keys {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn force_http1_from_env() -> bool {
    env_var_non_empty(&["MIMO_FORCE_HTTP1", "XIAOMIMIMO_FORCE_HTTP1"])
        .map(|v| v.to_ascii_lowercase())
        .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "yes" | "on"))
}

pub fn resolve_config(overrides: &ConfigOverrides) -> Result<ResolvedConfig> {
    let file_cfg = FileConfig::load_default()?;
    let env_key = env_var_non_empty(&["MIMO_API_KEY", "XIAOMI_MIMO_API_KEY"]);
    let env_base = env_var_non_empty(&["MIMO_BASE_URL", "XIAOMI_MIMO_BASE_URL"]);
    let env_region = env_var_non_empty(&["MIMO_REGION", "MIMO_MODE", "XIAOMI_MIMO_MODE"]);

    let api_key = first_non_empty(&[
        overrides.api_key.as_deref(),
        env_key.as_deref(),
        file_cfg.api_key.as_deref(),
    ])
    .ok_or_else(|| {
        anyhow::anyhow!(
            "Missing Xiaomi MiMo API key. Set MIMO_API_KEY (or XIAOMI_MIMO_API_KEY), pass --api-key, or add `api_key` to ~/.mimo-voice/config.toml."
        )
    })?;

    let base_url_input = first_non_empty(&[
        overrides.base_url.as_deref(),
        env_base.as_deref(),
        file_cfg.base_url.as_deref(),
    ]);
    let region_input = first_non_empty(&[
        overrides.region.as_deref(),
        env_region.as_deref(),
        file_cfg.region.as_deref(),
    ]);

    let base_url = resolve_base_url(base_url_input.as_deref(), region_input.as_deref(), &api_key)?;

    Ok(ResolvedConfig {
        api_key,
        base_url,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_token_plan_and_payg_endpoints() {
        assert_eq!(
            resolve_base_url(None, None, "tp-secret123").unwrap(),
            BASE_URL_TOKEN_PLAN_CN
        );
        assert_eq!(
            resolve_base_url(None, None, "sk-payg123").unwrap(),
            BASE_URL_PAYG
        );
        assert_eq!(
            resolve_base_url(None, Some("sgp"), "tp-secret123").unwrap(),
            BASE_URL_TOKEN_PLAN_SGP
        );
        assert_eq!(
            resolve_base_url(None, Some("token-plan-ams"), "tp-secret123").unwrap(),
            BASE_URL_TOKEN_PLAN_AMS
        );
        assert_eq!(
            resolve_base_url(Some("https://custom.example.com"), Some("cn"), "tp-1").unwrap(),
            "https://custom.example.com/v1"
        );
        assert_eq!(
            resolve_base_url(Some("https://custom.example.com/v1/"), None, "sk-1").unwrap(),
            "https://custom.example.com/v1"
        );
    }

    #[test]
    fn rejects_invalid_region() {
        assert!(resolve_base_url(None, Some("mars"), "tp-1").is_err());
    }
}
