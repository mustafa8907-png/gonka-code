use std::{
    collections::HashMap,
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

use gonka_core::{
    AnthropicConfig, AnthropicProvider, GeminiConfig, GeminiProvider, LlmProvider, ModelCatalog,
    ModelListFuture, OpenAiConfig, OpenAiProvider, ThinkingEffort,
};
use gonka_core::providers::{GONKA_CODE_BASE_URL, GONKA_CODE_MODELS};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProviderKind {
    #[serde(rename = "claude")]
    Claude,
    #[serde(rename = "chatgpt")]
    ChatGpt,
    #[serde(rename = "gemini")]
    Gemini,
    #[serde(rename = "openai-compatible")]
    OpenAiCompat,
    /// A Gonka Network broker picked from GONKA_BROKERS.
    #[serde(rename = "gonka")]
    Gonka,
    #[serde(rename = "gonka-code")]
    GonkaCode,
}

impl ProviderKind {
    pub const ALL: [Self; 6] = [
        Self::Claude,
        Self::ChatGpt,
        Self::Gemini,
        Self::OpenAiCompat,
        Self::Gonka,
        Self::GonkaCode,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Claude => "Claude",
            Self::ChatGpt => "ChatGPT",
            Self::Gemini => "Gemini",
            Self::OpenAiCompat => "OpenAI-compatible",
            Self::Gonka => "Gonka brokers",
            Self::GonkaCode => "Gonka Code",
        }
    }

    pub fn default_base_url(self) -> &'static str {
        match self {
            Self::Claude => "https://api.anthropic.com",
            Self::ChatGpt => "https://api.openai.com/v1",
            Self::Gemini => "https://generativelanguage.googleapis.com",
            Self::OpenAiCompat => "http://localhost:11434/v1",
            // Chosen from GONKA_BROKERS in the broker picker.
            Self::Gonka => GONKA_BROKERS[0].base_url,
            Self::GonkaCode => GONKA_CODE_BASE_URL,
        }
    }

    pub fn default_model(self) -> &'static str {
        match self {
            Self::Claude => "claude-sonnet-4-20250514",
            Self::ChatGpt => "gpt-4o-mini",
            Self::Gemini => "gemini-2.5-flash",
            Self::OpenAiCompat => "local-model",
            Self::Gonka => GONKA_BROKERS[0].default_model,
            Self::GonkaCode => GONKA_CODE_MODELS[0],
        }
    }

    pub fn needs_base_url(self) -> bool {
        matches!(self, Self::OpenAiCompat)
    }
}

/// One model from a provider's model list, with the reasoning efforts it
/// advertises (empty when the provider does not say). The model picker shows
/// the effort count as a badge, so users can compare models — and choose an
/// effort — without connecting to each one first.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub supported_efforts: Vec<ThinkingEffort>,
}

impl ModelInfo {
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            supported_efforts: Vec::new(),
        }
    }
}

impl From<&str> for ModelInfo {
    fn from(id: &str) -> Self {
        Self::new(id)
    }
}

impl From<String> for ModelInfo {
    fn from(id: String) -> Self {
        Self::new(id)
    }
}

/// Current Unix time in seconds; `0` if the clock is before the epoch.
pub fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

/// How long a fetched supported-efforts list is served from the on-disk
/// cache before `/thinking` refetches it in the background.
pub const SUPPORTED_EFFORTS_CACHE_TTL_SECS: u64 = 24 * 60 * 60;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SupportedEffortsCacheEntry {
    efforts: Vec<ThinkingEffort>,
    fetched_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ModelsCacheEntry {
    models: Vec<ModelInfo>,
    fetched_at: u64,
}

/// A Gonka Network inference broker: an OpenAI-compatible endpoint that
/// routes requests to decentralized GPU hosts. Brokers issue their own API
/// keys and set their own prices, models and limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GonkaBroker {
    pub id: &'static str,
    pub label: &'static str,
    pub base_url: &'static str,
    pub default_model: &'static str,
}

/// Brokers listed in the Gonka developer directory, with the OpenAI-compatible
/// base URL each one documents.
pub const GONKA_BROKERS: [GonkaBroker; 9] = [
    GonkaBroker {
        id: "joingonka",
        label: "JoinGonka",
        base_url: "https://gate.joingonka.ai/v1",
        default_model: "zai-org/GLM-5.3-Flash",
    },
    GonkaBroker {
        id: "gonka-api",
        label: "Gonka API",
        base_url: "https://api.gonka-api.org/v1",
        default_model: "MiniMaxAI/MiniMax-M2.7",
    },
    GonkaBroker {
        id: "dahl",
        label: "Dahl Inference",
        base_url: "https://inference.dahl.global/v1",
        default_model: "MiniMaxAI/MiniMax-M2.7",
    },
    GonkaBroker {
        id: "gonka-broker",
        label: "Gonka Broker",
        base_url: "https://proxy.gonkabroker.com/v1",
        default_model: "MiniMaxAI/MiniMax-M2.7",
    },
    GonkaBroker {
        id: "gonkagate",
        label: "GonkaGate",
        base_url: "https://api.gonkagate.com/v1",
        default_model: "deepseek-ai/deepseek-v4-flash-0731",
    },
    GonkaBroker {
        id: "gonkarouter",
        label: "GonkaRouter",
        base_url: "https://api.gonkarouter.io/v1",
        default_model: "zai-org/GLM-5.3-Flash",
    },
    GonkaBroker {
        id: "gonka-gg",
        label: "Gonka.gg",
        base_url: "https://api.proxy.gonka.gg/v1",
        default_model: "MiniMaxAI/MiniMax-M2.7",
    },
    GonkaBroker {
        id: "gonka24",
        label: "Gonka24",
        base_url: "https://api.gonka24.com/v1",
        default_model: "MiniMaxAI/MiniMax-M2.7",
    },
    GonkaBroker {
        id: "mingles",
        label: "Mingles Router",
        base_url: "https://router.mingles.ai/v1",
        default_model: "MiniMaxAI/MiniMax-M2.7",
    },
];

/// Inserts or replaces the profile with the same broker identity
/// (kind + name + base URL); model, key and effort ride along on replace.
fn upsert_profile(profiles: &mut Vec<Connection>, profile: Connection) {
    if let Some(existing) = profiles.iter_mut().find(|candidate| candidate.same_profile(&profile)) {
        *existing = profile;
    } else {
        profiles.push(profile);
    }
}

/// Writes `payload` to `path` with owner-only permissions where supported,
/// replacing the target atomically: the payload lands in a unique sibling
/// temp file first and is renamed over the target, so a crash or a failed
/// write mid-way never leaves a truncated profiles/provider file behind.
fn write_private_file(path: &Path, payload: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
    }
    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("data");
    let temp = path.with_file_name(format!(
        ".{file_name}.tmp-{}-{nanos}-{seq}",
        std::process::id()
    ));
    let write_temp = || -> Result<(), String> {
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        options.mode(0o600);
        let mut file = options.open(&temp).map_err(|error| error.to_string())?;
        file.write_all(payload).map_err(|error| error.to_string())?;
        file.sync_all().map_err(|error| error.to_string())?;
        drop(file);
        #[cfg(unix)]
        fs::set_permissions(&temp, fs::Permissions::from_mode(0o600))
            .map_err(|error| error.to_string())?;
        Ok(())
    };
    if let Err(error) = write_temp() {
        let _ = fs::remove_file(&temp);
        return Err(error);
    }
    match fs::rename(&temp, path) {
        Ok(()) => {
            #[cfg(unix)]
            if let Some(parent) = path.parent() {
                if let Ok(directory) = fs::File::open(parent) {
                    let _ = directory.sync_all();
                }
            }
            Ok(())
        }
        Err(error) => {
            let _ = fs::remove_file(&temp);
            Err(format!("could not replace {}: {error}", path.display()))
        }
    }
}

/// Locks a sibling file so two processes cannot interleave profile updates.
fn lock_profiles(target: &Path) -> Result<fs::File, String> {
    if let Some(parent) = target.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    let mut lock_name = target.as_os_str().to_os_string();
    lock_name.push(".lock");
    let path = PathBuf::from(lock_name);
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .map_err(|error| format!("could not open profiles lock {}: {error}", path.display()))?;
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let locked = gonka_core::paths::try_lock_file_exclusive(&file)
            .map_err(|error| format!("could not lock profiles {}: {error}", path.display()))?;
        if locked {
            return Ok(file);
        }
        if Instant::now() >= deadline {
            return Err(format!("timed out waiting for the profiles lock {}", path.display()));
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Connection {
    pub kind: ProviderKind,
    pub name: String,
    pub api_key: String,
    pub base_url: String,
    pub model: String,
    pub thinking_effort: Option<ThinkingEffort>,
}

impl Connection {
    pub fn gonka_code(thinking_effort: Option<ThinkingEffort>) -> Self {
        let kind = ProviderKind::GonkaCode;
        Self {
            kind,
            name: kind.label().into(),
            api_key: String::new(),
            base_url: kind.default_base_url().into(),
            model: kind.default_model().into(),
            thinking_effort,
        }
    }

    pub fn from_env() -> Option<Self> {
        // An explicit GONKA_PROVIDER wins over every other environment
        // variable: `GONKA_PROVIDER=openai` must not be hijacked by a stray
        // GONKA_BROKER_URL, and `GONKA_PROVIDER=gonka` must dispatch to a
        // Gonka broker even when only the API key (no URL) is set.
        let requested = env::var("GONKA_PROVIDER")
            .ok()
            .map(|value| value.trim().to_ascii_lowercase());
        let kind = match requested.as_deref() {
            Some("gonka-code") => {
                let effort = env::var("GONKA_THINKING_EFFORT")
                    .ok()
                    .and_then(|value| ThinkingEffort::from_config(&value).ok().flatten());
                let mut connection = Self::gonka_code(effort);
                if let Some(model) = env::var("GONKA_MODEL").ok().and_then(|value| non_empty(&value)) {
                    connection.model = model;
                }
                return Some(connection);
            }
            None | Some("") => {
                // No explicit choice: the Gonka quickstart variables take
                // precedence, then the historical OpenAI default.
                if let Some(connection) = Self::from_gonka_env() {
                    return Some(connection);
                }
                ProviderKind::ChatGpt
            }
            Some("gonka" | "gonka-broker" | "gonkabroker") => {
                if let Some(connection) = Self::from_gonka_env() {
                    return Some(connection);
                }
                let api_key = non_empty(&env::var("GONKA_BROKER_API_KEY").unwrap_or_default())?;
                let model = env::var("GONKA_MODEL")
                    .ok()
                    .filter(|value| !value.trim().is_empty())
                    .unwrap_or_else(|| ProviderKind::Gonka.default_model().to_string());
                let thinking_effort = env::var("GONKA_THINKING_EFFORT")
                    .ok()
                    .and_then(|value| ThinkingEffort::from_config(&value).ok().flatten());
                return Some(Self {
                    kind: ProviderKind::Gonka,
                    name: "Gonka broker".to_string(),
                    api_key,
                    base_url: ProviderKind::Gonka.default_base_url().to_string(),
                    model,
                    thinking_effort,
                });
            }
            Some("anthropic" | "claude") => ProviderKind::Claude,
            Some("gemini" | "google") => ProviderKind::Gemini,
            Some("openai" | "chatgpt") => ProviderKind::ChatGpt,
            Some("openai-compatible" | "compatible") => ProviderKind::OpenAiCompat,
            Some(_) => return None,
        };
        let (key_var, base_var, model_var, fallback_key) = match kind {
            ProviderKind::Claude => (
                "ANTHROPIC_API_KEY",
                "ANTHROPIC_BASE_URL",
                "ANTHROPIC_MODEL",
                None,
            ),
            ProviderKind::ChatGpt | ProviderKind::OpenAiCompat => {
                ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", None)
            }
            ProviderKind::Gemini => (
                "GEMINI_API_KEY",
                "GEMINI_BASE_URL",
                "GEMINI_MODEL",
                Some("GOOGLE_API_KEY"),
            ),
            ProviderKind::Gonka => (
                "GONKA_BROKER_API_KEY",
                "GONKA_BROKER_URL",
                "GONKA_MODEL",
                None,
            ),
            ProviderKind::GonkaCode => unreachable!("the built-in provider is handled above"),
        };
        let api_key = env::var(key_var)
            .ok()
            .or_else(|| fallback_key.and_then(|name| env::var(name).ok()))
            .unwrap_or_default();
        let base_url = env::var(base_var)
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| kind.default_base_url().to_string());
        let model = env::var(model_var)
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| kind.default_model().to_string());
        // A keyless connection to the provider's public endpoint cannot work,
        // so report "unconfigured" and let /model build the connection instead.
        if api_key.trim().is_empty()
            && base_url.trim().trim_end_matches('/') == kind.default_base_url()
        {
            return None;
        }
        let thinking_effort = env::var("GONKA_THINKING_EFFORT")
            .ok()
            .and_then(|value| ThinkingEffort::from_config(&value).ok().flatten());
        Some(Self {
            kind,
            name: kind.label().to_string(),
            api_key,
            base_url,
            model,
            thinking_effort,
        })
    }

    /// Official Gonka quickstart variables: GONKA_BROKER_URL,
    /// GONKA_BROKER_API_KEY and GONKA_MODEL.
    fn from_gonka_env() -> Option<Self> {
        let base_url = env::var("GONKA_BROKER_URL")
            .ok()
            .filter(|value| !value.trim().is_empty())?;
        let api_key = env::var("GONKA_BROKER_API_KEY").unwrap_or_default();
        let model = env::var("GONKA_MODEL")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| ProviderKind::Gonka.default_model().to_string());
        let thinking_effort = env::var("GONKA_THINKING_EFFORT")
            .ok()
            .and_then(|value| ThinkingEffort::from_config(&value).ok().flatten());
        Some(Self {
            kind: ProviderKind::Gonka,
            name: "Gonka broker".to_string(),
            api_key,
            base_url,
            model,
            thinking_effort,
        })
    }

    /// Loads the global provider settings, migrating a legacy per-workspace
    /// `.gonka-code/provider.json` into the global tree on first sight.
    pub fn load_global(workspace: &Path) -> Option<Self> {
        if let Some(connection) = Self::load_file(&gonka_core::paths::provider_path()) {
            return Some(connection);
        }
        let legacy = Self::load_file(&gonka_core::paths::legacy_provider_path(workspace))?;
        // Copy forward so later launches (and other workspaces) see it too.
        let _ = legacy.save_global();
        Some(legacy)
    }

    /// Saves to the global provider settings file and upserts this
    /// connection into the multi-broker profile list. A profile failure
    /// (unreadable/corrupt profiles file, lock timeout, write error) is
    /// reported to the caller instead of being silently dropped, so the
    /// per-profile thinking effort and model choice are never lost quietly.
    pub fn save_global(&self) -> Result<(), String> {
        self.save_to(&gonka_core::paths::provider_path())?;
        self.save_profile_global()?;
        Ok(())
    }

    fn same_profile(&self, other: &Connection) -> bool {
        self.kind == other.kind && self.name == other.name && self.base_url == other.base_url
    }

    fn profiles_path() -> PathBuf {
        gonka_core::paths::provider_path().with_file_name("profiles.json")
    }

    /// Strict profile load for writes: a missing file is an empty list,
    /// but an unreadable or unparseable file is an error. Treating a
    /// corrupt profiles.json as empty on write would silently overwrite
    /// (and lose) every other saved broker profile.
    fn load_profiles_at(path: &Path) -> Result<Vec<Self>, String> {
        match fs::read_to_string(path) {
            Ok(json) => {
                if json.trim().is_empty() {
                    return Err(format!("profiles file {} is empty", path.display()));
                }
                serde_json::from_str(&json)
                    .map_err(|error| format!("could not parse profiles {}: {error}", path.display()))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(error) => Err(format!("could not read profiles {}: {error}", path.display())),
        }
    }

    fn save_profiles_to(path: &Path, profiles: &[Self]) -> Result<(), String> {
        let payload = serde_json::to_vec_pretty(profiles).map_err(|error| error.to_string())?;
        write_private_file(path, &payload)
    }

    /// All saved broker/provider profiles, in first-saved order. Lenient
    /// read for display: an unreadable file shows as an empty list here,
    /// but writes go through the strict, locked updaters below and fail
    /// loudly instead of clobbering the file.
    pub fn profiles_global() -> Vec<Self> {
        Self::load_profiles_at(&Self::profiles_path()).unwrap_or_default()
    }

    /// Inserts or replaces this connection in the profile list. The
    /// read-modify-write runs under the cross-process profiles lock and
    /// fails (leaving the file untouched) when the existing profiles
    /// cannot be read or parsed.
    pub fn save_profile_global(&self) -> Result<(), String> {
        let path = Self::profiles_path();
        let _lock = lock_profiles(&path)?;
        let mut profiles = Self::load_profiles_at(&path)?;
        upsert_profile(&mut profiles, self.clone());
        Self::save_profiles_to(&path, &profiles)
    }

    /// Removes this connection's profile (same broker identity), leaving
    /// the active single-connection file untouched. Fails without touching
    /// the file when the existing profiles cannot be read or parsed.
    pub fn remove_profile_global(&self) -> Result<(), String> {
        let path = Self::profiles_path();
        let _lock = lock_profiles(&path)?;
        let mut profiles = Self::load_profiles_at(&path)?;
        profiles.retain(|candidate| !candidate.same_profile(self));
        Self::save_profiles_to(&path, &profiles)
    }

    /// Removes the saved provider settings, both the global file and any
    /// legacy per-workspace copy. Returns true when a file was removed.
    pub fn remove_saved(workspace: &Path) -> Result<bool, String> {
        let global = remove_file_if_exists(&gonka_core::paths::provider_path())?;
        let legacy = remove_file_if_exists(&gonka_core::paths::legacy_provider_path(workspace))?;
        Ok(global || legacy)
    }

    fn load_file(path: &Path) -> Option<Self> {
        let json = fs::read_to_string(path).ok()?;
        serde_json::from_str(&json).ok()
    }

    /// Legacy per-workspace layout; kept for tests and manual inspection.
    #[cfg(test)]
    pub fn load(workspace: &Path) -> Option<Self> {
        Self::load_file(&workspace.join(".gonka-code/provider.json"))
    }

    /// Legacy per-workspace layout; kept for tests and manual inspection.
    #[cfg(test)]
    pub fn save(&self, workspace: &Path) -> Result<(), String> {
        let directory = workspace.join(".gonka-code");
        fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
        self.save_to(&directory.join("provider.json"))
    }

    fn save_to(&self, path: &Path) -> Result<(), String> {
        let payload = serde_json::to_vec_pretty(self).map_err(|error| error.to_string())?;
        write_private_file(path, &payload)
    }

    fn normalized_base_url(&self) -> String {
        let mut base = self.base_url.trim().trim_end_matches('/').to_string();
        match self.kind {
            ProviderKind::GonkaCode => return GONKA_CODE_BASE_URL.into(),
            ProviderKind::Claude => {
                if let Some(value) = base.strip_suffix("/v1/messages") {
                    base = value.to_string();
                } else if let Some(value) = base.strip_suffix("/messages") {
                    base = value.to_string();
                }
            }
            ProviderKind::Gemini => {
                if let Some(index) = base.find("/models/") {
                    base.truncate(index);
                }
            }
            ProviderKind::ChatGpt | ProviderKind::OpenAiCompat | ProviderKind::Gonka => {
                if let Some(value) = base.strip_suffix("/chat/completions") {
                    base = value.to_string();
                } else if let Some(value) = base.strip_suffix("/models") {
                    base = value.to_string();
                }
                let root = reqwest::Url::parse(&base)
                    .ok()
                    .map(|url| url.path().trim_end_matches('/').to_string())
                    .unwrap_or_default();
                if root.is_empty() {
                    base.push_str("/v1");
                }
            }
        }
        base
    }

    pub fn provider(&self) -> Result<Arc<dyn LlmProvider>, String> {
        match self.kind {
            ProviderKind::GonkaCode => OpenAiProvider::gonka_code(&self.model, self.thinking_effort.clone())
                .map(|provider| Arc::new(provider) as Arc<dyn LlmProvider>)
                .map_err(|error| error.to_string()),
            ProviderKind::Claude => {
                let config = AnthropicConfig {
                    base_url: self.normalized_base_url(),
                    api_key: non_empty(&self.api_key),
                    model: self.model.clone(),
                    thinking_effort: self.thinking_effort.clone(),
                    ..AnthropicConfig::default()
                };
                AnthropicProvider::new(config)
                    .map(|provider| Arc::new(provider) as Arc<dyn LlmProvider>)
                    .map_err(|error| error.to_string())
            }
            ProviderKind::ChatGpt | ProviderKind::OpenAiCompat | ProviderKind::Gonka => {
                let config = OpenAiConfig {
                    base_url: self.normalized_base_url(),
                    api_key: non_empty(&self.api_key),
                    model: self.model.clone(),
                    thinking_effort: self.thinking_effort.clone(),
                    include_usage: self.kind == ProviderKind::ChatGpt,
                    ..OpenAiConfig::default()
                };
                OpenAiProvider::new(config)
                    .map(|provider| Arc::new(provider) as Arc<dyn LlmProvider>)
                    .map_err(|error| error.to_string())
            }
            ProviderKind::Gemini => {
                let config = GeminiConfig {
                    base_url: self.normalized_base_url(),
                    api_key: non_empty(&self.api_key),
                    model: self.model.clone(),
                    thinking_effort: self.thinking_effort.clone(),
                    ..GeminiConfig::default()
                };
                GeminiProvider::new(config)
                    .map(|provider| Arc::new(provider) as Arc<dyn LlmProvider>)
                    .map_err(|error| error.to_string())
            }
        }
    }

    pub fn models_url(&self) -> String {
        let base = self.normalized_base_url();
        match self.kind {
            ProviderKind::Claude => {
                if base.ends_with("/v1") {
                    format!("{base}/models")
                } else {
                    format!("{base}/v1/models")
                }
            }
            ProviderKind::Gemini => {
                if base.ends_with("/v1beta") {
                    format!("{base}/models")
                } else {
                    format!("{base}/v1beta/models")
                }
            }
            ProviderKind::ChatGpt | ProviderKind::OpenAiCompat | ProviderKind::Gonka | ProviderKind::GonkaCode => {
                format!("{base}/models")
            }
        }
    }

    /// GETs `url` as JSON with this provider's auth headers. Shared by the
    /// model-list fetch and the supported-efforts fetch.
    async fn fetch_json_value(&self, url: &str) -> Result<Value, String> {
        let _ = rustls::crypto::ring::default_provider().install_default();
        let client = Client::builder()
            .timeout(Duration::from_secs(20))
            .user_agent(format!("gonka-code/{}", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|error| error.to_string())?;
        let mut request = client
            .get(url)
            .header(reqwest::header::ACCEPT, "application/json");
        match self.kind {
            ProviderKind::GonkaCode => return Err("Gonka Code uses a built-in model list".into()),
            ProviderKind::Claude => {
                request = request
                    .header("x-api-key", self.api_key.trim())
                    .header("anthropic-version", "2023-06-01");
            }
            ProviderKind::Gemini => {
                request = request.header("x-goog-api-key", self.api_key.trim());
            }
            ProviderKind::ChatGpt | ProviderKind::OpenAiCompat | ProviderKind::Gonka => {
                if !self.api_key.trim().is_empty() {
                    request = request.bearer_auth(self.api_key.trim());
                }
            }
        }
        let response = request.send().await.map_err(|error| error.to_string())?;
        let status = response.status();
        if !status.is_success() {
            let detail = response.text().await.unwrap_or_default();
            return Err(format!("HTTP {status}: {}", truncate(&detail, 800)));
        }
        response.json().await.map_err(|error| error.to_string())
    }

    /// The raw model-list payload. A local OpenAI-compatible server that
    /// 404s `/v1/models` (Ollama) falls back to `/api/tags`, as before.
    async fn fetch_models_value(&self) -> Result<Value, String> {
        match self.fetch_json_value(&self.models_url()).await {
            Ok(value) => Ok(value),
            Err(error)
                if self.kind == ProviderKind::OpenAiCompat
                    && error.starts_with("HTTP 404") =>
            {
                let base = self.normalized_base_url();
                let root = base.strip_suffix("/v1").unwrap_or(&base);
                match self.fetch_json_value(&format!("{root}/api/tags")).await {
                    Ok(value) => Ok(value),
                    Err(_) => Err(error),
                }
            }
            Err(error) => Err(error),
        }
    }

    pub async fn fetch_models(&self) -> Result<Vec<String>, String> {
        if let Some(models) = self.bundled_models() {
            return Ok(models.into_iter().map(|model| model.id).collect());
        }
        let value = self.fetch_models_value().await?;
        let mut models = parse_model_list(self.kind, &value);
        models.sort();
        models.dedup();
        if models.is_empty() {
            return Err("provider returned no models".into());
        }
        Ok(models)
    }

    /// Like [`Connection::fetch_models`], but keeps each model's advertised
    /// reasoning efforts for badging and pre-connect effort cycling.
    pub async fn fetch_model_infos(&self) -> Result<Vec<ModelInfo>, String> {
        if let Some(models) = self.bundled_models() {
            return Ok(models);
        }
        let value = self.fetch_models_value().await?;
        let mut infos = parse_model_infos(self.kind, &value);
        infos.sort_by(|left, right| left.id.cmp(&right.id));
        if infos.is_empty() {
            return Err("provider returned no models".into());
        }
        Ok(infos)
    }

    pub fn bundled_models(&self) -> Option<Vec<ModelInfo>> {
        (self.kind == ProviderKind::GonkaCode)
            .then(|| GONKA_CODE_MODELS.iter().copied().map(ModelInfo::from).collect())
    }

    /// The built-in list (timestamp 0), or the persisted model list with its
    /// fetch timestamp (Unix seconds). Used so `/models` and saved profiles reopen instantly
    /// without a network round-trip; `r` in the picker forces a refresh.
    pub fn cached_models(&self) -> Option<(Vec<ModelInfo>, u64)> {
        if let Some(models) = self.bundled_models() {
            return Some((models, 0));
        }
        self.cached_models_at(&models_cache_path())
    }

    fn cached_models_at(&self, path: &Path) -> Option<(Vec<ModelInfo>, u64)> {
        let cache = load_models_cache_at(path);
        cache
            .get(&models_cache_key(self))
            .map(|entry| (entry.models.clone(), entry.fetched_at))
    }

    /// Persists a freshly fetched model list for this endpoint.
    pub fn store_models_cache(&self, models: &[ModelInfo]) -> Result<(), String> {
        if self.kind == ProviderKind::GonkaCode {
            return Ok(());
        }
        self.store_models_cache_at(&models_cache_path(), models)
    }

    fn store_models_cache_at(&self, path: &Path, models: &[ModelInfo]) -> Result<(), String> {
        let _lock = lock_profiles(path)?;
        let mut cache = load_models_cache_at(path);
        cache.insert(
            models_cache_key(self),
            ModelsCacheEntry {
                models: models.to_vec(),
                fetched_at: unix_now_secs(),
            },
        );
        let payload = serde_json::to_vec_pretty(&cache).map_err(|error| error.to_string())?;
        write_private_file(path, &payload)
    }

    /// The cached supported-efforts list for this connection's exact
    /// endpoint + model, with when it was fetched (Unix seconds). Seeded
    /// into the picker at startup/connect so it opens instantly with the
    /// model's real efforts instead of a network round-trip.
    pub fn cached_supported_efforts(&self) -> Option<(Vec<ThinkingEffort>, u64)> {
        self.cached_supported_efforts_at(&supported_efforts_cache_path())
    }

    fn cached_supported_efforts_at(&self, path: &Path) -> Option<(Vec<ThinkingEffort>, u64)> {
        let cache = load_supported_efforts_cache_at(path);
        cache
            .get(&supported_efforts_cache_key(self))
            .map(|entry| (entry.efforts.clone(), entry.fetched_at))
    }

    /// Persists a freshly fetched supported-efforts list for this
    /// connection, stamped with the current time.
    pub fn store_supported_efforts_cache(
        &self,
        efforts: &[ThinkingEffort],
    ) -> Result<(), String> {
        self.store_supported_efforts_cache_at(&supported_efforts_cache_path(), efforts)
    }

    fn store_supported_efforts_cache_at(
        &self,
        path: &Path,
        efforts: &[ThinkingEffort],
    ) -> Result<(), String> {
        let _lock = lock_profiles(path)?;
        let mut cache = load_supported_efforts_cache_at(path);
        cache.insert(
            supported_efforts_cache_key(self),
            SupportedEffortsCacheEntry {
                efforts: efforts.to_vec(),
                fetched_at: unix_now_secs(),
            },
        );
        let payload =
            serde_json::to_vec_pretty(&cache).map_err(|error| error.to_string())?;
        write_private_file(path, &payload)
    }

    /// Fetches the reasoning/thinking efforts this connection's model
    /// advertises, in the order the provider lists them.
    ///
    /// The model-list payload is scanned first (many OpenAI-compatible
    /// brokers and gateways embed the supported efforts right on the model
    /// object); if it carries none, the single-model endpoint
    /// (`GET /v1/models/{id}`) is tried. An empty result means "the provider
    /// does not advertise efforts" — callers fall back to the built-in list.
    /// A failed list fetch is an error; a failed single-model probe is not.
    pub async fn fetch_supported_efforts(&self) -> Result<Vec<ThinkingEffort>, String> {
        if self.kind == ProviderKind::GonkaCode {
            return Ok(Vec::new());
        }
        let value = self.fetch_models_value().await?;
        let mut efforts = parse_supported_efforts(&value, &self.model, true);
        if efforts.is_empty() {
            if let Some(url) = self.single_model_url() {
                if let Ok(single) = self.fetch_json_value(&url).await {
                    efforts = parse_supported_efforts(&single, &self.model, false);
                }
            }
        }
        Ok(efforts)
    }

    fn single_model_url(&self) -> Option<String> {
        let model = self.model.trim();
        let model = model.strip_prefix("models/").unwrap_or(model).trim();
        if model.is_empty() {
            return None;
        }
        Some(format!(
            "{}/{}",
            self.models_url(),
            percent_encode_segment(model)
        ))
    }
}

/// [`ModelCatalog`] backed by the active saved connection: sub-agents may
/// pick any model served by the same provider/broker, and `list_models`
/// reports the cached or live model list for that endpoint.
#[derive(Debug, Clone)]
pub struct ConnectionCatalog {
    connection: Connection,
}

impl ConnectionCatalog {
    pub fn new(connection: Connection) -> Self {
        Self { connection }
    }
}

impl ModelCatalog for ConnectionCatalog {
    fn provider_for(&self, model: Option<&str>) -> Result<Arc<dyn LlmProvider>, String> {
        match model.map(str::trim).filter(|model| !model.is_empty()) {
            None => self.connection.provider(),
            Some(model) => {
                let mut connection = self.connection.clone();
                connection.model = model.to_string();
                connection.provider()
            }
        }
    }

    fn known_models(&self) -> Vec<String> {
        let Some((models, _)) = self.connection.cached_models() else {
            return Vec::new();
        };
        let mut ids: Vec<String> = models.into_iter().map(|model| model.id).collect();
        if !self.connection.model.trim().is_empty()
            && !ids.iter().any(|id| id == &self.connection.model)
        {
            ids.push(self.connection.model.clone());
        }
        ids.sort();
        ids.dedup();
        ids
    }

    fn fetch_models<'a>(&'a self) -> ModelListFuture<'a> {
        Box::pin(async move {
            let infos = self.connection.fetch_model_infos().await?;
            let _ = self.connection.store_models_cache(&infos);
            let mut ids: Vec<String> = infos.into_iter().map(|model| model.id).collect();
            ids.sort();
            ids.dedup();
            if ids.is_empty() {
                return Err("provider returned no models".into());
            }
            Ok(ids)
        })
    }

    fn provider_label(&self) -> String {
        format!("{} ({})", self.connection.name, self.connection.base_url)
    }
}

fn remove_file_if_exists(path: &Path) -> Result<bool, String> {
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.to_string()),
    }
}

fn non_empty(value: &str) -> Option<String> {
    let value = value.trim();
    (!value.is_empty()).then(|| value.to_string())
}

fn parse_model_list(kind: ProviderKind, value: &Value) -> Vec<String> {
    match kind {
        ProviderKind::Gemini => value
            .get("models")
            .and_then(Value::as_array)
            .map(|models| {
                models
                    .iter()
                    .filter(|model| {
                        model
                            .get("supportedGenerationMethods")
                            .and_then(Value::as_array)
                            .is_some_and(|methods| {
                                methods
                                    .iter()
                                    .filter_map(Value::as_str)
                                    .any(|method| method == "generateContent")
                            })
                    })
                    .filter_map(|model| model.get("name").and_then(Value::as_str))
                    .map(|name| name.strip_prefix("models/").unwrap_or(name).to_string())
                    .collect()
            })
            .unwrap_or_default(),
        ProviderKind::OpenAiCompat | ProviderKind::Gonka => value
            .get("data")
            .and_then(Value::as_array)
            .map(|models| {
                models
                    .iter()
                    .filter_map(|model| model.get("id").and_then(Value::as_str))
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .or_else(|| {
                value.get("models").and_then(Value::as_array).map(|models| {
                    models
                        .iter()
                        .filter_map(|model| {
                            model
                                .get("name")
                                .or_else(|| model.get("model"))
                                .and_then(Value::as_str)
                        })
                        .map(str::to_string)
                        .collect()
                })
            })
            .unwrap_or_default(),
        ProviderKind::Claude | ProviderKind::ChatGpt | ProviderKind::GonkaCode => value
            .get("data")
            .and_then(Value::as_array)
            .map(|models| {
                models
                    .iter()
                    .filter_map(|model| model.get("id").and_then(Value::as_str))
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default(),
    }
}

fn models_cache_path() -> PathBuf {
    gonka_core::paths::provider_path().with_file_name("models.json")
}

fn models_cache_key(connection: &Connection) -> String {
    format!("{:?}|{}", connection.kind, connection.normalized_base_url())
}

fn load_models_cache_at(path: &Path) -> HashMap<String, ModelsCacheEntry> {
    fs::read_to_string(path)
        .ok()
        .and_then(|json| serde_json::from_str(&json).ok())
        .unwrap_or_default()
}

fn supported_efforts_cache_path() -> PathBuf {
    gonka_core::paths::provider_path().with_file_name("efforts.json")
}

fn supported_efforts_cache_key(connection: &Connection) -> String {
    format!(
        "{:?}|{}|{}",
        connection.kind,
        connection.normalized_base_url(),
        connection.model.trim()
    )
}

fn load_supported_efforts_cache_at(path: &Path) -> HashMap<String, SupportedEffortsCacheEntry> {
    fs::read_to_string(path)
        .ok()
        .and_then(|json| serde_json::from_str(&json).ok())
        .unwrap_or_default()
}

/// Model ids plus their advertised efforts from a model-list payload.
/// Mirrors [`parse_model_list`]'s per-kind extraction, but keeps the model
/// objects so their effort fields can be scanned.
fn parse_model_infos(kind: ProviderKind, value: &Value) -> Vec<ModelInfo> {
    let mut pairs: Vec<(String, &Value)> = Vec::new();
    match kind {
        ProviderKind::Gemini => {
            if let Some(models) = value.get("models").and_then(Value::as_array) {
                for model in models {
                    let can_generate = model
                        .get("supportedGenerationMethods")
                        .and_then(Value::as_array)
                        .is_some_and(|methods| {
                            methods
                                .iter()
                                .filter_map(Value::as_str)
                                .any(|method| method == "generateContent")
                        });
                    if can_generate {
                        if let Some(name) = model.get("name").and_then(Value::as_str) {
                            pairs.push((
                                name.strip_prefix("models/").unwrap_or(name).to_string(),
                                model,
                            ));
                        }
                    }
                }
            }
        }
        ProviderKind::OpenAiCompat | ProviderKind::Gonka => {
            if let Some(models) = value.get("data").and_then(Value::as_array) {
                for model in models {
                    if let Some(id) = model.get("id").and_then(Value::as_str) {
                        pairs.push((id.to_string(), model));
                    }
                }
            } else if let Some(models) = value.get("models").and_then(Value::as_array) {
                for model in models {
                    if let Some(id) = model
                        .get("name")
                        .or_else(|| model.get("model"))
                        .and_then(Value::as_str)
                    {
                        pairs.push((id.to_string(), model));
                    }
                }
            }
        }
        ProviderKind::Claude | ProviderKind::ChatGpt | ProviderKind::GonkaCode => {
            if let Some(models) = value.get("data").and_then(Value::as_array) {
                for model in models {
                    if let Some(id) = model.get("id").and_then(Value::as_str) {
                        pairs.push((id.to_string(), model));
                    }
                }
            }
        }
    }
    let mut infos: Vec<ModelInfo> = Vec::new();
    for (id, item) in pairs {
        let efforts = scan_supported_efforts(item);
        if let Some(existing) = infos.iter_mut().find(|info| info.id == id) {
            for effort in efforts {
                if !existing
                    .supported_efforts
                    .iter()
                    .any(|seen| seen.canonical() == effort.canonical())
                {
                    existing.supported_efforts.push(effort);
                }
            }
        } else {
            infos.push(ModelInfo {
                id,
                supported_efforts: efforts,
            });
        }
    }
    infos
}

/// Extracts the efforts a model object advertises. Providers and brokers
/// disagree on the field name (`supported_reasoning_efforts`,
/// `reasoning.efforts`, `capabilities.thinking_levels`, ...), so the scan is
/// structural rather than key-exact: any key mentioning an effort/thinking
/// level — or a generic `levels`/`values`/`options` key nested under a
/// reasoning/thinking/capabilities object — contributes its string leaves.
/// Built-in names map to the built-in levels; anything else the model
/// advertises is preserved verbatim as a custom effort so it can be shown
/// and selected even though it is not in our built-in list.
fn parse_supported_efforts(value: &Value, model: &str, from_list: bool) -> Vec<ThinkingEffort> {
    let wanted = supported_effort_model_key(model);
    let mut saw_list = false;
    let lists: Vec<&Vec<Value>> = match value {
        Value::Array(items) => vec![items],
        Value::Object(object) => ["data", "models", "items"]
            .iter()
            .filter_map(|key| object.get(*key))
            .filter_map(Value::as_array)
            .collect(),
        _ => Vec::new(),
    };
    for items in &lists {
        saw_list = true;
        for item in items.iter() {
            if supported_effort_model_key_of(item).as_deref() == Some(wanted.as_str()) {
                return scan_supported_efforts(item);
            }
        }
    }
    if let Some(object) = value.as_object() {
        if let Some(inner) = object.get("data").filter(|item| item.is_object()) {
            if supported_effort_model_key_of(inner).as_deref() == Some(wanted.as_str()) {
                return scan_supported_efforts(inner);
            }
        }
    }
    if from_list && saw_list {
        // The model is not in the advertised list; efforts belonging to
        // other models must not leak into this model's picker.
        return Vec::new();
    }
    // Single-model response (or a list response without a list wrapper):
    // treat the root as the model unless it identifies a different one.
    match supported_effort_model_key_of(value) {
        Some(id) if id != wanted => Vec::new(),
        _ => scan_supported_efforts(value),
    }
}

fn supported_effort_model_key(model: &str) -> String {
    let model = model.trim();
    model
        .strip_prefix("models/")
        .unwrap_or(model)
        .trim()
        .to_string()
}

fn supported_effort_model_key_of(value: &Value) -> Option<String> {
    let object = value.as_object()?;
    for key in ["id", "name", "model"] {
        if let Some(id) = object.get(key).and_then(Value::as_str) {
            let id = supported_effort_model_key(id);
            if !id.is_empty() {
                return Some(id);
            }
        }
    }
    None
}

fn scan_supported_efforts(value: &Value) -> Vec<ThinkingEffort> {
    let mut efforts = Vec::new();
    collect_supported_efforts(value, false, &mut efforts);
    efforts
}

fn collect_supported_efforts(
    value: &Value,
    effort_context: bool,
    efforts: &mut Vec<ThinkingEffort>,
) {
    match value {
        Value::Array(items) => {
            for item in items {
                collect_supported_efforts(item, effort_context, efforts);
            }
        }
        Value::Object(map) => {
            for (key, item) in map {
                let normalized = normalize_effort_key(key);
                if is_effort_key(&normalized, effort_context) {
                    collect_effort_values(item, efforts);
                } else {
                    let nested = effort_context
                        || normalized.contains("reasoning")
                        || normalized.contains("thinking")
                        || normalized.contains("capabilit")
                        || normalized.contains("effort");
                    collect_supported_efforts(item, nested, efforts);
                }
            }
        }
        _ => {}
    }
}

fn is_effort_key(normalized: &str, effort_context: bool) -> bool {
    normalized.contains("effort")
        || normalized.contains("thinkinglevel")
        || normalized.contains("reasoninglevel")
        || (effort_context
            && matches!(
                normalized,
                "levels"
                    | "level"
                    | "values"
                    | "options"
                    | "supported"
                    | "available"
                    | "supportedlevels"
                    | "availablelevels"
            ))
}

fn collect_effort_values(value: &Value, efforts: &mut Vec<ThinkingEffort>) {
    match value {
        Value::String(text) => {
            for part in text.split([',', ';']) {
                push_supported_effort(part, efforts);
            }
        }
        Value::Number(number) => push_supported_effort(&number.to_string(), efforts),
        Value::Array(items) => {
            for item in items {
                collect_effort_values(item, efforts);
            }
        }
        Value::Object(map) => {
            // {"name": "low", ...} / {"id": ..., "value": ...} element form.
            for key in ["name", "id", "value", "effort", "level", "label", "title"] {
                if let Some(text) = map.get(key).and_then(Value::as_str) {
                    push_supported_effort(text, efforts);
                    return;
                }
                if let Some(number) = map.get(key).and_then(Value::as_number) {
                    push_supported_effort(&number.to_string(), efforts);
                    return;
                }
            }
            // {"low": true, "high": {"budget": ...}} map form.
            for (key, item) in map {
                if matches!(normalize_effort_key(key).as_str(), "enabled" | "supported" | "available" | "default" | "type") {
                    continue;
                }
                if item.as_bool().is_some() || item.is_object() || item.is_array() {
                    push_supported_effort(key, efforts);
                }
            }
        }
        _ => {}
    }
}

fn push_supported_effort(raw: &str, efforts: &mut Vec<ThinkingEffort>) {
    let raw = raw.trim();
    if raw.is_empty() {
        return;
    }
    // `auto` is our own picker pseudo-level, never a provider effort.
    if matches!(raw.to_ascii_lowercase().as_str(), "auto" | "default") {
        return;
    }
    if let Some(effort) = ThinkingEffort::parse(raw) {
        if !efforts.iter().any(|existing| existing.canonical() == effort.canonical()) {
            efforts.push(effort);
        }
    }
}

fn normalize_effort_key(key: &str) -> String {
    key.chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .map(|character| character.to_ascii_lowercase())
        .collect()
}

fn percent_encode_segment(value: &str) -> String {
    let mut encoded = String::new();
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                encoded.push(byte as char)
            }
            _ => encoded.push_str(&format!("%{byte:02X}")),
        }
    }
    encoded
}

fn truncate(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut output: String = text.chars().take(max_chars.saturating_sub(3)).collect();
    output.push_str("...");
    output
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn local_connection(base_url: &str) -> Connection {
        Connection {
            kind: ProviderKind::OpenAiCompat,
            name: "Local".into(),
            api_key: String::new(),
            base_url: base_url.into(),
            model: "local-model".into(),
            thinking_effort: None,
        }
    }

    #[test]
    fn profile_upsert_replaces_same_broker_and_keeps_others() {
        let connection = |name: &str, model: &str| Connection {
            kind: ProviderKind::Gonka,
            name: name.into(),
            api_key: "k".into(),
            base_url: format!("https://{name}.example/v1"),
            model: model.into(),
            thinking_effort: None,
        };
        let mut profiles = vec![connection("Dahl", "m1"), connection("JoinGonka", "m2")];
        upsert_profile(&mut profiles, connection("Dahl", "m3"));
        assert_eq!(profiles.len(), 2);
        assert_eq!(profiles[0].model, "m3");
        upsert_profile(&mut profiles, connection("Mingles", "m4"));
        assert_eq!(profiles.len(), 3);
    }

    #[test]
    fn gonka_broker_directory_uses_versioned_base_urls() {
        assert_eq!(GONKA_BROKERS.len(), 9);
        for broker in GONKA_BROKERS {
            assert!(broker.base_url.starts_with("https://"), "{broker:?}");
            assert!(broker.base_url.ends_with("/v1"), "{broker:?}");
            assert!(!broker.default_model.is_empty());
        }
        let names: Vec<&str> = GONKA_BROKERS.iter().map(|broker| broker.label).collect();
        assert!(names.contains(&"JoinGonka"));
        assert!(names.contains(&"GonkaRouter"));
    }

    #[test]
    fn normalizes_openai_compatible_base_urls() {
        let connection = local_connection("http://localhost:11434");
        assert_eq!(connection.models_url(), "http://localhost:11434/v1/models");
        let connection = local_connection("http://localhost:11434/v1/chat/completions");
        assert_eq!(connection.models_url(), "http://localhost:11434/v1/models");
    }

    #[test]
    fn global_load_migrates_legacy_provider_json() {
        let workspace = std::env::temp_dir().join(format!(
            "gonka-code-provider-migrate-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&workspace).unwrap();
        let connection = Connection {
            kind: ProviderKind::OpenAiCompat,
            name: "Local".into(),
            api_key: "legacy-key".into(),
            base_url: "http://localhost:11434/v1".into(),
            model: "local-model".into(),
            thinking_effort: Some(ThinkingEffort::High),
        };
        connection.save(&workspace).unwrap();

        let global_root = workspace.join("global-data");
        std::env::set_var("GONKA_HOME", &global_root);
        let loaded = Connection::load_global(&workspace);
        std::env::remove_var("GONKA_HOME");

        assert_eq!(loaded, Some(connection));
        assert!(global_root.join("provider.json").exists());
        let _ = std::fs::remove_dir_all(&workspace);
    }

    #[test]
    fn parses_ollama_tag_model_lists() {
        let value = json!({"models":[{"name":"llama3:latest"},{"model":"qwen:7b"}]});
        assert_eq!(
            parse_model_list(ProviderKind::OpenAiCompat, &value),
            vec!["llama3:latest".to_string(), "qwen:7b".to_string()]
        );
    }

    #[tokio::test]
    async fn fetches_models_from_a_local_openai_compatible_server() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0_u8; 1024];
            while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                let read = socket.read(&mut buffer).await.unwrap();
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&buffer[..read]);
            }
            let request = String::from_utf8_lossy(&request);
            assert!(request.starts_with("GET /v1/models "), "{request}");
            let body = r#"{"data":[{"id":"local-model"}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });
        let connection = local_connection(&format!("http://{address}"));
        let models = connection.fetch_models().await.unwrap();
        server.await.unwrap();
        assert_eq!(models, vec!["local-model".to_string()]);
    }

    #[test]
    fn saved_connection_round_trips_with_private_unix_permissions() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let workspace = env::temp_dir().join(format!(
            "gonka-code-provider-test-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&workspace).unwrap();
        let connection = Connection {
            kind: ProviderKind::OpenAiCompat,
            name: "Local".into(),
            api_key: "test-key".into(),
            base_url: "http://localhost:11434/v1".into(),
            model: "local-model".into(),
            thinking_effort: Some(ThinkingEffort::High),
        };
        connection.save(&workspace).unwrap();
        assert_eq!(Connection::load(&workspace), Some(connection));
        #[cfg(unix)]
        {
            let mode = fs::metadata(workspace.join(".gonka-code/provider.json"))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        fs::remove_dir_all(workspace).unwrap();
    }

    #[test]
    fn builds_provider_model_urls() {
        let mut connection = Connection {
            kind: ProviderKind::Claude,
            name: ProviderKind::Claude.label().into(),
            api_key: "key".into(),
            base_url: "https://api.anthropic.com".into(),
            model: "claude".into(),
            thinking_effort: None,
        };
        assert_eq!(
            connection.models_url(),
            "https://api.anthropic.com/v1/models"
        );
        connection.kind = ProviderKind::Gemini;
        connection.base_url = "https://generativelanguage.googleapis.com".into();
        assert_eq!(
            connection.models_url(),
            "https://generativelanguage.googleapis.com/v1beta/models"
        );
        connection.kind = ProviderKind::OpenAiCompat;
        connection.base_url = "http://localhost:1234/v1/".into();
        assert_eq!(connection.models_url(), "http://localhost:1234/v1/models");
    }

    #[test]
    fn removes_saved_provider_settings() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = env::temp_dir().join(format!(
            "gonka-code-provider-remove-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let file = root.join("provider.json");
        fs::write(&file, "{}").unwrap();
        assert!(remove_file_if_exists(&file).unwrap());
        assert!(!remove_file_if_exists(&file).unwrap());
        assert!(!file.exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn parses_openai_and_gemini_model_lists() {
        let openai = json!({"data":[{"id":"gpt-4o"},{"id":"gpt-4o-mini"}]});
        assert_eq!(
            parse_model_list(ProviderKind::ChatGpt, &openai),
            vec!["gpt-4o", "gpt-4o-mini"]
        );
        let gemini = json!({"models":[
            {"name":"models/gemini-2.5-flash","supportedGenerationMethods":["generateContent"]},
            {"name":"models/embedding-001","supportedGenerationMethods":["embedContent"]}
        ]});
        assert_eq!(
            parse_model_list(ProviderKind::Gemini, &gemini),
            vec!["gemini-2.5-flash"]
        );
    }

    #[test]
    fn parses_supported_efforts_from_the_matching_model_only() {
        let value = json!({"data":[
            {"id":"other-model","supported_reasoning_efforts":["low","max"]},
            {"id":"mock-model","supported_reasoning_efforts":["minimal","low","HIGH","ultra","low"]}
        ]});
        // Order is the provider's, duplicates and case variants collapse,
        // and the unknown-to-us "ultra" survives as a custom effort.
        assert_eq!(
            parse_supported_efforts(&value, "mock-model", true),
            vec![
                ThinkingEffort::Minimal,
                ThinkingEffort::Low,
                ThinkingEffort::High,
                ThinkingEffort::Custom("ultra".into()),
            ]
        );
        // A model that is not in the list advertises nothing (another
        // model's efforts must not leak into its picker).
        assert!(parse_supported_efforts(&value, "missing", true).is_empty());
    }

    #[test]
    fn parses_nested_map_and_single_model_supported_efforts() {
        let nested = json!({"id":"m","capabilities":{"reasoning":{"supported_efforts":[{"name":"low"},{"effort":"turbo"}]}}});
        assert_eq!(
            parse_supported_efforts(&nested, "m", false),
            vec![ThinkingEffort::Low, ThinkingEffort::Custom("turbo".into())]
        );
        let mapped = json!({"id":"m","reasoning_effort":{"low":true,"high":{"budget":1024},"enabled":true}});
        // JSON object members do not have a provider-defined order.
        let mapped_efforts = parse_supported_efforts(&mapped, "m", false);
        assert_eq!(mapped_efforts.len(), 2);
        assert!(mapped_efforts.contains(&ThinkingEffort::Low));
        assert!(mapped_efforts.contains(&ThinkingEffort::High));
        let comma = json!({"id":"m","supported_thinking_levels":"low, ultra"});
        assert_eq!(
            parse_supported_efforts(&comma, "m", false),
            vec![ThinkingEffort::Low, ThinkingEffort::Custom("ultra".into())]
        );
        // A single-model payload identifying a different model is not ours.
        let other = json!({"id":"other","supported_reasoning_efforts":["low"]});
        assert!(parse_supported_efforts(&other, "m", false).is_empty());
    }

    #[tokio::test]
    async fn fetches_supported_efforts_from_the_model_list() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0_u8; 1024];
            while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                let read = socket.read(&mut buffer).await.unwrap();
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&buffer[..read]);
            }
            let request = String::from_utf8_lossy(&request);
            assert!(request.starts_with("GET /v1/models "), "{request}");
            let body = r#"{"data":[{"id":"local-model","supported_reasoning_efforts":["low","ultra"]}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });
        let connection = local_connection(&format!("http://{address}"));
        let efforts = connection.fetch_supported_efforts().await.unwrap();
        server.await.unwrap();
        assert_eq!(
            efforts,
            vec![ThinkingEffort::Low, ThinkingEffort::Custom("ultra".into())]
        );
    }

    #[test]
    fn parses_model_infos_with_effort_badges() {
        let value = json!({"data":[
            {"id":"b-model","supported_reasoning_efforts":["low","ultra"]},
            {"id":"a-model"},
            {"id":"b-model","supported_reasoning_efforts":["high"]}
        ]});
        let infos = parse_model_infos(ProviderKind::Gonka, &value);
        assert_eq!(infos.len(), 2);
        let badge = infos.iter().find(|info| info.id == "b-model").unwrap();
        assert_eq!(
            badge.supported_efforts,
            vec![
                ThinkingEffort::Low,
                ThinkingEffort::Custom("ultra".into()),
                ThinkingEffort::High,
            ]
        );
        let plain = infos.iter().find(|info| info.id == "a-model").unwrap();
        assert!(plain.supported_efforts.is_empty());
    }

    #[test]
    fn supported_efforts_cache_round_trips_per_connection() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = env::temp_dir().join(format!(
            "gonka-code-efforts-cache-{}-{unique}",
            std::process::id()
        ));
        let path = root.join("efforts.json");
        let connection = local_connection("http://localhost:11434/v1");
        assert_eq!(connection.cached_supported_efforts_at(&path), None);
        connection
            .store_supported_efforts_cache_at(
                &path,
                &[ThinkingEffort::Low, ThinkingEffort::Custom("ultra".into())],
            )
            .unwrap();
        let (efforts, fetched_at) = connection.cached_supported_efforts_at(&path).unwrap();
        assert_eq!(
            efforts,
            vec![ThinkingEffort::Low, ThinkingEffort::Custom("ultra".into())]
        );
        assert!(fetched_at > 0);
        // A different model on the same endpoint has its own cache slot.
        let mut other = connection.clone();
        other.model = "other-model".into();
        assert_eq!(other.cached_supported_efforts_at(&path), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn corrupt_profiles_file_is_an_error_not_an_empty_list() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = env::temp_dir().join(format!(
            "gonka-code-profiles-strict-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let path = root.join("profiles.json");
        // Missing file: a legitimately empty list.
        assert_eq!(Connection::load_profiles_at(&path).unwrap(), Vec::new());
        // Corrupt and empty files must error so a write never clobbers them.
        fs::write(&path, "not json").unwrap();
        assert!(Connection::load_profiles_at(&path).is_err());
        fs::write(&path, "  ").unwrap();
        assert!(Connection::load_profiles_at(&path).is_err());
        fs::write(&path, "[]").unwrap();
        assert_eq!(Connection::load_profiles_at(&path).unwrap(), Vec::new());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn atomic_private_write_replaces_content_and_leaves_no_temp() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = env::temp_dir().join(format!(
            "gonka-code-atomic-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let path = root.join("profiles.json");
        write_private_file(&path, b"first").unwrap();
        write_private_file(&path, b"second").unwrap();
        assert_eq!(fs::read(&path).unwrap().as_slice(), b"second".as_slice());
        #[cfg(unix)]
        {
            let mode = fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        let leftovers: Vec<_> = fs::read_dir(&root)
            .unwrap()
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(leftovers, vec!["profiles.json".to_string()], "{leftovers:?}");
        fs::remove_dir_all(root).unwrap();
    }
}
