//! Remote MCP connections shared by the terminal and the agent.

mod oauth;
mod transport;

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use reqwest::{Client, Url};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::Mutex as AsyncMutex;

use crate::{llm::ToolSpec, paths};
use transport::{Connection, RpcError};

#[derive(Debug, Clone)]
pub struct McpManager {
    directory: PathBuf,
    servers: Arc<Mutex<BTreeMap<String, Arc<Server>>>>,
}

#[derive(Debug, Clone)]
pub struct ServerRow {
    pub url: String,
    pub status: String,
    pub login_url: Option<String>,
}

struct Server {
    url: Url,
    state: Mutex<ServerState>,
    operation: AsyncMutex<()>,
}

impl std::fmt::Debug for Server {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Server")
            .field("url", &self.url)
            .finish_non_exhaustive()
    }
}

enum ServerState {
    Offline(String),
    Connecting,
    Login {
        url: String,
        expires: Instant,
    },
    Connected {
        connection: Connection,
        tools: Vec<RemoteTool>,
    },
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RemoteTool {
    name: String,
    description: Option<String>,
    input_schema: Value,
}

impl McpManager {
    pub fn load(workspace: &Path) -> Result<Self, String> {
        let directory = paths::data_dir()
            .join("mcp")
            .join(paths::workspace_hash(workspace));
        let mut servers = BTreeMap::new();
        match std::fs::read_dir(&directory) {
            Ok(entries) => {
                for entry in entries {
                    let path = entry.map_err(|error| error.to_string())?.path();
                    if path.extension().and_then(|extension| extension.to_str()) != Some("url") {
                        continue;
                    }
                    let address =
                        std::fs::read_to_string(&path).map_err(|error| error.to_string())?;
                    let url = server_url(&address)?;
                    servers.insert(url.to_string(), Arc::new(Server::new(url)));
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.to_string()),
        }
        Ok(Self {
            directory,
            servers: Arc::new(Mutex::new(servers)),
        })
    }

    pub fn restore(&self) {
        for server in self.servers.lock().unwrap().values().cloned() {
            tokio::spawn(server.connect(false));
        }
    }

    pub async fn add(&self, address: &str) -> Result<Option<String>, String> {
        let url = server_url(address)?;
        let server = {
            let mut servers = self.servers.lock().unwrap();
            if let Some(server) = servers.get(url.as_str()) {
                server.clone()
            } else {
                // Publish the URL only after the complete file has been written.
                std::fs::create_dir_all(&self.directory).map_err(|error| error.to_string())?;
                let path = self
                    .directory
                    .join(format!("{}.url", identifier(url.as_str())));
                let temporary = path.with_extension(format!("{}.tmp", oauth::random_token()?));
                let saved = std::fs::write(&temporary, url.as_str())
                    .and_then(|()| std::fs::rename(&temporary, path));
                if let Err(error) = saved {
                    let _ = std::fs::remove_file(temporary);
                    return Err(format!("could not save MCP server: {error}"));
                }
                let server = Arc::new(Server::new(url.clone()));
                servers.insert(url.to_string(), server.clone());
                server
            }
        };
        server.connect(true).await
    }

    pub async fn login(&self, address: &str) -> Result<Option<String>, String> {
        let url = server_url(address)?;
        let server = self
            .servers
            .lock()
            .unwrap()
            .get(url.as_str())
            .cloned()
            .ok_or("MCP server is not saved. Add its URL using /mcp first.")?;
        server.connect(true).await
    }

    pub fn rows(&self) -> Vec<ServerRow> {
        self.servers
            .lock()
            .unwrap()
            .values()
            .map(|server| {
                let state = server.state.lock().unwrap();
                let (status, login_url) = match &*state {
                    ServerState::Offline(status) => (status.clone(), None),
                    ServerState::Connecting => ("Connecting…".into(), None),
                    ServerState::Login { url, expires } if *expires > Instant::now() => {
                        ("Waiting for browser sign-in".into(), Some(url.clone()))
                    }
                    ServerState::Login { .. } => ("Sign-in expired · Enter to retry".into(), None),
                    ServerState::Connected { tools, .. } => {
                        (format!("Connected · {} tools", tools.len()), None)
                    }
                };
                ServerRow {
                    url: server.url.to_string(),
                    status,
                    login_url,
                }
            })
            .collect()
    }

    pub(crate) fn specs(&self) -> Vec<ToolSpec> {
        let servers = self.servers.lock().unwrap();
        if servers.is_empty() {
            return Vec::new();
        }
        let mut specs = vec![ToolSpec {
            name: "mcp_login".into(),
            description: "Get a browser sign-in link for a saved MCP server. Give the link to the user; they complete sign-in in their browser. Use the exact saved server URL.".into(),
            parameters: json!({
                "type": "object", "properties": { "url": { "type": "string", "enum": servers.keys().collect::<Vec<_>>() } },
                "required": ["url"], "additionalProperties": false
            }),
        }];
        for server in servers.values() {
            if let ServerState::Connected { tools, .. } = &*server.state.lock().unwrap() {
                specs.extend(tools.iter().map(|tool| ToolSpec {
                    name: tool.alias(&server.url),
                    description: format!(
                        "MCP {} at {}: {}",
                        tool.name,
                        server.url,
                        tool.description.as_deref().unwrap_or_default()
                    ),
                    parameters: tool.input_schema.clone(),
                }));
            }
        }
        specs
    }

    pub(crate) async fn execute(&self, name: &str, arguments: &Value) -> Result<String, String> {
        if name == "mcp_login" {
            let address = arguments
                .get("url")
                .and_then(Value::as_str)
                .ok_or("url is required")?;
            return Ok(match self.login(address).await? {
                Some(link) => {
                    format!("Open this link in a browser on the machine running Gonka Code: {link}")
                }
                None => "MCP server is connected; no sign-in is needed.".into(),
            });
        }
        if !arguments.is_object() {
            return Err("MCP tool arguments must be an object".into());
        }
        let (server, connection, remote_name) = self
            .tool_target(name)
            .ok_or("MCP tool is unavailable. Check /mcp for connection status.")?;
        let result = match connection
            .request(
                "tools/call",
                json!({ "name": remote_name, "arguments": arguments }),
            )
            .await
        {
            Ok(result) => result,
            Err(error @ (RpcError::Unauthorized(_) | RpcError::SessionExpired)) => {
                let mut state = server.state.lock().unwrap();
                if let ServerState::Connected {
                    connection: current,
                    ..
                } = &*state
                {
                    if current.same_session(&connection) {
                        *state = ServerState::Offline("Disconnected · Enter to reconnect".into());
                    }
                }
                return Err(format!("{error}. Reconnect through /mcp before retrying."));
            }
            Err(error) => return Err(error.to_string()),
        };
        let output = result.to_string();
        if result.get("isError").and_then(Value::as_bool) == Some(true) {
            Err(output)
        } else {
            Ok(output)
        }
    }

    pub(crate) fn approval_preview(&self, name: &str, arguments: &Value) -> Option<String> {
        let (server, _, remote_name) = self.tool_target(name)?;
        let arguments = serde_json::to_string_pretty(arguments).ok()?;
        Some(format!(
            "Server: {}\nTool: {remote_name:?}\n{arguments}",
            server.url
        ))
    }

    fn tool_target(&self, name: &str) -> Option<(Arc<Server>, Connection, String)> {
        self.servers.lock().unwrap().values().find_map(|server| {
            let state = server.state.lock().unwrap();
            let ServerState::Connected { connection, tools } = &*state else {
                return None;
            };
            let tool = tools.iter().find(|tool| tool.alias(&server.url) == name)?;
            Some((server.clone(), connection.clone(), tool.name.clone()))
        })
    }
}

impl Server {
    fn new(url: Url) -> Self {
        Self {
            url,
            state: Mutex::new(ServerState::Offline(
                "Disconnected · Enter to connect".into(),
            )),
            operation: AsyncMutex::new(()),
        }
    }

    async fn connect(self: Arc<Self>, allow_login: bool) -> Result<Option<String>, String> {
        let _operation = self.operation.lock().await;
        {
            let mut state = self.state.lock().unwrap();
            match &*state {
                ServerState::Connected { .. } => return Ok(None),
                ServerState::Login { url, expires } if *expires > Instant::now() => {
                    return Ok(Some(url.clone()))
                }
                _ => *state = ServerState::Connecting,
            }
        }
        let result = self.connect_inner(allow_login).await;
        if let Err(error) = &result {
            *self.state.lock().unwrap() = ServerState::Offline(error.clone());
        }
        result
    }

    async fn connect_inner(self: &Arc<Self>, allow_login: bool) -> Result<Option<String>, String> {
        let _ = rustls::crypto::ring::default_provider().install_default();
        let client = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(30))
            .user_agent("Gonka Code")
            .build()
            .map_err(|error| error.to_string())?;
        match self.discover(client.clone(), None).await {
            Ok(()) => Ok(None),
            Err(RpcError::Unauthorized(_)) if !allow_login => {
                Err("Sign-in required · Enter to sign in".into())
            }
            Err(RpcError::Unauthorized(challenge)) => {
                let login = oauth::begin(client.clone(), &self.url, &challenge).await?;
                let url = login.url.to_string();
                *self.state.lock().unwrap() = ServerState::Login {
                    url: url.clone(),
                    expires: login.expires,
                };
                let server = self.clone();
                let active_link = url.clone();
                tokio::spawn(async move {
                    let token = login.complete().await;
                    let _operation = server.operation.lock().await;
                    if !matches!(&*server.state.lock().unwrap(), ServerState::Login { url, .. } if *url == active_link)
                    {
                        return;
                    }
                    let result = match token {
                        Ok(token) => server
                            .discover(client, Some(token))
                            .await
                            .map_err(|error| error.to_string()),
                        Err(error) => Err(error),
                    };
                    if let Err(error) = result {
                        *server.state.lock().unwrap() = ServerState::Offline(error);
                    }
                });
                Ok(Some(url))
            }
            Err(error) => Err(error.to_string()),
        }
    }

    async fn discover(&self, client: Client, token: Option<String>) -> Result<(), RpcError> {
        let (connection, tools) = transport::discover(client, self.url.clone(), token).await?;
        *self.state.lock().unwrap() = ServerState::Connected { connection, tools };
        Ok(())
    }
}

impl RemoteTool {
    fn alias(&self, url: &Url) -> String {
        let label: String = self
            .name
            .chars()
            .map(|character| {
                if character.is_ascii_alphanumeric() {
                    character
                } else {
                    '_'
                }
            })
            .take(32)
            .collect();
        format!(
            "mcp__{label}_{}",
            identifier(&format!("{url}\n{}", self.name))
        )
    }
}

fn identifier(text: &str) -> String {
    let digest = ring::digest::digest(&ring::digest::SHA256, text.as_bytes());
    digest.as_ref()[..12]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn endpoint(address: &str) -> Result<Url, String> {
    let url = Url::parse(address).map_err(|_| "invalid MCP or OAuth URL")?;
    let loopback = matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"));
    if !(url.scheme() == "https" || url.scheme() == "http" && loopback)
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
    {
        return Err(
            "Use an HTTPS URL (HTTP is allowed on localhost), without credentials or a fragment"
                .into(),
        );
    }
    Ok(url)
}

fn server_url(address: &str) -> Result<Url, String> {
    let address = address.trim();
    if address.len() > 2048 {
        return Err("MCP URL is too long".into());
    }
    let url = endpoint(address)?;
    if url.query().is_some() {
        return Err(
            "Enter the MCP endpoint without query parameters; use browser sign-in for credentials"
                .into(),
        );
    }
    Ok(url)
}

#[cfg(test)]
mod tests;
