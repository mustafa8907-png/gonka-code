use std::{
    collections::HashSet,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use reqwest::{
    header::{HeaderValue, CONTENT_TYPE, WWW_AUTHENTICATE},
    Client, RequestBuilder, Response, StatusCode, Url,
};
use serde_json::{json, Value};
use thiserror::Error;

use super::RemoteTool;
use crate::providers::common::SseParser;

const PROTOCOL: &str = "2025-11-25";
const MAX_BODY: usize = 2 * 1024 * 1024;
const ACCEPT: &str = "application/json, text/event-stream";

#[derive(Debug, Error)]
pub(super) enum RpcError {
    #[error("MCP sign-in required")]
    Unauthorized(String),
    #[error("MCP session expired")]
    SessionExpired,
    #[error("{0}")]
    Message(String),
    #[error("MCP HTTP request failed: {0}")]
    Http(#[from] reqwest::Error),
}

#[derive(Clone)]
pub(super) struct Connection {
    client: Client,
    url: Url,
    token: Option<Arc<str>>,
    protocol: Option<String>,
    session: Option<HeaderValue>,
    sequence: Arc<AtomicU64>,
}

impl Connection {
    fn post(&self, message: &Value) -> RequestBuilder {
        let mut request = self
            .client
            .post(self.url.clone())
            .header("Accept", ACCEPT)
            .json(message);
        if let Some(protocol) = &self.protocol {
            request = request.header("MCP-Protocol-Version", protocol);
        }
        if let Some(session) = &self.session {
            request = request.header("Mcp-Session-Id", session.clone());
        }
        if let Some(token) = &self.token {
            request = request.bearer_auth(token.as_ref());
        }
        request
    }

    pub(super) fn same_session(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.sequence, &other.sequence)
    }

    pub(super) async fn request(&self, method: &str, params: Value) -> Result<Value, RpcError> {
        let id = self.sequence.fetch_add(1, Ordering::Relaxed);
        let reply = self
            .post(&json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }))
            .send()
            .await?;
        if reply.status() == StatusCode::NOT_FOUND && self.session.is_some() {
            return Err(RpcError::SessionExpired);
        }
        rpc_reply(reply, id).await
    }
}

pub(super) async fn discover(
    client: Client,
    url: Url,
    token: Option<String>,
) -> Result<(Connection, Vec<RemoteTool>), RpcError> {
    let mut connection = Connection {
        client,
        url,
        token: token.map(Arc::from),
        protocol: None,
        session: None,
        sequence: Arc::new(AtomicU64::new(2)),
    };
    let response = connection
        .post(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": { "protocolVersion": PROTOCOL, "capabilities": {},
                "clientInfo": { "name": "Gonka Code", "version": env!("CARGO_PKG_VERSION") } }
        }))
        .send()
        .await?;
    connection.session = response.headers().get("Mcp-Session-Id").cloned();
    let initialized = rpc_reply(response, 1).await?;
    let protocol = initialized
        .get("protocolVersion")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !matches!(protocol, PROTOCOL | "2025-06-18" | "2025-03-26") {
        return Err(RpcError::Message(format!(
            "Unsupported MCP protocol version: {protocol:?}"
        )));
    }
    connection.protocol = Some(protocol.into());
    check_status(
        &connection
            .post(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }))
            .send()
            .await?,
    )?;
    let mut tools = Vec::new();
    if initialized.pointer("/capabilities/tools").is_none() {
        return Ok((connection, tools));
    }
    let mut seen = HashSet::new();
    let mut names = HashSet::new();
    let mut params = json!({});
    loop {
        let mut page = connection.request("tools/list", params).await?;
        let listed: Vec<RemoteTool> = serde_json::from_value(page["tools"].take())
            .map_err(|error| RpcError::Message(format!("Invalid MCP tools list: {error}")))?;
        for tool in listed {
            if !tool.name.is_empty()
                && tool.input_schema.is_object()
                && names.insert(tool.name.clone())
            {
                tools.push(tool);
            }
        }
        if tools.len() > 128 {
            return Err(RpcError::Message(
                "MCP server exposes more than 128 tools".into(),
            ));
        }
        let Some(cursor) = page
            .get("nextCursor")
            .and_then(Value::as_str)
            .filter(|cursor| !cursor.is_empty())
        else {
            break;
        };
        if seen.len() >= 32 || !seen.insert(cursor.to_string()) {
            return Err(RpcError::Message(
                "MCP tools/list exceeded its pagination limit".into(),
            ));
        }
        params = json!({ "cursor": cursor });
    }
    Ok((connection, tools))
}

fn check_status(response: &Response) -> Result<(), RpcError> {
    if response.status() == StatusCode::UNAUTHORIZED {
        let challenge = response
            .headers()
            .get_all(WWW_AUTHENTICATE)
            .iter()
            .filter_map(|header| header.to_str().ok())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(RpcError::Unauthorized(challenge));
    }
    if !response.status().is_success() {
        return Err(RpcError::Message(format!(
            "MCP server returned HTTP {}",
            response.status()
        )));
    }
    Ok(())
}

pub(super) async fn read_body(mut response: Response) -> Result<Vec<u8>, RpcError> {
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        if chunk.len() > MAX_BODY - body.len() {
            return Err(RpcError::Message("MCP response exceeded 2 MiB".into()));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

async fn rpc_reply(mut response: Response, id: u64) -> Result<Value, RpcError> {
    check_status(&response)?;
    let sse = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            value
                .split(';')
                .next()
                .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("text/event-stream"))
        });
    if !sse {
        let body = read_body(response).await?;
        return decode_reply(&body, id)?
            .ok_or_else(|| RpcError::Message("MCP response ID did not match the request".into()));
    }

    let mut events = SseParser::new();
    let mut received = 0;
    while let Some(chunk) = response.chunk().await? {
        if chunk.len() > MAX_BODY - received {
            return Err(RpcError::Message("MCP event stream exceeded 2 MiB".into()));
        }
        received += chunk.len();
        for event in events.push(&chunk) {
            if let Some(result) = decode_reply(event.as_bytes(), id)? {
                return Ok(result);
            }
        }
    }
    Err(RpcError::Message(
        "MCP event stream closed before the reply arrived".into(),
    ))
}

fn decode_reply(body: &[u8], id: u64) -> Result<Option<Value>, RpcError> {
    let mut message: Value = serde_json::from_slice(body)
        .map_err(|error| RpcError::Message(format!("Invalid MCP JSON-RPC response: {error}")))?;
    if message.get("method").is_some() || message.get("id").and_then(Value::as_u64) != Some(id) {
        return Ok(None);
    }
    if let Some(error) = message.get("error") {
        return Err(RpcError::Message(format!("MCP RPC error: {error}")));
    }
    message
        .as_object_mut()
        .and_then(|object| object.remove("result"))
        .map(Some)
        .ok_or_else(|| RpcError::Message("MCP reply did not contain a result".into()))
}
