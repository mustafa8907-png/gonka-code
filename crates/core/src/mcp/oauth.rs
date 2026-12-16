use std::time::{Duration, Instant};

use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use reqwest::{Client, Response, Url};
use ring::{
    digest,
    rand::{SecureRandom, SystemRandom},
};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::json;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    time::timeout,
};

use super::{endpoint, transport::read_body};

const LOGIN_WINDOW: Duration = Duration::from_secs(300);

#[derive(Deserialize)]
struct ResourceMetadata {
    resource: String,
    authorization_servers: Vec<String>,
}

#[derive(Deserialize)]
struct AuthorizationMetadata {
    issuer: String,
    authorization_endpoint: String,
    token_endpoint: String,
    registration_endpoint: Option<String>,
    code_challenge_methods_supported: Vec<String>,
}

#[derive(Deserialize)]
struct Registration {
    client_id: String,
    token_endpoint_auth_method: Option<String>,
}

#[derive(Deserialize)]
struct AccessToken {
    access_token: String,
    token_type: String,
}

pub(super) struct Login {
    pub url: Url,
    pub expires: Instant,
    client: Client,
    listener: TcpListener,
    token_endpoint: Url,
    client_id: String,
    redirect: String,
    resource: Url,
    state: String,
    verifier: String,
}

pub(super) fn random_token() -> Result<String, String> {
    let mut bytes = [0; 32];
    SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| "Could not get secure random bytes")?;
    Ok(URL_SAFE_NO_PAD.encode(bytes))
}

pub(super) async fn begin(
    client: Client,
    resource: &Url,
    challenge: &str,
) -> Result<Login, String> {
    let explicit = bearer_parameter(challenge, "resource_metadata");
    let mut metadata_urls = Vec::new();
    if let Some(address) = explicit {
        metadata_urls.push(endpoint(address)?);
    } else {
        metadata_urls.push(well_known(resource, "oauth-protected-resource", false));
        if resource.path() != "/" {
            let mut root = resource.clone();
            root.set_path("/");
            metadata_urls.push(well_known(&root, "oauth-protected-resource", false));
        }
    }
    let metadata: ResourceMetadata = discover(&client, metadata_urls)
        .await
        .map_err(|error| format!("Cannot discover MCP OAuth resource metadata: {error}"))?;
    // A root resource can explicitly cover this server's path on the same origin.
    let protected = endpoint(&metadata.resource)?;
    if protected != *resource
        && !(protected.origin() == resource.origin()
            && protected.query().is_none()
            && protected.path() == "/")
    {
        return Err("MCP OAuth metadata describes a different resource".into());
    }
    let issuer = metadata
        .authorization_servers
        .first()
        .ok_or("MCP server did not advertise an authorization server")?;
    let issuer = endpoint(issuer)?;
    if issuer.query().is_some() {
        return Err("OAuth issuer must not contain a query".into());
    }
    let mut candidates = vec![
        well_known(&issuer, "oauth-authorization-server", false),
        well_known(&issuer, "openid-configuration", true),
    ];
    if issuer.path() != "/" {
        candidates.insert(1, well_known(&issuer, "openid-configuration", false));
    }
    let authorization: AuthorizationMetadata = discover(&client, candidates)
        .await
        .map_err(|error| format!("Cannot discover MCP authorization server: {error}"))?;
    if endpoint(&authorization.issuer)? != issuer {
        return Err("OAuth metadata issuer does not match the advertised issuer".into());
    }
    if !authorization
        .code_challenge_methods_supported
        .iter()
        .any(|method| method == "S256")
    {
        return Err("OAuth server must support PKCE with S256".into());
    }
    let mut url = endpoint(&authorization.authorization_endpoint)?;
    let token_endpoint = endpoint(&authorization.token_endpoint)?;
    let registration = endpoint(authorization.registration_endpoint.as_deref()
        .ok_or("OAuth server does not offer dynamic client registration; this server needs a preconfigured OAuth client")?)?;
    let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .map_err(|error| format!("Cannot listen for browser sign-in: {error}"))?;
    let port = listener
        .local_addr()
        .map_err(|error| error.to_string())?
        .port();
    let redirect = format!("http://127.0.0.1:{port}/oauth/callback");
    let response = client
        .post(registration)
        .json(&json!({
            "client_name": "Gonka Code", "redirect_uris": [&redirect],
            "grant_types": ["authorization_code"], "response_types": ["code"],
            "token_endpoint_auth_method": "none"
        }))
        .send()
        .await
        .map_err(|error| error.to_string())?;
    let registered: Registration = decode(response)
        .await
        .map_err(|error| format!("OAuth client registration failed: {error}"))?;
    if registered.client_id.is_empty()
        || registered
            .token_endpoint_auth_method
            .as_deref()
            .is_some_and(|method| method != "none")
    {
        return Err("OAuth server did not register a public client".into());
    }
    let state = random_token()?;
    let verifier = random_token()?;
    let proof = digest::digest(&digest::SHA256, verifier.as_bytes());
    let proof = URL_SAFE_NO_PAD.encode(proof.as_ref());
    url.query_pairs_mut().extend_pairs([
        ("response_type", "code"),
        ("client_id", &registered.client_id),
        ("redirect_uri", &redirect),
        ("state", &state),
        ("code_challenge", &proof),
        ("code_challenge_method", "S256"),
        ("resource", resource.as_str()),
    ]);
    if let Some(scope) = bearer_parameter(challenge, "scope") {
        url.query_pairs_mut().append_pair("scope", scope);
    }
    Ok(Login {
        url,
        expires: Instant::now() + LOGIN_WINDOW,
        client,
        listener,
        token_endpoint,
        client_id: registered.client_id,
        redirect,
        resource: resource.clone(),
        state,
        verifier,
    })
}

impl Login {
    pub async fn complete(self) -> Result<String, String> {
        let (mut socket, result) = timeout(
            self.expires.saturating_duration_since(Instant::now()),
            self.callback(),
        )
        .await
        .map_err(|_| "MCP sign-in expired · Enter to retry")??;
        let token = match result {
            Ok(code) => self.exchange(&code).await,
            Err(error) => Err(error),
        };
        let (status, message) = if token.is_ok() {
            ("200 OK", "Sign-in complete. Return to Gonka Code.")
        } else {
            (
                "400 Bad Request",
                "Sign-in failed. Return to Gonka Code for details.",
            )
        };
        let _ = timeout(
            Duration::from_secs(2),
            respond(&mut socket, status, message),
        )
        .await;
        token
    }

    async fn callback(&self) -> Result<(TcpStream, Result<String, String>), String> {
        loop {
            let (mut socket, _) = self
                .listener
                .accept()
                .await
                .map_err(|error| error.to_string())?;
            if let Ok(Some(result)) =
                timeout(Duration::from_secs(3), self.read_callback(&mut socket)).await
            {
                return Ok((socket, result));
            }
            let _ = timeout(
                Duration::from_secs(1),
                respond(&mut socket, "400 Bad Request", "Invalid OAuth callback."),
            )
            .await;
        }
    }

    async fn read_callback(&self, socket: &mut TcpStream) -> Option<Result<String, String>> {
        let mut request = Vec::new();
        let mut buffer = [0; 1024];
        loop {
            let count = socket.read(&mut buffer).await.ok()?;
            if count == 0 || request.len() + count > 8192 {
                return None;
            }
            request.extend_from_slice(&buffer[..count]);
            if request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                break;
            }
        }
        let request = std::str::from_utf8(&request).ok()?;
        let (first, headers) = request.split_once("\r\n")?;
        let path = first.strip_prefix("GET ")?.split_once(' ')?.0;
        let query = path.strip_prefix("/oauth/callback?")?;
        let redirect = Url::parse(&self.redirect).ok()?;
        let host = format!("127.0.0.1:{}", redirect.port()?);
        if !headers
            .lines()
            .take_while(|line| !line.is_empty())
            .any(|line| {
                line.split_once(':').is_some_and(|(name, value)| {
                    name.eq_ignore_ascii_case("host") && value.trim() == host
                })
            })
        {
            return None;
        }
        let mut target = redirect;
        target.set_query(Some(query));
        let mut pairs = target.query_pairs();
        let state = pairs.find(|(name, _)| name == "state")?.1;
        if state != self.state {
            return None;
        }
        if target.query_pairs().any(|(name, _)| name == "error") {
            return Some(Err("OAuth sign-in was denied or cancelled".into()));
        }
        let code = target.query_pairs().find(|(name, _)| name == "code")?.1;
        Some(Ok(code.into_owned()))
    }

    async fn exchange(&self, code: &str) -> Result<String, String> {
        let mut form = self.token_endpoint.clone();
        form.set_query(None);
        form.query_pairs_mut().extend_pairs([
            ("grant_type", "authorization_code"),
            ("code", code),
            ("redirect_uri", &self.redirect),
            ("client_id", &self.client_id),
            ("code_verifier", &self.verifier),
            ("resource", self.resource.as_str()),
        ]);
        let response = self
            .client
            .post(self.token_endpoint.clone())
            .header("Content-Type", "application/x-www-form-urlencoded")
            .body(form.query().unwrap_or_default().to_string())
            .send()
            .await
            .map_err(|error| error.without_url().to_string())?;
        let token: AccessToken = decode(response)
            .await
            .map_err(|error| format!("OAuth token exchange failed: {error}"))?;
        if token.access_token.is_empty() || !token.token_type.eq_ignore_ascii_case("Bearer") {
            return Err("OAuth server did not return a bearer token".into());
        }
        Ok(token.access_token)
    }
}

async fn respond(socket: &mut TcpStream, status: &str, message: &str) -> std::io::Result<()> {
    let response = format!("HTTP/1.1 {status}\r\nContent-Type: text/plain; charset=utf-8\r\nCache-Control: no-store\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{message}", message.len());
    socket.write_all(response.as_bytes()).await
}

fn well_known(base: &Url, name: &str, suffix: bool) -> Url {
    let mut url = base.clone();
    let path = base.path().trim_end_matches('/');
    let path = if suffix {
        format!("{path}/.well-known/{name}")
    } else {
        format!("/.well-known/{name}{path}")
    };
    url.set_path(&path);
    url.set_query(None);
    url
}

fn bearer_parameter<'a>(challenge: &'a str, name: &str) -> Option<&'a str> {
    let start = challenge.to_ascii_lowercase().find("bearer ")? + "bearer ".len();
    let mut parameters = &challenge[start..];
    while let Some((key, value)) = parameters.trim_start().split_once('=') {
        let key = key.trim();
        if key.contains(char::is_whitespace) {
            break;
        }
        let value = value.trim_start();
        let (value, remaining) = if let Some(quoted) = value.strip_prefix('"') {
            quoted.split_once('"')?
        } else {
            value
                .split_once(',')
                .map_or((value, ""), |(value, tail)| (value.trim_end(), tail))
        };
        if key.eq_ignore_ascii_case(name) {
            return Some(value);
        }
        parameters = remaining.trim_start().trim_start_matches(',');
    }
    None
}

async fn discover<T: DeserializeOwned>(client: &Client, candidates: Vec<Url>) -> Result<T, String> {
    let mut error = "no metadata endpoint".to_string();
    for url in candidates {
        match client.get(url).send().await {
            Ok(response) => match decode(response).await {
                Ok(metadata) => return Ok(metadata),
                Err(failure) => error = failure,
            },
            Err(failure) => error = failure.to_string(),
        }
    }
    Err(error)
}

async fn decode<T: DeserializeOwned>(response: Response) -> Result<T, String> {
    if !response.status().is_success() {
        return Err(format!("HTTP {}", response.status()));
    }
    let body = read_body(response)
        .await
        .map_err(|error| error.to_string())?;
    serde_json::from_slice(&body).map_err(|error| error.to_string())
}
