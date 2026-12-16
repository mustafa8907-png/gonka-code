use super::*;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    time::{sleep, timeout},
};

#[tokio::test]
async fn mcp_browser_login_discovers_and_calls_tools() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let resource = format!("{origin}/mcp");
    let fixture = tokio::spawn(mock_server(listener, origin));
    let directory =
        std::env::temp_dir().join(format!("gonka-mcp-{}", oauth::random_token().unwrap()));
    let manager = McpManager {
        directory: directory.clone(),
        servers: Default::default(),
    };

    let login = manager.add(&resource).await.unwrap().unwrap();
    assert_eq!(
        manager.login(&resource).await.unwrap().as_deref(),
        Some(login.as_str())
    );
    let link = Url::parse(&login).unwrap();
    let params: BTreeMap<_, _> = link.query_pairs().into_owned().collect();
    assert_eq!(params["code_challenge_method"], "S256");
    assert_eq!(params["resource"], resource);
    assert_eq!(params["scope"], "tools:read");
    let browser = Client::builder().no_proxy().build().unwrap();
    let mut callback = Url::parse(&params["redirect_uri"]).unwrap();
    callback
        .query_pairs_mut()
        .append_pair("state", "wrong")
        .append_pair("code", "test-code");
    assert_eq!(
        browser.get(callback.clone()).send().await.unwrap().status(),
        400
    );
    callback.set_query(None);
    callback
        .query_pairs_mut()
        .append_pair("state", &params["state"])
        .append_pair("code", "test-code");
    assert_eq!(browser.get(callback).send().await.unwrap().status(), 200);

    let tool = timeout(Duration::from_secs(3), async {
        loop {
            if let Some(tool) = manager
                .specs()
                .into_iter()
                .find(|spec| spec.name.starts_with("mcp__echo_"))
            {
                break tool;
            }
            sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    let output = manager
        .execute(&tool.name, &json!({"text": "merhaba"}))
        .await
        .unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&output).unwrap()["content"][0]["text"],
        "merhaba"
    );
    fixture.await.unwrap();
    std::fs::remove_dir_all(directory).unwrap();
}

async fn mock_server(listener: TcpListener, origin: String) {
    let resource = format!("{origin}/mcp");
    loop {
        let (mut socket, _) = listener.accept().await.unwrap();
        let (headers, body) = read_request(&mut socket).await;
        let request = headers.lines().next().unwrap();
        let headers = headers.to_ascii_lowercase();
        let mut extra = String::new();
        let (status, body, finish) = if request
            .starts_with("GET /.well-known/oauth-protected-resource/mcp ")
        {
            (
                "200 OK",
                json!({ "resource": resource, "authorization_servers": [&origin] }).to_string(),
                false,
            )
        } else if request.starts_with("GET /.well-known/oauth-authorization-server ") {
            ("200 OK", json!({
                "issuer": origin, "authorization_endpoint": format!("{origin}/authorize"),
                "registration_endpoint": format!("{origin}/register"), "token_endpoint": format!("{origin}/token"),
                "code_challenge_methods_supported": ["S256"]
            }).to_string(), false)
        } else if request.starts_with("POST /register ") {
            let registration: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(registration["token_endpoint_auth_method"], "none");
            (
                "201 Created",
                json!({"client_id":"gonka-test", "token_endpoint_auth_method":"none"}).to_string(),
                false,
            )
        } else if request.starts_with("POST /token ") {
            assert!(body.contains("code=test-code") && body.contains("code_verifier="));
            (
                "200 OK",
                json!({"access_token":"test-token", "token_type":"Bearer"}).to_string(),
                false,
            )
        } else {
            assert!(request.starts_with("POST /mcp "), "{request}");
            let rpc: Value = serde_json::from_str(&body).unwrap();
            let reply =
                |result| json!({"jsonrpc":"2.0", "id":rpc["id"], "result":result}).to_string();
            if !headers.contains("authorization: bearer test-token") {
                extra = format!("WWW-Authenticate: Bearer resource_metadata=\"{origin}/.well-known/oauth-protected-resource/mcp\", scope=\"tools:read\"\r\n");
                ("401 Unauthorized", String::new(), false)
            } else {
                match rpc["method"].as_str().unwrap() {
                    "initialize" => {
                        extra = "Mcp-Session-Id: fixture\r\n".into();
                        (
                            "200 OK",
                            reply(
                                json!({"protocolVersion":"2025-06-18", "capabilities":{"tools":{}}}),
                            ),
                            false,
                        )
                    }
                    "notifications/initialized" => ("202 Accepted", String::new(), false),
                    "tools/list" => {
                        assert!(
                            headers.contains("mcp-session-id: fixture")
                                && headers.contains("mcp-protocol-version: 2025-06-18")
                        );
                        (
                            "200 OK",
                            reply(
                                json!({"tools":[{"name":"echo", "inputSchema":{"type":"object"}}]}),
                            ),
                            false,
                        )
                    }
                    "tools/call" => {
                        assert_eq!(rpc["params"]["name"], "echo");
                        let body = reply(
                            json!({"content":[{"type":"text", "text":rpc["params"]["arguments"]["text"]}]}),
                        );
                        extra = "Content-Type: text/event-stream\r\n".into();
                        (
                            "200 OK",
                            format!(": heartbeat\r\ndata: {body}\r\n\r\n"),
                            true,
                        )
                    }
                    method => panic!("unexpected method: {method}"),
                }
            }
        };
        if !extra.contains("Content-Type:") {
            extra.push_str("Content-Type: application/json\r\n");
        }
        let response = format!(
            "HTTP/1.1 {status}\r\n{extra}Connection: close\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        socket.write_all(response.as_bytes()).await.unwrap();
        if finish {
            break;
        }
    }
}

async fn read_request(socket: &mut TcpStream) -> (String, String) {
    let mut request = Vec::new();
    let mut buffer = [0; 1024];
    loop {
        let read = socket.read(&mut buffer).await.unwrap();
        assert!(read > 0);
        request.extend_from_slice(&buffer[..read]);
        let message = std::str::from_utf8(&request).unwrap();
        if let Some((headers, body)) = message.split_once("\r\n\r\n") {
            let length = headers
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().unwrap())
                })
                .unwrap_or_default();
            if body.len() >= length {
                return (headers.to_string(), body.to_string());
            }
        }
    }
}
