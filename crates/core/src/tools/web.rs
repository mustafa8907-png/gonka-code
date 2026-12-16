use std::time::Duration;

use reqwest::{Client, Url};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::OnceCell;

use super::{required_str, truncate_chars};
use crate::providers::common::http_client;

const API_BASE: &str = "https://api.keenable.ai/v1";
const MAX_RESPONSE_BYTES: usize = 1024 * 1024;
static CLIENT: OnceCell<Client> = OnceCell::const_new();

#[derive(Deserialize)]
struct Results<T> {
    results: Vec<T>,
}

#[derive(Deserialize)]
struct SearchHit {
    title: Option<String>,
    url: String,
    snippet: Option<String>,
}

#[derive(Deserialize)]
struct FetchedPage {
    title: Option<String>,
    url: Option<String>,
    content: Option<String>,
    error: Option<Value>,
}

pub(super) async fn search(arguments: &Value) -> Result<String, String> {
    let query = required_str(arguments, "query")?.trim();
    if !(1..=512).contains(&query.chars().count()) {
        return Err("query must be between 1 and 512 characters".into());
    }
    let max_results = match arguments.get("max_results") {
        Some(value) => value
            .as_u64()
            .filter(|count| (1..=8).contains(count))
            .ok_or("max_results must be an integer between 1 and 8")? as usize,
        None => 5,
    };

    let response = post("search", &json!({ "query": query, "max_results": max_results })).await?;
    format_search(&response, max_results)
}

pub(super) async fn fetch(arguments: &Value) -> Result<String, String> {
    let address = required_str(arguments, "url")?.trim();
    let url = Url::parse(address).map_err(|_| "url must be an absolute HTTP or HTTPS URL")?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err("url must be an HTTP or HTTPS address without credentials".into());
    }

    let response = post("fetch", &json!({ "urls": [url.as_str()] })).await?;
    format_fetch(&response, address)
}

async fn post(endpoint: &str, body: &Value) -> Result<Vec<u8>, String> {
    let client = CLIENT
        .get_or_try_init(|| async { http_client() })
        .await
        .map_err(|error| format!("Keenable {endpoint}: {error}"))?;
    let mut response = client
        .post(format!("{API_BASE}/{endpoint}/public"))
        .header("X-Keenable-Title", "Gonka Code")
        .timeout(Duration::from_secs(30))
        .json(body)
        .send()
        .await
        .map_err(|error| format!("Keenable {endpoint}: {error}"))?;
    let status = response.status();
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| format!("Keenable {endpoint}: {error}"))?
    {
        if chunk.len() > MAX_RESPONSE_BYTES - bytes.len() {
            return Err(format!("Keenable {endpoint} (HTTP {status}): response exceeds 1 MiB"));
        }
        bytes.extend_from_slice(&chunk);
    }
    if !status.is_success() {
        let detail = truncate_chars(String::from_utf8_lossy(&bytes).into_owned(), 600);
        return Err(format!("Keenable {endpoint} (HTTP {status}): {detail}"));
    }
    Ok(bytes)
}

fn format_search(response: &[u8], max_results: usize) -> Result<String, String> {
    let Results { results } = serde_json::from_slice::<Results<SearchHit>>(response)
        .map_err(|error| format!("invalid Keenable search response: {error}"))?;
    if results.is_empty() {
        return Ok("No web search results.".into());
    }
    Ok(results
        .into_iter()
        .take(max_results)
        .enumerate()
        .map(|(index, result)| {
            let title = result.title.filter(|title| !title.trim().is_empty())
                .unwrap_or_else(|| "Untitled page".into());
            let title = truncate_chars(title, 200);
            let snippet = truncate_chars(result.snippet.unwrap_or_default(), 500);
            format!("{}. {title}\n{}\n{snippet}", index + 1, result.url)
        })
        .collect::<Vec<_>>()
        .join("\n\n"))
}

fn format_fetch(response: &[u8], requested_url: &str) -> Result<String, String> {
    let Results { results } = serde_json::from_slice::<Results<FetchedPage>>(response)
        .map_err(|error| format!("invalid Keenable fetch response: {error}"))?;
    let page = results.into_iter().next().ok_or("Keenable returned no page")?;
    let url = page.url.as_deref().unwrap_or(requested_url);
    if let Some(error) = page.error {
        return Err(format!("Keenable could not fetch {url}: {error}"));
    }
    let content = page.content.as_deref()
        .filter(|text| !text.trim().is_empty())
        .ok_or_else(|| format!("Keenable returned no content for {url}"))?;
    let title = page.title.as_deref().unwrap_or("Fetched page");
    Ok(format!("{title}\n{url}\n\n{content}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_keeps_source_urls_and_snippets() {
        let response = br#"{"results":[{"title":"Rust Book","url":"https://doc.rust-lang.org/book/","snippet":"Official guide"}]}"#;
        assert_eq!(format_search(response, 5).unwrap(), "1. Rust Book\nhttps://doc.rust-lang.org/book/\nOfficial guide");
    }

    #[test]
    fn fetch_reports_the_resolved_url_and_page_level_errors() {
        let response = br##"{"results":[{"url":"https://example.com/final","title":"Title","content":"# Page"}]}"##;
        assert_eq!(format_fetch(response, "https://example.com/").unwrap(), "Title\nhttps://example.com/final\n\n# Page");
        let blocked = br#"{"results":[{"error":{"message":"blocked"}}]}"#;
        assert!(format_fetch(blocked, "https://example.com/").unwrap_err().contains("blocked"));
    }
}
