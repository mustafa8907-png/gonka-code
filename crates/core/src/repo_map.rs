use std::{
    fs,
    path::{Path, PathBuf},
};

pub const DEFAULT_TOKEN_BUDGET: usize = 1_000;

const MAX_FILES: usize = 400;
const MAX_FILE_BYTES: u64 = 256 * 1024;
const MAX_TOTAL_BYTES: u64 = 8 * 1024 * 1024;
const MAX_SYMBOLS_PER_FILE: usize = 80;
const MAX_SIGNATURE_CHARS: usize = 110;
const CHARS_PER_TOKEN_NUM: usize = 7;
const CHARS_PER_TOKEN_DEN: usize = 2;

/// A compact, deterministic symbol map of the workspace.
///
/// It is intentionally dependency-free and approximate: the model gets enough
/// information to choose a file without paying for a full AST. Bodies are never
/// included, only declaration signatures and 1-based line numbers.
#[derive(Debug, Clone, Default)]
pub struct RepoMap {
    text: String,
    files: usize,
    symbols: usize,
    estimated_tokens: usize,
}

impl RepoMap {
    /// Builds a map capped by an approximate token budget. A budget of zero
    /// disables the map. Unreadable files and huge/binary files are skipped.
    pub fn build(root: &Path, token_budget: usize) -> Self {
        if token_budget == 0 {
            return Self::default();
        }
        let budget_chars =
            token_budget.saturating_mul(CHARS_PER_TOKEN_NUM) / CHARS_PER_TOKEN_DEN;
        let mut paths = Vec::new();
        collect_files(root, &mut paths);
        if paths.is_empty() {
            return Self::default();
        }

        let mut entries = Vec::new();
        let mut total_bytes = 0u64;
        for path in paths {
            let Ok(metadata) = fs::metadata(&path) else {
                continue;
            };
            if metadata.len() > MAX_FILE_BYTES {
                continue;
            }
            total_bytes = total_bytes.saturating_add(metadata.len());
            if total_bytes > MAX_TOTAL_BYTES {
                break;
            }
            let Ok(content) = fs::read_to_string(&path) else {
                continue;
            };
            let extension = path
                .extension()
                .and_then(|value| value.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            let lines: Vec<&str> = content.lines().collect();
            let mut symbols = extract_symbols(&extension, &lines);
            symbols.truncate(MAX_SYMBOLS_PER_FILE);
            if symbols.is_empty() {
                continue;
            }
            let relative = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            let file_name = path.file_name().and_then(|value| value.to_str()).unwrap_or("");
            let entry_point = matches!(file_name, "lib.rs" | "main.rs" | "mod.rs");
            entries.push(FileEntry {
                path: relative,
                symbols,
                rust: extension == "rs",
                entry_point,
                depth: path.components().count(),
            });
        }
        if entries.is_empty() {
            return Self::default();
        }
        entries.sort_by(|left, right| {
            (!left.rust, !left.entry_point, left.depth, &left.path).cmp(&(
                !right.rust,
                !right.entry_point,
                right.depth,
                &right.path,
            ))
        });

        let header = "Repo map (path: line item):\n";
        if budget_chars <= header.chars().count() {
            return Self::default();
        }
        let mut body = String::new();
        let mut used_chars = header.chars().count();
        let mut files = 0;
        let mut symbols = 0;

        for entry in entries {
            let mut line = format!("{}:", entry.path);
            let mut file_symbols = 0;
            for symbol in entry.symbols {
                let piece = format!(" {} {};", symbol.line, symbol.text);
                let extra = line.chars().count() + piece.chars().count() + 1;
                if used_chars.saturating_add(extra) > budget_chars {
                    break;
                }
                line.push_str(&piece);
                file_symbols += 1;
                symbols += 1;
            }
            if file_symbols == 0 {
                continue;
            }
            let addition = if body.is_empty() {
                line
            } else {
                format!("\n{line}")
            };
            used_chars = used_chars.saturating_add(addition.chars().count());
            body.push_str(&addition);
            files += 1;
        }

        if body.is_empty() {
            return Self::default();
        }
        let text = format!("{header}{body}");
        let chars = text.chars().count();
        Self {
            estimated_tokens: estimate_tokens(chars),
            text,
            files,
            symbols,
        }
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn files(&self) -> usize {
        self.files
    }

    pub fn symbols(&self) -> usize {
        self.symbols
    }

    pub fn estimated_tokens(&self) -> usize {
        self.estimated_tokens
    }
}

#[derive(Debug)]
struct FileEntry {
    path: String,
    symbols: Vec<Symbol>,
    rust: bool,
    entry_point: bool,
    depth: usize,
}

#[derive(Debug)]
struct Symbol {
    line: usize,
    text: String,
}

fn estimate_tokens(chars: usize) -> usize {
    chars.saturating_mul(2).saturating_add(6) / 7
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if out.len() >= MAX_FILES {
        return;
    }
    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = read_dir.filter_map(Result::ok).collect();
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        if out.len() >= MAX_FILES {
            break;
        }
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        let name = entry.file_name().to_string_lossy().to_string();
        if file_type.is_dir() {
            if !skip_dir(&name) {
                collect_files(&entry.path(), out);
            }
        } else if file_type.is_file() && is_source_file(&entry.path()) {
            out.push(entry.path());
        }
    }
}

fn skip_dir(name: &str) -> bool {
    if name.starts_with('.') {
        return true;
    }
    matches!(
        name,
        "target"
            | "node_modules"
            | "vendor"
            | "dist"
            | "build"
            | "bin"
            | "obj"
            | "coverage"
            | "__pycache__"
            | "venv"
            | "env"
    )
}

fn is_source_file(path: &Path) -> bool {
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    matches!(
        extension.as_str(),
        "rs" | "py"
            | "pyi"
            | "js"
            | "jsx"
            | "mjs"
            | "cjs"
            | "ts"
            | "tsx"
            | "go"
            | "java"
            | "kt"
            | "kts"
            | "c"
            | "h"
            | "cc"
            | "cpp"
            | "hpp"
            | "cs"
            | "rb"
            | "php"
            | "swift"
            | "scala"
            | "lua"
    )
}

fn extract_symbols(extension: &str, lines: &[&str]) -> Vec<Symbol> {
    match extension {
        "rs" => extract_rust(lines),
        "py" | "pyi" => extract_python(lines),
        "js" | "jsx" | "mjs" | "cjs" | "ts" | "tsx" => extract_js(lines),
        "go" => extract_go(lines),
        _ => Vec::new(),
    }
}

fn extract_rust(lines: &[&str]) -> Vec<Symbol> {
    let mut symbols = Vec::new();
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index].trim_start();
        if line.starts_with("#[cfg(test)]") {
            index = skip_test_item(lines, index + 1);
            continue;
        }
        if line.starts_with("//")
            || line.starts_with("/*")
            || line.starts_with('*')
            || line.starts_with("#[")
            || line.starts_with("#![")
        {
            index += 1;
            continue;
        }
        let declaration = is_rust_public_item(line) || is_rust_impl(line);
        if !declaration {
            index += 1;
            continue;
        }
        let (raw, consumed) = collect_until(lines, index, |candidate| {
            candidate.contains('{') || candidate.trim_end().ends_with(';')
        });
        let text = clean_signature(&raw);
        if !text.is_empty() {
            symbols.push(Symbol {
                line: index + 1,
                text,
            });
        }
        index += consumed.max(1);
    }
    symbols
}

/// Skips the item following a `#[cfg(test)]` attribute, including its
/// braces. This keeps test-only helpers out of the production map.
fn skip_test_item(lines: &[&str], mut index: usize) -> usize {
    while index < lines.len() {
        let line = lines[index].trim();
        if line.is_empty() || line.starts_with("#[") {
            index += 1;
            continue;
        }
        let mut depth = 0isize;
        let mut saw_brace = false;
        for (offset, candidate) in lines[index..].iter().enumerate() {
            let candidate = candidate.trim();
            depth += candidate.matches('{').count() as isize;
            depth -= candidate.matches('}').count() as isize;
            saw_brace |= candidate.contains('{');
            if saw_brace && depth <= 0 {
                return index + offset + 1;
            }
            if !saw_brace && candidate.ends_with(';') {
                return index + offset + 1;
            }
        }
        return lines.len();
    }
    lines.len()
}

fn is_rust_public_item(line: &str) -> bool {
    let rest = if let Some(rest) = line.strip_prefix("pub(") {
        let Some(close) = rest.find(')') else {
            return false;
        };
        rest[close + 1..].trim_start()
    } else if let Some(rest) = line.strip_prefix("pub ") {
        rest.trim_start()
    } else {
        return false;
    };
    let rest = strip_function_qualifiers(rest);
    rest.starts_with("fn ")
        || rest.starts_with("struct ")
        || rest.starts_with("enum ")
        || rest.starts_with("trait ")
}

fn is_rust_impl(line: &str) -> bool {
    let line = line.strip_prefix("unsafe ").unwrap_or(line);
    line == "impl" || line.starts_with("impl ") || line.starts_with("impl<")
}

fn strip_function_qualifiers(mut line: &str) -> &str {
    loop {
        if let Some(rest) = line
            .strip_prefix("async ")
            .or_else(|| line.strip_prefix("const "))
            .or_else(|| line.strip_prefix("unsafe "))
        {
            line = rest.trim_start();
            continue;
        }
        if let Some(rest) = line.strip_prefix("extern ") {
            let rest = rest.trim_start();
            if let Some(quoted) = rest.strip_prefix('"') {
                if let Some(close) = quoted.find('"') {
                    line = quoted[close + 1..].trim_start();
                    continue;
                }
            }
            line = rest;
            continue;
        }
        return line;
    }
}

fn extract_python(lines: &[&str]) -> Vec<Symbol> {
    let mut symbols = Vec::new();
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index].trim_start();
        let rest = line
            .strip_prefix("async def ")
            .or_else(|| line.strip_prefix("def "))
            .or_else(|| line.strip_prefix("class "));
        let Some(rest) = rest else {
            index += 1;
            continue;
        };
        let name = rest
            .split(|character: char| character == '(' || character == ':' || character.is_whitespace())
            .next()
            .unwrap_or_default();
        if name.is_empty() || name.starts_with('_') {
            index += 1;
            continue;
        }
        let (raw, consumed) = collect_until(lines, index, |candidate| {
            candidate.trim_end().ends_with(':')
        });
        let text = clean_signature(&raw).trim_end_matches(':').trim().to_string();
        if !text.is_empty() {
            symbols.push(Symbol {
                line: index + 1,
                text,
            });
        }
        index += consumed.max(1);
    }
    symbols
}

fn extract_js(lines: &[&str]) -> Vec<Symbol> {
    let mut symbols = Vec::new();
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index].trim_start();
        let declaration = line.starts_with("export function ")
            || line.starts_with("export async function ")
            || line.starts_with("export default function ")
            || line.starts_with("export class ")
            || line.starts_with("export default class ")
            || line.starts_with("export abstract class ")
            || line.starts_with("export interface ")
            || line.starts_with("export type ");
        if !declaration {
            index += 1;
            continue;
        }
        let (raw, consumed) = collect_until(lines, index, |candidate| {
            candidate.contains('{') || candidate.trim_end().ends_with(';')
        });
        let text = clean_signature(&raw);
        if !text.is_empty() {
            symbols.push(Symbol {
                line: index + 1,
                text,
            });
        }
        index += consumed.max(1);
    }
    symbols
}

fn extract_go(lines: &[&str]) -> Vec<Symbol> {
    let mut symbols = Vec::new();
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index].trim_start();
        let exported = if let Some(rest) = line.strip_prefix("func ") {
            let name = if rest.starts_with('(') {
                rest.find(')')
                    .map(|close| rest[close + 1..].trim_start())
                    .unwrap_or_default()
            } else {
                rest
            };
            name.chars().next().map(|value| value.is_uppercase()).unwrap_or(false)
        } else if let Some(rest) = line.strip_prefix("type ") {
            rest.chars().next().map(|value| value.is_uppercase()).unwrap_or(false)
        } else {
            false
        };
        if !exported {
            index += 1;
            continue;
        }
        let (raw, consumed) = collect_until(lines, index, |candidate| {
            candidate.contains('{') || candidate.trim_end().ends_with(';')
        });
        let text = clean_signature(&raw);
        if !text.is_empty() {
            symbols.push(Symbol {
                line: index + 1,
                text,
            });
        }
        index += consumed.max(1);
    }
    symbols
}

fn collect_until<F>(lines: &[&str], start: usize, stop: F) -> (String, usize)
where
    F: Fn(&str) -> bool,
{
    let mut raw = String::new();
    let mut consumed = 0;
    for offset in 0..8 {
        let Some(line) = lines.get(start + offset) else {
            break;
        };
        consumed = offset + 1;
        let trimmed = line.trim();
        if !raw.is_empty() {
            raw.push(' ');
        }
        raw.push_str(trimmed);
        if stop(trimmed) {
            break;
        }
    }
    (raw, consumed)
}

fn clean_signature(raw: &str) -> String {
    let head = raw.split('{').next().unwrap_or(raw);
    let head = head.trim().trim_end_matches(';').trim();
    let head = head.split(" where ").next().unwrap_or(head);
    let normalized = head
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_end_matches('=')
        .trim()
        .to_string();
    truncate_chars(&normalized, MAX_SIGNATURE_CHARS)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut output: String = text
        .chars()
        .take(max_chars.saturating_sub(3))
        .collect();
    output.push_str("...");
    output
}

#[cfg(test)]
mod tests {
    use std::{
        path::{Path, PathBuf},
        sync::atomic::{AtomicU64, Ordering},
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::*;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "gonka-code-repo-map-{}-{stamp}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write(dir: &TestDir, relative: &str, content: &str) {
        let path = dir.path().join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, content).unwrap();
    }

    #[test]
    fn extracts_rust_public_symbols_and_lines() {
        let dir = TestDir::new();
        write(
            &dir,
            "src/lib.rs",
            r#"pub struct Public {
    value: u8,
}
struct Private;
impl Public {
    pub fn method(&self) {}
    fn hidden(&self) {}
}
pub trait Service {
    fn call(&self);
}
pub enum Mode { A, B }
pub async fn fetch(
    client: &Client,
    path: &str,
) -> Result<String, Error> {
    todo!()
}
fn private() {}
#[cfg(test)]
mod tests {
    pub struct TestOnly;
    impl TestOnly {
        pub fn test_method(&self) {}
    }
}
"#,
        );

        let map = RepoMap::build(dir.path(), 1_000);
        let text = map.text();

        assert!(text.contains("src/lib.rs:"));
        assert!(text.contains("1 pub struct Public"));
        assert!(text.contains("5 impl Public"));
        assert!(text.contains("6 pub fn method"));
        assert!(text.contains("9 pub trait Service"));
        assert!(text.contains("12 pub enum Mode"));
        assert!(text.contains("13 pub async fn fetch"));
        assert!(!text.contains("Private"));
        assert!(!text.contains("hidden"));
        assert!(!text.contains("private"));
        assert!(!text.contains("TestOnly"));
        assert!(!text.contains("test_method"));
        assert!(map.files() >= 1);
        assert!(map.symbols() >= 6);
    }

    #[test]
    fn honors_token_budget() {
        let dir = TestDir::new();
        let mut source = String::new();
        for index in 0..200 {
            source.push_str(&format!(
                "pub fn function_{index}(value: u32) -> u32 {{ value }}\n"
            ));
        }
        write(&dir, "src/generated.rs", &source);

        let map = RepoMap::build(dir.path(), 60);
        assert!(!map.is_empty());
        assert!(map.estimated_tokens() <= 60);
        assert!(map.text().chars().count() <= 60 * CHARS_PER_TOKEN_NUM / CHARS_PER_TOKEN_DEN);
        assert!(!map.text().contains("function_199"));
    }

    #[test]
    fn skips_target_and_hidden_directories() {
        let dir = TestDir::new();
        write(&dir, "src/lib.rs", "pub struct Kept;\n");
        write(&dir, "target/generated.rs", "pub struct Generated;\n");
        write(&dir, ".hidden/secret.rs", "pub struct Secret;\n");

        let map = RepoMap::build(dir.path(), 1_000);
        assert!(map.text().contains("pub struct Kept"));
        assert!(!map.text().contains("Generated"));
        assert!(!map.text().contains("Secret"));
    }

    #[test]
    fn extracts_python_and_go_public_symbols() {
        let dir = TestDir::new();
        write(
            &dir,
            "tool.py",
            "class Public:\n    pass\ndef run(value):\n    pass\ndef _hidden():\n    pass\n",
        );
        write(
            &dir,
            "main.go",
            "package main\nfunc Run() {}\nfunc hidden() {}\ntype Server struct {}\n",
        );

        let map = RepoMap::build(dir.path(), 1_000);
        let text = map.text();
        assert!(text.contains("class Public"));
        assert!(text.contains("def run"));
        assert!(!text.contains("_hidden"));
        assert!(text.contains("func Run"));
        assert!(text.contains("type Server"));
        assert!(!text.contains("func hidden"));
    }

    #[test]
    fn empty_workspace_is_empty() {
        let dir = TestDir::new();
        let map = RepoMap::build(dir.path(), 1_000);
        assert!(map.is_empty());
        assert_eq!(map.estimated_tokens(), 0);
    }
}
