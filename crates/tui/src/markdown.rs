//! Small dependency-free markdown renderer for assistant replies.
//!
//! It covers the constructs coding models actually emit: fenced code,
//! headings, lists, quotes, rules and inline code/emphasis/links. Anything it
//! does not understand is rendered as plain text, and an unterminated fence is
//! treated as code so streaming replies never panic or lose content.

use ratatui::{
    style::{Color, Modifier, Style},
    text::{Line, Span},
};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

const TEXT: Color = Color::Reset;
// Emphasis follows the terminal's default foreground (Reset, usually bold or
// underlined at the use site) rather than a fixed white/pale color, so
// headings and links stay readable on light terminal backgrounds too. Code
// uses a mid gray that reads on both dark and light backgrounds.
const ACCENT: Color = Color::Reset;
const CODE: Color = Color::DarkGray;
const LINK: Color = Color::Reset;
const DIM: Color = Color::DarkGray;

pub fn render(text: &str, width: usize) -> Vec<Line<'static>> {
    let width = width.max(8);
    let mut lines = Vec::new();
    let mut fence: Option<char> = None;
    let source: Vec<&str> = text.split('\n').collect();
    let mut index = 0;

    while index < source.len() {
        let raw = source[index];
        let trimmed = raw.trim_start();

        // Inside a fence everything is literal: a table-looking row must not
        // be rendered as a live table before the closing marker.
        if let Some(marker) = fence {
            if is_fence(trimmed, marker) {
                fence = None;
                lines.push(Line::from(Span::styled("╰────", Style::default().fg(DIM))));
            } else {
                push_code_line(&mut lines, raw, width);
            }
            index += 1;
            continue;
        }

        // GitHub-style tables: a header row followed by a `| --- |` separator.
        if is_table_row(trimmed)
            && source
                .get(index + 1)
                .is_some_and(|next| is_table_separator(next.trim_start()))
        {
            let mut rows = vec![parse_table_row(trimmed)];
            // Skip the separator row entirely: push_table draws its own rule,
            // so keeping the separator as a body row would render it twice.
            index += 2;
            while index < source.len() && is_table_row(source[index].trim_start()) {
                rows.push(parse_table_row(source[index].trim_start()));
                index += 1;
            }
            push_table(&mut lines, &rows, width);
            continue;
        }

        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            let marker = trimmed.chars().next().unwrap_or('`');
            fence = Some(marker);
            let language = trimmed.trim_start_matches(marker).trim();
            let label = if language.is_empty() {
                "code".to_string()
            } else {
                language.to_string()
            };
            lines.push(Line::from(Span::styled(
                format!("╭─ {label}"),
                Style::default().fg(DIM),
            )));
            index += 1;
            continue;
        }

        if trimmed.is_empty() {
            lines.push(Line::from(""));
            index += 1;
            continue;
        }

        let hashes = trimmed.chars().take_while(|character| *character == '#').count();
        if (1..=6).contains(&hashes) && trimmed.chars().nth(hashes) == Some(' ') {
            let content = trimmed[hashes..].trim();
            let heading_style = Style::default()
                .fg(ACCENT)
                .add_modifier(Modifier::BOLD);
            lines.extend(wrap_spans(inline_spans(content, heading_style), width));
            index += 1;
            continue;
        }

        if is_rule(trimmed) {
            lines.push(Line::from(Span::styled(
                "─".repeat(width.min(48)),
                Style::default().fg(DIM),
            )));
            index += 1;
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix('>') {
            let content = rest.strip_prefix(' ').unwrap_or(rest);
            let spans = inline_spans(content, Style::default().fg(DIM));
            for line in wrap_spans(spans, width.saturating_sub(2)) {
                lines.push(prepend(line, "│ ", Style::default().fg(DIM)));
            }
            index += 1;
            continue;
        }

        if let Some((marker, rest)) = list_item(trimmed) {
            let indent = marker.width();
            let spans = inline_spans(rest, Style::default().fg(TEXT));
            for (index, line) in wrap_spans(spans, width.saturating_sub(indent + 2))
                .into_iter()
                .enumerate()
            {
                let prefix = if index == 0 {
                    format!("{marker} ")
                } else {
                    " ".repeat(indent + 1)
                };
                lines.push(prepend(line, &prefix, Style::default().fg(ACCENT)));
            }
            index += 1;
            continue;
        }

        let spans = inline_spans(trimmed, Style::default().fg(TEXT));
        lines.extend(wrap_spans(spans, width));
        index += 1;
    }

    lines
}

/// A raw markdown table row: `|`-separated cells. As in GitHub-flavored
/// markdown the outer pipes are optional (`a | b` is a row, as is
/// `| a | b |`), but at least one pipe must be present so ordinary prose and
/// rules are never mistaken for a one-column table.
fn is_table_row(trimmed: &str) -> bool {
    trimmed.contains('|')
}

/// A separator row like `| --- | :---: |` or `--- | :---:`; every cell is
/// optional colons around at least one dash.
fn is_table_separator(trimmed: &str) -> bool {
    if !is_table_row(trimmed) {
        return false;
    }
    let cells = parse_table_row(trimmed);
    !cells.is_empty()
        && cells.iter().all(|cell| {
            let cell = cell.trim();
            !cell.is_empty()
                && cell.contains('-')
                && cell
                    .chars()
                    .all(|character| matches!(character, '-' | ':'))
        })
}

/// Splits a table row into cells, dropping any outer delimiters.
fn parse_table_row(row: &str) -> Vec<String> {
    let body = row.strip_prefix('|').unwrap_or(row);
    let body = body.strip_suffix('|').unwrap_or(body);
    // Minimal escape support so literal pipes (`\|`) survive the split.
    let mut cells = Vec::new();
    let mut cell = String::new();
    let mut escaped = false;
    for character in body.chars() {
        if escaped {
            if character != '|' {
                cell.push('\\');
            }
            cell.push(character);
            escaped = false;
        } else if character == '\\' {
            escaped = true;
        } else if character == '|' {
            cells.push(std::mem::take(&mut cell));
        } else {
            cell.push(character);
        }
    }
    if escaped {
        cell.push('\\');
    }
    cells.push(cell);
    cells
        .into_iter()
        .map(|cell| cell.trim().to_string())
        .collect()
}

/// Renders an aligned table: bold accent header, dim rule, padded body cells.
fn push_table(lines: &mut Vec<Line<'static>>, rows: &[Vec<String>], width: usize) {
    let Some(header) = rows.first() else {
        return;
    };
    let columns = header.len().max(1);
    let mut widths = vec![0usize; columns];
    for row in rows {
        for (column, cell) in row.iter().enumerate().take(columns) {
            // Measure the *rendered* cell (inline markup stripped), so a
            // `**bold**` cell is as wide as the word "bold", not its markup.
            widths[column] = widths[column].max(UnicodeWidthStr::width(rendered_cell_text(cell).as_str()));
        }
    }
    // Shrink over-wide columns proportionally so the table fits the pane.
    let gutters = columns.saturating_sub(1).saturating_mul(2) + 2;
    let budget = width.saturating_sub(gutters).max(1);
    let total: usize = widths.iter().sum();
    if total > budget {
        let scale = budget as f32 / total as f32;
        for column in widths.iter_mut() {
            *column = ((*column as f32 * scale).floor() as usize).max(1);
        }
    }

    let push_row = |lines: &mut Vec<Line<'static>>, row: &[String], style: Style| {
        let mut spans = Vec::new();
        spans.push(Span::styled("  ", Style::default().fg(DIM)));
        for column in 0..columns {
            if column > 0 {
                spans.push(Span::styled("  ", Style::default().fg(DIM)));
            }
            let cell = row.get(column).map(String::as_str).unwrap_or("");
            // Render inline markup (bold/code/links/emphasis) inside cells
            // instead of showing the raw markdown, truncating with an
            // ellipsis only when the rendered cell exceeds its column.
            let cell_spans = inline_spans(cell, style);
            let rendered_width: usize = cell_spans
                .iter()
                .map(|span| UnicodeWidthStr::width(span.content.as_ref()))
                .sum();
            let column_width = widths[column];
            let mut used = 0usize;
            if rendered_width > column_width {
                let budget = column_width.saturating_sub(1);
                for span in cell_spans {
                    let mut text = String::new();
                    for character in span.content.chars() {
                        let character_width = UnicodeWidthChar::width(character).unwrap_or(0);
                        if used + character_width > budget {
                            break;
                        }
                        text.push(character);
                        used += character_width;
                    }
                    if !text.is_empty() {
                        spans.push(Span::styled(text, span.style));
                    }
                    if used >= budget {
                        break;
                    }
                }
                if column_width > 0 {
                    spans.push(Span::styled("…", style));
                    used += 1;
                }
            } else {
                for span in cell_spans {
                    used += UnicodeWidthStr::width(span.content.as_ref());
                    spans.push(span);
                }
            }
            if used < column_width {
                spans.push(Span::styled(" ".repeat(column_width - used), style));
            }
        }
        lines.push(Line::from(spans));
    };

    push_row(lines, header, Style::default().fg(ACCENT).add_modifier(Modifier::BOLD));
    let rule: Vec<String> = widths.iter().map(|width| "-".repeat(*width)).collect();
    push_row(lines, &rule, Style::default().fg(DIM));
    for row in rows.iter().skip(1) {
        push_row(lines, row, Style::default().fg(TEXT));
    }
}

/// Plain visible text of a table cell after inline rendering.
fn rendered_cell_text(cell: &str) -> String {
    inline_spans(cell, Style::default().fg(TEXT))
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
}

fn is_fence(trimmed: &str, marker: char) -> bool {
    let fence: String = std::iter::repeat(marker).take(3).collect();
    trimmed.starts_with(&fence)
        && trimmed
            .trim_end()
            .chars()
            .all(|character| character == marker)
}

fn is_rule(trimmed: &str) -> bool {
    let mut characters = trimmed.chars().filter(|character| !character.is_whitespace());
    let Some(first) = characters.next() else {
        return false;
    };
    if !matches!(first, '-' | '*' | '_') {
        return false;
    }
    characters.all(|character| character == first) && trimmed.chars().filter(|c| *c == first).count() >= 3
}

fn list_item(line: &str) -> Option<(String, &str)> {
    for marker in ["- ", "* ", "+ "] {
        if let Some(rest) = line.strip_prefix(marker) {
            return Some(("•".to_string(), rest));
        }
    }
    let digits: String = line.chars().take_while(|character| character.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    let rest = line[digits.len()..].strip_prefix(". ")?;
    Some((format!("{digits}."), rest))
}

fn push_code_line(lines: &mut Vec<Line<'static>>, raw: &str, width: usize) {
    let content_width = width.saturating_sub(2).max(1);
    let expanded = raw.replace('\t', "    ");
    for chunk in hard_wrap(&expanded, content_width) {
        lines.push(Line::from(vec![
            Span::styled("│ ", Style::default().fg(DIM)),
            Span::styled(chunk, Style::default().fg(CODE)),
        ]));
    }
    if expanded.is_empty() {
        lines.push(Line::from(Span::styled("│", Style::default().fg(DIM))));
    }
}

fn prepend(line: Line<'static>, prefix: &str, style: Style) -> Line<'static> {
    let mut spans = Vec::with_capacity(line.spans.len() + 1);
    spans.push(Span::styled(prefix.to_string(), style));
    spans.extend(line.spans);
    Line::from(spans)
}

fn inline_spans(text: &str, base: Style) -> Vec<Span<'static>> {
    let characters: Vec<char> = text.chars().collect();
    let mut spans = Vec::new();
    let mut buffer = String::new();
    let mut index = 0;

    while index < characters.len() {
        // Bare URLs (https://…) become underlined links like [label](url).
        if characters[index] == 'h'
            && matches!(
                characters.get(index..).map(|slice| slice.iter().take(8).collect::<String>()),
                Some(prefix) if prefix.starts_with("http://") || prefix.starts_with("https://")
            )
        {
            let end = index
                + characters[index..]
                    .iter()
                    .position(|character| character.is_whitespace() || *character == ')')
                    .unwrap_or(characters.len() - index);
            flush(&mut buffer, base, &mut spans);
            let url: String = characters[index..end].iter().collect();
            let url = url.trim_end_matches(['.', ',', ';']).to_string();
            spans.push(Span::styled(
                url.clone(),
                Style::default().fg(LINK).add_modifier(Modifier::UNDERLINED),
            ));
            index += url.chars().count();
            continue;
        }

        if characters[index] == '`' {
            if let Some(end) = find_char(&characters, index + 1, '`') {
                flush(&mut buffer, base, &mut spans);
                let code: String = characters[index + 1..end].iter().collect();
                spans.push(Span::styled(code, Style::default().fg(CODE)));
                index = end + 1;
                continue;
            }
        }

        if index + 1 < characters.len() {
            let marker = characters[index];
            if (marker == '*' || marker == '~') && characters[index + 1] == marker {
                if let Some(end) = find_pair(&characters, index + 2, marker) {
                    flush(&mut buffer, base, &mut spans);
                    let content: String = characters[index + 2..end].iter().collect();
                    let style = if marker == '*' {
                        base.add_modifier(Modifier::BOLD)
                    } else {
                        base.add_modifier(Modifier::CROSSED_OUT)
                    };
                    spans.extend(inline_spans(&content, style));
                    index = end + 2;
                    continue;
                }
            }
        }

        if characters[index] == '*' {
            if let Some(end) = find_char(&characters, index + 1, '*') {
                if end > index + 1 {
                    flush(&mut buffer, base, &mut spans);
                    let content: String = characters[index + 1..end].iter().collect();
                    spans.extend(inline_spans(&content, base.add_modifier(Modifier::ITALIC)));
                    index = end + 1;
                    continue;
                }
            }
        }

        if characters[index] == '[' {
            if let Some((label, url, end)) = parse_link(&characters, index) {
                flush(&mut buffer, base, &mut spans);
                spans.push(Span::styled(
                    label.clone(),
                    Style::default().fg(LINK).add_modifier(Modifier::UNDERLINED),
                ));
                if !url.is_empty() && url != label {
                    spans.push(Span::styled(format!(" ({url})"), Style::default().fg(DIM)));
                }
                index = end;
                continue;
            }
        }

        buffer.push(characters[index]);
        index += 1;
    }

    flush(&mut buffer, base, &mut spans);
    spans
}

fn flush(buffer: &mut String, style: Style, spans: &mut Vec<Span<'static>>) {
    if buffer.is_empty() {
        return;
    }
    spans.push(Span::styled(std::mem::take(buffer), style));
}

fn find_char(characters: &[char], start: usize, target: char) -> Option<usize> {
    (start..characters.len()).find(|index| characters[*index] == target)
}

fn find_pair(characters: &[char], start: usize, marker: char) -> Option<usize> {
    (start..characters.len().saturating_sub(1))
        .find(|index| characters[*index] == marker && characters[*index + 1] == marker)
}

fn parse_link(characters: &[char], start: usize) -> Option<(String, String, usize)> {
    let close = find_char(characters, start + 1, ']')?;
    if characters.get(close + 1) != Some(&'(') {
        return None;
    }
    let end = find_char(characters, close + 2, ')')?;
    let label: String = characters[start + 1..close].iter().collect();
    let url: String = characters[close + 2..end].iter().collect();
    Some((label, url, end + 1))
}

fn wrap_spans(spans: Vec<Span<'static>>, width: usize) -> Vec<Line<'static>> {
    let width = width.max(1);
    let mut characters: Vec<(char, Style)> = Vec::new();
    for span in spans {
        for character in span.content.chars() {
            characters.push((character, span.style));
        }
    }
    if characters.is_empty() {
        return vec![Line::from("")];
    }

    let mut lines: Vec<Vec<(char, Style)>> = Vec::new();
    let mut current: Vec<(char, Style)> = Vec::new();
    let mut current_width = 0usize;
    let mut last_space: Option<usize> = None;

    for (character, style) in characters {
        if character == '\n' {
            lines.push(std::mem::take(&mut current));
            current_width = 0;
            last_space = None;
            continue;
        }
        let character_width = character.width().unwrap_or(0);
        if current_width + character_width > width && !current.is_empty() {
            if let Some(space) = last_space {
                let tail = current.split_off(space + 1);
                lines.push(std::mem::take(&mut current));
                current = tail;
                current_width = current
                    .iter()
                    .map(|(character, _)| character.width().unwrap_or(0))
                    .sum();
            } else {
                lines.push(std::mem::take(&mut current));
                current_width = 0;
            }
            last_space = current
                .iter()
                .position(|(character, _)| *character == ' ');
        }
        current.push((character, style));
        current_width += character_width;
        if character == ' ' {
            last_space = Some(current.len() - 1);
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }

    lines
        .into_iter()
        .map(|line| {
            let mut spans: Vec<Span<'static>> = Vec::new();
            let mut run = String::new();
            let mut run_style: Option<Style> = None;
            for (character, style) in line {
                if run_style != Some(style) {
                    if !run.is_empty() {
                        spans.push(Span::styled(
                            std::mem::take(&mut run),
                            run_style.unwrap_or_default(),
                        ));
                    }
                    run_style = Some(style);
                }
                run.push(character);
            }
            if !run.is_empty() {
                spans.push(Span::styled(run, run_style.unwrap_or_default()));
            }
            Line::from(spans)
        })
        .collect()
}

fn hard_wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut lines = Vec::new();
    for raw in text.split('\n') {
        if raw.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut current = String::new();
        let mut current_width = 0usize;
        for character in raw.chars() {
            let character_width = character.width().unwrap_or(0);
            if current_width + character_width > width && !current.is_empty() {
                lines.push(std::mem::take(&mut current));
                current_width = 0;
            }
            current.push(character);
            current_width += character_width;
        }
        if !current.is_empty() {
            lines.push(current);
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(lines: &[Line<'_>]) -> Vec<String> {
        lines
            .iter()
            .map(|line| {
                line.spans
                    .iter()
                    .map(|span| span.content.as_ref())
                    .collect::<String>()
            })
            .collect()
    }

    #[test]
    fn renders_headings_and_lists() {
        let lines = render("# Title\n\n- one\n- two", 40);
        let text = plain(&lines);
        assert_eq!(text[0], "Title");
        assert!(text.contains(&"• one".to_string()));
        assert!(text.contains(&"• two".to_string()));
    }

    #[test]
    fn keeps_fenced_code_verbatim_and_survives_streaming() {
        let lines = render("```rust\nfn main() {}\n", 40);
        let text = plain(&lines);
        assert!(text.iter().any(|line| line.contains("fn main() {}")));
        // An unterminated fence must still render its content.
        assert!(text.iter().any(|line| line.starts_with('│')));
    }

    #[test]
    fn parses_inline_code_and_emphasis() {
        let spans = inline_spans(
            "use `cargo test` and **read** the *docs*",
            Style::default(),
        );
        let joined = spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>();
        assert_eq!(joined, "use cargo test and read the docs");
        assert!(spans
            .iter()
            .any(|span| span.content.as_ref() == "cargo test"));
        assert!(spans
            .iter()
            .any(|span| span.style.add_modifier.contains(Modifier::BOLD)));
    }

    #[test]
    fn renders_aligned_tables_with_header_rule() {
        let lines = render(
            "| Tool | Use |\n| --- | --- |\n| read | reads file slices |\n| exec | runs commands |",
            60,
        );
        let text = plain(&lines);
        // Header, dim rule and both body rows survive.
        assert!(text.iter().any(|line| line.contains("Tool") && line.contains("Use")));
        assert!(text.iter().any(|line| line.contains("read") && line.contains("reads file slices")));
        assert!(text.iter().any(|line| line.contains("exec") && line.contains("runs commands")));
        // Rule row is made of dashes.
        assert!(text.iter().any(|line| line.contains("--")));
        // Column padding keeps rows equal width.
        let body: Vec<&String> = text.iter().skip(1).collect();
        assert!(body.windows(2).all(|pair| pair[0].width() == pair[1].width()));
    }

    #[test]
    fn renders_bare_urls_as_underlined_links() {
        let spans = inline_spans("see https://example.com/docs now", Style::default());
        let joined: String = spans.iter().map(|span| span.content.as_ref()).collect();
        assert_eq!(joined, "see https://example.com/docs now");
        let link = spans
            .iter()
            .find(|span| span.content.contains("example.com"))
            .unwrap();
        assert!(link.style.add_modifier.contains(Modifier::UNDERLINED));
    }

    #[test]
    fn table_separator_is_not_rendered_twice() {
        let lines = render(
            "| Tool | Use |\n| --- | --- |\n| read | reads |\n| exec | runs |",
            60,
        );
        let text = plain(&lines);
        // Header + exactly one rule + two body rows.
        assert_eq!(text.len(), 4, "lines: {text:?}");
        let rules = text
            .iter()
            .filter(|line| {
                let trimmed = line.trim();
                !trimmed.is_empty() && trimmed.chars().all(|c| c == '-' || c == ' ')
            })
            .count();
        assert_eq!(rules, 1, "separator rendered {rules} times: {text:?}");
    }

    #[test]
    fn tables_without_outer_pipes_render() {
        let lines = render("Tool | Use\n--- | ---\nread | reads", 60);
        let text = plain(&lines);
        assert!(text.iter().any(|line| line.contains("Tool") && line.contains("Use")));
        assert!(text.iter().any(|line| line.contains("read") && line.contains("reads")));
    }

    #[test]
    fn inline_markup_renders_in_headings_and_table_cells() {
        let lines = render("## A **bold** `code` heading", 60);
        let text = plain(&lines);
        assert_eq!(text[0], "A bold code heading");
        assert!(lines[0]
            .spans
            .iter()
            .any(|span| span.style.add_modifier.contains(Modifier::BOLD)));

        let lines = render(
            "| **Tool** | `Use` |\n| --- | --- |\n| read | *reads* files |",
            60,
        );
        let text = plain(&lines);
        assert!(text.iter().any(|line| line.contains("Tool") && line.contains("Use") && !line.contains('*')));
        assert!(text.iter().any(|line| line.contains("read") && line.contains("reads files")));
    }

    #[test]
    fn wraps_long_paragraphs() {
        let lines = render("alpha beta gamma delta epsilon zeta eta theta", 12);
        assert!(lines.len() > 1);
        assert!(lines
            .iter()
            .all(|line| line.width() <= 12));
    }
}
