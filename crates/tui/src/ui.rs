use std::path::Path;

use ratatui::{
    layout::{Alignment, Constraint, Direction, Flex, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{
        block::Padding, Block, BorderType, Borders, Clear, Paragraph, Scrollbar,
        ScrollbarOrientation, ScrollbarState, Wrap,
    },
    Frame,
};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::{
    app::{
        approval_preview, broker_filter, effort_color, git_modal_line_count, model_filter,
        catalogue_filter, profile_rows, ProfileRow, provider_filter, session_filter, App, ClickAction, ClickTarget, FooterTone, ModelModal,
        McpModal, Overlay, SessionTransfer,
        PRODUCT_NAME, PROVIDER_DESCRIPTIONS, SHORTCUTS, SLASH_COMMANDS, ThinkingEffortRow, ACCENT,
        OUR_TEXT, USER_BOX_BG, USER_BOX_BORDER, USER_BOX_TEXT,
    },
    input::InputEditor,
    providers::{unix_now_secs, Connection, ProviderKind, GONKA_BROKERS},
};

// The UI paints no background of its own, so text follows the terminal theme;
// only accents carry fixed colors.
const DIM: Color = Color::Rgb(110, 115, 141);
const TEXT: Color = Color::Reset;
const BLUE: Color = Color::White;
const LIGHT_BLUE: Color = Color::White;
const YELLOW: Color = Color::Gray;
const RED: Color = Color::White;

/// Chunky geometric P drawn from half blocks, one string per terminal row.
const LOGO: [&str; 6] = [
    "████████",
    "██▀▀▀▀▀▀",
    "██  ▄▄▄▄",
    "██  ██ ██",
    "██▄▄██ ██",
    "▀▀▀▀▀▀▀▀",
];

const TIPS: [&str; 4] = [
    "Use AGENTS.md files to customize interactions",
    "/help for more information",
    "Ask coding questions, edit code or run commands",
    "Be specific for the best results",
];

const CTX_BAR_CELLS: usize = 10;

pub fn draw(frame: &mut Frame<'_>, app: &mut App) {
    app.click_targets.clear();
    app.inspector_persistent = false;
    app.inspector_area = Rect::default();
    app.modal_area = Rect::default();
    let area = frame.area();
    if area.width < 12 || area.height < 8 {
        return;
    }

    let compact = area.height < 16;
    // Prompt text wraps at the same width render_input/render_input_boxed
    // reserve for it, so long drafts grow the composer instead of scrolling
    // off the right edge.
    let input_text_width = if compact {
        area.width.saturating_sub(2)
    } else {
        area.width.saturating_sub(4)
    }
    .max(1) as usize;
    let input_lines = app
        .input_visual_line_count(input_text_width)
        .clamp(1, if compact { 3 } else { 6 }) as u16;
    // The composer is framed like the user message box: one border row above
    // and one below, unless the terminal is too short for the extra rows.
    let input_height = if compact { input_lines } else { input_lines + 2 };
    let footer = app.footer_status();
    let approval = app.pending_approval.clone();
    let question = app.pending_question.clone();
    let approval_height = approval
        .as_ref()
        .map(|request| approval_panel_height(request, app, area.height))
        .unwrap_or(0);
    let question_height = question
        .as_ref()
        .map(|request| question_panel_height(request, app, area))
        .unwrap_or(0);
    let todo_max = if compact { 3 } else { 6 };
    let todo_panel_height = if app.todos_open && !app.todo_lines.is_empty() {
        let shown = app.todo_lines.len().min(todo_max);
        (shown + usize::from(app.todo_lines.len() > todo_max)) as u16
    } else {
        0
    };
    let mut constraints = vec![Constraint::Length(if compact { 1 } else { 6 })];
    constraints.push(Constraint::Min(1)); // transcript
    if !compact {
        constraints.push(Constraint::Length(1)); // "? for shortcuts"
    }
    if approval.is_some() {
        constraints.push(Constraint::Length(approval_height)); // inline approval
    }
    if question.is_some() {
        constraints.push(Constraint::Length(question_height)); // inline question
    }
    if todo_panel_height > 0 {
        constraints.push(Constraint::Length(todo_panel_height)); // pinned todos
    }
    constraints.push(Constraint::Length(1)); // rule above the composer
    constraints.push(Constraint::Length(1)); // permission mode + status
    constraints.push(Constraint::Length(input_height)); // message input
    if footer.is_some() {
        constraints.push(Constraint::Length(1)); // transient status below the composer
    }
    constraints.push(Constraint::Length(1)); // rule below the composer
    constraints.push(Constraint::Length(1)); // model · ctx · directory
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(area);

    let mut index = 0;
    if compact {
        render_header_compact(frame, chunks[index], app);
    } else {
        render_header(frame, chunks[index], app);
    }
    index += 1;
    let transcript = if compact {
        chunks[index]
    } else {
        // Leave one blank row between the header and the first transcript line.
        let rect = chunks[index];
        Rect { y: rect.y + 1, height: rect.height.saturating_sub(1), ..rect }
    };
    index += 1;
    render_chat(frame, transcript, app);
    if !compact {
        render_shortcut_hint(frame, chunks[index], app);
        index += 1;
    }
    if let Some(request) = approval.as_ref() {
        render_approval_inline(frame, chunks[index], request, app);
        index += 1;
    }
    if let Some(request) = question.as_ref() {
        render_question_inline(frame, chunks[index], request, app);
        index += 1;
    }
    if todo_panel_height > 0 {
        render_todos_panel(frame, chunks[index], app, todo_max);
        index += 1;
    }
    render_rule(frame, chunks[index]);
    index += 1;
    render_status_row(frame, chunks[index], app);
    index += 1;
    let input_area = chunks[index];
    if compact {
        render_input(frame, input_area, app);
    } else {
        render_input_boxed(frame, input_area, app);
    }
    index += 1;
    if let Some(status) = footer {
        render_footer(frame, chunks[index], &status);
        index += 1;
    }
    render_rule(frame, chunks[index]);
    index += 1;
    render_context_row(frame, chunks[index], app);

    if app.overlay.is_some() {
        dim_backdrop(frame);
    }
    if app.pending_question.is_none() && app.slash_menu_visible() {
        render_slash_menu(frame, input_area, app);
    } else if app.pending_question.is_none() && app.mention_menu_visible() {
        render_mention_menu(frame, input_area, app);
    }
    if app.overlay.is_some() {
        render_overlay(frame, area, app);
    }
}

/// Dims everything behind a modal without repainting the background.
fn dim_backdrop(frame: &mut Frame<'_>) {
    let area = frame.area();
    frame.buffer_mut().set_style(
        area,
        Style::default().fg(DIM).add_modifier(Modifier::DIM),
    );
}

fn render_header(frame: &mut Frame<'_>, area: Rect, app: &App) {
    let logo_width = 8.min(area.width);
    let logo_lines: Vec<Line<'_>> = LOGO
        .iter()
        .map(|row| {
            Line::from(Span::styled(
                *row,
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
            ))
        })
        .collect();
    frame.render_widget(Paragraph::new(logo_lines), Rect { width: logo_width, ..area });

    let title_x = area.x + (logo_width + 2).min(area.width);
    // The rounded tips box sits right of the branding block; when it is
    // visible the branding text stops short of its border.
    let box_x = 35.min(area.width.saturating_sub(1));
    let box_width = area.width.saturating_sub(box_x + 2).min(54);
    let box_visible = area.width >= 56 && box_width >= 24;
    let title_width = if box_visible {
        box_x.saturating_sub(title_x + 1)
    } else {
        area.right().saturating_sub(title_x)
    };
    if title_width > 4 {
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled(
                    format!("{PRODUCT_NAME} CLI"),
                    Style::default().fg(OUR_TEXT).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!(" v{}", env!("CARGO_PKG_VERSION")),
                    Style::default().fg(DIM),
                ),
            ])),
            Rect { x: title_x, y: area.y + 1, width: title_width, height: 1, ..area },
        );
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled("Signed in", Style::default().fg(TEXT).add_modifier(Modifier::BOLD)),
                Span::styled(
                    format!(
                        "  {}",
                        app.session_title.as_deref().unwrap_or("Local Session")
                    ),
                    Style::default().fg(DIM),
                ),
            ])),
            Rect { x: title_x, y: area.y + 2, width: title_width, height: 1, ..area },
        );
    }

    if box_visible {
        let rect = Rect {
            x: area.x + box_x,
            y: area.y,
            width: box_width,
            height: area.height.min(6),
        };
        let block = Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(DIM))
            .title(" Tips for getting started ")
            .title_style(Style::default().fg(ACCENT).add_modifier(Modifier::BOLD))
            .padding(Padding::horizontal(1));
        let inner = block.inner(rect);
        frame.render_widget(block, rect);
        let lines: Vec<Line<'_>> = TIPS
            .iter()
            .enumerate()
            .map(|(index, tip)| {
                Line::from(vec![
                    Span::styled(format!("{}. ", index + 1), Style::default().fg(DIM)),
                    Span::styled(*tip, Style::default().fg(TEXT)),
                ])
            })
            .collect();
        frame.render_widget(Paragraph::new(lines), inner);
    }
}

fn render_header_compact(frame: &mut Frame<'_>, area: Rect, app: &App) {
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled("▌", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
            Span::styled(
                format!(" {PRODUCT_NAME} CLI v{}", env!("CARGO_PKG_VERSION")),
                Style::default().fg(OUR_TEXT).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "  ·  {}",
                    app.session_title.as_deref().unwrap_or("Local Session")
                ),
                Style::default().fg(DIM),
            ),
        ])),
        area,
    );
}

fn render_shortcut_hint(frame: &mut Frame<'_>, area: Rect, app: &mut App) {
    let text = "? for shortcuts";
    let width = text.width().min(area.width as usize) as u16;
    let rect = Rect { x: area.right().saturating_sub(width), width, ..area };
    frame.render_widget(
        Paragraph::new(Span::styled(text, Style::default().fg(DIM)))
            .alignment(Alignment::Right),
        rect,
    );
    app.click_targets.push(ClickTarget { rect, action: ClickAction::OpenShortcuts });
}

fn render_rule(frame: &mut Frame<'_>, area: Rect) {
    frame.render_widget(
        Paragraph::new(Span::styled(
            "─".repeat(area.width as usize),
            Style::default().fg(DIM),
        )),
        area,
    );
}

fn render_status_row(frame: &mut Frame<'_>, area: Rect, app: &App) {
    let left = app.permission_hint();
    let left_width = left.width().min(area.width as usize) as u16;
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(
                app.permission_mode_text(),
                Style::default()
                    .fg(app.permission_color())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(app.permission_hint_tail(), Style::default().fg(DIM)),
        ])),
        Rect { width: left_width, ..area },
    );
    let right = app.status_text();
    let right_width = right.width().min(area.width as usize) as u16;
    if left_width + right_width + 1 <= area.width {
        frame.render_widget(
            Paragraph::new(Span::styled(right, Style::default().fg(DIM)))
                .alignment(Alignment::Right),
            Rect { x: area.right().saturating_sub(right_width), width: right_width, ..area },
        );
    }
}

fn render_footer(frame: &mut Frame<'_>, area: Rect, status: &crate::app::FooterStatus) {
    let color = match status.tone {
        FooterTone::Info => DIM,
        FooterTone::Working => ACCENT,
        FooterTone::Success => Color::Rgb(166, 227, 161),
        FooterTone::Error => Color::Rgb(243, 139, 168),
    };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            status.text.as_str(),
            Style::default().fg(color),
        ))),
        area,
    );
}

fn render_input(frame: &mut Frame<'_>, area: Rect, app: &mut App) {
    if area.width < 4 || area.height == 0 {
        return;
    }
    let prompt_width = 2;
    frame.render_widget(
        Paragraph::new(Span::styled("> ", Style::default().fg(TEXT))),
        Rect { width: prompt_width, ..area },
    );
    let text_area = Rect {
        x: area.x + prompt_width,
        width: area.width.saturating_sub(prompt_width),
        ..area
    };
    if app.input.is_empty() {
        // "> █ Type your message or @path/to/file": the cursor sits right
        // before the placeholder.
        frame.render_widget(
            Paragraph::new(Span::styled(
                "Type your message or @path/to/file",
                Style::default().fg(DIM),
            )),
            Rect { x: text_area.x + 1, width: text_area.width.saturating_sub(1), ..area },
        );
        if app.overlay.is_none() && app.pending_approval.is_none() && app.pending_question.is_none() {
            frame.set_cursor_position((text_area.x, text_area.y));
        }
        return;
    }
    let viewport = app.input.viewport(area.height as usize, text_area.width as usize);
    frame.render_widget(
        Paragraph::new(viewport.lines.join("\n")).style(Style::default().fg(TEXT)),
        text_area,
    );
    if app.overlay.is_none() && app.pending_approval.is_none() {
        frame.set_cursor_position((text_area.x + viewport.cursor.0, text_area.y + viewport.cursor.1));
    }
}

fn render_input_boxed(frame: &mut Frame<'_>, area: Rect, app: &mut App) {
    if area.width < 6 || area.height < 3 {
        render_input(frame, area, app);
        return;
    }
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(if app.busy { ACCENT } else { USER_BOX_BORDER }))
        .style(Style::default().bg(USER_BOX_BG));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width < 4 || inner.height == 0 {
        return;
    }
    let prompt_width = 2;
    let text_style = Style::default().fg(USER_BOX_TEXT).bg(USER_BOX_BG);
    frame.render_widget(
        Paragraph::new(Span::styled("> ", text_style)),
        Rect { width: prompt_width.min(inner.width), ..inner },
    );
    let text_area = Rect {
        x: inner.x + prompt_width,
        y: inner.y,
        width: inner.width.saturating_sub(prompt_width),
        height: inner.height,
    };
    if app.input.is_empty() {
        frame.render_widget(
            Paragraph::new(Span::styled(
                "Type your message or @path/to/file",
                Style::default().fg(DIM).bg(USER_BOX_BG),
            )),
            Rect {
                x: text_area.x + 1,
                width: text_area.width.saturating_sub(1),
                ..text_area
            },
        );
        if app.overlay.is_none() && app.pending_approval.is_none() && app.pending_question.is_none() {
            frame.set_cursor_position((text_area.x, text_area.y));
        }
        return;
    }
    let viewport = app.input.viewport(inner.height as usize, text_area.width as usize);
    frame.render_widget(
        Paragraph::new(viewport.lines.join("\n")).style(text_style),
        text_area,
    );
    if app.overlay.is_none() && app.pending_approval.is_none() {
        frame.set_cursor_position((text_area.x + viewport.cursor.0, text_area.y + viewport.cursor.1));
    }
}

fn render_todos_panel(frame: &mut Frame<'_>, area: Rect, app: &App, max_shown: usize) {
    let shown = app.todo_lines.len().min(max_shown);
    let mut lines: Vec<Line<'_>> = Vec::new();
    for line in app.todo_lines.iter().take(shown) {
        let (marker, text) = if let Some(rest) = line.strip_prefix("[x] ") {
            ("[x]", rest)
        } else if let Some(rest) = line.strip_prefix("[~] ") {
            ("[~]", rest)
        } else if let Some(rest) = line.strip_prefix("[ ] ") {
            ("[ ]", rest)
        } else {
            ("", line.as_str())
        };
        let (marker_style, text_style) = if marker == "[x]" {
            (Style::default().fg(DIM), Style::default().fg(DIM))
        } else if marker == "[~]" {
            (
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
            )
        } else {
            (Style::default().fg(DIM), Style::default().fg(TEXT))
        };
        let mut spans = Vec::new();
        if !marker.is_empty() {
            spans.push(Span::styled(format!("{marker} "), marker_style));
        }
        spans.push(Span::styled(text.to_string(), text_style));
        lines.push(Line::from(spans));
    }
    if app.todo_lines.len() > shown {
        lines.push(Line::from(Span::styled(
            format!("  +{} more", app.todo_lines.len() - shown),
            Style::default().fg(DIM),
        )));
    }
    frame.render_widget(Paragraph::new(lines), area);
}

fn render_context_row(frame: &mut Frame<'_>, area: Rect, app: &mut App) {
    let dir = short_dir(&app.workspace, (area.width / 3).max(8) as usize);
    let percent = app.context_percent();
    let filled = percent as usize * CTX_BAR_CELLS / 100;
    let bar = format!(
        "{}{}",
        "▓".repeat(filled),
        "░".repeat(CTX_BAR_CELLS - filled)
    );
    let mut spans = vec![
        Span::styled(
            app.model.clone(),
            Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" • {}", app.effort_label()),
            Style::default()
                .fg(app.effort_color())
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("  ·  ctx ", Style::default().fg(DIM)),
        Span::styled(bar, Style::default().fg(DIM)),
        Span::styled(format!(" {percent}%"), Style::default().fg(DIM)),
    ];
    let mut hint_rect: Option<Rect> = None;
    if !app.todo_lines.is_empty() {
        let hint = " · Ctrl+O todos";
        let start_width: usize = spans.iter().map(|span| span.content.as_ref().width()).sum();
        let start_x = area.x.saturating_add(start_width.min(u16::MAX as usize) as u16);
        if start_x < area.right() {
            hint_rect = Some(Rect {
                x: start_x,
                y: area.y,
                width: (hint.width() as u16).min(area.right() - start_x),
                height: 1,
            });
        }
        spans.push(Span::styled(hint, Style::default().fg(DIM)));
    }
    spans.push(Span::styled(" · ", Style::default().fg(DIM)));
    spans.push(Span::styled(dir, Style::default().fg(DIM)));
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
    if let Some(rect) = hint_rect {
        app.click_targets.push(ClickTarget { rect, action: ClickAction::ToggleTodos });
    }
}

fn render_chat(frame: &mut Frame<'_>, area: Rect, app: &mut App) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let text_width = area.width.saturating_sub(1).max(1);
    app.chat_width = text_width;
    app.chat_viewport = area.height;
    let viewport = app.render_chat_viewport(text_width);
    frame.render_widget(
        Paragraph::new(viewport.chat.lines),
        Rect { width: text_width, ..area },
    );
    for block in viewport.chat.blocks {
        app.click_targets.push(ClickTarget {
            rect: Rect {
                x: area.x,
                y: area.y + block.start as u16,
                width: text_width,
                height: (block.end - block.start) as u16,
            },
            action: ClickAction::ToggleBlock(block.id),
        });
    }
    if let Some((maximum, position)) = viewport.scrollbar {
        let mut state = ScrollbarState::new(maximum).position(position);
        frame.render_stateful_widget(
            Scrollbar::new(ScrollbarOrientation::VerticalRight)
                .begin_symbol(None)
                .end_symbol(None)
                .track_style(Style::default().fg(DIM))
                .thumb_style(Style::default().fg(Color::Gray)),
            Rect { x: area.right().saturating_sub(1), width: 1, ..area },
            &mut state,
        );
    }
}

fn render_slash_menu(frame: &mut Frame<'_>, input_area: Rect, app: &mut App) {
    use gonka_core::ThinkingEffort;

    // One menu, two modes: slash commands while typing `/cmd`, and effort
    // values while typing `/effort <prefix>` (advertised efforts included,
    // each in its picker color).
    let mut items: Vec<(String, String, Color, ClickAction)> = Vec::new();
    if app.effort_argument_query().is_some() {
        for (index, row) in app.effort_suggestions().into_iter().enumerate() {
            let custom = matches!(row.effort, Some(ThinkingEffort::Custom(_)));
            let color = if row.advertised || custom {
                effort_color(&row.effort)
            } else {
                DIM
            };
            let value = row
                .effort
                .as_ref()
                .map_or("auto", |effort| effort.as_str())
                .to_string();
            items.push((
                value,
                row.description,
                color,
                ClickAction::EffortSuggestion(index),
            ));
        }
    } else {
        for command in app.slash_matches() {
            let description = SLASH_COMMANDS
                .iter()
                .find(|(name, _)| *name == command)
                .map(|(_, description)| *description)
                .unwrap_or("")
                .to_string();
            items.push((
                command.to_string(),
                description,
                TEXT,
                ClickAction::Command(command),
            ));
        }
    }
    if items.is_empty() {
        return;
    }
    // The menu opens above the composer. Cap its height and window the rows
    // around the selection (with a "more" indicator) instead of letting a
    // long match list cover the transcript.
    const MAX_SLASH_ROWS: usize = 6;
    let truncated = items.len() > MAX_SLASH_ROWS;
    let data_rows = if truncated { MAX_SLASH_ROWS - 1 } else { items.len() };
    let height = (data_rows as u16 + if truncated { 1 } else { 0 } + 1).min(input_area.y);
    if height < 2 {
        return;
    }
    let width = input_area.width.min(96);
    if width < 10 {
        return;
    }
    let menu_area = Rect { x: input_area.x, y: input_area.y.saturating_sub(height), width, height };
    app.modal_area = menu_area;
    frame.render_widget(Clear, menu_area);
    let block = Block::default()
        .borders(Borders::TOP)
        .border_style(Style::default().fg(ACCENT))
        .padding(Padding::new(1, 1, 0, 0));
    let inner = block.inner(menu_area);
    frame.render_widget(block, menu_area);
    let selected = app.slash_selected();
    let start = selected
        .saturating_sub(data_rows / 2)
        .min(items.len().saturating_sub(data_rows));
    let label_width = items
        .iter()
        .map(|(text, _, _, _)| text.chars().count())
        .max()
        .unwrap_or(12)
        .clamp(12, 20);
    // Narrow terminals keep the values and drop the descriptions instead of
    // clipping them mid-word.
    let show_descriptions = inner.width >= 56;
    let mut lines: Vec<Line<'_>> = items
        .iter()
        .enumerate()
        .skip(start)
        .take(data_rows.max(1))
        .map(|(index, (text, description, color, _))| {
            let selected = index == selected;
            let mut spans = vec![
                Span::styled(if selected { "› " } else { "  " }, Style::default().fg(ACCENT)),
                Span::styled(
                    format!("{text:<width$}", width = label_width),
                    Style::default()
                        .fg(if selected && *color == TEXT { ACCENT } else { *color })
                        .add_modifier(if selected {
                            Modifier::BOLD | Modifier::UNDERLINED
                        } else {
                            Modifier::BOLD
                        }),
                ),
            ];
            if show_descriptions {
                spans.push(Span::styled(description.as_str(), Style::default().fg(DIM)));
            }
            Line::from(spans)
        })
        .collect();
    if truncated {
        let above = start;
        let below = items.len().saturating_sub(start + data_rows);
        let hint = if above > 0 && below > 0 {
            format!("  ↑ {above} above · ↓ {below} more · {}/{}", selected + 1, items.len())
        } else if below > 0 {
            format!("  ↓ {below} more · {}/{}", selected + 1, items.len())
        } else {
            format!("  ↑ {above} above · {}/{}", selected + 1, items.len())
        };
        lines.push(Line::from(Span::styled(hint, Style::default().fg(DIM))));
    }
    frame.render_widget(Paragraph::new(lines), inner);
    for (offset, item) in items.iter().skip(start).take(data_rows.max(1)).enumerate() {
        app.click_targets.push(ClickTarget {
            rect: Rect { x: inner.x, y: inner.y + offset as u16, width: inner.width, height: 1 },
            action: item.3.clone(),
        });
    }
}

fn render_mention_menu(frame: &mut Frame<'_>, input_area: Rect, app: &mut App) {
    let matches = app.mention_matches();
    if matches.is_empty() {
        return;
    }
    const MAX_MENTION_ROWS: usize = 6;
    let truncated = matches.len() > MAX_MENTION_ROWS;
    let data_rows = if truncated { MAX_MENTION_ROWS - 1 } else { matches.len() };
    let height = (data_rows as u16 + if truncated { 1 } else { 0 } + 1).min(input_area.y);
    if height < 2 {
        return;
    }
    let width = input_area.width.min(96);
    if width < 10 {
        return;
    }
    let menu_area = Rect { x: input_area.x, y: input_area.y.saturating_sub(height), width, height };
    app.modal_area = menu_area;
    frame.render_widget(Clear, menu_area);
    let block = Block::default()
        .borders(Borders::TOP)
        .border_style(Style::default().fg(ACCENT))
        .padding(Padding::new(1, 1, 0, 0));
    let inner = block.inner(menu_area);
    frame.render_widget(block, menu_area);
    let selected = app.mention_selected_clamped(matches.len());
    let start = selected
        .saturating_sub(data_rows / 2)
        .min(matches.len().saturating_sub(data_rows));
    let mut lines: Vec<Line<'_>> = matches
        .iter()
        .enumerate()
        .skip(start)
        .take(data_rows.max(1))
        .map(|(index, path)| {
            let active = index == selected;
            Line::from(vec![
                Span::styled(if active { "› " } else { "  " }, Style::default().fg(ACCENT)),
                Span::styled(
                    format!("@{path}"),
                    Style::default()
                        .fg(if active { ACCENT } else { TEXT })
                        .add_modifier(if active { Modifier::BOLD } else { Modifier::empty() }),
                ),
            ])
        })
        .collect();
    if truncated {
        let above = start;
        let below = matches.len().saturating_sub(start + data_rows);
        let hint = if above > 0 && below > 0 {
            format!("  ↑ {above} above · ↓ {below} more · {}/{}", selected + 1, matches.len())
        } else if below > 0 {
            format!("  ↓ {below} more · {}/{}", selected + 1, matches.len())
        } else {
            format!("  ↑ {above} above · {}/{}", selected + 1, matches.len())
        };
        lines.push(Line::from(Span::styled(hint, Style::default().fg(DIM))));
    }
    frame.render_widget(Paragraph::new(lines), inner);
    for offset in 0..data_rows.min(matches.len().saturating_sub(start)) {
        app.click_targets.push(ClickTarget {
            rect: Rect { x: inner.x, y: inner.y + offset as u16, width: inner.width, height: 1 },
            action: ClickAction::Mention(start + offset),
        });
    }
}

fn render_overlay(frame: &mut Frame<'_>, area: Rect, app: &mut App) {
    let overlay = app.overlay.clone();
    let model_picker = matches!(overlay, Some(Overlay::Models(ModelModal::Models { manual: false, .. })))
        || matches!(overlay, Some(Overlay::Models(ModelModal::Catalogue { .. })));
    let modal = if model_picker {
        Rect { x: area.x + 1, y: area.y + 1, width: area.width.saturating_sub(2), height: area.height.saturating_sub(2) }
    } else {
        let percent_x = match overlay.as_ref() {
            Some(Overlay::Sessions(_))
            | Some(Overlay::Mcp(_))
            | Some(Overlay::Git(_))
            | Some(Overlay::Checkpoints(_)) => 92,
            // Narrow terminals get a wider thinking picker instead of
            // clipping descriptions inside a 76% box.
            Some(Overlay::Thinking(_)) if area.width < 70 => 92,
            Some(Overlay::Models(_)) => 88,
            _ => 76,
        };
        // Each modal sizes to its content (title + body + footer) instead of a
        // fixed tiny box, then `centered_rect` clamps it to the terminal with a
        // small margin so large content is never squeezed into a small modal.
        let inner_lines = match overlay.as_ref() {
            Some(Overlay::Mcp(modal)) => (modal.rows.len().min(12) as u16 + 4).max(7),
            Some(Overlay::Models(ModelModal::Providers { .. })) => {
                1 + 1 + 1 + 5 + ProviderKind::ALL.len() as u16 + 1
            }
            Some(Overlay::Models(ModelModal::Brokers { .. })) => {
                1 + 2 + 1 + GONKA_BROKERS.len() as u16 + 1
            }
            Some(Overlay::Models(ModelModal::Profiles { profiles, .. })) => {
                1 + 1 + 1 + 5 + (profiles.len() as u16 + 2) + 1
            }
            Some(Overlay::Models(ModelModal::ProviderName { .. }))
            | Some(Overlay::Models(ModelModal::BaseUrl { .. }))
            | Some(Overlay::Models(ModelModal::Models { manual: true, .. })) => 1 + 1 + 3 + 1 + 1,
            Some(Overlay::Models(ModelModal::ApiKey { .. })) => 1 + 1 + 3 + 1 + 1 + 1,
            Some(Overlay::Models(ModelModal::Loading { .. })) => 2,
            Some(Overlay::Models(ModelModal::Models { manual: false, .. })) => 5,
            Some(Overlay::Models(ModelModal::Catalogue { .. })) => 5,
            Some(Overlay::Sessions(modal)) => 1 + 1 + modal.entries.len().max(1) as u16 * 2 + 1,
            Some(Overlay::Git(modal)) => 1 + git_modal_line_count(modal) as u16 + 1,
            Some(Overlay::Checkpoints(modal)) => {
                1 + modal.entries.len().max(1) as u16 * 2 + 1
            }
            Some(Overlay::Thinking(modal)) => 1 + modal.rows.len().max(1) as u16 + 1,
            Some(Overlay::Shortcuts) => 1 + SHORTCUTS.len() as u16 + 1,
            Some(Overlay::Welcome(_)) => 1 + 1 + 2 + 1 + 3 + 1,
            Some(Overlay::Inspector) => 1 + app.render_inspector(60).len().max(1) as u16 + 1,
            None => 5,
        };
        // +3 for the top border and the vertical padding inside the modal block.
        centered_rect(area, percent_x, inner_lines + 3)
    };
    app.modal_area = modal;
    frame.render_widget(Clear, modal);
    let block = Block::default()
        .borders(Borders::TOP)
        .border_style(Style::default().fg(ACCENT))
        .padding(Padding::new(2, 2, 1, 1));
    let inner = block.inner(modal);
    frame.render_widget(block, modal);

    match overlay.as_ref() {
        Some(Overlay::Mcp(modal)) => render_mcp(frame, inner, app, modal),
        Some(Overlay::Models(ModelModal::Models { manual: false, .. })) => {
            if let Some(overlay) = overlay.as_ref() {
                render_model_picker(frame, inner, app, overlay);
            }
        }
        Some(Overlay::Models(ModelModal::Profiles { profiles, selected, query })) => {
            render_profiles_picker(frame, inner, app, profiles, *selected, query.as_deref())
        }
        Some(Overlay::Models(ModelModal::Catalogue { .. })) => {
            if let Some(overlay) = overlay.as_ref() {
                render_catalogue_picker(frame, inner, app, overlay);
            }
        }
        Some(Overlay::Models(ModelModal::Providers { selected, query })) => {
            render_provider_picker(frame, inner, app, *selected, query.as_deref())
        }
        Some(Overlay::Models(ModelModal::Brokers { selected, query })) => {
            render_broker_picker(frame, inner, app, *selected, query.as_deref())
        }
        Some(Overlay::Models(ModelModal::ProviderName { kind, input })) => {
            render_form(frame, inner, &format!("{} provider name", kind.label()), input, false, None);
        }
        Some(Overlay::Models(ModelModal::BaseUrl { name, input, .. })) => {
            render_form(frame, inner, &format!("{name} base URL"), input, false, None);
        }
        Some(Overlay::Models(ModelModal::ApiKey { name, base_url, input, error, .. })) => {
            render_form(frame, inner, &format!("{name} API key"), input, true, error.as_deref());
            if inner.height > 3 {
                frame.render_widget(
                    Paragraph::new(format!("Base URL: {base_url}")).style(Style::default().fg(DIM)),
                    Rect { y: inner.bottom().saturating_sub(1), height: 1, ..inner },
                );
            }
        }
        Some(Overlay::Models(ModelModal::Loading { connection })) => {
            render_title(frame, inner, "Select Model");
            frame.render_widget(
                Paragraph::new(format!("Fetching {} models {}", connection.name, app.spinner()))
                    .style(Style::default().fg(DIM))
                    .alignment(Alignment::Center),
                inner,
            );
        }
        Some(Overlay::Models(ModelModal::Models { manual: true, manual_input, error, .. })) => {
            render_form(frame, inner, "Custom model", manual_input, false, error.as_deref());
        }
        Some(Overlay::Sessions(modal)) => render_sessions(frame, inner, app, modal),
        Some(Overlay::Git(modal)) => render_git(frame, inner, modal),
        Some(Overlay::Checkpoints(modal)) => render_checkpoints(frame, inner, app, modal),
        Some(Overlay::Thinking(modal)) => render_thinking(frame, inner, app, modal.selected),
        Some(Overlay::Shortcuts) => render_shortcuts(frame, inner),
        Some(Overlay::Welcome(modal)) => render_welcome(frame, inner, app, modal.selected),
        Some(Overlay::Inspector) => render_inspector(frame, inner, app),
        None => {}
    }
}

fn render_mcp(frame: &mut Frame<'_>, area: Rect, app: &mut App, modal: &McpModal) {
    if let Some(input) = &modal.input {
        render_form(frame, area, "Add MCP server · Streamable HTTP URL", input, false, None);
        return;
    }
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(1), Constraint::Length(1), Constraint::Length(1)])
        .split(area);
    render_title(frame, chunks[0], "MCP Connections");
    let list = chunks[1];
    let visible = usize::from(list.height);
    let start = (modal.selected + 1).saturating_sub(visible);
    for index in (start..=modal.rows.len()).take(visible) {
        let row = Rect { y: list.y + (index - start) as u16, height: 1, ..list };
        let selected = index == modal.selected;
        let label = if index == 0 {
            "+ Add".to_string()
        } else {
            let server = &modal.rows[index - 1];
            format!("{} · {}", server.status, server.url)
        };
        let label = label.chars().map(|c| if c.is_control() { ' ' } else { c }).collect::<String>();
        let style = if selected { Style::default().fg(OUR_TEXT).add_modifier(Modifier::BOLD) } else { Style::default().fg(TEXT) };
        frame.render_widget(Paragraph::new(format!("{} {label}", if selected { "›" } else { " " })).style(style), row);
        app.click_targets.push(ClickTarget { rect: row, action: ClickAction::McpRow(index) });
    }
    let link = modal.selected.checked_sub(1).and_then(|index| modal.rows.get(index)).and_then(|row| row.login_url.as_deref());
    if let Some(link) = link {
        frame.render_widget(Paragraph::new(link).style(Style::default().fg(DIM)), chunks[2]);
    }
    render_footer_line(frame, chunks[3], if link.is_some() {
        "Enter open browser · c copy sign-in link · Esc close"
    } else {
        "↑/↓ select · Enter add or connect · Esc close"
    });
}

fn render_shortcuts(frame: &mut Frame<'_>, area: Rect) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(1), Constraint::Length(1)])
        .split(area);
    render_title(frame, chunks[0], "? Shortcuts");
    let lines: Vec<Line<'_>> = SHORTCUTS
        .iter()
        .map(|(key, description)| {
            Line::from(vec![
                Span::styled(
                    format!("{key:<12}"),
                    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                ),
                Span::styled("  ", Style::default().fg(DIM)),
                Span::styled(*description, Style::default().fg(TEXT)),
            ])
        })
        .collect();
    frame.render_widget(Paragraph::new(lines), chunks[1]);
    render_footer_line(frame, chunks[2], "Esc close");
}

fn render_profiles_picker(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &mut App,
    profiles: &[Connection],
    selected: usize,
    query: Option<&str>,
) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(5),
            Constraint::Min(1),
            Constraint::Length(1),
        ])
        .split(area);
    render_title(frame, chunks[0], "Select Model");
    render_tabs(frame, chunks[1], &["Connected", "Available", "Custom"], 0);
    render_search_line(frame, chunks[2], query, "press / then type to filter profiles");
    render_overview(frame, chunks[3], app);
    let rows = profile_rows(profiles, query);
    let lines: Vec<Line<'_>> = rows
        .iter()
        .enumerate()
        .map(|(position, row)| {
            let active = position == selected;
            let marker = Span::styled(if active { "› " } else { "  " }, Style::default().fg(ACCENT));
            let bold = |text: String| {
                Span::styled(
                    text,
                    Style::default()
                        .fg(if active { ACCENT } else { TEXT })
                        .add_modifier(Modifier::BOLD),
                )
            };
            match row {
                ProfileRow::Profile(index) => {
                    let profile = &profiles[*index];
                    let mut spans = vec![
                        marker,
                        bold(format!("{:<22}", profile.name)),
                        Span::styled(
                            format!("{} · {}", profile.model, profile.base_url),
                            Style::default().fg(DIM),
                        ),
                    ];
                    if profile.name == app.provider && profile.model == app.model {
                        spans.push(Span::styled(" current", Style::default().fg(ACCENT)));
                    }
                    Line::from(spans)
                }
                ProfileRow::Catalogue => Line::from(vec![
                    marker,
                    bold("Browse catalogue".to_string()),
                    Span::styled("models across your saved brokers", Style::default().fg(DIM)),
                ]),
                ProfileRow::NewProvider => Line::from(vec![
                    marker,
                    bold("+ Connect a new provider".to_string()),
                    Span::styled("add another broker or provider", Style::default().fg(DIM)),
                ]),
            }
        })
        .collect();
    frame.render_widget(Paragraph::new(lines), chunks[4]);
    push_list_targets(app, chunks[4], 0, rows.len(), ClickAction::Profile);
    let footer = if query.is_some() {
        "type to filter · ↑/↓ select · Enter continue · Esc clear search"
    } else {
        "↑/↓ select · Enter continue · / search · d delete profile · Esc close"
    };
    render_footer_line(frame, chunks[5], footer);
}

fn render_catalogue_picker(frame: &mut Frame<'_>, area: Rect, app: &mut App, overlay: &Overlay) {
    let Overlay::Models(ModelModal::Catalogue { entries, selected, query, loading, error, brokers }) = overlay else {
        return;
    };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(1), Constraint::Min(1), Constraint::Length(1)])
        .split(area);
    let filtered = catalogue_filter(entries, query.as_deref());
    render_title(
        frame,
        chunks[0],
        &if *loading {
            format!("Model Catalogue — fetching from {brokers} broker(s)")
        } else {
            format!(
                "Model Catalogue — {} of {} models · {brokers} broker(s)",
                filtered.len(),
                entries.len()
            )
        },
    );
    render_search_line(frame, chunks[1], query.as_deref(), "press / then type to filter models");
    if *loading {
        frame.render_widget(
            Paragraph::new(format!("Fetching models from your brokers {}", app.spinner()))
                .style(Style::default().fg(DIM))
                .alignment(Alignment::Center),
            chunks[2],
        );
        render_footer_line(frame, chunks[3], "Esc back");
        return;
    }
    let list_height = chunks[2].height as usize;
    let start = (*selected)
        .saturating_sub(list_height.saturating_sub(1) / 2)
        .min(filtered.len().saturating_sub(list_height));
    let lines: Vec<Line<'_>> = if entries.is_empty() {
        vec![Line::from(Span::styled(
            "No models returned by your saved brokers yet.",
            Style::default().fg(DIM),
        ))]
    } else if filtered.is_empty() {
        vec![Line::from(Span::styled(
            format!("No models match \"{}\"", query.as_deref().unwrap_or_default()),
            Style::default().fg(DIM),
        ))]
    } else {
        filtered
            .iter()
            .enumerate()
            .skip(start)
            .take(list_height.max(1))
            .map(|(position, &index)| {
                let entry = &entries[index];
                let active = position == *selected;
                let mut spans = vec![
                    Span::styled(if active { "› " } else { "  " }, Style::default().fg(ACCENT)),
                    Span::styled(
                        entry.model.as_str(),
                        Style::default()
                            .fg(if active { ACCENT } else { TEXT })
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!(" · {}", entry.connection.name),
                        Style::default().fg(DIM),
                    ),
                ];
                if !entry.supported_efforts.is_empty() && chunks[2].width >= 56 {
                    spans.push(Span::styled(
                        format!(" · {} efforts", entry.supported_efforts.len()),
                        Style::default().fg(DIM),
                    ));
                }
                if entry.connection.name == app.provider && entry.model == app.model {
                    spans.push(Span::styled(" current", Style::default().fg(ACCENT)));
                }
                Line::from(spans)
            })
            .collect()
    };
    frame.render_widget(Paragraph::new(lines), chunks[2]);
    push_list_targets(app, chunks[2], start, filtered.len(), ClickAction::Catalogue);
    let base = if query.is_some() {
        "type to filter · ↑/↓ select · Enter connect via broker · Esc clear search"
    } else {
        "↑/↓ select · Enter connect via broker · / search · Esc back"
    };
    let footer = match error {
        Some(error) => format!("{base}  ·  {error}"),
        None => base.to_string(),
    };
    render_footer_line(frame, chunks[3], &footer);
}

fn render_provider_picker(frame: &mut Frame<'_>, area: Rect, app: &mut App, selected: usize, query: Option<&str>) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(1), Constraint::Length(1), Constraint::Length(5), Constraint::Min(1), Constraint::Length(1)])
        .split(area);
    render_title(frame, chunks[0], "Select Model");
    render_tabs(frame, chunks[1], &["Providers", "Available", "Custom"], 0);
    render_search_line(frame, chunks[2], query, "press / then type to filter");
    render_overview(frame, chunks[3], app);
    let filtered = provider_filter(query);
    let lines: Vec<Line<'_>> = if filtered.is_empty() {
        vec![Line::from(Span::styled(
            format!("No providers match \"{}\"", query.unwrap_or_default()),
            Style::default().fg(DIM),
        ))]
    } else {
        filtered
            .iter()
            .enumerate()
            .map(|(position, &index)| {
                let kind = ProviderKind::ALL[index];
                let active = position == selected;
                Line::from(vec![
                    Span::styled(if active { "› " } else { "  " }, Style::default().fg(ACCENT)),
                    Span::styled(
                        format!("{:<22}", kind.label()),
                        Style::default()
                            .fg(if active { ACCENT } else { TEXT })
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(PROVIDER_DESCRIPTIONS[index], Style::default().fg(DIM)),
                ])
            })
            .collect()
    };
    frame.render_widget(Paragraph::new(lines), chunks[4]);
    push_list_targets(app, chunks[4], 0, filtered.len(), ClickAction::Provider);
    let footer = if query.is_some() {
        "type to filter · ↑/↓ select · Enter continue · Esc clear search"
    } else {
        "↑/↓ select · Enter continue · / search · d remove saved · Esc close"
    };
    render_footer_line(frame, chunks[5], footer);
}

fn render_broker_picker(frame: &mut Frame<'_>, area: Rect, app: &mut App, selected: usize, query: Option<&str>) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(2),
            Constraint::Length(1),
            Constraint::Min(1),
            Constraint::Length(1),
        ])
        .split(area);
    render_title(frame, chunks[0], "Select Model");
    frame.render_widget(
        Paragraph::new(
            "Choose a Gonka Network broker, then paste its API key. Brokers are independent operators: check their pricing and models before going live.",
        )
        .style(Style::default().fg(DIM))
        .wrap(Wrap { trim: true }),
        chunks[1],
    );
    render_search_line(frame, chunks[2], query, "press / then type to filter brokers");
    let filtered = broker_filter(query);
    let lines: Vec<Line<'_>> = if filtered.is_empty() {
        vec![Line::from(Span::styled(
            format!("No brokers match \"{}\"", query.unwrap_or_default()),
            Style::default().fg(DIM),
        ))]
    } else {
        filtered
            .iter()
            .enumerate()
            .map(|(position, &index)| {
                let broker = GONKA_BROKERS[index];
                let active = position == selected;
                Line::from(vec![
                    Span::styled(if active { "› " } else { "  " }, Style::default().fg(ACCENT)),
                    Span::styled(
                        format!("{:<18}", broker.label),
                        Style::default()
                            .fg(if active { ACCENT } else { TEXT })
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(broker.base_url, Style::default().fg(DIM)),
                ])
            })
            .collect()
    };
    frame.render_widget(Paragraph::new(lines), chunks[3]);
    push_list_targets(app, chunks[3], 0, filtered.len(), ClickAction::Broker);
    let footer = if query.is_some() {
        "type to filter · ↑/↓ select · Enter continue · Esc clear search"
    } else {
        "↑/↓ select · Enter continue · / search · Esc back"
    };
    render_footer_line(frame, chunks[4], footer);
}

fn render_model_picker(frame: &mut Frame<'_>, area: Rect, app: &mut App, overlay: &Overlay) {
    let Overlay::Models(ModelModal::Models { connection, models, selected, query, error, .. }) = overlay else {
        return;
    };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(1), Constraint::Length(5), Constraint::Length(1), Constraint::Length(1), Constraint::Min(1), Constraint::Length(1)])
        .split(area);
    render_title(frame, chunks[0], "Select Model");
    let bundled = connection.kind == ProviderKind::GonkaCode;
    if bundled {
        render_tabs(frame, chunks[1], &["Connected", "Available"], 1);
    } else {
        render_tabs(frame, chunks[1], &["Connected", "Available", "Custom"], 1);
    }
    render_overview(frame, chunks[2], app);
    let filtered = model_filter(models, query.as_deref());
    let count_label = if query.is_some() {
        format!("{} of {} models  ", filtered.len(), models.len())
    } else {
        format!("{} models  ", models.len())
    };
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(
                format!("{}  ", connection.name),
                Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
            ),
            Span::styled(count_label, Style::default().fg(DIM)),
        ])),
        chunks[3],
    );
    render_search_line(frame, chunks[4], query.as_deref(), "press / then type to filter models");

    let list_height = chunks[5].height as usize;
    let start = (*selected).saturating_sub(list_height.saturating_sub(1) / 2);
    let lines: Vec<Line<'_>> = if models.is_empty() {
        vec![Line::from(Span::styled(
            "No models detected. Press Enter to list every model, or m to enter one manually.",
            Style::default().fg(DIM),
        ))]
    } else if filtered.is_empty() {
        vec![Line::from(Span::styled(
            format!("No models match \"{}\"", query.as_deref().unwrap_or_default()),
            Style::default().fg(DIM),
        ))]
    } else {
        filtered
            .iter()
            .enumerate()
            .skip(start)
            .take(list_height.max(1))
            .map(|(position, &index)| {
                let model = &models[index];
                let active = position == *selected;
                let mut spans = vec![
                    Span::styled(if active { "› " } else { "  " }, Style::default().fg(ACCENT)),
                    Span::styled(
                        model.id.as_str(),
                        Style::default()
                            .fg(if active { ACCENT } else { TEXT })
                            .add_modifier(Modifier::BOLD),
                    ),
                ];
                // Effort badge from the same fetch that listed the models;
                // dropped on narrow terminals to keep names readable.
                if !model.supported_efforts.is_empty() && chunks[5].width >= 44 {
                    spans.push(Span::styled(
                        format!(" · {} efforts", model.supported_efforts.len()),
                        Style::default().fg(DIM),
                    ));
                }
                if model.id == app.model {
                    spans.push(Span::styled("  current", Style::default().fg(ACCENT)));
                }
                Line::from(spans)
            })
            .collect()
    };
    frame.render_widget(Paragraph::new(lines), chunks[5]);
    push_list_targets(app, chunks[5], start, filtered.len(), ClickAction::Model);
    let footer = if query.is_some() {
        let base = "type to filter · ↑/↓ select · Enter connect · Esc clear search";
        match error {
            Some(error) => format!("{base}  ·  {error}"),
            None => base.to_string(),
        }
    } else if bundled {
        "↑/↓ select · Enter connect · e effort · p providers · / search · Esc close".to_string()
    } else if models.is_empty() {
        if let Some(error) = error {
            format!("Enter retry · r refresh · m manual · p providers · / search  ·  {error}")
        } else {
            "Enter retry · r refresh · m manual · p providers · / search · Esc close".to_string()
        }
    } else if let Some(error) = error {
        format!("↑/↓ select · Enter connect · e effort · p providers · r refresh · Tab manual · / search  ·  {error}")
    } else {
        "↑/↓ select · Enter connect · e effort · p providers · r refresh · Tab manual · / search · Esc close".to_string()
    };
    render_footer_line(frame, chunks[6], &footer);
}

fn render_overview(frame: &mut Frame<'_>, area: Rect, app: &App) {
    let lines = vec![
        Line::from(vec![
            Span::styled("Current Model  ", Style::default().fg(DIM)),
            Span::styled(app.model.as_str(), Style::default().fg(TEXT)),
        ]),
        Line::from(vec![
            Span::styled("Provider       ", Style::default().fg(DIM)),
            Span::styled(app.provider.as_str(), Style::default().fg(TEXT)),
        ]),
        Line::from(vec![
            Span::styled("Effort         ", Style::default().fg(DIM)),
            Span::styled(
                app.effort_label(),
                Style::default()
                    .fg(app.effort_color())
                    .add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(vec![
            Span::styled("Workspace      ", Style::default().fg(DIM)),
            Span::styled(short_path(&app.workspace, 48), Style::default().fg(TEXT)),
        ]),
        Line::from(vec![
            Span::styled("Status         ", Style::default().fg(DIM)),
            Span::styled("Connected", Style::default().fg(ACCENT)),
        ]),
    ];
    frame.render_widget(Paragraph::new(lines), area);
}

fn render_search_line(frame: &mut Frame<'_>, area: Rect, query: Option<&str>, placeholder: &str) {
    let line = match query {
        Some(query) => Line::from(vec![
            Span::styled("Search  ", Style::default().fg(DIM)),
            Span::styled(format!("/{query}▌"), Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
        ]),
        None => Line::from(vec![
            Span::styled("Search  ", Style::default().fg(DIM)),
            Span::styled(format!("/  {placeholder}"), Style::default().fg(DIM)),
        ]),
    };
    frame.render_widget(Paragraph::new(line), area);
}

fn render_tabs(frame: &mut Frame<'_>, area: Rect, tabs: &[&str], active: usize) {
    let mut spans = Vec::new();
    for (index, tab) in tabs.iter().enumerate() {
        if index > 0 {
            spans.push(Span::styled("  ·  ", Style::default().fg(DIM)));
        }
        spans.push(Span::styled(
            *tab,
            Style::default()
                .fg(if index == active { ACCENT } else { DIM })
                .add_modifier(if index == active { Modifier::BOLD } else { Modifier::empty() }),
        ));
    }
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn render_sessions(frame: &mut Frame<'_>, area: Rect, app: &mut App, modal: &crate::app::SessionsModal) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(1),
            Constraint::Length(1),
        ])
        .split(area);
    let filtered = session_filter(&modal.entries, modal.query.as_deref());
    let count = filtered.len();
    let total = modal.entries.len();
    render_title(
        frame,
        chunks[0],
        &if modal.rename_input.is_some() {
            "Rename session".to_string()
        } else if let Some(transfer) = &modal.transfer {
            match transfer {
                SessionTransfer::Export { .. } => "Export session".to_string(),
                SessionTransfer::Import { .. } => "Import session".to_string(),
            }
        } else if modal.delete_armed {
            "Delete session?".to_string()
        } else if modal.query.is_some() {
            format!("Sessions — {count} of {total} matching")
        } else if total == 0 {
            "Sessions".to_string()
        } else {
            format!("Sessions — {total} in this workspace")
        },
    );
    if let Some(transfer) = &modal.transfer {
        let (label, input) = match transfer {
            SessionTransfer::Export { input, .. } => ("Save to", input),
            SessionTransfer::Import { input } => ("Open file", input),
        };
        let line = Line::from(vec![
            Span::styled(format!("{label:<9}"), Style::default().fg(DIM)),
            Span::styled(
                format!("› {}▌", input.text()),
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
            ),
        ]);
        frame.render_widget(Paragraph::new(line), chunks[1]);
    } else if modal.rename_input.is_none() && !modal.delete_armed {
        render_search_line(frame, chunks[1], modal.query.as_deref(), "press / then type to filter by title, id or message");
    }
    let list_height = chunks[2].height as usize;
    let per_page = (list_height / 2).max(1);
    let start = modal
        .selected
        .saturating_sub(per_page / 2)
        .min(count.saturating_sub(per_page));
    let end = (start + per_page).min(count);
    let mut lines: Vec<Line<'_>> = Vec::new();
    if modal.entries.is_empty() {
        lines.push(Line::from(Span::styled(
            "No saved sessions yet. Chats are recorded once you send a prompt.",
            Style::default().fg(DIM),
        )));
    } else if filtered.is_empty() {
        lines.push(Line::from(Span::styled(
            format!("No sessions match \"{}\"", modal.query.as_deref().unwrap_or_default()),
            Style::default().fg(DIM),
        )));
    } else {
        // Two rows per entry: title (with a current marker), then id · count · age.
        for (position, &index) in filtered.iter().enumerate().skip(start).take(per_page) {
            let entry = &modal.entries[index];
            let is_selected = position == modal.selected;
            let is_current = app.session_id.as_deref() == Some(entry.id.as_str());
            let mut title_spans = vec![
                Span::styled(
                    if is_selected { "› " } else { "  " },
                    Style::default().fg(ACCENT),
                ),
                Span::styled(
                    entry
                        .title
                        .clone()
                        .unwrap_or_else(|| "untitled session".to_string()),
                    Style::default()
                        .fg(if is_selected { ACCENT } else { TEXT })
                        .add_modifier(if is_selected {
                            Modifier::BOLD
                        } else {
                            Modifier::empty()
                        }),
                ),
            ];
            if is_current {
                title_spans.push(Span::styled(" current", Style::default().fg(ACCENT)));
            }
            lines.push(Line::from(title_spans));
            lines.push(Line::from(Span::styled(
                format!(
                    "    {} · {} message{} · {}",
                    entry.id,
                    entry.messages,
                    if entry.messages == 1 { "" } else { "s" },
                    session_age(&entry.id),
                ),
                Style::default().fg(DIM),
            )));
        }
    }
    frame.render_widget(Paragraph::new(lines), chunks[2]);
    // Click targets line up with the title rows (every second line) that were
    // actually rendered, so a click maps to the filtered row under the cursor.
    for (offset, position) in (start..end).enumerate() {
        let y = chunks[2].y + (offset * 2) as u16;
        app.click_targets.push(ClickTarget {
            rect: Rect { x: chunks[2].x, y, width: chunks[2].width, height: 2 },
            action: ClickAction::Session(position),
        });
    }
    let footer = if let Some(input) = &modal.rename_input {
        format!("› {}▌ · Enter save · Esc cancel", input.text())
    } else if let Some(transfer) = &modal.transfer {
        match transfer {
            SessionTransfer::Export { .. } => {
                "Enter export to this path · Esc cancel".to_string()
            }
            SessionTransfer::Import { .. } => {
                "Enter import from this path · Esc cancel".to_string()
            }
        }
    } else if modal.delete_armed {
        "Delete this session? Enter confirm · Esc cancel".to_string()
    } else if modal.query.is_some() {
        "type to filter · ↑/↓ select · Enter resume · Esc clear search".to_string()
    } else {
        "↑/↓ select · Enter resume · / search · r rename · d delete · e export · i import · Esc close".to_string()
    };
    render_footer_line(frame, chunks[3], &footer);
}

/// Human age of a session, parsed from the millisecond timestamp in its id.
fn render_git(frame: &mut Frame<'_>, area: Rect, modal: &crate::app::GitModal) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(1), Constraint::Length(1)])
        .split(area);
    render_title(frame, chunks[0], &format!("Git — {}", modal.branch));
    let header = |text: String| {
        Line::from(Span::styled(
            text,
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ))
    };
    let mut lines: Vec<Line<'_>> = Vec::new();
    lines.push(Line::from(vec![
        Span::styled("Branch    ", Style::default().fg(DIM)),
        Span::styled(modal.branch.as_str(), Style::default().fg(TEXT).add_modifier(Modifier::BOLD)),
    ]));
    if !modal.upstream.is_empty() {
        lines.push(Line::from(vec![
            Span::styled("Upstream  ", Style::default().fg(DIM)),
            Span::styled(modal.upstream.as_str(), Style::default().fg(TEXT)),
        ]));
    }
    lines.push(Line::raw(""));
    lines.push(header(format!("Changes ({})", modal.changes.len())));
    if modal.changes.is_empty() {
        lines.push(Line::from(Span::styled("  clean working tree", Style::default().fg(DIM))));
    } else {
        for change in &modal.changes {
            lines.push(Line::from(Span::styled(format!("  {change}"), Style::default().fg(TEXT))));
        }
    }
    lines.push(Line::raw(""));
    lines.push(header("Diff summary".to_string()));
    if modal.diff_stat.is_empty() {
        lines.push(Line::from(Span::styled("  no changes", Style::default().fg(DIM))));
    } else {
        for line in &modal.diff_stat {
            lines.push(Line::from(Span::styled(format!("  {line}"), Style::default().fg(TEXT))));
        }
    }
    lines.push(Line::raw(""));
    lines.push(header("Recent commits".to_string()));
    if modal.recent.is_empty() {
        lines.push(Line::from(Span::styled("  none", Style::default().fg(DIM))));
    } else {
        for line in &modal.recent {
            lines.push(Line::from(Span::styled(format!("  {line}"), Style::default().fg(TEXT))));
        }
    }
    let height = chunks[1].height as usize;
    let scroll = (modal.scroll as usize).min(lines.len().saturating_sub(1));
    let visible: Vec<Line<'_>> = lines.into_iter().skip(scroll).take(height.max(1)).collect();
    frame.render_widget(Paragraph::new(visible), chunks[1]);
    render_footer_line(frame, chunks[2], "↑/↓ PgUp/PgDn scroll · Esc close");
}

fn render_checkpoints(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &mut App,
    modal: &crate::app::CheckpointsModal,
) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(1), Constraint::Length(1)])
        .split(area);
    let count = modal.entries.len();
    render_title(
        frame,
        chunks[0],
        &if count == 0 {
            "Checkpoints".to_string()
        } else {
            format!("Checkpoints — {count} in this workspace")
        },
    );
    let list_height = chunks[1].height as usize;
    let per_page = (list_height / 2).max(1);
    let start = modal
        .selected
        .saturating_sub(per_page / 2)
        .min(count.saturating_sub(per_page));
    let end = (start + per_page).min(count);
    let mut lines: Vec<Line<'_>> = Vec::new();
    if count == 0 {
        lines.push(Line::from(Span::styled(
            "No checkpoints yet. File edits made by the agent appear here.",
            Style::default().fg(DIM),
        )));
    } else {
        for (index, entry) in modal.entries.iter().enumerate().skip(start).take(per_page) {
            let active = index == modal.selected;
            lines.push(Line::from(vec![
                Span::styled(if active { "› " } else { "  " }, Style::default().fg(ACCENT)),
                Span::styled(
                    format!("#{seq:06}", seq = entry.sequence),
                    Style::default()
                        .fg(if active { ACCENT } else { TEXT })
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(format!(" · {}", checkpoint_age(entry.modified_millis)), Style::default().fg(DIM)),
            ]));
            let files = if entry.files.is_empty() {
                "no files recorded".to_string()
            } else {
                entry.files.join(", ")
            };
            lines.push(Line::from(Span::styled(format!("    {files}"), Style::default().fg(DIM))));
        }
    }
    frame.render_widget(Paragraph::new(lines), chunks[1]);
    for (offset, index) in (start..end).enumerate() {
        app.click_targets.push(ClickTarget {
            rect: Rect { x: chunks[1].x, y: chunks[1].y + (offset * 2) as u16, width: chunks[1].width, height: 2 },
            action: ClickAction::Checkpoint(index),
        });
    }
    let footer = if count == 0 {
        "Esc close"
    } else {
        "↑/↓ select · Enter rewind to this checkpoint · Esc close"
    };
    render_footer_line(frame, chunks[2], footer);
}

fn checkpoint_age(millis: u64) -> String {
    if millis == 0 {
        return "unknown".to_string();
    }
    let Some(created) = std::time::SystemTime::UNIX_EPOCH
        .checked_add(std::time::Duration::from_millis(millis))
    else {
        return "unknown".to_string();
    };
    let elapsed = std::time::SystemTime::now()
        .duration_since(created)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    match elapsed {
        0..=59 => "just now".to_string(),
        60..=3599 => format!("{}m ago", elapsed / 60),
        3600..=86_399 => format!("{}h ago", elapsed / 3600),
        86_400..=2_591_999 => format!("{}d ago", elapsed / 86_400),
        _ => format!("{}mo ago", elapsed / 2_592_000),
    }
}

fn session_age(id: &str) -> String {
    let Some(millis) = id.get(..13).and_then(|prefix| prefix.parse::<u64>().ok()) else {
        return "older".to_string();
    };
    let Some(created) = std::time::SystemTime::UNIX_EPOCH.checked_add(std::time::Duration::from_millis(millis)) else {
        return "older".to_string();
    };
    let elapsed = std::time::SystemTime::now()
        .duration_since(created)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    match elapsed {
        0..=59 => "just now".to_string(),
        60..=3599 => format!("{}m ago", elapsed / 60),
        3600..=86_399 => format!("{}h ago", elapsed / 3600),
        86_400..=2_591_999 => format!("{}d ago", elapsed / 86_400),
        _ => format!("{}mo ago", elapsed / 2_592_000),
    }
}

fn render_thinking(frame: &mut Frame<'_>, area: Rect, app: &mut App, selected: usize) {
    use gonka_core::ThinkingEffort;

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(1), Constraint::Length(1)])
        .split(area);
    let (rows, loading, fetched, fetched_at) = match &app.overlay {
        Some(Overlay::Thinking(modal)) => (
            modal.rows.clone(),
            modal.loading,
            modal.fetched,
            modal.fetched_at,
        ),
        _ => (Vec::new(), false, false, None),
    };
    let title = if loading {
        "Thinking effort · fetching model-supported efforts…".to_string()
    } else if fetched {
        match fetched_at {
            Some(ts) => {
                let elapsed = unix_now_secs().saturating_sub(ts);
                let age = if elapsed < 60 {
                    "just now".to_string()
                } else if elapsed < 3_600 {
                    format!("{}m ago", elapsed / 60)
                } else if elapsed < 86_400 {
                    format!("{}h ago", elapsed / 3_600)
                } else {
                    format!("{}d ago", elapsed / 86_400)
                };
                format!("Thinking effort · model-supported (cached · {age})")
            }
            None => "Thinking effort · all model-supported efforts".to_string(),
        }
    } else {
        "Thinking effort".to_string()
    };
    render_title(frame, chunks[0], &title);
    // Every row is shown: Auto, all efforts the connected model advertises
    // (including model-specific names outside the built-in list, each in
    // its own stable color), then built-ins the model did not advertise.
    // The colors are the same scale as the composer status row, so an
    // effort reads identically everywhere.
    let label_width = rows
        .iter()
        .map(|row| row.label.chars().count())
        .max()
        .unwrap_or(10)
        .clamp(10, 18);
    let current_key = app.thinking_effort.as_ref().map(|effort| effort.canonical());
    let lines: Vec<Line<'_>> = rows
        .iter()
        .enumerate()
        .map(|(index, row)| {
            let is_current = row.effort.as_ref().map(|effort| effort.canonical()) == current_key;
            let custom = matches!(row.effort, Some(ThinkingEffort::Custom(_)));
            let color = if row.advertised || custom {
                effort_color(&row.effort)
            } else {
                DIM
            };
            let mut name_style = Style::default()
                .fg(color)
                .add_modifier(if index == selected {
                    Modifier::BOLD
                } else {
                    Modifier::empty()
                });
            if index == selected {
                name_style = name_style.add_modifier(Modifier::UNDERLINED);
            }
            Line::from(vec![
                Span::styled(
                    if index == selected { "› " } else { "  " },
                    Style::default().fg(ACCENT),
                ),
                // ✓ marks the effort actually in effect, independent of
                // where the selection cursor currently sits.
                Span::styled(
                    if is_current { "✓ " } else { "  " },
                    Style::default().fg(ACCENT),
                ),
                Span::styled(
                    format!("{:<width$}", row.label, width = label_width),
                    name_style,
                ),
                Span::styled(
                    thinking_description(row, chunks[1].width),
                    Style::default().fg(DIM),
                ),
            ])
        })
        .collect();
    let visible = (chunks[1].height as usize).max(1);
    let scroll = if selected >= visible {
        selected + 1 - visible
    } else {
        0
    };
    frame.render_widget(
        Paragraph::new(lines).scroll((scroll.min(u16::MAX as usize) as u16, 0)),
        chunks[1],
    );
    push_list_targets(app, chunks[1], scroll, rows.len(), ClickAction::Thinking);
    let footer = if loading {
        "↑/↓ select · Enter apply · Esc close · fetching supported efforts…"
    } else {
        "↑/↓ select · Enter apply · r refetch · Esc close"
    };
    render_footer_line(frame, chunks[2], footer);
}

/// Picker description shortened for narrow modals: full provenance text on
/// wide terminals, tag-only text when the box cannot fit it.
fn thinking_description(row: &ThinkingEffortRow, width: u16) -> String {
    use gonka_core::ThinkingEffort;

    if width >= 76 {
        return row.description.clone();
    }
    let custom = matches!(row.effort, Some(ThinkingEffort::Custom(_)));
    if width >= 52 {
        if row.effort.is_none() {
            return "provider default".to_string();
        }
        if custom && row.advertised {
            return "model-specific".to_string();
        }
        if row.advertised {
            return row
                .description
                .split(" · supported by")
                .next()
                .unwrap_or(&row.description)
                .to_string();
        }
        if row.description.contains("not advertised") {
            return "not advertised by model".to_string();
        }
        return row.description.clone();
    }
    if row.effort.is_none() {
        "default".to_string()
    } else if custom && row.advertised {
        "model-specific".to_string()
    } else if row.advertised {
        "supported".to_string()
    } else {
        "not advertised".to_string()
    }
}

fn render_inspector(frame: &mut Frame<'_>, area: Rect, app: &mut App) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(1), Constraint::Length(1)])
        .split(area);
    render_title(frame, chunks[0], "Inspector");
    let lines = app.render_inspector(chunks[1].width);
    let total = lines.len();
    app.inspector_width = chunks[1].width;
    app.inspector_viewport = chunks[1].height;
    let maximum = total.saturating_sub(chunks[1].height as usize) as u16;
    app.inspector_scroll = app.inspector_scroll.min(maximum);
    frame.render_widget(Paragraph::new(lines).scroll((app.inspector_scroll, 0)), chunks[1]);
    render_footer_line(frame, chunks[2], "↑/↓ scroll · Esc close");
    app.click_targets.push(ClickTarget { rect: chunks[2], action: ClickAction::CloseOverlay });
}

fn render_form(
    frame: &mut Frame<'_>,
    area: Rect,
    label: &str,
    input: &InputEditor,
    masked: bool,
    error: Option<&str>,
) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(1), Constraint::Length(3), Constraint::Min(1), Constraint::Length(1)])
        .split(area);
    render_title(frame, chunks[0], label);
    frame.render_widget(Paragraph::new(""), chunks[1]);
    let block = Block::default()
        .borders(Borders::LEFT)
        .border_style(Style::default().fg(ACCENT));
    let inner = block.inner(chunks[2]);
    frame.render_widget(block, chunks[2]);
    let mut viewport = input.clone().viewport(inner.height as usize, inner.width as usize);
    if masked {
        viewport.lines = viewport
            .lines
            .into_iter()
            .map(|line| line.chars().map(|c| if c == '\n' { '\n' } else { '*' }).collect())
            .collect();
    }
    frame.render_widget(
        Paragraph::new(viewport.lines.join("\n")).style(Style::default().fg(TEXT)),
        inner,
    );
    if inner.width > 0 && inner.height > 0 {
        frame.set_cursor_position((inner.x + viewport.cursor.0, inner.y + viewport.cursor.1));
    }
    if let Some(error) = error {
        frame.render_widget(Paragraph::new(error).style(Style::default().fg(RED)), chunks[3]);
    }
    render_footer_line(frame, chunks[4], "Enter continue · Esc back");
}

fn render_title(frame: &mut Frame<'_>, area: Rect, title: &str) {
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(title, Style::default().fg(OUR_TEXT).add_modifier(Modifier::BOLD)),
            Span::styled("  Esc close", Style::default().fg(DIM)),
        ])),
        area,
    );
}

fn render_welcome(frame: &mut Frame<'_>, area: Rect, app: &mut App, selected: usize) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(2),
            Constraint::Length(1),
            Constraint::Length(3),
            Constraint::Length(1),
        ])
        .split(area);
    render_title(frame, chunks[0], "Welcome to Gonka Code");
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled(
                "Choose a provider to start coding.",
                Style::default().fg(OUR_TEXT).add_modifier(Modifier::BOLD),
            )),
            Line::from(Span::styled(
                "Gonka Code has built-in models that don't need an API key.",
                Style::default().fg(DIM),
            )),
        ])
        .wrap(Wrap { trim: true }),
        chunks[2],
    );
    let options = [
        ("Choose a Gonka broker", "Connect through the Gonka Network directory"),
        ("Use another provider", "Gonka Code, Claude, ChatGPT, Gemini or a custom endpoint"),
        ("Skip for now", "Continue without a provider; /model connects later"),
    ];
    let lines: Vec<Line<'_>> = options
        .iter()
        .enumerate()
        .map(|(index, (label, detail))| {
            let active = index == selected;
            Line::from(vec![
                Span::styled(if active { "› " } else { "  " }, Style::default().fg(ACCENT)),
                Span::styled(
                    format!("{label:<22}"),
                    Style::default()
                        .fg(if active { ACCENT } else { TEXT })
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(*detail, Style::default().fg(DIM)),
            ])
        })
        .collect();
    frame.render_widget(Paragraph::new(lines), chunks[4]);
    push_list_targets(app, chunks[4], 0, options.len(), ClickAction::Welcome);
    render_footer_line(frame, chunks[5], "↑/↓ select · Enter continue · Esc skip");
}

fn render_footer_line(frame: &mut Frame<'_>, area: Rect, text: &str) {
    frame.render_widget(Paragraph::new(text).style(Style::default().fg(DIM)), area);
}

fn push_list_targets(app: &mut App, area: Rect, start: usize, count: usize, action: impl Fn(usize) -> ClickAction) {
    let visible = area.height as usize;
    for index in 0..count.saturating_sub(start).min(visible) {
        app.click_targets.push(ClickTarget {
            rect: Rect { x: area.x, y: area.y + index as u16, width: area.width, height: 1 },
            action: action(start + index),
        });
    }
}

const APPROVAL_CHOICES: [&str; 4] = [
    "Approve",
    "Approve for this session",
    "Deny",
    "Deny for a reason",
];
const APPROVAL_CHOICES_COMPACT: [&str; 4] = [
    "Approve",
    "Session",
    "Deny",
    "Reason",
];

fn approval_panel_height(request: &crate::app::ApprovalRequest, app: &App, area_height: u16) -> u16 {
    if app.approval_reason.is_some() {
        return 4;
    }
    // Show the diff, but never more than half the screen: the transcript has
    // to stay readable while the user decides.
    let preview = approval_preview(request);
    let room = (area_height / 2).saturating_sub(6).max(1) as usize;
    preview.len().clamp(1, room.min(24)) as u16 + 6
}

/// Inline approval panel shown directly above the composer. It deliberately
/// is not a modal: the transcript stays readable and the prompt bar keeps its
/// place while the user picks a choice with the arrow keys.
fn render_approval_inline(
    frame: &mut Frame<'_>,
    area: Rect,
    request: &crate::app::ApprovalRequest,
    app: &mut App,
) {
    if area.height == 0 {
        return;
    }
    let title = format!(
        " Approval required · {} ",
        request.tool
    );
    frame.render_widget(
        Paragraph::new(truncate_with_ellipsis(&title, area.width as usize)).style(
            Style::default()
                .fg(LIGHT_BLUE)
                .add_modifier(Modifier::BOLD),
        ),
        Rect { height: 1, ..area },
    );

    if app.approval_reason.is_some() {
        let label = Line::from(Span::styled(
            "Deny reason:",
            Style::default().fg(YELLOW),
        ));
        frame.render_widget(
            Paragraph::new(label),
            Rect { x: area.x + 1, y: area.y + 1, width: area.width.saturating_sub(1), height: 1 },
        );
        let reason = app
            .approval_reason
            .as_ref()
            .map(|editor| editor.text())
            .unwrap_or_default();
        let text = truncate_with_ellipsis(
            &format!("{}▏", reason.replace('\n', " ")),
            area.width.saturating_sub(2) as usize,
        );
        frame.render_widget(
            Paragraph::new(text).style(Style::default().fg(TEXT)),
            Rect { x: area.x + 2, y: area.y + 2, width: area.width.saturating_sub(2), height: 1 },
        );
        let hint = "Enter sends the denial · Esc returns to the choices";
        frame.render_widget(
            Paragraph::new(truncate_with_ellipsis(hint, area.width as usize))
                .style(Style::default().fg(DIM)),
            Rect { y: area.y + area.height.saturating_sub(1), height: 1, ..area },
        );
        return;
    }

    let preview = approval_preview(request);
    let preview_height = area.height.saturating_sub(6) as usize;
    for (index, line) in preview.iter().take(preview_height).enumerate() {
        let style = if index < 2 && (line.starts_with("--- ") || line.starts_with("+++ ")) {
            Style::default().fg(DIM)
        } else if line.starts_with("@@") {
            Style::default().fg(BLUE)
        } else if line.starts_with('+') {
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
        } else if line.starts_with('-') {
            Style::default().fg(RED)
        } else if line.starts_with('$') {
            Style::default().fg(BLUE)
        } else {
            Style::default().fg(TEXT)
        };
        frame.render_widget(
            Paragraph::new(truncate_with_ellipsis(line, area.width.saturating_sub(2) as usize))
                .style(style),
            Rect { x: area.x + 2, y: area.y + 1 + index as u16, width: area.width.saturating_sub(2), height: 1 },
        );
    }

    let options_y = area.y + area.height.saturating_sub(5);
    let labels = if area.width < 62 {
        APPROVAL_CHOICES_COMPACT
    } else {
        APPROVAL_CHOICES
    };
    for (index, label) in labels.iter().enumerate() {
        let y = options_y + index as u16;
        if y >= area.bottom() {
            break;
        }
        let selected = index == app.approval_selected;
        let marker = if selected { "> " } else { "  " };
        let text = format!("{marker}{label}");
        let style = if selected {
            Style::default()
                .fg(LIGHT_BLUE)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(TEXT)
        };
        let rect = Rect { x: area.x, y, width: area.width, height: 1 };
        frame.render_widget(Paragraph::new(text).style(style), rect);
        app.click_targets.push(ClickTarget {
            rect,
            action: ClickAction::Approval { choice: index },
        });
    }

    let hint = "↑/↓ select · Enter confirm · Y allow · A session · N deny · D reason";
    frame.render_widget(
        Paragraph::new(truncate_with_ellipsis(hint, area.width as usize))
            .style(Style::default().fg(DIM)),
        Rect { y: area.y + area.height.saturating_sub(1), height: 1, ..area },
    );
}

fn question_text_rows(request: &crate::app::QuestionRequest, width: u16) -> u16 {
    request.question.lines().map(|line| line.width().max(1).div_ceil(width.saturating_sub(2).max(1) as usize))
        .sum::<usize>().clamp(1, 3) as u16
}

fn question_panel_height(request: &crate::app::QuestionRequest, app: &App, area: Rect) -> u16 {
    let rows = question_text_rows(request, area.width);
    let content = if app.question_answer.is_some() {
        rows + 4 // title, question, label, editor, hint
    } else {
        rows + 3 + request.options.len().min(7) as u16 // options + custom answer
    };
    content.min((area.height / 2).max(4))
}

/// Inline question panel directly above the composer, matching the approval
/// panel: the transcript remains visible and the answer has its own editor.
fn render_question_inline(
    frame: &mut Frame<'_>,
    area: Rect,
    request: &crate::app::QuestionRequest,
    app: &mut App,
) {
    if area.height == 0 {
        return;
    }
    frame.render_widget(
        Paragraph::new(" Question required ")
            .style(Style::default().fg(LIGHT_BLUE).add_modifier(Modifier::BOLD)),
        Rect { height: 1, ..area },
    );
    let question_rows = question_text_rows(request, area.width).min(area.height.saturating_sub(2));
    frame.render_widget(
        Paragraph::new(request.question.as_str()).wrap(Wrap { trim: false })
            .style(Style::default().fg(TEXT)),
        Rect { x: area.x.saturating_add(2), y: area.y + 1, width: area.width.saturating_sub(2), height: question_rows },
    );
    let choices_y = area.y + 1 + question_rows;
    if let Some(answer) = app.question_answer.as_mut() {
        if choices_y + 2 < area.bottom() {
            frame.render_widget(
                Paragraph::new("Write an answer:").style(Style::default().fg(YELLOW)),
                Rect { x: area.x + 1, y: choices_y, width: area.width.saturating_sub(1), height: 1 },
            );
            let editor_area = Rect { x: area.x + 2, y: choices_y + 1, width: area.width.saturating_sub(2), height: 1 };
            let viewport = answer.viewport(1, editor_area.width.max(1) as usize);
            frame.render_widget(
                Paragraph::new(viewport.lines.join("\n")).style(Style::default().fg(TEXT)),
                editor_area,
            );
            frame.set_cursor_position((editor_area.x + viewport.cursor.0, editor_area.y));
        }
        let hint = if request.options.is_empty() {
            "Enter send · Esc stop"
        } else {
            "Enter send · Esc back to choices"
        };
        frame.render_widget(
            Paragraph::new(hint).style(Style::default().fg(DIM)),
            Rect { y: area.bottom().saturating_sub(1), height: 1, ..area },
        );
        return;
    }

    let visible = area.bottom().saturating_sub(choices_y + 1) as usize;
    let total = request.options.len() + 1; // the last choice is free text
    let first = app.question_selected.saturating_sub(visible.saturating_sub(1));
    for index in first..(first + visible).min(total) {
        let label = if index == request.options.len() {
            "Write an answer…".to_string()
        } else {
            format!("{}. {}", index + 1, request.options[index])
        };
        let selected = index == app.question_selected;
        let marker = if selected { "> " } else { "  " };
        let text = truncate_with_ellipsis(&format!("{marker}{label}"), area.width as usize);
        let style = if selected {
            Style::default().fg(LIGHT_BLUE).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(TEXT)
        };
        let rect = Rect { x: area.x, y: choices_y + (index - first) as u16, width: area.width, height: 1 };
        frame.render_widget(Paragraph::new(text).style(style), rect);
        app.click_targets.push(ClickTarget { rect, action: ClickAction::Question { choice: index } });
    }
    frame.render_widget(
        Paragraph::new(truncate_with_ellipsis("↑/↓ select · Enter confirm · 1-9 choose · Esc stop", area.width as usize))
            .style(Style::default().fg(DIM)),
        Rect { y: area.bottom().saturating_sub(1), height: 1, ..area },
    );
}

fn centered_rect(area: Rect, percent_x: u16, height: u16) -> Rect {
    let width = ((area.width as u32 * percent_x as u32 / 100) as u16).min(area.width).max(10);
    // Leave a one-line margin top and bottom so a full-height modal still shows
    // a sliver of the transcript behind it.
    let height = height.min(area.height.saturating_sub(2)).max(3);
    let vertical = Layout::default()
        .direction(Direction::Vertical)
        .flex(Flex::Center)
        .constraints([Constraint::Length(height)])
        .split(area);
    let horizontal = Layout::default()
        .direction(Direction::Horizontal)
        .flex(Flex::Center)
        .constraints([Constraint::Length(width)])
        .split(vertical[0]);
    horizontal[0]
}

fn short_path(path: &str, max_width: usize) -> String {
    let path = Path::new(path);
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(path.to_str().unwrap_or("workspace"));
    let text = format!("~/{}", name);
    if text.width() <= max_width {
        return text;
    }
    truncate_with_ellipsis(&text, max_width)
}

/// Collapses the home directory to `~` and swaps path separators, so the
/// context row reads like `~/project`.
fn short_dir(path: &str, max_width: usize) -> String {
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok()
        .filter(|home| !home.is_empty());
    let display = collapse_home(path, home.as_deref());
    let display = if display.is_empty() { "~".to_string() } else { display };
    if display.width() <= max_width {
        return display;
    }
    truncate_with_ellipsis(&display, max_width)
}

fn collapse_home(path: &str, home: Option<&str>) -> String {
    match home {
        Some(home)
            if path
                .get(..home.len())
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case(home)) =>
        {
            format!("~{}", path[home.len()..].replace('\\', "/"))
        }
        _ => path.replace('\\', "/"),
    }
}

fn truncate_with_ellipsis(text: &str, max_width: usize) -> String {
    let mut output = String::new();
    let mut used = 0;
    for character in text.chars() {
        let next = used + character.width().unwrap_or(0);
        if next + 1 > max_width {
            break;
        }
        output.push(character);
        used = next;
    }
    output.push('…');
    output
}

#[cfg(test)]
mod tests {
    use crossterm::event::{KeyCode, KeyModifiers};
    use ratatui::{backend::TestBackend, Terminal};

    use super::*;
    use crate::app::App;

    #[test]
    fn home_collapse_handles_unicode_paths_without_panicking() {
        assert_eq!(collapse_home("/home/ışık/project", Some("/home/ışık")), "~/project");
        assert_eq!(collapse_home("/home/ışık/project", Some("/home/i")), "/home/ışık/project");
    }

    fn draw_once(terminal: &mut Terminal<TestBackend>, app: &mut App) {
        terminal.draw(|frame| draw(frame, app)).unwrap();
    }

    fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
        terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|cell| cell.symbol())
            .collect()
    }

    #[test]
    fn modal_height_fits_content_and_width_is_capped() {
        let area = Rect::new(0, 0, 120, 40);
        let modal = centered_rect(area, 76, 5);
        assert_eq!(modal.width, 91);
        assert_eq!(modal.height, 5);
        assert_eq!(modal.x, 15);
        assert_eq!(modal.y, 18);
    }

    #[test]
    fn arrow_keys_move_modal_selection() {
        let mut app = App::new("mock", "mock", 0, None);
        app.open_models();
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::Providers { selected: 1, .. }))
        ));
        app.handle_key(KeyCode::Up, KeyModifiers::NONE);
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::Providers { selected: 0, .. }))
        ));

        let connection = crate::providers::Connection {
            kind: ProviderKind::ChatGpt,
            name: ProviderKind::ChatGpt.label().into(),
            api_key: "key".into(),
            base_url: ProviderKind::ChatGpt.default_base_url().into(),
            model: "gpt-4o-mini".into(),
            thinking_effort: None,
        };
        app.start_model_fetch(connection);
        app.finish_model_fetch(Ok(vec!["a".into(), "b".into(), "c".into()]));
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        app.handle_key(KeyCode::Down, KeyModifiers::NONE);
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::Models { selected: 2, .. }))
        ));
    }

    #[test]
    fn provider_mouse_click_opens_api_key_and_esc_returns() {
        let backend = TestBackend::new(120, 40);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock", "mock", 0, None);
        app.open_models();
        draw_once(&mut terminal, &mut app);
        let target = app
            .click_targets
            .iter()
            .find(|target| matches!(target.action, ClickAction::Provider(1)))
            .unwrap()
            .rect;
        app.handle_mouse_click(target.x, target.y);
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::ApiKey { kind: ProviderKind::ChatGpt, .. }))
        ));
        app.handle_key(KeyCode::Esc, KeyModifiers::NONE);
        assert!(matches!(
            app.overlay,
            Some(Overlay::Models(ModelModal::Providers { .. }))
        ));
    }

    #[test]
    fn thinking_picker_shows_every_effort_including_model_specific() {
        use gonka_core::ThinkingEffort;

        let backend = TestBackend::new(120, 40);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock", "mock-model", 0, None);
        let fetch = app.begin_thinking_fetch();
        app.open_thinking();
        assert!(app.finish_thinking_fetch_for(
            fetch,
            "mock-model".into(),
            Ok(vec![
                ThinkingEffort::Minimal,
                ThinkingEffort::High,
                ThinkingEffort::Custom("Ultra".into()),
            ]),
        ));
        draw_once(&mut terminal, &mut app);
        let text = buffer_text(&terminal);
        // Everything is visible at once: the fetched model-specific effort,
        // the fetched built-ins, and the built-ins the model did not
        // advertise (XHigh/Max included).
        for expected in ["Minimal", "High", "Ultra", "Low", "Medium", "XHigh", "Max"] {
            assert!(text.contains(expected), "{expected} missing from picker:\n{text}");
        }
        assert!(text.contains("model-specific"), "custom row not marked:\n{text}");
        assert!(
            text.contains("not advertised"),
            "unadvertised built-ins not marked:\n{text}"
        );
        assert!(text.contains("cached"), "fetch provenance missing:\n{text}");
        assert!(text.contains("✓"), "current effort marker missing:\n{text}");
        assert!(text.contains("r refetch"), "refetch hint missing:\n{text}");
    }

    #[test]
    fn thinking_picker_narrow_terminal_uses_short_descriptions() {
        use gonka_core::ThinkingEffort;

        let backend = TestBackend::new(48, 24);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock", "mock-model", 0, None);
        app.seed_supported_efforts(
            "mock-model".into(),
            vec![
                ThinkingEffort::Minimal,
                ThinkingEffort::High,
                ThinkingEffort::Custom("Ultra".into()),
            ],
            Some(1_700_000_000),
        );
        app.set_thinking_effort(Some(ThinkingEffort::High));
        app.open_thinking();
        draw_once(&mut terminal, &mut app);
        let text = buffer_text(&terminal);
        for expected in ["Ultra", "XHigh", "Max", "model-specific", "not advertised"] {
            assert!(text.contains(expected), "{expected} missing on narrow picker:\n{text}");
        }
        // Full provenance prose does not fit (or render) at this width.
        assert!(
            !text.contains("supported by mock-model"),
            "full description should be shortened:\n{text}"
        );
    }

    #[test]
    fn inspector_modal_renders_state() {
        let backend = TestBackend::new(100, 30);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock-provider", "mock-model", 0, None);
        app.open_inspector();
        draw_once(&mut terminal, &mut app);
        let text = buffer_text(&terminal);
        assert!(text.contains("Inspector"), "inspector title missing:\n{text}");
        assert!(text.contains("mock-provider"), "provider missing:\n{text}");
        assert!(text.contains("mock-model"), "model missing:\n{text}");
        assert!(text.contains("scroll"), "scroll hint missing:\n{text}");
    }

    #[test]
    fn catalogue_picker_renders_broker_labels() {
        let backend = TestBackend::new(120, 40);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock", "mock", 0, None);
        let connection = |name: &str| crate::providers::Connection {
            kind: ProviderKind::Gonka,
            name: name.into(),
            api_key: "k".into(),
            base_url: format!("https://{name}.example/v1"),
            model: "m".into(),
            thinking_effort: None,
        };
        app.overlay = Some(Overlay::Models(ModelModal::Catalogue {
            entries: vec![
                crate::app::CatalogueEntry { connection: connection("Dahl"), model: "MiniMax-M2".into(), supported_efforts: Vec::new() },
                crate::app::CatalogueEntry { connection: connection("JoinGonka"), model: "GLM-5".into(), supported_efforts: Vec::new() },
            ],
            selected: 0,
            query: None,
            loading: false,
            error: None,
            brokers: 2,
        }));
        draw_once(&mut terminal, &mut app);
        let text = buffer_text(&terminal);
        assert!(text.contains("Model Catalogue"), "catalogue title missing:\n{text}");
        assert!(text.contains("MiniMax-M2") && text.contains("GLM-5"), "models missing:\n{text}");
        assert!(text.contains("Dahl") && text.contains("JoinGonka"), "broker labels missing:\n{text}");
    }

    #[test]
    fn sessions_picker_shows_current_marker_and_search_hint() {
        let backend = TestBackend::new(100, 24);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock", "mock", 0, None);
        app.session_id = Some("111".into());
        app.open_sessions(vec![
            gonka_core::SessionSummary { id: "111".into(), title: Some("Fix parser".into()), messages: 2, preview: String::new() },
            gonka_core::SessionSummary { id: "222".into(), title: Some("Other work".into()), messages: 1, preview: String::new() },
        ]);
        draw_once(&mut terminal, &mut app);
        let text = buffer_text(&terminal);
        assert!(text.contains("current"), "current marker missing:\n{text}");
        assert!(text.contains("/ search"), "search hint missing:\n{text}");
    }

    #[test]
    fn pinned_todos_panel_and_context_hint_render() {
        let backend = TestBackend::new(100, 24);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock", "mock", 0, None);
        app.workspace = "/tmp/demo".into();
        app.todo_lines = vec!["[x] first".into(), "[~] write tests".into(), "[ ] ship it".into()];
        app.todos_open = true;
        draw_once(&mut terminal, &mut app);
        let text = buffer_text(&terminal);
        assert!(text.contains("[~] write tests"), "panel missing:\n{text}");
        assert!(text.contains("Ctrl+O todos"), "context hint missing:\n{text}");
    }

    #[test]
    fn provider_modal_renders_compact_card() {
        let backend = TestBackend::new(120, 40);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock", "mock", 0, None);
        app.open_models();
        draw_once(&mut terminal, &mut app);
        let text = buffer_text(&terminal);
        assert!(text.contains("Select Model"));
        assert!(text.contains("Enter continue"));
    }

    #[test]
    fn main_screen_shows_branding_tips_and_composer_frame() {
        let backend = TestBackend::new(100, 24);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock", "mock", 0, None);
        app.workspace = "/tmp/demo".into();
        app.push_notice("ready");
        draw_once(&mut terminal, &mut app);
        let text = buffer_text(&terminal);
        assert!(text.contains("Gonka Code CLI"), "branding missing");
        assert!(text.contains("Tips for getting started"), "tips box missing");
        assert!(text.contains("? for shortcuts"), "hint row missing");
        assert!(text.contains("Ask Shift+Tab to Plan"), "permission row missing");
        assert!(text.contains("Type your message or @path/to/file"), "placeholder missing");
        assert!(text.contains("mock • "), "context row missing");
        assert!(text.contains("ctx"), "context bar missing");
        assert!(text.contains("/tmp/demo"), "working directory missing");
    }

    #[test]
    fn question_renders_inline_above_composer_and_accepts_clicks() {
        let backend = TestBackend::new(100, 24);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(gonka_core::AgentEvent::QuestionRequired {
            id: "q1".into(),
            question: "Which path should I use?".into(),
            options: vec!["first".into(), "second".into()],
        });
        draw_once(&mut terminal, &mut app);
        let text = buffer_text(&terminal);
        assert!(text.contains("Question required"), "question title missing:\n{text}");
        assert!(text.contains("Which path should I use?"), "question missing:\n{text}");
        assert!(text.contains("Write an answer"), "custom answer missing:\n{text}");
        assert_eq!(app.modal_area, Rect::default(), "question must not be a modal");
        let target = app.click_targets.iter().find(|target| {
            matches!(target.action, ClickAction::Question { choice: 1 })
        }).expect("option is clickable").rect;
        assert!(target.y > 6 && target.y < 20, "question is above the composer");
        let custom = app.click_targets.iter().find(|target| {
            matches!(target.action, ClickAction::Question { choice: 2 })
        }).expect("custom answer is clickable").rect;
        assert_eq!(app.handle_mouse_click(custom.x, custom.y), crate::app::Action::None);
        draw_once(&mut terminal, &mut app);
        assert!(buffer_text(&terminal).contains("Write an answer:"));
        assert_eq!(app.handle_key(KeyCode::Esc, KeyModifiers::NONE), crate::app::Action::None);
        draw_once(&mut terminal, &mut app);
        let target = app.click_targets.iter().find(|target| {
            matches!(target.action, ClickAction::Question { choice: 1 })
        }).expect("option remains clickable").rect;
        assert_eq!(app.handle_mouse_click(target.x, target.y),
            crate::app::Action::Answer { id: "q1".into(), text: "second".into() });
    }

    #[test]
    fn long_question_options_keep_the_selection_visible() {
        let backend = TestBackend::new(50, 20);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock", "mock", 0, None);
        app.handle_event(gonka_core::AgentEvent::QuestionRequired {
            id: "q1".into(),
            question: "Which option?".into(),
            options: (0..15).map(|n| format!("answer {n}")).collect(),
        });
        app.question_selected = 15;
        draw_once(&mut terminal, &mut app);
        assert!(buffer_text(&terminal).contains("Write an answer"));
        assert!(app.click_targets.iter().any(|target| {
            matches!(target.action, ClickAction::Question { choice: 15 })
        }));
    }

    #[test]
    fn logo_draws_in_monochrome() {
        let backend = TestBackend::new(100, 24);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock", "mock", 0, None);
        draw_once(&mut terminal, &mut app);
        let buffer = terminal.backend().buffer();
        let cell = &buffer[(0, 0)];
        assert_eq!(cell.symbol(), "█");
        assert_eq!(cell.fg, ACCENT.into());
    }

    #[test]
    fn shortcut_hint_click_opens_the_shortcuts_overlay() {
        let backend = TestBackend::new(100, 24);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock", "mock", 0, None);
        draw_once(&mut terminal, &mut app);
        let target = app
            .click_targets
            .iter()
            .find(|target| matches!(target.action, ClickAction::OpenShortcuts))
            .expect("hint is clickable");
        app.handle_mouse_click(target.rect.x, target.rect.y);
        assert!(matches!(app.overlay, Some(Overlay::Shortcuts)));
    }

    #[test]
    fn shortcuts_overlay_lists_the_keys() {
        let backend = TestBackend::new(100, 24);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock", "mock", 0, None);
        app.overlay = Some(Overlay::Shortcuts);
        draw_once(&mut terminal, &mut app);
        let text = buffer_text(&terminal);
        assert!(text.contains("? Shortcuts"));
        assert!(text.contains("Shift+Tab"));
        assert!(text.contains("Esc close"));
    }

    #[test]
    fn slash_menu_renders_above_the_input() {
        let backend = TestBackend::new(100, 24);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock", "mock", 0, None);
        for character in "/comp".chars() {
            app.handle_key(KeyCode::Char(character), KeyModifiers::NONE);
        }
        draw_once(&mut terminal, &mut app);
        assert!(buffer_text(&terminal).contains("/compact"));
    }

    #[test]
    fn input_row_tracks_the_cursor_over_typed_text() {
        let backend = TestBackend::new(100, 24);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock", "mock", 0, None);
        for character in "hi".chars() {
            app.handle_key(KeyCode::Char(character), KeyModifiers::NONE);
        }
        draw_once(&mut terminal, &mut app);
        let buffer = terminal.backend().buffer();
        let row = (0..24)
            .rev()
            .find(|row| (0..100).any(|col| buffer[(col, *row)].symbol() == ">"))
            .unwrap();
        let prompt_col = (0..100)
            .find(|col| buffer[(*col, row)].symbol() == ">")
            .unwrap();
        assert_eq!(buffer[(prompt_col, row)].symbol(), ">");
        assert_eq!(buffer[(prompt_col + 2, row)].symbol(), "h");
        assert_eq!(buffer[(prompt_col + 3, row)].symbol(), "i");
    }

    #[test]
    fn context_bar_fills_with_the_percent() {
        let backend = TestBackend::new(100, 24);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = App::new("mock", "mock", 0, None);
        app.cost = Some(gonka_core::CostUpdate {
            input_tokens: 100_000,
            cache_read_input_tokens: 0,
            cache_creation_input_tokens: 0,
            output_tokens: 0,
            request_usd: 0.0,
            session_usd: 0.0,
        });
        draw_once(&mut terminal, &mut app);
        let text = buffer_text(&terminal);
        assert!(text.contains("▓▓▓▓▓░░░░░ 50%"), "bar should be half full");
    }
}


