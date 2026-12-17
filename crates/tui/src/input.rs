use unicode_width::UnicodeWidthChar;

#[derive(Debug, Clone, Default)]
pub struct InputEditor {
    chars: Vec<char>,
    cursor: usize,
    vertical_scroll: usize,
    /// Width of the last viewport draw, so Up/Down can move across wrapped
    /// visual rows. `None` until the editor has been rendered (or in tests).
    wrap_width: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct InputViewport {
    pub lines: Vec<String>,
    pub cursor: (u16, u16),
}

impl InputEditor {
    pub fn from_text(text: impl Into<String>) -> Self {
        let chars: Vec<char> = text.into().chars().collect();
        let cursor = chars.len();
        Self {
            chars,
            cursor,
            vertical_scroll: 0,
            wrap_width: None,
        }
    }

    pub fn text(&self) -> String {
        self.chars.iter().collect()
    }

    pub fn cursor_pos(&self) -> usize {
        self.cursor
    }

    pub fn len_chars(&self) -> usize {
        self.chars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    pub fn insert(&mut self, character: char) {
        if character == '\n' {
            self.newline();
            return;
        }
        self.chars.insert(self.cursor, character);
        self.cursor += 1;
    }

    pub fn newline(&mut self) {
        self.chars.insert(self.cursor, '\n');
        self.cursor += 1;
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        self.cursor -= 1;
        self.chars.remove(self.cursor);
    }

    pub fn delete(&mut self) {
        if self.cursor < self.chars.len() {
            self.chars.remove(self.cursor);
        }
    }

    pub fn move_left(&mut self) {
        self.cursor = self.cursor.saturating_sub(1);
    }

    pub fn move_right(&mut self) {
        if self.cursor < self.chars.len() {
            self.cursor += 1;
        }
    }

    pub fn move_up(&mut self) {
        if let Some(width) = self.wrap_width {
            let rows = self.visual_rows(width);
            let (row_index, column) = self.cursor_location(&rows, width);
            if row_index == 0 {
                return;
            }
            let (start, end) = rows[row_index - 1];
            self.cursor = self.index_at_width(start, end, column);
            return;
        }
        let line = self.line_index();
        if line == 0 {
            return;
        }
        let column = self.width_between(self.line_start(line), self.cursor);
        let previous_end = self.line_start(line).saturating_sub(1);
        let previous_start = self.line_start(line - 1);
        self.cursor = self.index_at_width(previous_start, previous_end, column);
    }

    pub fn move_down(&mut self) {
        if let Some(width) = self.wrap_width {
            let rows = self.visual_rows(width);
            let (row_index, column) = self.cursor_location(&rows, width);
            if row_index >= rows.len() {
                return;
            }
            let target = row_index + 1;
            if target >= rows.len() {
                return;
            }
            let (start, end) = rows[target];
            self.cursor = self.index_at_width(start, end, column);
            return;
        }
        let line = self.line_index();
        let last_line = self.line_count().saturating_sub(1);
        if line >= last_line {
            return;
        }
        let column = self.width_between(self.line_start(line), self.cursor);
        let next_start = self.line_end(line) + 1;
        let next_end = self.line_end(line + 1);
        self.cursor = self.index_at_width(next_start, next_end, column);
    }

    pub fn home(&mut self) {
        self.cursor = self.line_start(self.line_index());
    }

    pub fn end(&mut self) {
        self.cursor = self.line_end(self.line_index());
    }

    pub fn clear(&mut self) {
        self.chars.clear();
        self.cursor = 0;
        self.vertical_scroll = 0;
        self.wrap_width = None;
    }

    pub fn take(&mut self) -> String {
        let text = self.text();
        self.clear();
        text
    }

    /// Number of visual rows the text occupies at `width`, accounting for
    /// both explicit newlines and soft-wrapped long lines.
    pub fn visual_line_count(&self, width: usize) -> usize {
        let width = width.max(1);
        let rows = self.visual_rows(width);
        let (cursor_row, _) = self.cursor_location(&rows, width);
        rows.len().max(cursor_row + 1)
    }

    pub fn viewport(&mut self, height: usize, width: usize) -> InputViewport {
        let height = height.max(1);
        let width = width.max(1);
        self.wrap_width = Some(width);
        let rows = self.visual_rows(width);
        let (cursor_row, cursor_col) = self.cursor_location(&rows, width);

        if cursor_row < self.vertical_scroll {
            self.vertical_scroll = cursor_row;
        } else if cursor_row >= self.vertical_scroll + height {
            self.vertical_scroll = cursor_row + 1 - height;
        }

        let mut lines = Vec::new();
        for row_index in self.vertical_scroll..(self.vertical_scroll + height) {
            if let Some(&(start, end)) = rows.get(row_index) {
                lines.push(self.chars[start..end].iter().collect());
            } else if row_index == cursor_row {
                // Cursor wrapped onto a fresh row after a line filled the
                // full width exactly; render that empty row for the cursor.
                lines.push(String::new());
            } else {
                break;
            }
        }
        if lines.is_empty() {
            lines.push(String::new());
        }

        InputViewport {
            lines,
            cursor: (
                cursor_col.min(width - 1) as u16,
                cursor_row.saturating_sub(self.vertical_scroll).min(height - 1) as u16,
            ),
        }
    }

    /// Visual row ranges `(start, end)` into `chars` at `width`: each logical
    /// line is split into rows whose display width fits the viewport, and
    /// empty logical lines still occupy one row.
    fn visual_rows(&self, width: usize) -> Vec<(usize, usize)> {
        let width = width.max(1);
        let mut rows = Vec::new();
        for line in 0..self.line_count() {
            let start = self.line_start(line);
            let end = self.line_end(line);
            self.wrap_line(start, end, width, &mut rows);
        }
        if rows.is_empty() {
            rows.push((0, 0));
        }
        rows
    }

    fn wrap_line(&self, start: usize, end: usize, width: usize, rows: &mut Vec<(usize, usize)>) {
        let mut row_start = start;
        let mut row_width = 0usize;
        let mut last_break: Option<usize> = None;
        let mut index = start;
        while index < end {
            let character = self.chars[index];
            let character_width = character.width().unwrap_or(0);
            if row_width > 0 && row_width + character_width > width {
                // Prefer wrapping at the last whitespace so words stay whole;
                // fall back to a hard character break for long words.
                let break_at = last_break
                    .filter(|&position| position > row_start)
                    .unwrap_or(index);
                rows.push((row_start, break_at));
                row_start = break_at;
                row_width = 0;
                last_break = None;
                index = break_at;
                continue;
            }
            if row_width == 0 && character_width > width {
                // A single wide glyph wider than the viewport gets its own row.
                rows.push((row_start, index + 1));
                index += 1;
                row_start = index;
                row_width = 0;
                last_break = None;
                continue;
            }
            row_width += character_width;
            index += 1;
            if character.is_whitespace() {
                last_break = Some(index);
            }
        }
        rows.push((row_start, end));
    }

    /// Visual row index and column for the cursor; when the cursor sits just
    /// past a full-width row, it wraps onto the next row at column 0.
    fn cursor_location(&self, rows: &[(usize, usize)], width: usize) -> (usize, usize) {
        let width = width.max(1);
        let mut row_index = 0;
        for (index, &(start, _)) in rows.iter().enumerate() {
            if start <= self.cursor {
                row_index = index;
            } else {
                break;
            }
        }
        let (start, end) = rows[row_index];
        let cursor_end = self.cursor.clamp(start, end);
        let column = self.width_between(start, cursor_end);
        if column >= width {
            (row_index + 1, 0)
        } else {
            (row_index, column)
        }
    }

    fn width_between(&self, start: usize, end: usize) -> usize {
        self.chars[start..end]
            .iter()
            .map(|character| character.width().unwrap_or(0))
            .sum()
    }

    pub fn line_count(&self) -> usize {
        self.chars.iter().filter(|character| **character == '\n').count() + 1
    }

    fn line_index(&self) -> usize {
        self.chars[..self.cursor]
            .iter()
            .filter(|character| **character == '\n')
            .count()
    }

    fn line_start(&self, line: usize) -> usize {
        if line == 0 {
            return 0;
        }
        self.chars
            .iter()
            .enumerate()
            .filter(|(_, character)| **character == '\n')
            .nth(line - 1)
            .map(|(index, _)| index + 1)
            .unwrap_or(self.chars.len())
    }

    fn line_end(&self, line: usize) -> usize {
        self.chars
            .iter()
            .enumerate()
            .skip(self.line_start(line))
            .find(|(_, character)| **character == '\n')
            .map(|(index, _)| index)
            .unwrap_or(self.chars.len())
    }

    fn index_at_width(&self, start: usize, end: usize, target: usize) -> usize {
        let mut width = 0usize;
        for (offset, character) in self.chars[start..end].iter().enumerate() {
            let next = width + character.width().unwrap_or(0);
            if next > target {
                return start + offset;
            }
            width = next;
        }
        end
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edits_and_takes_multiline_text() {
        let mut input = InputEditor::default();
        input.insert('a');
        input.newline();
        input.insert('b');
        input.move_left();
        input.insert('x');

        assert_eq!(input.text(), "a\nxb");
        input.backspace();
        assert_eq!(input.text(), "a\nb");
        assert_eq!(input.take(), "a\nb");
        assert!(input.is_empty());
    }

    #[test]
    fn moves_across_lines() {
        let mut input = InputEditor::default();
        for character in "one\ntwo\nthree".chars() {
            input.insert(character);
        }
        input.home();
        input.move_up();
        input.move_right();
        input.move_right();
        assert_eq!(input.text().chars().nth(input.cursor), Some('o'));
        input.move_down();
        assert_eq!(input.text().chars().nth(input.cursor), Some('r'));
    }

    #[test]
    fn viewport_keeps_cursor_visible() {
        let mut input = InputEditor::default();
        for line in 0..10 {
            if line > 0 {
                input.newline();
            }
            input.insert('x');
        }
        let viewport = input.viewport(3, 20);
        assert_eq!(viewport.cursor.1, 2);
        assert_eq!(viewport.lines.len(), 3);
    }

    #[test]
    fn viewport_soft_wraps_long_lines() {
        let mut input = InputEditor::default();
        for character in "abcdefghij".chars() {
            input.insert(character);
        }
        assert_eq!(input.visual_line_count(4), 3);
        let viewport = input.viewport(3, 4);
        assert_eq!(viewport.lines, vec!["abcd", "efgh", "ij"]);
        assert_eq!(viewport.cursor, (2, 2));
    }

    #[test]
    fn viewport_prefers_word_boundaries_when_wrapping() {
        let mut input = InputEditor::default();
        for character in "hello world".chars() {
            input.insert(character);
        }
        let viewport = input.viewport(3, 8);
        assert_eq!(viewport.lines, vec!["hello ", "world"]);
        assert_eq!(viewport.cursor, (5, 1));
    }

    #[test]
    fn cursor_wraps_onto_the_next_row_at_full_width() {
        let mut input = InputEditor::default();
        for character in "abcd".chars() {
            input.insert(character);
        }
        let viewport = input.viewport(3, 4);
        assert_eq!(viewport.lines, vec!["abcd", ""]);
        assert_eq!(viewport.cursor, (0, 1));
    }

    #[test]
    fn vertical_moves_follow_wrapped_rows() {
        let mut input = InputEditor::default();
        for character in "abcdefghij".chars() {
            input.insert(character);
        }
        input.viewport(3, 4);
        input.move_up();
        assert_eq!(input.text().chars().nth(input.cursor), Some('g'));
        input.move_down();
        assert_eq!(input.cursor, 10);
    }
}
