use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

#[derive(Debug, Clone, Default)]
pub struct InputEditor {
    chars: Vec<char>,
    cursor: usize,
    vertical_scroll: usize,
    horizontal_scroll: usize,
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
            horizontal_scroll: 0,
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
        let line = self.line_index();
        if line == 0 {
            return;
        }
        let column = self.chars[self.line_start(line)..self.cursor]
            .iter()
            .collect::<String>()
            .width();
        let previous_end = self.line_start(line).saturating_sub(1);
        let previous_start = self.line_start(line - 1);
        self.cursor = self.index_at_width(previous_start, previous_end, column);
    }

    pub fn move_down(&mut self) {
        let line = self.line_index();
        let last_line = self.line_count().saturating_sub(1);
        if line >= last_line {
            return;
        }
        let column = self.chars[self.line_start(line)..self.cursor]
            .iter()
            .collect::<String>()
            .width();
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
        self.horizontal_scroll = 0;
    }

    pub fn take(&mut self) -> String {
        let text = self.text();
        self.clear();
        text
    }

    pub fn viewport(&mut self, height: usize, width: usize) -> InputViewport {
        let height = height.max(1);
        let width = width.max(1);
        let line = self.line_index();
        let line_start = self.line_start(line);
        let column = self.chars[line_start..self.cursor]
            .iter()
            .collect::<String>()
            .width();

        if line < self.vertical_scroll {
            self.vertical_scroll = line;
        } else if line >= self.vertical_scroll + height {
            self.vertical_scroll = line + 1 - height;
        }
        if column < self.horizontal_scroll {
            self.horizontal_scroll = column;
        } else if column >= self.horizontal_scroll + width {
            self.horizontal_scroll = column + 1 - width;
        }

        let mut lines = Vec::new();
        for line_index in self.vertical_scroll..(self.vertical_scroll + height) {
            if line_index >= self.line_count() {
                break;
            }
            lines.push(self.visible_line(line_index, width));
        }
        if lines.is_empty() {
            lines.push(String::new());
        }

        InputViewport {
            lines,
            cursor: (
                column.saturating_sub(self.horizontal_scroll).min(width - 1) as u16,
                (line - self.vertical_scroll) as u16,
            ),
        }
    }

    fn visible_line(&self, line: usize, width: usize) -> String {
        let start = self.line_start(line);
        let end = self.line_end(line);
        let mut output = String::new();
        let mut output_width = 0usize;
        let mut current_width = 0usize;

        for character in &self.chars[start..end] {
            let character_width = character.width().unwrap_or(0);
            if current_width < self.horizontal_scroll {
                current_width += character_width;
                continue;
            }
            if output_width + character_width > width {
                break;
            }
            output.push(*character);
            output_width += character_width;
            current_width += character_width;
        }
        output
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
}
