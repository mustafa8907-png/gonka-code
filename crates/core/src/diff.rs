//! Dependency-free unified diff, used to preview file edits before the user
//! approves them.

/// Context lines kept around every change.
const CONTEXT: usize = 3;
/// Largest changed region that is diffed line by line. Beyond it the region
/// is reported as one replacement, so the LCS table stays bounded.
const MAX_LCS_CELLS: usize = 1_000_000;
/// Upper bound on the rendered diff, so a whole-file rewrite cannot flood the
/// approval prompt.
const MAX_OUTPUT_LINES: usize = 400;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Equal,
    Delete,
    Insert,
}

/// Unified diff of `old` → `new` for `path`, with `--- a/path` / `+++ b/path`
/// headers and `@@` hunks. Identical texts render as `"{path}: no changes"`;
/// a change that only adds or removes a trailing newline renders as
/// `"{path}: trailing newline changed"`.
pub fn unified(path: &str, old: &str, new: &str) -> String {
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    let ops = edit_script(&old_lines, &new_lines);
    if ops.iter().all(|(op, _)| *op == Op::Equal) {
        // `lines()` drops a trailing newline, so equal line bodies with
        // different source strings differ only in their final newline.
        return if old == new {
            format!("{path}: no changes")
        } else {
            format!("{path}: trailing newline changed")
        };
    }

    let mut lines = vec![format!("--- a/{path}"), format!("+++ b/{path}")];
    lines.extend(render_hunks(&ops));
    if lines.len() > MAX_OUTPUT_LINES {
        let hidden = lines.len() - MAX_OUTPUT_LINES;
        lines.truncate(MAX_OUTPUT_LINES);
        lines.push(format!("… {hidden} more diff lines"));
    }
    lines.join("\n")
}

/// Longest-common-subsequence edit script over lines. The common prefix and
/// suffix are trimmed first, so an exact-substring replacement only diffs the
/// region that actually changed.
fn edit_script<'a>(old: &[&'a str], new: &[&'a str]) -> Vec<(Op, &'a str)> {
    let mut prefix = 0;
    while prefix < old.len() && prefix < new.len() && old[prefix] == new[prefix] {
        prefix += 1;
    }
    let mut suffix = 0;
    while suffix < old.len() - prefix
        && suffix < new.len() - prefix
        && old[old.len() - 1 - suffix] == new[new.len() - 1 - suffix]
    {
        suffix += 1;
    }
    let old_mid = &old[prefix..old.len() - suffix];
    let new_mid = &new[prefix..new.len() - suffix];

    let mut ops = Vec::with_capacity(old.len().max(new.len()) + 1);
    ops.extend(old[..prefix].iter().map(|line| (Op::Equal, *line)));
    if old_mid.len().saturating_mul(new_mid.len()) > MAX_LCS_CELLS {
        ops.extend(old_mid.iter().map(|line| (Op::Delete, *line)));
        ops.extend(new_mid.iter().map(|line| (Op::Insert, *line)));
    } else {
        ops.extend(lcs_ops(old_mid, new_mid));
    }
    ops.extend(old[old.len() - suffix..].iter().map(|line| (Op::Equal, *line)));
    ops
}

fn lcs_ops<'a>(old: &[&'a str], new: &[&'a str]) -> Vec<(Op, &'a str)> {
    let (rows, columns) = (old.len(), new.len());
    let width = columns + 1;
    let mut table = vec![0u32; (rows + 1) * width];
    for row in (0..rows).rev() {
        for column in (0..columns).rev() {
            table[row * width + column] = if old[row] == new[column] {
                table[(row + 1) * width + column + 1] + 1
            } else {
                table[(row + 1) * width + column].max(table[row * width + column + 1])
            };
        }
    }

    let mut ops = Vec::new();
    let (mut row, mut column) = (0, 0);
    while row < rows || column < columns {
        if row < rows && column < columns && old[row] == new[column] {
            ops.push((Op::Equal, old[row]));
            row += 1;
            column += 1;
        } else if column < columns
            && (row == rows
                || table[row * width + column + 1] >= table[(row + 1) * width + column])
        {
            ops.push((Op::Insert, new[column]));
            column += 1;
        } else {
            ops.push((Op::Delete, old[row]));
            row += 1;
        }
    }
    ops
}

fn render_hunks(ops: &[(Op, &str)]) -> Vec<String> {
    // 1-based line number on each side before every op, so a hunk header can
    // name where it starts without rescanning the script.
    let mut old_numbers = Vec::with_capacity(ops.len() + 1);
    let mut new_numbers = Vec::with_capacity(ops.len() + 1);
    let (mut old_line, mut new_line) = (1usize, 1usize);
    for (op, _) in ops {
        old_numbers.push(old_line);
        new_numbers.push(new_line);
        match op {
            Op::Equal => {
                old_line += 1;
                new_line += 1;
            }
            Op::Delete => old_line += 1,
            Op::Insert => new_line += 1,
        }
    }
    old_numbers.push(old_line);
    new_numbers.push(new_line);

    let changes: Vec<usize> = (0..ops.len())
        .filter(|index| ops[*index].0 != Op::Equal)
        .collect();
    if changes.is_empty() {
        return Vec::new();
    }

    let mut hunks: Vec<(usize, usize)> = Vec::new();
    let mut start = changes[0].saturating_sub(CONTEXT);
    let mut end = (changes[0] + CONTEXT + 1).min(ops.len());
    for index in &changes[1..] {
        let next_start = index.saturating_sub(CONTEXT);
        if next_start <= end {
            end = (index + CONTEXT + 1).min(ops.len());
        } else {
            hunks.push((start, end));
            start = next_start;
            end = (index + CONTEXT + 1).min(ops.len());
        }
    }
    hunks.push((start, end));

    let mut lines = Vec::new();
    for (start, end) in hunks {
        let old_count = ops[start..end]
            .iter()
            .filter(|(op, _)| *op != Op::Insert)
            .count();
        let new_count = ops[start..end]
            .iter()
            .filter(|(op, _)| *op != Op::Delete)
            .count();
        let old_start = if old_count == 0 {
            old_numbers[start].saturating_sub(1)
        } else {
            old_numbers[start]
        };
        let new_start = if new_count == 0 {
            new_numbers[start].saturating_sub(1)
        } else {
            new_numbers[start]
        };
        lines.push(format!(
            "@@ -{old_start},{old_count} +{new_start},{new_count} @@"
        ));
        for (op, text) in &ops[start..end] {
            let marker = match op {
                Op::Equal => ' ',
                Op::Delete => '-',
                Op::Insert => '+',
            };
            lines.push(format!("{marker}{text}"));
        }
    }
    lines
}
