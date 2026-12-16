//! Automatic skill discovery. When the workspace contains instruction files
//! (AGENTS.md, CLAUDE.md, .cursorrules) or skill definitions (SKILL.md under
//! `skills/`, `.claude/skills/`, `.cursor/rules/`), they are registered as
//! skills: the three instruction files are also injected into the system
//! prompt, the rest load on demand through the `use_skill` tool. Built-in
//! guidance is available on demand unless a workspace skill of the same name exists.

use std::path::{Path, PathBuf};

use tokio::fs;

/// Upper bound for a single loaded skill, mirroring the tool output cap.
const MAX_SKILL_CHARS: usize = 8_000;
/// Combined cap for injected instruction files (AGENTS.md et al).
const MAX_INJECTED_CHARS: usize = 8_000;

// Only names and descriptions are advertised. The guidance is loaded on demand.
const BUILTIN_SKILLS: &[(&str, &str, &str)] = &[
    (
        "ui-design",
        "design or change a web, app or terminal interface",
        "Start with the user's design direction and inspect the nearest comparable screen. \
         Reuse existing components, tokens and interaction patterns. Give the main action a clear \
         hierarchy; check layout with long content and at relevant screen or terminal sizes. Check \
         keyboard and focus behavior and the loading, empty and error states that apply. Use a \
         rendered preview or snapshot when available and report what you could actually verify.",
    ),
    (
        "code-change",
        "implement or refactor nontrivial behavior",
        "Trace the normal entry point and relevant callers before editing. Reuse the repository's \
         representations and APIs; keep behavior outside the request stable. Where the change \
         affects stored data, retries or partial failures, follow existing compatibility and \
         recovery rules. Use the repository's checks and add a focused regression test when \
         existing coverage would miss the changed behavior.",
    ),
    (
        "code-review",
        "review code or a diff for defects and regressions",
        "Trace changed paths and their callers. Look for correctness, regressions, data loss and \
         meaningful test gaps. Report actionable findings in severity order with file and line \
         references, the conditions that trigger each issue, and its impact. Separate confirmed \
         issues from uncertainty. If no actionable issue is found, say so and note material \
         verification gaps.",
    ),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
}

#[derive(Debug, Default)]
pub struct SkillRegistry {
    skills: Vec<Skill>,
    /// Instruction files whose content belongs in every request's context.
    injected: Vec<Skill>,
}

impl SkillRegistry {
    /// Scans the workspace once at session start. Best-effort: unreadable
    /// entries are skipped, never failing the session.
    pub fn discover(root: &Path) -> Self {
        let mut registry = Self::default();

        // Instruction files: skill entry plus prompt injection.
        for (file, name) in [
            ("AGENTS.md", "agents"),
            ("CLAUDE.md", "claude"),
            (".cursorrules", "cursorrules"),
        ] {
            let path = root.join(file);
            if path.is_file() {
                registry.injected.push(Skill {
                    name: name.into(),
                    description: format!("workspace instructions from {file}"),
                    path,
                });
            }
        }

        // Skill definitions: <dir>/SKILL.md with a frontmatter name and
        // description when present.
        for directory in ["skills", ".claude/skills", ".cursor/rules"] {
            let base = root.join(directory);
            let Ok(entries) = std::fs::read_dir(&base) else {
                continue;
            };
            let mut entries: Vec<_> = entries.flatten().collect();
            entries.sort_by_key(|entry| entry.file_name());
            for entry in entries {
                let path = entry.path();
                let skill_file = if path.is_dir() {
                    path.join("SKILL.md")
                } else if path
                    .extension()
                    .is_some_and(|ext| ext == "md" || ext == "mdc")
                {
                    // `.cursor/rules/*.mdc`-style loose rule files.
                    path
                } else {
                    continue;
                };
                if !skill_file.is_file() {
                    continue;
                }
                let name = match frontmatter_field(&skill_file, "name") {
                    Some(name) => name,
                    None => {
                        let is_skill_file = skill_file
                            .file_name()
                            .and_then(|name| name.to_str())
                            .is_some_and(|name| name.eq_ignore_ascii_case("SKILL.md"));
                        // Named after the skill directory for SKILL.md, and
                        // after the file itself for loose `rules/*.mdc` files
                        // (their parent is the shared `rules` folder).
                        let fallback = if is_skill_file {
                            skill_file.parent().and_then(Path::file_name)
                        } else {
                            skill_file.file_stem()
                        };
                        match fallback.and_then(|name| name.to_str()) {
                            Some(name) => name.to_string(),
                            None => continue,
                        }
                    }
                };
                if registry.skill(&name).is_some() {
                    continue;
                }
                let description =
                    frontmatter_field(&skill_file, "description").unwrap_or_default();
                registry.skills.push(Skill {
                    name,
                    description,
                    path: skill_file,
                });
            }
        }
        registry
    }

    pub fn skills(&self) -> &[Skill] {
        &self.skills
    }

    pub fn injected(&self) -> &[Skill] {
        &self.injected
    }

    fn skill(&self, name: &str) -> Option<&Skill> {
        self.skills
            .iter()
            .find(|skill| skill.name.eq_ignore_ascii_case(name))
            .or_else(|| {
                self.injected
                    .iter()
                    .find(|skill| skill.name.eq_ignore_ascii_case(name))
            })
    }

    /// One-line summary for the `use_skill` tool description.
    pub fn summary(&self) -> String {
        self.skills
            .iter()
            .chain(self.injected.iter())
            .map(|skill| {
                if skill.description.is_empty() {
                    skill.name.clone()
                } else {
                    format!("{} ({})", skill.name, skill.description)
                }
            })
            .chain(
                BUILTIN_SKILLS
                    .iter()
                    .filter(|(name, _, _)| self.skill(name).is_none())
                    .map(|(name, description, _)| format!("{name} ({description})")),
            )
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Reads a skill's content, trimmed to the character cap.
    pub async fn load(&self, name: &str) -> Result<String, String> {
        if let Some(skill) = self.skill(name) {
            let content = fs::read_to_string(&skill.path)
                .await
                .map_err(|error| format!("{}: {error}", skill.path.display()))?;
            return Ok(truncate_chars(content, MAX_SKILL_CHARS));
        }
        BUILTIN_SKILLS
            .iter()
            .find(|(skill, _, _)| skill.eq_ignore_ascii_case(name))
            .map(|(_, _, guidance)| guidance.to_string())
            .ok_or_else(|| format!("unknown skill: {name}; available: {}", self.summary()))
    }

    /// Instruction-file contents for the system prompt, oldest-first order
    /// (AGENTS.md, CLAUDE.md, .cursorrules) under a shared character cap.
    pub fn injected_names(&self) -> Vec<String> {
        self.injected
            .iter()
            .map(|skill| skill.name.clone())
            .collect()
    }

    pub async fn injected_text(&self) -> String {
        let mut budget = MAX_INJECTED_CHARS;
        let mut sections = Vec::new();
        for skill in &self.injected {
            if budget == 0 {
                break;
            }
            let Ok(content) = fs::read_to_string(&skill.path).await else {
                continue;
            };
            let content = content.trim();
            if content.is_empty() {
                continue;
            }
            let content = truncate_chars(content.to_string(), budget);
            budget = budget.saturating_sub(content.chars().count());
            sections.push(format!("# {} ({})\n{}", skill.name, skill.description, content));
        }
        sections.join("\n\n")
    }
}

/// Extracts `name:` / `description:` from a leading YAML frontmatter block
/// without a YAML dependency; values may be quoted.
fn frontmatter_field(path: &Path, field: &str) -> Option<String> {
    let content = std::fs::read_to_string(path).ok()?;
    let rest = content.strip_prefix("---")?;
    let mut value = None;
    for line in rest.lines() {
        if line.trim() == "---" {
            break;
        }
        let trimmed = line.trim();
        if let Some(stripped) = trimmed
            .strip_prefix(field)
            .and_then(|rest| rest.strip_prefix(':'))
        {
            let stripped = stripped.trim().trim_matches('"').trim_matches('\'');
            value = Some(stripped.to_string());
        }
    }
    value.filter(|value| !value.is_empty())
}

fn truncate_chars(mut text: String, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text;
    }
    let cut = text
        .char_indices()
        .nth(max_chars)
        .map(|(index, _)| index)
        .unwrap_or(text.len());
    text.truncate(cut);
    text.push_str("\n[truncated]");
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn discovers_instruction_files_and_skills() {
        let dir = std::env::temp_dir().join(format!(
            "gonka-code-skills-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(dir.join("skills/scout")).await.unwrap();
        fs::create_dir_all(dir.join(".claude/skills/audit")).await.unwrap();
        fs::write(dir.join("AGENTS.md"), "always run cargo fmt").await.unwrap();
        fs::write(
            dir.join("skills/scout/SKILL.md"),
            "---\nname: scout\ndescription: explore the repo\n---\nRead the repo map first.",
        )
        .await
        .unwrap();
        fs::write(dir.join(".claude/skills/audit/SKILL.md"), "# Audit\ncheck deps").await.unwrap();
        fs::write(dir.join("skills/ui-design.md"), "# Workspace UI guidance")
            .await
            .unwrap();

        let registry = SkillRegistry::discover(&dir);
        let names: Vec<&str> = registry
            .skills()
            .iter()
            .map(|skill| skill.name.as_str())
            .collect();
        assert_eq!(names, vec!["scout", "ui-design", "audit"]);
        assert_eq!(registry.injected_names(), vec!["agents"]);

        let scout = registry.load("scout").await.unwrap();
        assert!(scout.contains("Read the repo map first."));
        assert_eq!(
            registry.load("UI-DESIGN").await.unwrap(),
            "# Workspace UI guidance"
        );
        assert_eq!(registry.summary().matches("ui-design").count(), 1);
        assert!(registry.summary().contains("code-review ("));
        assert!(registry
            .load("code-review")
            .await
            .unwrap()
            .contains("severity order"));
        assert!(registry.load("nope").await.is_err());

        let injected = registry.injected_text().await;
        assert!(injected.contains("always run cargo fmt"));
        assert!(!injected.contains("severity order"));

        fs::remove_dir_all(&dir).await.unwrap();
    }
}
