//! Automatic skill discovery. When the workspace contains instruction files
//! (AGENTS.md, CLAUDE.md, .cursorrules) or skill definitions (SKILL.md under
//! `skills/`, `.claude/skills/`, `.cursor/rules/`), they are registered as
//! skills: the three instruction files are also injected into the system
//! prompt, the rest load on demand through the `use_skill` tool. Built-in
//! guidance is available on demand unless a workspace skill of the same name exists.

use std::path::{Path, PathBuf};

use tokio::fs;

/// Upper bound for each skill document or reference.
const MAX_SKILL_CHARS: usize = 8_000;
/// Bound the combined response without cutting any selected reference in half.
const MAX_SKILL_RESPONSE_CHARS: usize = 16_000;
/// Combined cap for injected instruction files (AGENTS.md et al).
const MAX_INJECTED_CHARS: usize = 8_000;

const DESIGN_SKILL: &str = "no-slop-saas-ui";
const CODE_CHANGE_SKILL: &str = "code-change";
const DESIGN_REFERENCES: &[(&str, &str, &str)] = &[
    (
        "landing-pages",
        "landing-pages.md",
        include_str!("../../../skills/design/references/landing-pages.md"),
    ),
    (
        "dashboards",
        "dashboards.md",
        include_str!("../../../skills/design/references/dashboards.md"),
    ),
    (
        "ux-flows",
        "ux-flows.md",
        include_str!("../../../skills/design/references/ux-flows.md"),
    ),
];

const CODE_CHANGE_REFERENCES: &[(&str, &str, &str)] = &[
    (
        "implementation",
        "implementation.md",
        include_str!("../../../skills/code-change/references/implementation.md"),
    ),
    (
        "debugging",
        "debugging.md",
        include_str!("../../../skills/code-change/references/debugging.md"),
    ),
    (
        "refactoring",
        "refactoring.md",
        include_str!("../../../skills/code-change/references/refactoring.md"),
    ),
];

// Only names and descriptions are advertised. The guidance is loaded on demand.
const BUILTIN_SKILLS: &[(&str, &str, &str)] = &[
    (
        DESIGN_SKILL,
        "substantive SaaS web UI/UX design, redesign, implementation, or UX review; optional references for landing pages, dashboards, and UX flows",
        include_str!("../../../skills/design/SKILL.md"),
    ),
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
        CODE_CHANGE_SKILL,
        "implement a substantial feature, debug a failure, or refactor without changing behavior",
        include_str!("../../../skills/code-change/SKILL.md"),
    ),
    (
        "code-review",
        "review code or a diff for defects and regressions",
        include_str!("../../../skills/code-review/SKILL.md"),
    ),
    (
        "security-audit",
        "defensive cybersecurity audits and static vulnerability reviews of code, diffs, dependencies, or configuration",
        include_str!("../../../skills/security-audit/SKILL.md"),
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

    pub(crate) async fn load_with_references(
        &self,
        name: &str,
        references: &[String],
    ) -> Result<String, String> {
        if references.is_empty() {
            return self.load(name).await;
        }
        let available = if name.eq_ignore_ascii_case(DESIGN_SKILL) {
            DESIGN_REFERENCES
        } else if name.eq_ignore_ascii_case(CODE_CHANGE_SKILL) {
            CODE_CHANGE_REFERENCES
        } else {
            return Err(format!("skill `{name}` does not support references"));
        };
        if let Some(unknown) = references
            .iter()
            .find(|reference| !available.iter().any(|(id, _, _)| *id == reference.as_str()))
        {
            let names = available.iter().map(|(id, _, _)| *id).collect::<Vec<_>>();
            return Err(format!(
                "unknown reference `{unknown}` for `{name}`; use {}",
                names.join(", ")
            ));
        }

        let mut content = self.load(name).await?;
        let workspace_skill = self.skill(name);
        for &(id, file, bundled) in available {
            if !references.iter().any(|reference| reference.as_str() == id) {
                continue;
            }
            let reference = if let Some(skill) = workspace_skill {
                let path = skill.path.with_file_name("references").join(file);
                let text = fs::read_to_string(&path)
                    .await
                    .map_err(|error| format!("{}: {error}", path.display()))?;
                truncate_chars(text, MAX_SKILL_CHARS)
            } else {
                bundled.to_string()
            };
            if content.chars().count() + 2 + reference.chars().count() > MAX_SKILL_RESPONSE_CHARS {
                return Err(
                    "combined skill response exceeds 16,000 characters; request fewer references"
                        .into(),
                );
            }
            content.push_str("\n\n");
            content.push_str(&reference);
        }
        Ok(content)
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
    async fn built_in_coding_workflows_load_only_the_requested_guidance() {
        let registry = SkillRegistry::default();
        let workflows = [
            ("implementation", "# Feature Implementation"),
            ("debugging", "# Debugging and Bug Fixes"),
            ("refactoring", "# Behavior-Preserving Refactoring"),
        ];
        for (reference, _) in workflows {
            let content = registry
                .load_with_references("code-change", &[reference.into()])
                .await
                .unwrap();
            assert!(content.contains("# Code Change"));
            for (candidate, heading) in workflows {
                assert_eq!(content.contains(heading), candidate == reference);
            }
        }

        let review = registry.load("code-review").await.unwrap();
        assert!(review.contains("# Code Review"));
        assert!(!review.contains("# Code Change"));
        assert!(registry
            .load_with_references("code-change", &["dashboards".into()])
            .await
            .is_err());
    }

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
