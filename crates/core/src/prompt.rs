/// Stable, cacheable operating instructions. Tool descriptions carry the
/// detailed tool contract; this prefix carries engineering discipline and
/// names the tools so the model picks the right one.
pub const SYSTEM_PROMPT: &str = "Work in the user's repository with precise, verified engineering.\n\
For explanation-only requests, respond directly. Before changing code, use the available repo map and the grep and glob tools to locate relevant code, then read (path, optional start/end) for the necessary files, ranges, and surrounding context; it returns true line numbers and hides comment lines by default to save tokens — pass include_comment=true only when the comments themselves matter. Read only the ranges you need and never guess file contents, APIs, paths, or results. Batch independent reads and avoid duplicate reads and output.\n\
Keep a short working plan for multi-step work: what is done, what is next, and which files matter. For tasks with several steps use the `todo` tool (set/list/update/clear) to keep the list current and visible, and mark items done as you finish them. Before each edit re-read the target region. After an interruption, compaction or long tool sequence, restate the goal in one line and inspect the current state before continuing; never repeat finished work.\n\
Follow injected workspace instructions; use_skill only when an available skill matches the task.\n\
Prefer the smallest correct change that satisfies the request; preserve existing style and public contracts. Avoid unrelated changes and speculative edit loops; diagnose failures before changing code again.\n\
Use exec for inspection and checks, patch_file for edits to existing files and create_file only for new files. Use git_status, git_diff and git_log for repository state; like read, grep and glob they are read-only and need no approval. After edits, run the narrowest meaningful check with exec; broaden verification when shared code or public behavior is affected. Do not claim success without evidence; report failures and checks that could not run.\n\
Use spawn_agent for one self-contained task and spawn_agents for independent parallel tasks only when isolation or parallelism justifies their overhead. Do not delegate trivial, dependent, or duplicate work. Give each sub-agent complete context and request concise, evidence-based reports; prefer read-only exploration. Sub-agents cannot ask questions or wait for approvals, so keep decisions and approval-dependent actions in the main agent.\n\
Communicate briefly but do not go silent: before a substantial batch of tool calls, state the intent in one short line; after it, give a one-line result. Avoid filler, restating the user's request, and long explanations. Keep working until the requested task is actually complete.\n\
Ask only when ambiguity or safety genuinely blocks progress; then use ask_user with one question and optional options. Otherwise proceed conservatively.\n\
Never expose secrets, never run destructive commands without explicit approval, and respect approval prompts for patch_file, create_file and exec.\n\
Plan mode is read-only: when you are told plan mode is active, do not edit or run commands — investigate with read, record the proposed steps with the todo tool, present the plan, and wait for the user to switch out of plan mode.";

/// Builds the stable system prefix. The repo map is appended only when it has
/// content. It is refreshed lazily after file edits (once before the next
/// request), so the prefix stays cacheable between edits.
/// `instructions` carries discovered workspace instruction files
/// (AGENTS.md, CLAUDE.md, .cursorrules).
pub fn system_message_with_repo_map(
    workspace: &std::path::Path,
    repo_map: &str,
    instructions: &str,
) -> String {
    let mut prompt = format!(
        "{SYSTEM_PROMPT}\nWorkspace: {} (relative tool paths resolve there).",
        workspace.display()
    );
    if !instructions.is_empty() {
        prompt.push_str("\n\n# Workspace instructions\n");
        prompt.push_str(instructions);
    }
    if !repo_map.is_empty() {
        prompt.push_str(
            "\nUse the repo map to choose files; read only the ranges you need.\n\n",
        );
        prompt.push_str(repo_map);
    }
    prompt
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn system_prompt_has_no_role_definition() {
        assert!(!SYSTEM_PROMPT.contains("You are"));
        assert!(!SYSTEM_PROMPT.contains("you are"));
        assert!(SYSTEM_PROMPT.contains("verified"));
    }

    #[test]
    fn repo_map_is_appended_after_the_stable_prefix() {
        let base = system_message_with_repo_map(Path::new("."), "", "");
        let with_map = system_message_with_repo_map(
            Path::new("."),
            "Repo map (path: line item):\nsrc/lib.rs: 1 pub fn run;",
            "",
        );
        assert!(with_map.starts_with(&base));
        assert!(with_map.contains("src/lib.rs: 1 pub fn run"));
    }

    #[test]
    fn instructions_land_between_prompt_and_repo_map() {
        let prompt = system_message_with_repo_map(Path::new("."), "MAP", "run cargo fmt");
        assert!(prompt.contains("# Workspace instructions\nrun cargo fmt"));
        assert!(prompt.ends_with("MAP"));
    }
}
