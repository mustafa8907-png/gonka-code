---
name: security-audit
description: Find and triage security weaknesses through static review of workspace code, diffs, dependencies, and configuration. Report evidence and recommend fixes.
---

# Defensive Security Audit

Adapted for Gonka Code from Trail of Bits' [Sharp Edges Analysis](https://github.com/trailofbits/skills/blob/c8b882174a4a67ef0ff56ea9eb1f02fd62e764e5/plugins/sharp-edges/skills/sharp-edges/SKILL.md) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This adaptation limits verification to defensive review and adds guidance for diffs and reporting. This document is licensed under CC BY-SA 4.0.

1. **Scope the review.** Identify the code, change, or configuration to review. Start at normal entry points and trace the relevant callers and trust boundaries. For a diff, check which safeguards changed and whether existing callers still get the same protection.
2. **Check that the default path is secure.** Examine authentication, authorization, secret handling, cryptographic APIs, input validation, and dependency risks where relevant. Follow defaults and overrides through parsing and validation. Check whether missing, empty, invalid, or conflicting values, ignored errors, and recovery paths weaken security. Prefer APIs that make the safe choice the default and reject invalid combinations.
3. **Verify findings from local evidence.** Read the guard, the code that relies on it, and any tests that assert the intended security property. For dependency findings, match the locked version against a trusted advisory and distinguish a version match from confirmed project impact. Keep speculative findings separate. Use static inspection and, when needed, focused checks of secure behavior in local tests. Do not probe live targets, reproduce exploitation, or create exploit code or payloads.
4. **Report what to fix.** Lead with findings in severity order, citing file and line, the missing or weakened safeguard, the security impact, and a concrete remediation. State any material assumptions or review gaps. If there are no confirmed findings, say so. Keep the review read-only unless the user also asks for changes.
