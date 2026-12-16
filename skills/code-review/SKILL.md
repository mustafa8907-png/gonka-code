---
name: code-review
description: Review code, diffs, or pull requests for actionable defects, behavioral regressions, and meaningful verification gaps. Does not modify files unless asked.
---

# Code Review

Identify what the change is supposed to do. Read the diff, trace relevant callers and entry points, and check the assertions in nearby tests rather than relying on test names or the presence of test files.

- **Correctness and compatibility:** check input boundaries, defaults, old data, public contracts, failure paths, retries, and concurrency where applicable. Identify the conditions that make a problem reachable.
- **Maintainability and architecture:** flag complexity or coupling when it has a concrete impact. Prefer existing project conventions over personal style, and distinguish material duplication from harmless repetition.
- **Production impact:** look for data loss, permission mistakes, accidental disclosure, and performance regressions where the changed paths give a reason to check. Keep evaluation and suggestions defensive.
- **Verification:** ask whether tests exercise the changed behavior, relevant failure cases, and the normal entry point. Check whether any assertions, coverage, or validation were weakened. Use focused permitted checks when they would materially improve a finding.

Lead with actionable findings in severity order. Give a file and line, the triggering condition, the user or system impact, and a concrete fix or next check. Mark uncertainty explicitly. If there are no actionable findings, say so and report any material verification gaps. Leave implementation to a separate request unless the user asked for fixes.
