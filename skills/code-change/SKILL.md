---
name: code-change
description: Use for nontrivial feature implementation, bug diagnosis or fixes, and behavior-preserving refactors. Select implementation, debugging, or refactoring guidance based on the task. For review-only tasks use code-review.
---

# Code Change

Use the `use_skill` reference that matches the work: `implementation` for a substantial feature, `debugging` for a failure or unexpected behavior, and `refactoring` for a cleanup that should preserve behavior. Include a second reference only if the task genuinely spans both.

1. Identify what should change at the normal entry point and what must remain compatible. Inspect relevant callers, local project conventions, and existing tests before editing. If the user asks only for diagnosis, stop at diagnosis.
2. Implement the smallest complete solution. Fix the cause, reuse the repository's APIs and representations, and leave unrelated code and user changes intact. Add a dependency or abstraction only when it clearly simplifies the solution.
3. When the change touches stored data, retries, concurrent operations, or partial failures, preserve the repository's compatibility and recovery guarantees. Check existing records and relevant failure paths where applicable.
4. Verify the requested behavior with the most focused available check. Add a regression test when the user or project requires it, or when existing coverage would miss a concrete regression. Broaden checks when shared code or a public contract changes. Respect the user's tool, test, and Git constraints; never assume permission to commit or push.

Review the diff once for missed requirements, unrelated changes, and accidentally weakened checks. Report the behavior delivered, evidence, and anything you could not verify.
