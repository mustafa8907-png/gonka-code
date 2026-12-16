# Debugging and Bug Fixes

- Establish expected and actual behavior and gather the smallest useful reproduction. Keep the failing input, error message, or test output. Check for an existing failure or environmental cause before attributing it to the code being examined.
- Trace the affected entry point and narrow down where correct state first becomes incorrect. Test one plausible hypothesis at a time. Prefer existing logs, focused tests, and read-only inspection over speculative edits. If reproduction is unavailable, distinguish a code-supported diagnosis from a hypothesis.
- Fix the point where the invariant is broken instead of masking a downstream symptom. Avoid suppressing a check, swallowing an error, or widening a fallback unless that is part of the intended behavior.
- Repeat the original reproduction or closest permitted check. Add a focused regression test when existing tests would miss this failure. Verify neighboring behavior when the fix changes a shared path. For diagnosis-only requests, report the cause, evidence, and how to confirm it without modifying files.
