# Behavior-Preserving Refactoring

- Identify what makes the code hard to understand or maintain: repeated decisions, unclear ownership, deeply nested control flow, or misleading names. Avoid style-only churn and changes whose main benefit is fewer lines.
- Establish the observable behavior first. Check relevant callers, error semantics, defaults, ordering, side effects, and serialized data where applicable. If uncertain and coverage would miss a concrete regression, capture that behavior with a focused check first.
- Simplify in coherent steps. Reuse existing representations and APIs, remove redundant branches where safe, and extract code only when the result is easier to follow. Keep unrelated fixes separate from a behavior-preserving change.
- Compare the result against the same inputs and checks used for the original. Review the diff specifically for accidental contract changes and say when parity could not be verified.
