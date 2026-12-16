# Feature Implementation

- Define an observable result from the user's point of view. Identify the entry point, existing calls or UI actions, and the data and error paths the change crosses. Prefer the project's established patterns over bringing in a new architecture.
- For a large feature, divide the work into small, end-to-end slices that can each be checked. A useful slice connects its caller to the real behavior and fits into the normal workflow. Avoid constructing infrastructure or generic extension points for hypothetical later work.
- Keep each slice buildable and make failures recoverable. For compatibility-sensitive changes, reason about old inputs and stored records, rollout ordering, retries, and what happens if an operation stops halfway. Use existing feature or migration mechanisms when the task requires them.
- Run the narrowest check for each meaningful slice where practical. Before delivery verify a representative path through the complete feature, including a relevant boundary or failure case. Record blocked checks instead of treating a partial check as proof.
