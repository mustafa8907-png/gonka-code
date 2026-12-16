# Product UI and UX Flows

Use for forms, onboarding, settings, navigation, dialogs, and user journeys. Also use for UX reviews that don't involve implementation.

## Map the task

1. Identify the user's starting point, intended outcome, and the information or permissions they need.
2. Walk the main path from entry to confirmation. Remove unnecessary choices and use action labels that predict the result.
3. Identify likely interruptions: invalid input, empty data, permission limits, a failed request, or leaving midway. Make the next action and recovery path clear.

## Design the interaction

- Give inputs persistent labels, useful examples where needed, and errors close to the affected field. Associate messages with controls, keep entered values after recoverable failures, and provide a focused first error or accessible error summary when useful.
- Show pending and success states for consequential actions. Prevent unintended duplicate submissions where applicable, and offer retry when an action can be safely retried. Request confirmation for actions with serious consequences, or offer undo when the product supports it.
- Keep back, cancel, and close behavior predictable. For modal dialogs and drawers, place focus intentionally on open, keep it within modal content, support Escape when dismissal is appropriate, and restore focus on close. Ensure backdrop and link dismissal make sense for the flow and don't silently lose unsaved input.
- Design for realistic content: long labels, missing values, small screens, and the input methods users actually use. Avoid bringing landing-page hero treatments or dashboard charts into a flow unless they help complete the task.

## Review or verify

- Walk the normal path, an error-and-retry path, and cancellation or empty state when applicable. Check keyboard order and focus, feedback during pending work, and what changes after success.
- For design-only work, describe the steps and states without implying they were tested. For a review, list issues by impact, name the step or control, explain how the user is affected, and propose a specific improvement. Leave code and design files alone unless implementation is requested.
