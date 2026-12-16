---
name: no-slop-saas-ui
description: Use for substantive SaaS web UI/UX design, implementation, redesign, or review of landing pages, dashboards, product screens, and user flows. Works for design-only briefs as well as code. For isolated style fixes or terminal interfaces, use general ui-design instead.
---

# No-Slop Modern SaaS UI/UX Design

Give marketing pages room for one memorable centerpiece. Give product interfaces clarity, tactile feedback, and data users can act on. Design for the user's task and product instead of repeating the same visual formula.

## Scope and references

Follow the user's brief and workspace instructions. For existing products, inspect the closest comparable screen and reuse its components, tokens, theme, and interaction conventions. Adopt a new palette, font, theme, or layout only if it serves the requested design. Keep unrelated screens and behaviors stable.

Select only the relevant references in the `use_skill` call. Gonka supplies the selected guidance together with this skill. The paths below are for locating the references in the skill's source:

- New or redesigned landing page or marketing site: `skills/design/references/landing-pages.md`.
- Dashboard, analytics, workspace, or data-heavy product screen: `skills/design/references/dashboards.md`.
- Form, onboarding, navigation, settings, multi-step workflow, or UX review: `skills/design/references/ux-flows.md`.

Combine references when the work calls for it: a dashboard filter redesign needs the dashboard's data conventions and the flow's interaction states. A design-only or review request does not authorize file edits or require any framework. For implementation, use the project's existing stack.

## Start with the user's task

Identify who uses the screen, the main action or decision, what information is needed before acting, and how the user recovers when something goes wrong. Use the real content, data, and constraints you have. Make reversible assumptions when sufficient and surface any that materially affect the result.

For a new screen or substantive redesign, form a three-line design brief before implementation:

1. **Color and surfaces:** mood, contrast, and where the focal accent belongs.
2. **Typography and shape:** type roles, density, and corner treatment.
3. **Layout and focus:** the main action or decision, how the layout supports it, and the states worth checking.

Share the brief when it helps align on a direction or when the user asks for the design rationale. Skip the ceremony for a narrow change.

## Shared visual craft

- Give every screen a clear focal point. Avoid decorative pills, numbered eyebrows, and hype labels above headings. Keep functional status labels such as `Paid`, `Active`, or `24 ms` where users need them. Avoid stacked announcement, navigation, and metadata bars unless the product needs them.
- Prefer the existing color system. If a new design needs one, derive a palette from the product's domain using semantic tokens for canvas, panels, elevation, borders, text, muted text, and accent states. Avoid reflexive emerald, blue, or indigo defaults, flat gray-on-gray, neon halos, and blurred gradient blobs. Use tonal depth and a deliberate accent rather than tinting every surface. Keep sticky headers readable over moving content.
- Reuse type and radius tokens when present. For a new system, choose a deliberate type voice (geometric, technical, editorial, or neutral) with fallback fonts. Keep type roles limited and use tabular numerals for comparable metrics and table values. Reserve monospace for code, IDs, and other technical content. Keep nested radii visually concentric; preserve the casing of code tokens and slash commands.
- Use clear product language and concrete facts. Reuse supplied brand assets and verified names and numbers. Label demo data and placeholders; never invent customer relationships or present sample numbers as real. Choose diagrams, inline SVG, or CSS visuals when they clarify an idea, and real imagery when the subject calls for it. Use the project's icons; keep decorative icons restrained and avoid unreliable remote placeholders.

## Responsive, accessible, and interactive

- Check a narrow and a wide viewport relevant to the product (for example, 375 px and 1440 px). Avoid page-level horizontal overflow; give genuinely wide tables their own scroll area. Let multi-column layouts reflow in a meaningful order. Give touch controls generous targets, around 44 px where practical, without forcing desktop density onto touch screens.
- Keep keyboard access, visible focus, meaningful labels, and logical reading order. Don't rely on color alone for status or charts. Aim for WCAG AA: at least 4.5:1 for normal text and 3:1 for large text and meaningful non-text UI indicators. Preserve the existing theme behavior and check affected themes; add a theme switch only when the brief calls for it. If adding one, honor the system preference until overridden and handle unavailable storage gracefully.
- Use motion to communicate state, not as decoration by default. Prefer `transform` and `opacity` for animated movement; avoid layout-triggering animation and use paint-heavy effects sparingly. Keep feedback short, leave controls usable during transitions, and honor `prefers-reduced-motion` without hiding content or feedback.

## Deliver and verify

- **Design only:** describe the screen structure, visual direction, primary interaction, and key states. Include a prototype only if asked or appropriate to the requested deliverable.
- **Implementation:** verify the main interaction and relevant failure and recovery paths through the normal entry point. When a browser preview is available, render narrow and wide views and exercise the interaction; check the affected theme, keyboard operation, and reduced motion where applicable. Run the project's relevant checks.
- **UX review:** report issues by user impact, with the affected screen or step, the observed problem, and a concrete recommendation. Keep confirmed findings distinct from assumptions.

Before delivery, check visual hierarchy, clear labels and focus, overflow, applicable states, and data consistency. State what was actually checked; if no preview was available, distinguish code inspection from visual verification.
