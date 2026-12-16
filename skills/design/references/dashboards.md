# Dashboards and Data-Rich Product UI

Use for analytics, admin tools, and workspaces where people need to read data, make decisions, or take action. Avoid importing marketing hero slogans or uncomfortable amounts of whitespace into a tool used repeatedly.

## Orient around decisions

- Identify the primary decision and most useful metric or action. Make timeframe, units, environment, and data freshness visible when they affect interpretation. Keep workspace headers functional: title, actual context or filters, and a primary action as needed.
- Avoid defaulting to four interchangeable KPI cards followed by an oversized chart. Give the primary metric a distinct surface when hierarchy helps. An asymmetric chart and companion panel (for example, 8/4 or 7/5 on wide screens) works when the companion supplies relevant context such as a breakdown, readiness status, or recent activity. Use a simpler layout when it makes comparison easier.
- Align the baselines of comparable KPI cards. Add a sparkline, prior-period benchmark, target bar, or delta only if it explains the number. Use tabular numerals for aligned values and put active navigation treatments where they are easy to see.

## Data and interactions

- Use a chart suited to the question. A multi-series SVG chart, restrained area fills, and a two-to-four-color palette can help when comparing real series. Use labels, markers, or line styles so color isn't the only distinction.
- Only show range and series controls that work. Correctly update the chart, units, and dependent values when the selection changes. Make hover details available by keyboard, by tap, or through an accessible data alternative as appropriate. Use locale-appropriate axis labels with unambiguous units.
- Keep KPIs, tables, chart totals, percentages, and filters consistent with the same source and timeframe. Clearly label sample datasets and any meaningful differences in aggregation. Use functional status labels and readable IDs where they help someone act.
- Handle loading, empty, filtered-empty, stale, and error states where relevant. Keep the selected period and filters clear across states. When the layout stacks, put the most important decision and action first; contain wide-table scrolling to the table region.

## Verify

Change a filter or range and confirm that the dependent views agree. Check keyboard or touch access to details, data formatting, empty and error states, and a narrow viewport with realistic counts and long labels.
