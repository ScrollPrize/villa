# Progress Prize form rollover

Each month's Progress Prize submissions go to that month's own Google Form,
titled `<Month> <YYYY> Progress Prizes`. At the cutoff (midnight
`America/Los_Angeles` after the last day of the month; the page says 11:59pm
Pacific), a maintainer switches to the next month's form and updates the
deadline and form link on `docs/34_prizes.md`.

The rollover is done locally with the `progress-prize-rollover` Claude Code
skill (`.claude/skills/progress-prize-rollover/SKILL.md` at the repository
root). The maintainer copies, publishes and switches the forms in the Google
Forms UI; the skill checks both forms' public state, updates the page, and opens
and merges the pull request. Nothing runs in CI and no Google credentials are
involved: only the new form's public responder link enters the repository.

## The page markers

The deadline and form link live between these markers in the Progress Prizes
section of `docs/34_prizes.md`, one line each:

```text
{/* progress-prizes:deadline:start */}
Submissions are evaluated monthly, ... The next deadline is 11:59pm Pacific, December 31st, 2026!
{/* progress-prizes:deadline:end */}
...
{/* progress-prizes:form:start */}
[Submission Form](https://docs.google.com/forms/d/e/.../viewform)
{/* progress-prizes:form:end */}
```

`markdown.mjs` parses and rewrites them strictly (the deadline must be the last
day of a month in canonical wording; the link must be a public `forms.gle` or
`docs.google.com/forms/d/e/.../viewform` URL), and `dates.mjs` does the Pacific
calendar arithmetic.

## `rollover.mjs`

Node 20 or newer, no install:

```bash
cd scrollprize.org
node scripts/progress-prizes/rollover.mjs status
node scripts/progress-prizes/rollover.mjs check-form URL --title 'January 2027 Progress Prizes' --expect open
node scripts/progress-prizes/rollover.mjs update --responder-uri URL
```

- `status` prints the month the page shows now, the next month's title and
  deadline, and whether the current month's cutoff has passed.
- `check-form` fetches a public form link and reports `open`, `closed` (Google
  redirects a form that stopped accepting responses to `.../closedform`) or
  `unavailable`, plus the served title; it exits 1 unless the state and title
  match.
- `update` moves the page to the month after the one it shows, with the given
  link.

## Tests

```bash
cd scrollprize.org
node --test scripts/progress-prizes/test/*.test.mjs
```

The `Progress Prize public safety` workflow runs these (and the Atlas tests) on
pull requests that touch the prizes page or this directory.
