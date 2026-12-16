---
name: progress-prize-rollover
description: Roll the monthly Vesuvius Challenge Progress Prize submission form over to the next month at the cutoff (midnight Pacific after the last day of the month) — guide the maintainer through copying, publishing and switching the Google Forms, check both forms' public state, update the deadline and form link on scrollprize.org/docs/34_prizes.md, and open and merge the PR. Use when the user asks to roll over / switch / cut off the progress prize form, or to set up next month's progress prize form.
---

# Progress Prize form rollover

Each month gets its own Google Form, titled `<Month> <YYYY> Progress Prizes`. At the cutoff (00:00 America/Los_Angeles on the 1st; the page says 11:59pm Pacific on the last day), the old form stops accepting responses, the new one opens, and `scrollprize.org/docs/34_prizes.md` gets the new deadline and link between its `progress-prizes:*` markers.

The Google steps are done by the user in the Forms UI; everything else is yours.

The helper is `scrollprize.org/scripts/progress-prizes/rollover.mjs` (Node ≥ 20; no install). Below, `node` means a Node ≥ 20 binary: check `node --version` and, if it's older, use one from `~/.nvm/versions/node/`.

## 1. Status

From any up-to-date checkout of `origin/main`, in `scrollprize.org/`:

```
node scripts/progress-prizes/rollover.mjs status
```

It prints the `source` month (what the page shows now: title, deadline, `responderUri`), the `target` month (title, deadline), and `pastCutoff`.

- If `pastCutoff` is false, the page is current. Unless the user wants to prepare `<target title>` ahead of the cutoff, say there is nothing to roll over and stop. Otherwise do step 2 only, then tell them to come back at the cutoff.
- If `pastCutoff` is true, do steps 2–4.

## 2. Prepare the new form and the page PR

The old form stays open and the page unchanged until step 3.

If a `progress-prize-rollover-<target>` worktree, branch or PR already exists (`git -C <villa> worktree list`, `gh pr list --head progress-prize-rollover-<target>`), this is a resumed rollover: continue on that branch and PR, skip what is already done, and never have the user make a second copy of the form.

- If the page change is there (`git diff origin/main -- docs/34_prizes.md` in the worktree's `scrollprize.org/`, or `gh pr diff <pr>`), its link is the new form's; don't re-run `update`. If `check-form` reports that form `open`, the forms are being switched: go to step 3.
- If not, ask the user whether `<target title>` already exists, and if so, ask for its responder link instead of giving the copy steps below.

Otherwise, work in a fresh worktree, never in the user's checkout:

```
git -C <villa> fetch origin main
git -C <villa> worktree add ../villa-progress-prize-<target> -b progress-prize-rollover-<target> origin/main
```

`<target>` is the new month as `YYYY-MM`. Give the user these steps, filled in with the real titles, and wait for them to paste the new form's link:

1. Open last month's form (`<source title>`) in Google Forms, in the Shared Drive folder where the monthly forms live.
2. ⋮ (More) → **Make a copy**. Name it exactly `<target title>`, keep the same folder, and tick **Share it with the same collaborators**.
3. In the copy: **Publish**, with responders set to **Anyone with the link**, and turn **Accepting responses** off for now.
4. Copy the copy's **responder link** (⋮ → Copy responder link, or Send → link) — a `forms.gle/...` or `docs.google.com/forms/d/e/.../viewform` URL — and paste it here.

Never ask for or handle the forms' edit URLs or IDs; only the public responder link goes in the repo.

In the worktree's `scrollprize.org/`:

```
node scripts/progress-prizes/rollover.mjs check-form '<new link>' --title '<target title>' --expect closed
node scripts/progress-prizes/rollover.mjs update --responder-uri '<new link>'
git diff
node --test scripts/progress-prizes/test/*.test.mjs
```

`check-form` exits 1 and prints `state` (`open`, `closed`, `unavailable`) and the title Google served when the form isn't as expected. Tell the user exactly what's wrong (not published, wrong title, already accepting responses), wait for them to fix it, and re-run until it passes. The diff must be exactly the two managed lines (deadline and form link). Then commit, push and open the PR:

```
git commit -am "scrollprize.org: Progress Prize rollover <target>"
git push -u origin progress-prize-rollover-<target>
gh pr create --base main --title "Progress Prize rollover <target>" --body "<the two changed lines, and that the new form was checked>"
gh pr checks <pr> --watch
```

`CI`, `Public no-secret tests` and `Vercel` must pass; GitHub skips the other jobs on a page-only PR. If one fails, fix and push.

## 3. The user switches the forms

Only once `pastCutoff` is true and those checks pass. Show the user the PR link and the check results, and ask before merging. On their go-ahead, ask them to turn **Accepting responses** on in `<target title>` and off in `<source title>`, then check both:

```
node scripts/progress-prizes/rollover.mjs check-form '<new link>' --title '<target title>' --expect open
node scripts/progress-prizes/rollover.mjs check-form '<source responderUri>' --title '<source title>' --expect closed
```

Tell the user exactly what's wrong (not accepting responses, old form still open), wait for them to fix it, and re-run until both pass.

## 4. Merge

Merge straight away:

```
gh pr merge <pr> --squash --delete-branch
```

Until the merge is deployed, the page links to the closed form. If the PR can't be merged (failing check, review required), report why at once; the user decides whether to fix it now or turn the old form's responses back on meanwhile. After the merge, remove the worktree (`git worktree remove`), and tell the user it may take a few minutes for scrollprize.org/prizes to show the new link.

## Reporting

Finish with: the PR link and whether it's merged, the new form's link, and the results of both form checks.
