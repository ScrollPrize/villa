---
name: progress-prize-rollover
description: Roll the monthly Vesuvius Challenge Progress Prize submission form over to the next month at the cutoff (midnight Pacific after the last day of the month) — guide the maintainer through copying, publishing and switching the Google Forms, check both forms' public state, update the deadline and form link on scrollprize.org/docs/34_prizes.md, and open and merge the PR. Use when the user asks to roll over / switch / cut off the progress prize form, or to set up next month's progress prize form.
---

# Progress Prize form rollover

Each month gets its own Google Form, titled `<Month> <YYYY> Progress Prizes`. At the cutoff (00:00 America/Los_Angeles on the 1st; the page says 11:59pm Pacific on the last day), the old form stops accepting responses, the new one opens, and `scrollprize.org/docs/34_prizes.md` gets the new deadline and link between its `progress-prizes:*` markers.

The Google steps are done by the user in the Forms UI; everything else is yours. Do the whole thing in one session, stopping only where a step says to wait for the user.

The helper is `scrollprize.org/scripts/progress-prizes/rollover.mjs` (Node ≥ 20; no install). Below, `node` means a Node ≥ 20 binary: check `node --version` and, if it's older, use one from `~/.nvm/versions/node/`.

## 1. Worktree and status

Work in a fresh worktree on current `origin/main`, never in the user's checkout:

```
git -C <villa> fetch origin main
git -C <villa> worktree add ../villa-progress-prize-<target> -b progress-prize-rollover-<target> origin/main
```

`<target>` is the new month as `YYYY-MM` (from `status` below; you can run `status` from any up-to-date checkout first). If the branch name already exists, pick a new one rather than reusing or resetting it.

In the worktree's `scrollprize.org/`:

```
node scripts/progress-prizes/rollover.mjs status
```

It prints the `source` month (what the page shows now: title, deadline, `responderUri`), the `target` month (title, deadline), and `pastCutoff`.

- If the page already shows the month that is running now in Pacific time, the rollover is done: say so and stop.
- If `pastCutoff` is false, it's too early to switch. The user can still prepare the new form (step 2, leaving it not accepting responses); tell them to come back at the cutoff for the switch and the page change, and stop after step 2.

## 2. The user copies and switches the forms

Give the user these steps, filled in with the real titles, and wait for them to paste the new form's link:

1. Open last month's form (`<source title>`) in Google Forms, in the Shared Drive folder where the monthly forms live.
2. ⋮ (More) → **Make a copy**. Name it exactly `<target title>`, keep the same folder, and tick **Share it with the same collaborators**.
3. In the copy: **Publish**, with responders set to **Anyone with the link**, and make sure it is **accepting responses**.
4. Copy the copy's **responder link** (⋮ → Copy responder link, or Send → link) — a `forms.gle/...` or `docs.google.com/forms/d/e/.../viewform` URL — and paste it here.
5. In last month's form, turn **Accepting responses** off.

Never ask for or handle the forms' edit URLs or IDs; only the public responder link goes in the repo.

## 3. Check both forms

```
node scripts/progress-prizes/rollover.mjs check-form '<new link>' --title '<target title>' --expect open
node scripts/progress-prizes/rollover.mjs check-form '<source responderUri>' --title '<source title>' --expect closed
```

Each exits 1 and prints `state` (`open`, `closed`, `unavailable`) and the title Google served when the form isn't as expected. Tell the user exactly what's wrong (not published, not accepting responses, wrong title, old form still open), wait for them to fix it, and re-run until both pass.

## 4. Update the page and open the PR

```
node scripts/progress-prizes/rollover.mjs update --responder-uri '<new link>'
git diff
node --test "scripts/progress-prizes/**/*.test.mjs"
```

The diff must be exactly the two managed lines (deadline and form link). Then commit, push and open the PR:

```
git commit -am "scrollprize.org: Progress Prize rollover <target>"
git push -u origin progress-prize-rollover-<target>
gh pr create --base main --title "Progress Prize rollover <target>" --body "<the two changed lines, and that both forms were checked>"
gh pr checks <pr> --watch --required
```

## 5. Merge

Show the user the PR link and the check results, and ask before merging. On their go-ahead:

```
gh pr merge <pr> --squash --delete-branch
```

If it can't be merged (failing check, review required), report why and stop. After the merge, remove the worktree (`git worktree remove`), and tell the user it may take a few minutes for scrollprize.org/prizes to show the new link.

## Reporting

Finish with: the PR link and whether it's merged, the new form's link, and the results of both form checks.
