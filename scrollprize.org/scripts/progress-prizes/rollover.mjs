#!/usr/bin/env node
// Local helper for the monthly Progress Prize form rollover. A maintainer runs
// it through the progress-prize-rollover skill (.claude/skills/); see README.md.
//
//   status     [--file PAGE] [--now ISO]
//   check-form URL --title TITLE --expect open|closed
//   update     --responder-uri URL [--file PAGE]
//
// Every command prints one JSON object. check-form exits 1 when the form is not
// in the expected state.

import { readFile, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

import { getCycleDeadline, nextCycle } from './dates.mjs';
import {
  assertPublicResponderUri,
  parseProgressPrizeMarkdown,
  updateProgressPrizeMarkdown,
} from './markdown.mjs';

export const DEFAULT_PAGE_PATH = resolve(
  dirname(fileURLToPath(import.meta.url)),
  '../../docs/34_prizes.md',
);

/** The form title (and Drive file name) for a cycle, e.g. "December 2026 Progress Prizes". */
export function cycleTitle(cycle) {
  const deadline = getCycleDeadline(cycle);
  return `${deadline.monthName} ${deadline.year} Progress Prizes`;
}

/** What the page says now, and what the next rollover changes it to. */
export function rolloverStatus(markdown, now) {
  const page = parseProgressPrizeMarkdown(markdown);
  const targetCycle = nextCycle(page.cycle);
  const target = getCycleDeadline(targetCycle);
  return {
    source: {
      cycle: page.cycle,
      title: cycleTitle(page.cycle),
      deadline: page.deadline.label,
      cutoffAt: page.deadline.cutoffAt.toISOString(),
      responderUri: page.responderUri,
    },
    target: {
      cycle: targetCycle,
      title: cycleTitle(targetCycle),
      deadline: target.label,
      cutoffAt: target.cutoffAt.toISOString(),
    },
    now: now.toISOString(),
    pastCutoff: now.getTime() >= page.deadline.cutoffAt.getTime(),
  };
}

function htmlTitle(html) {
  const match = /<title>([^<]*)<\/title>/i.exec(html);
  return match ? match[1].trim() : undefined;
}

/**
 * Classifies a fetched public form. Google redirects a form that has stopped
 * accepting responses to .../closedform; an open one stays on .../viewform and
 * carries the form's data. Anything else (sign-in page, 404, unpublished) is
 * unavailable.
 */
export function classifyForm({ status, url, html }) {
  const path = new URL(url).pathname;
  const title = htmlTitle(html);
  let state = 'unavailable';
  if (status === 200 && /^\/forms\/d\/e\/[A-Za-z0-9_-]+\/closedform\/?$/.test(path)) {
    state = 'closed';
  } else if (
    status === 200
    && /^\/forms\/d\/e\/[A-Za-z0-9_-]+\/viewform\/?$/.test(path)
    && html.includes('FB_PUBLIC_LOAD_DATA_')
  ) {
    state = 'open';
  }
  return { state, title, finalUrl: url, status };
}

// Copied links carry ?usp=... and may carry prefilled answers; neither belongs on the page.
function responderLink(responderUri) {
  const url = new URL(assertPublicResponderUri(responderUri));
  url.search = '';
  return url.toString();
}

export async function checkForm(responderUri, { fetchImpl = globalThis.fetch } = {}) {
  const uri = responderLink(responderUri);
  const response = await fetchImpl(uri, {
    redirect: 'follow',
    headers: { 'user-agent': 'Mozilla/5.0 (progress-prize-rollover)' },
  });
  const html = await response.text();
  return classifyForm({ status: response.status, url: response.url || uri, html });
}

export function applyRollover(markdown, responderUri) {
  const page = parseProgressPrizeMarkdown(markdown);
  const targetCycle = nextCycle(page.cycle);
  const uri = responderLink(responderUri);
  if (uri === page.responderUri) {
    throw new Error('The new responder link is the same as the current one');
  }
  return updateProgressPrizeMarkdown(markdown, {
    targetCycle,
    responderUri: uri,
    expectedCurrentResponderUri: page.responderUri,
  });
}

function parseNow(value) {
  if (value === undefined) return new Date();
  const now = new Date(value);
  if (Number.isNaN(now.getTime())) throw new TypeError('--now must be an ISO-8601 instant');
  return now;
}

export async function runRolloverCli(argv, {
  read = readFile,
  write = writeFile,
  fetchImpl = globalThis.fetch,
  output = (value) => process.stdout.write(`${value}\n`),
} = {}) {
  const { values, positionals } = parseArgs({
    args: argv,
    allowPositionals: true,
    options: {
      file: { type: 'string' },
      now: { type: 'string' },
      title: { type: 'string' },
      expect: { type: 'string' },
      'responder-uri': { type: 'string' },
    },
  });
  const [command, ...rest] = positionals;
  const file = resolve(values.file ?? DEFAULT_PAGE_PATH);

  let result;
  let ok = true;
  if (command === 'status' && rest.length === 0) {
    result = rolloverStatus(await read(file, 'utf8'), parseNow(values.now));
  } else if (command === 'check-form' && rest.length === 1) {
    if (values.expect !== 'open' && values.expect !== 'closed') {
      throw new TypeError('check-form needs --expect open or --expect closed');
    }
    if (!values.title) throw new TypeError('check-form needs --title');
    const form = await checkForm(rest[0], { fetchImpl });
    const titleMatches = form.title === values.title;
    ok = form.state === values.expect && titleMatches;
    result = { ...form, expected: { state: values.expect, title: values.title }, titleMatches, ok };
  } else if (command === 'update' && rest.length === 0) {
    if (!values['responder-uri']) throw new TypeError('update needs --responder-uri');
    const update = applyRollover(await read(file, 'utf8'), values['responder-uri']);
    await write(file, update.content, 'utf8');
    result = {
      file,
      from: { cycle: update.current.cycle, responderUri: update.current.responderUri },
      to: {
        cycle: update.next.cycle,
        deadline: update.next.deadline.label,
        responderUri: update.next.responderUri,
      },
    };
  } else {
    throw new TypeError(
      'usage: rollover.mjs status | check-form URL --title T --expect open|closed | update --responder-uri URL',
    );
  }
  output(JSON.stringify(result, null, 2));
  return { ok, result };
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  try {
    const { ok } = await runRolloverCli(process.argv.slice(2));
    if (!ok) process.exitCode = 1;
  } catch (error) {
    process.stderr.write(`rollover: ${error.message}\n`);
    process.exitCode = 1;
  }
}
