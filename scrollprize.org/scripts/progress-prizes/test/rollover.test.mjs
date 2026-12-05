import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

import { PROGRESS_PRIZE_MARKERS, parseProgressPrizeMarkdown } from '../markdown.mjs';
import {
  DEFAULT_PAGE_PATH,
  applyRollover,
  classifyForm,
  cycleTitle,
  rolloverStatus,
  runRolloverCli,
} from '../rollover.mjs';

const OLD = 'https://docs.google.com/forms/d/e/OldForm_123/viewform';
const NEW = 'https://docs.google.com/forms/d/e/NewForm_456/viewform';

function page(deadline = 'December 31st, 2026', uri = OLD) {
  return [
    '## Progress Prizes',
    '',
    PROGRESS_PRIZE_MARKERS.deadlineStart,
    `Submissions are evaluated monthly, and multiple submissions/awards per month are permitted. The next deadline is 11:59pm Pacific, ${deadline}!`,
    PROGRESS_PRIZE_MARKERS.deadlineEnd,
    '',
    PROGRESS_PRIZE_MARKERS.formStart,
    `[Submission Form](${uri})`,
    PROGRESS_PRIZE_MARKERS.formEnd,
    '',
    '## Terms and Conditions',
    '',
  ].join('\n');
}

function capture() {
  const lines = [];
  return { lines, output: (value) => lines.push(JSON.parse(value)) };
}

test('form titles follow the cycle and cross the year boundary', () => {
  assert.equal(cycleTitle('2026-12'), 'December 2026 Progress Prizes');
  assert.equal(cycleTitle('2027-01'), 'January 2027 Progress Prizes');
});

test('status targets the following month and tracks the Pacific cutoff', () => {
  const before = rolloverStatus(page(), new Date('2027-01-01T07:59:59Z'));
  assert.equal(before.source.cycle, '2026-12');
  assert.equal(before.source.title, 'December 2026 Progress Prizes');
  assert.equal(before.source.responderUri, OLD);
  assert.equal(before.target.cycle, '2027-01');
  assert.equal(before.target.title, 'January 2027 Progress Prizes');
  assert.equal(before.target.deadline, '11:59pm Pacific, January 31st, 2027');
  assert.equal(before.pastCutoff, false);
  assert.equal(rolloverStatus(page(), new Date('2027-01-01T08:00:00Z')).pastCutoff, true);
});

test('the repository page parses for status', async () => {
  const status = rolloverStatus(await readFile(DEFAULT_PAGE_PATH, 'utf8'), new Date());
  assert.match(status.target.cycle, /^\d{4}-\d{2}$/);
});

test('forms are classified from Google\'s public responses', () => {
  const html = (title, extra = '') => `<html><title>${title}</title>${extra}</html>`;
  assert.deepEqual(
    classifyForm({
      status: 200,
      url: NEW,
      html: html('January 2027 Progress Prizes', 'var FB_PUBLIC_LOAD_DATA_ = [];'),
    }).state,
    'open',
  );
  assert.equal(
    classifyForm({
      status: 200,
      url: 'https://docs.google.com/forms/d/e/OldForm_123/closedform',
      html: html('December 2026 Progress Prizes'),
    }).state,
    'closed',
  );
  assert.equal(classifyForm({ status: 200, url: NEW, html: html('Sign in') }).state, 'unavailable');
  assert.equal(
    classifyForm({ status: 404, url: NEW, html: html('x', 'FB_PUBLIC_LOAD_DATA_') }).state,
    'unavailable',
  );
  assert.equal(
    classifyForm({
      status: 200,
      url: 'https://accounts.google.com/v3/signin/identifier',
      html: 'FB_PUBLIC_LOAD_DATA_',
    }).state,
    'unavailable',
  );
});

test('check-form fails unless both state and title match', async () => {
  const fetchImpl = async (uri) => ({
    status: 200,
    url: uri,
    text: async () => '<title>January 2027 Progress Prizes</title> FB_PUBLIC_LOAD_DATA_',
  });
  const good = await runRolloverCli(
    ['check-form', NEW, '--title', 'January 2027 Progress Prizes', '--expect', 'open'],
    { fetchImpl, output: () => {} },
  );
  assert.equal(good.ok, true);
  const wrongTitle = await runRolloverCli(
    ['check-form', NEW, '--title', 'December 2026 Progress Prizes', '--expect', 'open'],
    { fetchImpl, output: () => {} },
  );
  assert.equal(wrongTitle.ok, false);
  const wrongState = await runRolloverCli(
    ['check-form', NEW, '--title', 'January 2027 Progress Prizes', '--expect', 'closed'],
    { fetchImpl, output: () => {} },
  );
  assert.equal(wrongState.ok, false);
  await assert.rejects(
    runRolloverCli(['check-form', 'https://example.com/form', '--title', 't', '--expect', 'open'], {
      fetchImpl,
      output: () => {},
    }),
  );
});

test('update rewrites only the managed lines to the next month', async () => {
  let written;
  const { lines, output } = capture();
  await runRolloverCli(['update', '--responder-uri', NEW, '--file', '/page.md'], {
    read: async () => page(),
    write: async (_file, content) => { written = content; },
    output,
  });
  const parsed = parseProgressPrizeMarkdown(written);
  assert.equal(parsed.cycle, '2027-01');
  assert.equal(parsed.responderUri, NEW);
  assert.equal(lines[0].from.cycle, '2026-12');
  assert.equal(lines[0].to.deadline, '11:59pm Pacific, January 31st, 2027');
  assert.deepEqual(
    written.split('\n').filter((line, index) => line !== page().split('\n')[index]).length,
    2,
  );
});

test('update stores the copied link without its query', () => {
  assert.equal(parseProgressPrizeMarkdown(applyRollover(page(), `${NEW}?usp=sharing`).content).responderUri, NEW);
});

test('update refuses to reuse the current form link', () => {
  assert.throws(() => applyRollover(page(), OLD), /same as the current one/);
  assert.throws(() => applyRollover(page(), `${OLD}?usp=sf_link`), /same as the current one/);
});
