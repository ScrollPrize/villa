import {saved, at, here} from './site.js';
import {viewer} from './viewer.js';

const $ = id => document.getElementById(id);
const query = new URLSearchParams(here.search);
const route = decodeURIComponent(here.pathname);
const link = (text, url) => Object.assign(document.createElement('a'), {textContent:text, href:url});
const expUrl = e => at('/experiment/' + encodeURIComponent(e.id));
const viewUrl = (e, r) => at('/view?' + new URLSearchParams({experiment:e.id, run:r.id}));
const blindUrl = (e, r) => '/blind?' + new URLSearchParams({experiment:e.id, run:r.id});
const date = s => s.slice(0, 16).replace('T', ' ');
const format = e => date(e.date) + '  ·  ' + e.title;
const pageLink = page => at('/read/' + page.split('/').map(encodeURIComponent).join('/'));
const assetLink = page => (saved ? 'content/files/' : '/files/') + page.split('/').map(encodeURIComponent).join('/');
let stateFilter = query.get('state') || '', verdictFilter = query.get('rule') || '';
const familyUrl = (id, search = '', sort = '', section = '') => {
    const params = new URLSearchParams();
    if (section) params.set('section', section);
    if (id != null) params.set('family', id);
    if (search) params.set('q', search);
    if (sort && sort !== 'date') params.set('sort', sort);
    if (stateFilter) params.set('state', stateFilter);
    if (verdictFilter) params.set('rule', verdictFilter);
    return at('/notebook' + (params.size ? '?' + params : ''));
};
const element = (tag, text) => Object.assign(document.createElement(tag), {textContent:text});
const plural = (n, noun) => n + ' ' + noun + (n === 1 ? '' : 's');
const tokenOf = doc => doc.querySelector('meta[name="vc-exec-token"]')?.content || '';
let execToken = tokenOf(document);
let catalog, active, showingViewer, displayed, page, currentRun, version;
let editor = null, opened = new Set();
let execEnvs = [], execState = {running:false}, execTimer = null;

function notice(message) {
    $('notice').textContent = message;
    $('notice').hidden = !message;
}

async function request(path, params = {}) {
    if (saved) return saved.request(path, params);
    const response = await fetch('/api/' + path + '?' + new URLSearchParams(params));
    if (!response.ok) throw Error(await response.text());
    return response.json();
}

async function postExec(endpoint, payload) {
    const send = () => fetch('/api/' + endpoint, {
        method: 'POST',
        headers: {'Content-Type': 'application/json', 'X-VC-Token': execToken},
        body: JSON.stringify(payload),
    });
    let response = await send();
    if (response.status === 403) {      // the viewer was restarted since this page was opened, and has a new token
        const token = tokenOf(new DOMParser().parseFromString(await (await fetch(location.pathname)).text(), 'text/html'));
        if (token && token !== execToken) {
            execToken = token;
            response = await send();
        }
    }
    if (!response.ok) throw Error(await response.text());
    return response.json();
}

function updateExecUI() {
    const enabled = !!(catalog?.execEnabled && execToken && page?.endsWith('.ipynb'));
    const box = $('execBox');
    if (!box) return;
    box.hidden = !enabled;
    if (!enabled) return;
    const running = !!execState.running;
    const busyCell = running ? execState.cell_index : null;
    $('runAll').disabled = running || !execEnvs.length || !!editor;
    $('stopKernel').hidden = !running;
    $('restartKernel').disabled = !execEnvs.length;
    $('envSelect').disabled = running;
    const status = $('execStatus');
    status.className = running ? 'running' : (execState.error ? 'error' : '');
    if (running) {
        status.textContent = busyCell != null ? `Running cell ${busyCell + 1}…${execState.elapsed ? ` ${Math.round(execState.elapsed)} s` : ''}` : 'Starting kernel…';
    } else if (execState.error) {
        status.textContent = 'Error: ' + execState.error;
    } else if (execState.active_env) {
        const env = execEnvs.find(e => e.id === execState.active_env);
        status.textContent = env ? 'Kernel ready · ' + env.kind : 'Kernel ready';
    } else {
        status.textContent = execEnvs.length ? 'Kernel idle' : 'No Python env found';
    }
    for (const sec of $('document').querySelectorAll('section.cell.code')) {
        const idx = Number(sec.dataset.cellIndex);
        const isThis = running && busyCell === idx;
        // A page redrawn with new output continues the wheel where the old one was.
        if (isThis && !sec.classList.contains('running')) $('reader').style.setProperty('--spin', `-${Date.now() % 900}ms`);
        sec.classList.toggle('running', isThis);
        const btn = sec.querySelector('.cellRun:not(.cellRunFrom)');
        if (btn) {
            btn.disabled = running || !execEnvs.length;
            btn.textContent = isThis ? 'Running' : btn.dataset.label || '▶ Run';
            sec.querySelector('.cellRunFrom').disabled = btn.disabled;
        }
    }
    for (const section of $('document').querySelectorAll('.notebookSection'))
        section.classList.toggle('busy', !!section.querySelector('.code.running'));
}

function wireCellRunButtons() {
    if (!(catalog?.execEnabled && execToken && page?.endsWith('.ipynb'))) return;
    for (const sec of $('document').querySelectorAll('section.cell.code')) {
        const input = sec.querySelector('.input');
        const idx = Number(sec.dataset.cellIndex);
        if (!input || Number.isNaN(idx) || input.querySelector('.cellRun')) continue;
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'cellRun';
        btn.textContent = '▶ Run';
        btn.title = 'Run this code cell';
        btn.onclick = () => runCells([idx]);
        const from = document.createElement('button');
        from.type = 'button';
        from.className = 'cellRun cellRunFrom';
        from.textContent = '▶ From here';
        from.title = 'Run this code cell and all below it';
        from.onclick = () => runCells(codeCells().filter(n => n >= idx));
        const actions = document.createElement('div');
        actions.className = 'cellActions';
        actions.append(from, btn);
        input.append(actions);
    }
    updateExecUI();
}

// The rule cell is checked, not run in the kernel, and it is edited here: writing it first is what makes it worth something.
function wireRule() {
    const editable = !!(catalog?.execEnabled && execToken && active && page === active.page && page.endsWith('.ipynb') && active.rule !== undefined);
    const cell = $('document').querySelector('.cell.rule'), editor = $('ruleEditor');
    if (!editable) return;
    const button = (text, click) => Object.assign(element('button', text), {type: 'button', className: 'ruleButton', onclick: click});
    const open = () => {
        $('ruleSource').value = cell?.querySelector('pre code').textContent || '';
        $('ruleRemove').hidden = !cell;
        editor.hidden = false;
        editor.scrollIntoView({block: 'center'});
        $('ruleSource').focus();
    };
    const save = async source => {
        try {
            notice('');
            await postExec('rule', {experiment: active.id, source});
            editor.hidden = true;
            await renderPage(true);
        } catch (e) { notice(e.message); }
    };
    if (cell) {
        const index = Number(cell.dataset.cellIndex), run = cell.querySelector('.cellRun:not(.cellRunFrom)');
        run.dataset.label = '▶ Check';
        run.title = 'Check the rule on the published results';
        cell.querySelector('.cellRunFrom').hidden = true;
        cell.querySelector('.ruleHead').append(button('Edit', open));
        run.onclick = () => runCells([index]);
    } else {
        $('studyState').hidden = false;
        $('studyState').append(button('Add pass/fail rule', open));
    }
    $('ruleCancel').onclick = () => { editor.hidden = true; };
    $('ruleRemove').onclick = () => { if (confirm('Remove this rule and its result from the notebook?')) save(''); };
    editor.onsubmit = event => {
        event.preventDefault();
        if ($('ruleSource').value.trim()) save($('ruleSource').value);
        else notice('Write a rule first, or remove it.');
    };
}

async function pollExec() {
    if (execTimer) { clearTimeout(execTimer); execTimer = null; }
    if (!(catalog?.execEnabled && execToken && page?.endsWith('.ipynb'))) return;
    try {
        const wasRunning = !!execState.running;
        execState = await request('exec/status', {path: page});
        updateExecUI();
        const rev = await request('revision', {path: page});
        if (rev !== version) await renderPage(true);
        if (execState.running) {
            execTimer = setTimeout(pollExec, 500);
        } else if (wasRunning) {
            // One final refresh to guarantee last output flush is rendered.
            const finalRev = await request('revision', {path: page});
            if (finalRev !== version) await renderPage(true);
        }
    } catch (e) {
        notice(e.message);
    }
}

const codeCells = () => [...$('document').querySelectorAll('section.cell.code')]
    .map(s => Number(s.dataset.cellIndex)).filter(n => !Number.isNaN(n));

async function runCells(indices) {
    if (!page || !indices.length) return;
    const env = $('envSelect').value;
    try {
        notice('');
        execState = await postExec('exec', {path: page, cells: indices, env});
        updateExecUI();
        pollExec();
    } catch (e) {
        notice(e.message);
    }
}

async function initExec() {
    if (!(catalog?.execEnabled && execToken)) return;
    try {
        const info = await request('envs');
        execEnvs = info.envs || [];
        if (info.notice && localStorage.getItem('vc-kernel-notice') !== info.notice) notice(info.notice);     // once, not on every page
        localStorage.setItem('vc-kernel-notice', info.notice || '');
        const sel = $('envSelect');
        sel.replaceChildren(...execEnvs.map(e => {
            const opt = new Option(e.label, e.id);
            opt.title = e.python;
            return opt;
        }));
        const saved = localStorage.getItem('vc_notebook_env');
        if (saved && execEnvs.some(e => e.id === saved)) sel.value = saved;
        else if (execEnvs.length) sel.value = execEnvs[0].id;
        sel.onchange = () => localStorage.setItem('vc_notebook_env', sel.value);
        $('runAll').onclick = () => runCells(codeCells());
        $('stopKernel').onclick = async () => {
            try {
                execState = await postExec('interrupt', {path: page});
                updateExecUI();
            } catch (e) { notice(e.message); }
        };
        $('restartKernel').onclick = async () => {
            try {
                execState = await postExec('restart', {path: page});
                updateExecUI();
            } catch (e) { notice(e.message); }
        };
    } catch (e) {
        notice(e.message);
    }
}

// The exporter runs on the server, so a page opened later shows the same export.
function wireExport() {
    if (!catalog.exportEnabled || !execToken || route === '/blind') return;
    const box = $('exportBox'), scope = $('exportScope'), family = active ? active.family : query.get('family');
    const choices = [];
    if (active) choices.push([`This experiment: ${active.title}`, {experiment: active.id}]);
    else if (page && page !== catalog.page) choices.push(['This page and the experiments it links to', {page}]);
    const group = catalog.families?.find(f => f.id === family);
    if (group) choices.push([`Family: ${group.title} (${plural(group.count, 'experiment')})`, {family: group.id}]);
    choices.push([`Whole study (${plural(catalog.experiments.length, 'experiment')})`, {}]);
    scope.replaceChildren(...choices.map(([text], i) => new Option(text, i)));
    // A whole study can open on a conclusion: the one being read, unless another is chosen.
    const conclusions = catalog.conclusions || [], first = $('exportFirst');
    first.replaceChildren(new Option('The list of experiments', ''), ...conclusions.map(c => new Option(c.title, c.page, false, c.page === page)));
    const whole = () => Number(scope.value) === choices.length - 1;
    scope.onchange = () => { $('exportFirstField').hidden = !whole() || !conclusions.length; };
    scope.onchange();
    let timer;
    const show = ({state, folder, lines, cores, threads}) => {
        const running = state === 'running', field = $('exportThreads');
        if (!field.value) field.value = Math.min(localStorage.getItem('vc-export-threads') || threads, cores);
        field.max = cores;
        $('exportCores').textContent = `of ${cores} CPU cores. More is faster, but slows other work.`;
        scope.disabled = first.disabled = $('exportImages').disabled = field.disabled = $('exportStart').disabled = running;
        $('exportStop').hidden = !running;
        $('exportStatus').textContent = running ? 'Exporting to ' + folder
            : state === 'done' ? `Done. Open ${folder}/index.html` : state === 'failed' ? 'The export failed. Its incomplete folder was removed.'
            : state === 'stopped' ? 'Stopped. The incomplete folder was removed.' : 'New exports go to ' + folder;
        $('exportLog').textContent = lines.join('\n');
        $('exportLog').hidden = !lines.length;
        clearTimeout(timer);
        if (running && box.open) timer = setTimeout(update, 700);
    };
    const attempt = async action => {
        try { show(await action()); } catch (e) { $('exportStatus').textContent = e.message; }
    };
    const update = () => attempt(() => request('export'));
    $('export').hidden = false;
    $('export').onclick = () => { box.showModal(); update(); };
    $('exportStart').onclick = () => {
        if (!$('exportThreads').reportValidity()) return;
        const threads = $('exportThreads').valueAsNumber;
        localStorage.setItem('vc-export-threads', threads);
        attempt(() => postExec('export', {...choices[scope.value][1], small:$('exportImages').value === 'small', threads,
            ...(whole() && first.value ? {first:first.value} : {})}));
    };
    $('exportStop').onclick = () => attempt(() => postExec('export/stop', {}));
    $('exportClose').onclick = () => box.close();
}

function menu() {
    $('brand').textContent = catalog.title;
    const family = catalog.families?.find(f => f.id === active?.family);
    $('familyField').hidden = !family;
    if (family) {
        $('familyLink').textContent = family.title;
        $('familyLink').href = familyUrl(family.id);
    }
    if (route === '/blind') {
        $('studyNav').hidden = $('familyField').hidden = true;
        $('switch').hidden = false;
        $('switch').textContent = 'Leave blind vote ↗';
        $('switch').href = viewUrl(active, currentRun);
        return;
    }
    if (!active) return;
    const runs = active.comparisons;
    const toggle = $('switch');
    toggle.hidden = false;
    if (!showingViewer) {
        toggle.textContent = 'View images ↗';
        toggle.hidden = !runs.length;
        if (runs.length) toggle.href = viewUrl(active, currentRun || runs[0]);
        return;
    }
    $('comparisonField').hidden = false;
    $('comparison').replaceChildren(...runs.map(r => new Option(r.label, r.id)));
    $('comparison').value = currentRun.id;
    $('comparison').onchange = () => location.assign(viewUrl(active, {id:$('comparison').value}));
    $('blind').hidden = !catalog.blindEnabled;
    $('blind').href = blindUrl(active, currentRun);
    toggle.hidden = !active.page;
    toggle.textContent = 'Read experiment ↗';
    toggle.href = expUrl(active) + '?' + new URLSearchParams({run:currentRun.id});
}

function matching(search) {
    const words = search.toLowerCase().replaceAll(',', '').trim().split(/\s+/);
    if (!words[0]) return catalog.experiments;
    return catalog.experiments.filter(e => {
        const text = [e.directory, e.id, e.title, e.question, e.summary, ...(e.tags || []).flatMap(t => [t.label, t.note]), e.date, ...e.comparisons.map(r=>r.label)]
            .join(' ').replaceAll(',','').toLowerCase();
        return words.every(w => text.includes(w));
    });
}

// Experiments with a hiding tag stay out of the lists until the checkbox of the experiments page asks for them.
const hiding = e => (e.tags || []).filter(t => t.hide);
let showHidden = false;
try { showHidden = localStorage.getItem('vc_notebook_show_hidden') === 'yes'; } catch { /* Storage may be blocked. */ }
const listed = e => showHidden || !hiding(e).length;

// The state of the work on an experiment. Only a server that may run cells may also write one to a notebook.
const STATES = ['active', 'paused', 'completed', 'completed:positive', 'completed:negative', 'inconclusive', 'archived', 'abandoned'];
const capital = s => (s[0].toUpperCase() + s.slice(1)).replace(':', ': ');
const stateClass = s => 'state ' + s.replace(':', ' ');
// "completed" finds both outcomes too.
const hasState = (e, s) => s === 'none' ? !e.state : e.state === s || !!e.state?.startsWith(s + ':');
const inState = e => !stateFilter || hasState(e, stateFilter);

function stateBadge(e, changed) {
    if (e.state === undefined) return null;      // a server started before states existed
    if (!(catalog.execEnabled && execToken && e.page?.endsWith('.ipynb')))
        return e.state ? Object.assign(element('span', capital(e.state)), {className: stateClass(e.state)}) : null;
    const select = document.createElement('select');
    const show = () => { select.className = stateClass(e.state || 'unset'); select.value = e.state || ''; };
    select.add(new Option('No state', ''));
    for (const s of STATES) select.add(new Option(capital(s), s));
    select.setAttribute('aria-label', 'State of ' + e.title);
    select.onchange = async () => {
        try {
            notice('');
            await postExec('state', {experiment: e.id, state: select.value});
            e.state = select.value;
            changed?.();
        } catch (error) { notice(error.message); }
        show();
    };
    show();
    return select;
}

function stateChoice(entries) {
    $('state').hidden = !entries.some(e => e.state !== undefined);
    const select = $('state'), n = s => entries.filter(e => hasState(e, s)).length;
    select.replaceChildren(new Option(`All states (${entries.length})`, ''),
        ...STATES.map(s => new Option(`${capital(s)} (${n(s)})`, s)), new Option(`No state (${n('none')})`, 'none'));
    select.value = stateFilter;
}

// The verdict of an experiment's own pass/fail rule. "open" is every rule without a valid verdict.
const VERDICTS = {passed: 'Passed', failed: 'Failed', error: 'Rule could not be checked', changed: 'Check rule again', unchecked: 'Rule not checked yet'};
const settled = e => e.rule && (['passed', 'failed'].includes(e.rule.verdict) ? e.rule.verdict : 'open');
const byRule = e => !verdictFilter || (settled(e) || 'none') === verdictFilter;

function verdictBadge(e) {
    if (!e.rule) return null;
    const a = link(VERDICTS[e.rule.verdict], expUrl(e) + '#pass-fail-rule');
    a.className = 'verdict ' + e.rule.verdict;
    const when = e.rule.defined && `Rule set ${date(e.rule.defined)}, ${e.rule.after_results ? 'after' : 'before'} there were results.`;
    a.title = [when, e.rule.checked && `Checked ${date(e.rule.checked)}.`].filter(Boolean).join(' ');
    return a;
}

function verdictChoice(entries) {
    const select = $('verdict'), n = v => entries.filter(e => (settled(e) || 'none') === v).length;
    select.hidden = !verdictFilter && !catalog.experiments.some(e => e.rule);
    select.replaceChildren(new Option('Any rule result', ''), ...[['passed', 'Passed'], ['failed', 'Failed'], ['open', 'Not checked'], ['none', 'No rule']]
        .map(([v, label]) => new Option(`${label} (${n(v)})`, v)));
    select.value = verdictFilter;
}

function hiddenChoice(entries) {
    const hidden = entries.filter(e => hiding(e).length);
    const labels = [...new Set(hidden.flatMap(e => hiding(e).map(t => t.label)))];
    $('hiddenField').hidden = !hidden.length;
    $('hiddenLabel').textContent = `Show ${labels.join(', ')} (${hidden.length})`;
    $('showHidden').checked = showHidden;
}

function studyRow(e, sortMode = 'date', showFamily = false) {
    const row = document.createElement('div');
    row.className = 'study';
    const stamp = (sortMode === 'updated' || sortMode === 'updated-flat') && e.updated ? e.updated : e.date;
    const [day, time] = date(stamp).split(' ');
    const when = element('time', day);
    when.dateTime = stamp;
    when.title = e.updated ? `Created ${date(e.date)} · Updated ${date(e.updated)}` : date(e.date);
    when.append(element('span', time));
    const body = document.createElement('div');
    body.className = 'studyBody';
    const run = e.comparisons[0];
    const title = link(e.title, e.page || !run ? expUrl(e) : viewUrl(e,run));
    title.title = e.directory + '/';
    body.append(title);
    if (showFamily && e.family) {
        const fam = catalog.families.find(f => f.id === e.family);
        if (fam) {
            const tag = element('small', ' · ' + fam.title);
            tag.style.color = 'var(--muted)';
            body.append(tag);
        }
    }
    for (const t of e.tags || []) body.append(Object.assign(element('span', t.label), {className: 'tag ' + t.color, title: t.note}));
    for (const t of e.tags || []) if (t.note) body.append(Object.assign(element('p', t.note), {className: 'tagNote ' + t.color}));
    if (e.question) body.append(element('p', e.question));
    row.append(when, body);
    const side = document.createElement('div');
    side.className = 'studySide';
    if (run) {
        const images = link(plural(e.comparisons.length, 'comparison') + ' ↗', viewUrl(e,run));
        images.setAttribute('aria-label', 'Compare images for ' + e.title);
        side.append(images);
    } else side.append(element('small', 'Notebook only'));
    const verdict = verdictBadge(e);
    if (verdict) side.append(verdict);
    const state = stateBadge(e, browse);
    if (state) side.append(state);
    row.append(side);
    return row;
}

function browse() {
    const selected = catalog.families.find(f => f.id === query.get('family'));
    const search = $('filter').value;
    const sortMode = $('sort')?.value || 'date';
    $('conclusionsTab').href = familyUrl(selected?.id, search, sortMode, 'conclusions');
    const byKey = e => Date.parse((sortMode === 'updated' || sortMode === 'updated-flat') ? (e.updated || e.date) : e.date) || 0;
    const matches = [...matching(search)].sort((a, b) => byKey(b) - byKey(a));
    const entries = matches.filter(e => listed(e) && inState(e) && byRule(e));
    const inFamily = (e, fid) => e.family === fid || (fid && e.family.startsWith(fid + '/'));
    const directGroups = new Map(catalog.families.map(f => [f.id, []]));
    const subtreeGroups = new Map(catalog.families.map(f => [f.id, []]));
    for (const e of entries) {
        directGroups.get(e.family)?.push(e);
        for (const f of catalog.families) {
            if (inFamily(e, f.id)) subtreeGroups.get(f.id).push(e);
        }
    }
    const visible = selected ? (subtreeGroups.get(selected.id) || []) : entries;
    const here = matches.filter(e => !selected || inFamily(e, selected.id));
    hiddenChoice(here);
    stateChoice(here.filter(e => listed(e) && byRule(e)));
    verdictChoice(here.filter(e => listed(e) && inState(e)));
    const count = visible.reduce((sum,e) => sum + e.comparisons.length, 0);
    $('collection').textContent = selected?.title || 'All experiments';
    $('totals').textContent = plural(visible.length, 'experiment') + ' · ' + plural(count, 'comparison');
    if (selected?.id) $('totals').append(element('div', 'experiments/' + selected.id + '/'));
    document.title = (selected ? selected.title + ' · ' : '') + catalog.title;
    $('indexBook').hidden = !catalog.page;
    if (catalog.page) $('indexBook').href = pageLink(catalog.page);
    const nav = $('families'), root = $('groups');
    nav.replaceChildren();
    root.replaceChildren();
    function choice(id, title, n, depth = 0) {
        const a = link(title, familyUrl(id, search, sortMode));
        if (depth > 0) {
            a.className = 'subfamily';
            a.style.paddingLeft = (12 + depth * 16) + 'px';
        }
        a.append(element('span', n));
        if (id === selected?.id) a.setAttribute('aria-current', 'page');
        nav.append(a);
    }
    // Hierarchical order: sort siblings at each level by latest update when sortMode === 'updated'
    function orderHierarchy(parentId = '') {
        const kids = catalog.families.filter(f => (f.parent || '') === parentId && (parentId !== '' || f.depth === 0));
        if (sortMode === 'updated') {
            kids.sort((a, b) => {
                const la = subtreeGroups.get(a.id)?.[0], lb = subtreeGroups.get(b.id)?.[0];
                return (lb ? byKey(lb) : 0) - (la ? byKey(la) : 0);
            });
        }
        const out = [];
        for (const k of kids) {
            out.push(k);
            if (k.id) out.push(...orderHierarchy(k.id));
        }
        return out;
    }
    const orderedFamilies = orderHierarchy('');
    choice(undefined, 'All families', entries.length, 0);
    for (const family of orderedFamilies) {
        choice(family.id, family.depth > 0 ? (family.shortTitle || family.title) : family.title, (subtreeGroups.get(family.id) || []).length, family.depth || 0);
    }
    if (!selected && sortMode === 'updated-flat') {
        const section = document.createElement('section');
        for (const e of entries) section.append(studyRow(e, sortMode, true));
        if (entries.length) root.append(section);
    } else {
        const sectionsToShow = orderedFamilies.filter(family => {
            const items = directGroups.get(family.id) || [];
            if (!items.length) return false;
            if (!selected) return true;
            return family.id === selected.id || (selected.id && family.id.startsWith(selected.id + '/'));
        });
        const showHeadings = !selected || sectionsToShow.length > 1 || (sectionsToShow[0]?.id !== selected.id);
        for (const family of sectionsToShow) {
            const items = directGroups.get(family.id) || [];
            const section = document.createElement('section');
            if (showHeadings) {
                const heading = document.createElement('h2');
                const label = selected && family.id.startsWith(selected.id + '/')
                    ? family.title.slice(selected.title.length).replace(/^\s*\/\s*/, '')
                    : family.title;
                heading.append(link(label || family.title, familyUrl(family.id, search, sortMode)), element('span', items.length));
                section.append(heading);
            }
            for (const e of items) section.append(studyRow(e, sortMode, false));
            root.append(section);
        }
    }
    if (!visible.length) {
        root.append(element('p', here.some(listed) ? 'No experiment here has this state or rule result. ' : here.length ? 'Every experiment here is hidden by its tag. ' : 'No experiments match this search. '), link('Clear filters', '/notebook'));
    }
}

function directory() {
    const root = $('directory');
    root.replaceChildren();
    if (active && page === active.page) return;
    const existing = new Set([...$('document').querySelectorAll('a')].map(a => a.getAttribute('href')));
    const missing = catalog.experiments.filter(e => !existing.has(expUrl(e)) && listed(e));
    if (!missing.length) return;
    const title = document.createElement('h2');
    title.textContent = page ? 'Additional experiments' : 'Experiments';
    root.append(title);
    for (const e of missing) {
        const a = link(format(e), e.page || !e.comparisons.length ? expUrl(e) : viewUrl(e,e.comparisons[0]));
        a.className = 'entry';
        if (e.question) a.append(Object.assign(document.createElement('small'), {textContent:e.question}));
        root.append(a);
    }
}

function filterIndex() {
    const words = $('search').value.toLowerCase().replaceAll(',', '').trim();
    $('matches').hidden = !words;
    $('document').hidden = $('directory').hidden = !!words;
    if (!words) return;
    const count = document.createElement('small');
    const found = matching(words), entries = found.filter(listed);
    count.textContent = plural(entries.length, 'experiment') + (found.length > entries.length ? ` · ${found.length - entries.length} hidden by tags` : '');
    $('matches').replaceChildren(count);
    for (const e of entries) {
        const a = link(format(e), e.page || !e.comparisons.length ? expUrl(e) : viewUrl(e,e.comparisons[0]));
        a.className = 'entry';
        if (e.question) a.append(Object.assign(document.createElement('small'),{textContent:e.question}));
        $('matches').append(a);
    }
}

// Keep code inputs and outputs together. Markdown files arrive as one cell,
// so first split at rendered headings (never at text inside code fences).
function foldSections(doc, expanded) {
    if (doc.querySelector('.markdown > h2')?.id !== 'summary') return;
    for (const cell of doc.querySelectorAll(':scope > .markdown')) {
        let part = cell;
        for (const node of [...cell.childNodes]) {
            if (node.matches?.('h2:not(#summary), h3') && node !== cell.firstElementChild) {
                const next = cell.cloneNode(false);
                next.dataset.cell = cell.dataset.cell + '-' + node.id;
                part.after(next);
                part = next;
            }
            if (part !== cell) part.append(node);
        }
    }
    let section, group;
    for (const cell of [...doc.children]) {
        const heading = cell.matches('.markdown') && cell.firstElementChild;
        if (heading && heading.matches('h2:not(#summary), h3')) {
            const details = document.createElement('details');
            details.className = 'notebookSection';
            details.dataset.cell = cell.dataset.cell;
            details.open = expanded.has(heading.id);
            const summary = document.createElement('summary');
            summary.append(heading);
            details.append(summary);
            if (heading.tagName === 'H2') section = null;
            if (section) section.append(details);
            else cell.before(details);
            if (heading.tagName === 'H2') section = details;
            group = details;
        }
        if (group) group.append(cell);
    }
}

function revealHeading(hash) {
    const target = $(decodeURIComponent(hash.slice(1)));
    if (!target || !$('document').contains(target)) return;
    for (let d = target.closest('details'); d; d = d.parentElement.closest('details')) d.open = true;
    return target;
}

// Open ancestors before the browser (or the offline reader) follows a
// fragment, including repeated clicks on the currently selected heading.
document.addEventListener('click', event => {
    const href = event.target.closest('a')?.getAttribute('href');
    if (href?.startsWith('#') && !href.startsWith('#/')) revealHeading(href);
}, true);
if (!saved) window.addEventListener('hashchange', () => revealHeading(location.hash)?.scrollIntoView());

// One button starts and ends editing. The page is not redrawn meanwhile, whatever else changes in the study.
async function toggleEdit() {
    const button = $('edit'), status = (text, error = false) => {
        $('editStatus').textContent = text;
        $('editStatus').classList.toggle('error', error);
    };
    button.disabled = true;
    try {
        notice('');
        if (!editor) {
            opened = new Set([...$('document').querySelectorAll('details[open] > summary > [id]')].map(h => h.id));
            const {edit} = await import('./edit.js');
            editor = await edit({doc: $('document'), path: page, request, post: postExec, status});
        } else {
            await editor.flush();
            if (editor.dirty() && !confirm('Some changes could not be saved. Leave editing and lose them?')) return;
            const back = editor.close();
            editor = null;
            status('');
            await renderPage(true, opened);
            back();
        }
    } catch (e) {
        notice(e.message);
    } finally {
        button.disabled = false;
        button.textContent = editor ? '✓ Done' : '✎ Edit';
        button.title = editor ? 'Show the finished page. Changes are already saved.' : 'Change the text of this page';
        button.setAttribute('aria-pressed', String(!!editor));
        updateExecUI();
    }
}

async function renderPage(refresh = false, keep = []) {
    if (editor) return;
    const doc = $('document');
    const old = [...doc.children].find(el => el.getBoundingClientRect().bottom >= 0);
    const top = old?.getBoundingClientRect().top;
    const file = page ? await request('page', {path:page}) : null;
    // Direct file bookmarks can refer to an experiment's former flat path.
    if (file && !active && route.startsWith('/read/')) {
        page = file.path;
        active = catalog.experiments.find(e => e.page === page);
        if (active) {
            currentRun = active.comparisons[0];
            menu();
        }
    }
    version = file?.version;
    displayed = true;
    $('reader').hidden = false;
    $('studyPath').hidden = !active?.family;
    if (active?.family) $('studyPath').textContent = active.directory + '/';
    const state = active && page === active.page && stateBadge(active);
    $('studyState').hidden = !state;
    $('studyState').replaceChildren(...(state ? [state] : []));
    $('headings').replaceChildren();
    $('download').hidden = !page;
    $('editBox').hidden = !(page && catalog.execEnabled && execToken);
    $('edit').onclick = toggleEdit;
    $('live').textContent = file ? (page.endsWith('.ipynb') ? file.count + ' saved cells' : 'Markdown') : 'Index';
    if (file) {
        // The server escapes code, disables raw HTML, and sanitizes rich outputs.
        const expanded = new Set([...doc.querySelectorAll('details[open] > summary > [id]')].map(h => h.id).concat([...keep]));
        doc.innerHTML = file.html;
        foldSections(doc, expanded);
        for (const a of doc.querySelectorAll('a')) {
            // Notebook links should also work on a different local preview port.
            if (a.hostname === '127.0.0.1' && a.port === '8624' && ['/view','/notebook','/blind'].includes(a.pathname))
                a.href = a.pathname + a.search + a.hash;
        }
        for (const table of doc.querySelectorAll('table')) {
            const wrapper = document.createElement('div');
            wrapper.className = 'tableWrap';
            table.before(wrapper);
            wrapper.append(table);
            if (table.querySelector('img')) table.className = 'plates';
        }
        for (const heading of file.toc) {
            if (heading.level === 'h3' && $(heading.id)?.closest('.notebookSection')) continue;
            const a = link(heading.title, '#' + heading.id);
            a.className = heading.level;
            a.onclick = event => {
                if (!editor) return;
                event.preventDefault();
                editor.find(heading.title);
            };
            $('headings').append(a);
        }
        $('download').textContent = 'Download ' + page.split('.').pop() + ' ↓';
        $('download').href = assetLink(page);
        wireCellRunButtons();
        wireRule();
        updateExecUI();
    } else {
        const h1 = document.createElement('h1');
        h1.textContent = active?.title || catalog.title;
        doc.replaceChildren(h1);
        if (active) for (const r of active.comparisons) doc.append(link(r.label, viewUrl(active,r)));
    }
    if (!active && !catalog.families?.length && (!page || page === catalog.page)) {
        directory();
        $('search').hidden = catalog.experiments.length < 5;
        $('search').oninput = filterIndex;
        filterIndex();
    }
    $('related').replaceChildren();
    for (const name of (active?.notes || catalog.notes)) {
        if (name === page || name.includes('/')) continue;
        $('related').append(link(name, pageLink(name)));
    }
    const notes = (active?.notes || catalog.notes).filter(name => name.includes('/'));
    if (notes.length) {
        const picker = document.createElement('select');
        picker.setAttribute('aria-label','Additional notes');
        picker.add(new Option('Supporting notes…',''));
        for (const name of notes) picker.add(new Option(name.replace(/^notes\//,''),pageLink(name)));
        picker.onchange = () => {if (picker.value) location.assign(picker.value);};
        $('related').append(picker);
    }
    document.title = (doc.querySelector('h1')?.textContent || catalog.title) + ' · Notebook';
    if (refresh && old) {
        const next = [...doc.children].find(el => el.dataset.cell === old.dataset.cell);
        if (next) window.scrollBy(0, next.getBoundingClientRect().top - top);
        $('live').textContent += ' · updated';
    } else if (here.hash) {
        revealHeading(here.hash)?.scrollIntoView();
    }
}

async function followSaves() {
    if (saved) return;
    if (!document.hidden && displayed && !editor) {
        try {
            const latest = await request('catalog');
            const next = latest.experiments.find(e => active?.id === e.id);
            // A writer can briefly leave an incomplete JSON file. Keep the last
            // good page and camera until a complete snapshot is available.
            if (active && !next) throw Error(latest.errors.join('\n') || 'This experiment has moved.');
            if (JSON.stringify(catalog) !== JSON.stringify(latest)) {
                if (!!catalog.families?.length !== !!latest.families?.length ||
                    (active && active.page !== next.page)) {
                    location.reload();
                    return;
                }
                catalog = latest;
                active = next;
                if (active) {
                    const run = active.comparisons.find(r => r.id === currentRun?.id);
                    if (showingViewer && (!run || run.version !== currentRun.version)) {
                        location.reload();
                        return;
                    }
                    currentRun = run || active.comparisons[0];
                }
                menu();
                if (!$('library').hidden) browse();
                else if (!active && !catalog.families?.length && (!page || page === catalog.page)) {
                    directory();
                    filterIndex();
                }
            }
            if (page && version !== await request('revision', {path:page})) await renderPage(true);
            notice(latest.errors.join('\n'));
        } catch (e) {
            notice('Waiting for a saved copy. ' + e.message);
        }
    }
    setTimeout(followSaves, 2500);
}

async function start() {
    catalog = await request('catalog');
    notice(catalog.errors.join('\n'));
    const conclusions = route === '/notebook' && query.get('section') === 'conclusions';
    const concluding = conclusions || catalog.conclusions?.some(c => route === '/read/' + c.page);
    $(concluding ? 'conclusionsTab' : 'experimentsTab').setAttribute('aria-current', 'page');
    if (conclusions) {
        $('brand').textContent = catalog.title;
        $('experimentsTab').href = familyUrl(query.get('family'), query.get('q'), query.get('sort'));
        $('conclusions').hidden = false;
        if (catalog.conclusions?.length) $('conclusionList').replaceChildren(...catalog.conclusions.map(c => {
            const item = document.createElement('article');
            const title = document.createElement('h2');
            title.append(link(c.title, pageLink(c.page)));
            item.append(title, element('p', c.text));
            return item;
        }));
        wireExport();
        document.title = 'Conclusions · ' + catalog.title;
        return;
    }
    const id = route.startsWith('/experiment/') ? route.slice(12) : query.get('experiment');
    const selected = catalog.experiments.find(e => e.id === (id || catalog.home)) || catalog.experiments[0];
    if (id && selected?.id !== id) throw Error('Experiment unavailable. ' + catalog.errors.join('\n'));
    const grouped = catalog.families?.length;
    const single = !grouped && catalog.experiments.length === 1 && !catalog.page;
    showingViewer = route === '/view' || (route === '/' && (id || catalog.start === 'viewer' ||
                    (!grouped && !catalog.page && !selected?.page && selected?.comparisons.length)));
    if (route.startsWith('/read/')) page = route.slice(6);
    else if (route.startsWith('/experiment/') || route === '/blind' || showingViewer || single) active = selected;
    if (active) {
        currentRun = active.comparisons.find(r => r.id === query.get('run')) || active.comparisons[0];
        page = active.page;
    } else if (!grouped) page ??= catalog.page;
    if (!currentRun) showingViewer = false;
    if (route === '/blind') {
        const chosen = active?.comparisons.find(r => r.id === query.get('run'));
        if (!id || !chosen) throw Error('A blind vote link needs an experiment and one of its comparisons.');
        menu();
        $('viewer').hidden = false;
        document.title = 'Blind vote · ' + catalog.title;
        const {blind} = await import('./blind.js');
        return blind(query, active, chosen, {request, post:postExec, notice});
    }
    menu();
    wireExport();
    if (showingViewer) {
        page = null;
        const data = await request('comparison', {experiment:active.id, run:currentRun.id});
        $('question').textContent = active.question || active.title;
        $('published').textContent = date(currentRun.date) + ' ' + currentRun.date.slice(19);
        $('viewer').hidden = false;
        document.title = active.title + ' · ' + currentRun.label;
        await viewer(data, catalog.extensions, active, currentRun);
        displayed = true;
    } else if (grouped && !active && !page) {
        $('library').hidden = false;
        $('filter').value = query.get('q') || '';
        const sort = $('sort');
        if (sort) {
            const key = 'vc_notebook_sort';
            const valid = value => [...sort.options].some(option => option.value === value);
            const preferredSort = () => {
                try {
                    const value = localStorage.getItem(key);
                    if (valid(value)) return value;
                } catch { /* Storage may be blocked, especially for offline exports. */ }
                return 'date';
            };
            const requested = query.get('sort');
            sort.value = valid(requested) ? requested : preferredSort();
            sort.onchange = () => {
                try { localStorage.setItem(key, sort.value); } catch { /* Keep URL sorting available. */ }
                history.replaceState(null, '', familyUrl(query.get('family'), $('filter').value, sort.value));
                browse();
            };
        }
        $('filter').oninput = () => {
            history.replaceState(null, '', familyUrl(query.get('family'), $('filter').value, $('sort')?.value || 'date'));
            browse();
        };
        $('state').onchange = () => {
            stateFilter = $('state').value;
            history.replaceState(null, '', familyUrl(query.get('family'), $('filter').value, $('sort')?.value || 'date'));
            browse();
        };
        $('verdict').onchange = () => {
            verdictFilter = $('verdict').value;
            history.replaceState(null, '', familyUrl(query.get('family'), $('filter').value, $('sort')?.value || 'date'));
            browse();
        };
        $('showHidden').onchange = () => {
            showHidden = $('showHidden').checked;
            try { localStorage.setItem('vc_notebook_show_hidden', showHidden ? 'yes' : 'no'); } catch { /* This page only. */ }
            browse();
        };
        browse();
        displayed = true;
    } else {
        await initExec();
        await renderPage();
        if (catalog?.execEnabled && execToken && page?.endsWith('.ipynb')) pollExec();
    }
    setTimeout(followSaves, 2500);
}

start().catch(e => notice(e.message));
