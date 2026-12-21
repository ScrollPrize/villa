import {viewer} from './viewer.js';

const $ = id => document.getElementById(id);
const query = new URLSearchParams(location.search);
const route = decodeURIComponent(location.pathname);
const link = (text, url) => Object.assign(document.createElement('a'), {textContent:text, href:url});
const expUrl = e => '/experiment/' + encodeURIComponent(e.id);
const viewUrl = (e, r) => '/view?' + new URLSearchParams({experiment:e.id, run:r.id});
const date = s => s.slice(0, 16).replace('T', ' ');
const format = e => date(e.date) + '  ·  ' + e.title;
const pageLink = page => '/read/' + page.split('/').map(encodeURIComponent).join('/');
const assetLink = page => '/files/' + page.split('/').map(encodeURIComponent).join('/');
const familyUrl = (id, search = '', sort = '') => {
    const params = new URLSearchParams();
    if (id != null) params.set('family', id);
    if (search) params.set('q', search);
    if (sort && sort !== 'date') params.set('sort', sort);
    return '/notebook' + (params.size ? '?' + params : '');
};
const element = (tag, text) => Object.assign(document.createElement(tag), {textContent:text});
const plural = (n, noun) => n + ' ' + noun + (n === 1 ? '' : 's');
const execToken = document.querySelector('meta[name="vc-exec-token"]')?.content || '';
let catalog, active, showingViewer, displayed, page, currentRun, version;
let execEnvs = [], execState = {running:false}, execTimer = null;

function notice(message) {
    $('notice').textContent = message;
    $('notice').hidden = !message;
}

async function request(path, params = {}) {
    const response = await fetch('/api/' + path + '?' + new URLSearchParams(params));
    if (!response.ok) throw Error(await response.text());
    return response.json();
}

async function postExec(endpoint, payload) {
    const response = await fetch('/api/' + endpoint, {
        method: 'POST',
        headers: {'Content-Type': 'application/json', 'X-VC-Token': execToken},
        body: JSON.stringify(payload),
    });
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
    $('runAll').disabled = running || !execEnvs.length;
    $('stopKernel').hidden = !running;
    $('restartKernel').disabled = !execEnvs.length;
    $('envSelect').disabled = running;
    const status = $('execStatus');
    status.className = running ? 'running' : (execState.error ? 'error' : '');
    if (running) {
        status.textContent = busyCell != null ? `Running cell ${busyCell + 1}…` : 'Starting kernel…';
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
        sec.classList.toggle('running', isThis);
        const btn = sec.querySelector('.cellRun');
        if (btn) {
            btn.disabled = running || !execEnvs.length;
            btn.textContent = isThis ? 'Running…' : '▶ Run';
        }
    }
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
        input.append(btn);
    }
    updateExecUI();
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
        $('runAll').onclick = () => {
            const indices = [...$('document').querySelectorAll('section.cell.code')]
                .map(s => Number(s.dataset.cellIndex))
                .filter(n => !Number.isNaN(n));
            runCells(indices);
        };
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

function menu() {
    $('brand').textContent = catalog.title;
    const select = $('experiment');
    select.replaceChildren();
    if (!active) select.add(new Option('Choose an experiment…', ''));
    $('familyField').hidden = true;
    if (catalog.families?.length) {
        const groups = new Map();
        for (const family of catalog.families) {
            const group = document.createElement('optgroup');
            group.label = family.title;
            groups.set(family.id, group);
            select.append(group);
            if (family.id === active?.family) {
                $('familyLink').textContent = family.title;
                $('familyLink').href = familyUrl(family.id);
                $('familyField').hidden = false;
            }
        }
        for (const e of catalog.experiments) {
            groups.get(e.family).append(new Option(e.title + '  ·  ' + date(e.date), e.id));
        }
    } else {
        for (const e of catalog.experiments) select.add(new Option(format(e), e.id));
    }
    select.value = active?.id || '';
    $('experimentField').hidden = !catalog.experiments.length;
    select.onchange = () => {
        const e = catalog.experiments.find(study => study.id === select.value);
        if (!e) return;
        const run = e.comparisons[0];
        location.assign((showingViewer || !e.page) && run ? viewUrl(e, run) : expUrl(e));
    };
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
    toggle.hidden = !active.page;
    toggle.textContent = 'Read experiment ↗';
    toggle.href = expUrl(active) + '?' + new URLSearchParams({run:currentRun.id});
}

function matching(search) {
    const words = search.toLowerCase().replaceAll(',', '').trim().split(/\s+/);
    if (!words[0]) return catalog.experiments;
    return catalog.experiments.filter(e => {
        const text = [e.directory, e.id, e.title, e.question, e.summary, e.date, ...e.comparisons.map(r=>r.label)]
            .join(' ').replaceAll(',','').toLowerCase();
        return words.every(w => text.includes(w));
    });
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
    if (e.question) body.append(element('p', e.question));
    row.append(when, body);
    if (run) {
        const images = link(plural(e.comparisons.length, 'comparison') + ' ↗', viewUrl(e,run));
        images.setAttribute('aria-label', 'Compare images for ' + e.title);
        row.append(images);
    } else row.append(element('small', 'Notebook only'));
    return row;
}

function browse() {
    const selected = catalog.families.find(f => f.id === query.get('family'));
    const search = $('filter').value;
    const sortMode = $('sort')?.value || 'date';
    const byKey = e => Date.parse((sortMode === 'updated' || sortMode === 'updated-flat') ? (e.updated || e.date) : e.date) || 0;
    const entries = [...matching(search)].sort((a, b) => byKey(b) - byKey(a));
    const groups = new Map(catalog.families.map(f => [f.id, []]));
    for (const e of entries) groups.get(e.family).push(e);
    const visible = selected ? groups.get(selected.id) : entries;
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
    function choice(id, title, n) {
        const a = link(title, familyUrl(id, search, sortMode));
        a.append(element('span', n));
        if (id === selected?.id) a.setAttribute('aria-current', 'page');
        nav.append(a);
    }
    const orderedFamilies = sortMode === 'updated'
        ? [...catalog.families].sort((a, b) => {
            const la = groups.get(a.id)[0], lb = groups.get(b.id)[0];
            return (lb ? byKey(lb) : 0) - (la ? byKey(la) : 0);
        })
        : catalog.families;
    choice(undefined, 'All families', entries.length);
    for (const family of orderedFamilies) {
        choice(family.id, family.title, groups.get(family.id).length);
    }
    if (!selected && sortMode === 'updated-flat') {
        const section = document.createElement('section');
        for (const e of entries) section.append(studyRow(e, sortMode, true));
        if (entries.length) root.append(section);
    } else {
        for (const family of orderedFamilies) {
            const items = groups.get(family.id);
            if (!items.length || (selected && selected !== family)) continue;
            const section = document.createElement('section');
            if (!selected) {
                const heading = document.createElement('h2');
                heading.append(link(family.title, familyUrl(family.id, search, sortMode)), element('span', items.length));
                section.append(heading);
            }
            for (const e of items) section.append(studyRow(e, sortMode, false));
            root.append(section);
        }
    }
    if (!visible.length) {
        root.append(element('p', 'No experiments match this search. '), link('Clear filters', familyUrl(undefined, '', sortMode)));
    }
}

function directory() {
    const root = $('directory');
    root.replaceChildren();
    if (active && page === active.page) return;
    const existing = new Set([...$('document').querySelectorAll('a')].map(a => a.pathname));
    const missing = catalog.experiments.filter(e => !existing.has(expUrl(e)));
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
    const entries = matching(words);
    count.textContent = plural(entries.length, 'experiment');
    $('matches').replaceChildren(count);
    for (const e of entries) {
        const a = link(format(e), e.page || !e.comparisons.length ? expUrl(e) : viewUrl(e,e.comparisons[0]));
        a.className = 'entry';
        if (e.question) a.append(Object.assign(document.createElement('small'),{textContent:e.question}));
        $('matches').append(a);
    }
}

async function renderPage(refresh = false) {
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
    $('headings').replaceChildren();
    $('download').hidden = !page;
    $('live').textContent = file ? (page.endsWith('.ipynb') ? file.count + ' saved cells' : 'Markdown') : 'Index';
    if (file) {
        // The server escapes code, disables raw HTML, and sanitizes rich outputs.
        doc.innerHTML = file.html;
        for (const a of doc.querySelectorAll('a')) {
            // Notebook links should also work on a different local preview port.
            if (a.hostname === '127.0.0.1' && a.port === '8624' && ['/view','/notebook'].includes(a.pathname))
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
            const a = link(heading.title, '#' + heading.id);
            a.className = heading.level;
            $('headings').append(a);
        }
        $('download').textContent = 'Download ' + page.split('.').pop() + ' ↓';
        $('download').href = assetLink(page);
        wireCellRunButtons();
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
    } else if (location.hash) {
        $(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView();
    }
}

async function followSaves() {
    if (!document.hidden && displayed) {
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
    const id = route.startsWith('/experiment/') ? route.slice(12) : query.get('experiment');
    const selected = catalog.experiments.find(e => e.id === (id || catalog.home)) || catalog.experiments[0];
    if (id && selected?.id !== id) throw Error('Experiment unavailable. ' + catalog.errors.join('\n'));
    const grouped = catalog.families?.length;
    const single = !grouped && catalog.experiments.length === 1 && !catalog.page;
    showingViewer = route === '/view' || (route === '/' && (id || catalog.start === 'viewer' ||
                    (!grouped && !catalog.page && !selected?.page && selected?.comparisons.length)));
    if (route.startsWith('/read/')) page = route.slice(6);
    else if (route.startsWith('/experiment/') || showingViewer || single) active = selected;
    if (active) {
        currentRun = active.comparisons.find(r => r.id === query.get('run')) || active.comparisons[0];
        page = active.page;
    } else if (!grouped) page ??= catalog.page;
    if (!currentRun) showingViewer = false;
    menu();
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
        const initSort = query.get('sort') || 'date';
        if ($('sort')) {
            $('sort').value = ['date', 'updated', 'updated-flat'].includes(initSort) ? initSort : 'date';
            $('sort').onchange = () => {
                history.replaceState(null, '', familyUrl(query.get('family'), $('filter').value, $('sort').value));
                browse();
            };
        }
        $('filter').oninput = () => {
            history.replaceState(null, '', familyUrl(query.get('family'), $('filter').value, $('sort')?.value || 'date'));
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
