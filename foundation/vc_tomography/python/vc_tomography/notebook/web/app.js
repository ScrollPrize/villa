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
let catalog, active, showingViewer, displayed, page, currentRun, version;

function notice(message) {
    $('notice').textContent = message;
    $('notice').hidden = !message;
}

async function request(path, params = {}) {
    const response = await fetch('/api/' + path + '?' + new URLSearchParams(params));
    if (!response.ok) throw Error(await response.text());
    return response.json();
}

function menu() {
    const select = $('experiment');
    select.replaceChildren();
    if (!active) select.add(new Option('Choose an experiment…', ''));
    for (const e of catalog.experiments) select.add(new Option(format(e), e.id));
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
    const entries = catalog.experiments.filter(e => {
        const text = [e.title,e.question,e.summary,e.date,...e.comparisons.map(r=>r.label)]
            .join(' ').replaceAll(',','').toLowerCase();
        return words.split(/\s+/).every(w => text.includes(w));
    });
    count.textContent = entries.length + (entries.length === 1 ? ' experiment' : ' experiments');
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
    version = file?.version;
    displayed = true;
    $('reader').hidden = false;
    $('headings').replaceChildren();
    $('download').hidden = !page;
    $('live').textContent = file ? (page.endsWith('.ipynb') ? file.count + ' saved cells' : 'Markdown') : 'Index';
    if (file) {
        // The server escapes code, disables raw HTML, and sanitizes rich outputs.
        doc.innerHTML = file.html;
        for (const a of doc.querySelectorAll('a')) {
            // Notebook links should also work on a different local preview port.
            if (a.hostname === '127.0.0.1' && a.port === '8624' && a.pathname === '/view')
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
    } else {
        const h1 = document.createElement('h1');
        h1.textContent = active?.title || catalog.title;
        doc.replaceChildren(h1);
        if (active) for (const r of active.comparisons) doc.append(link(r.label, viewUrl(active,r)));
    }
    if (!active && (!page || page === catalog.page)) {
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
                if (!active && !showingViewer && (!page || page === catalog.page)) {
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
    $('brand').textContent = catalog.title;
    notice(catalog.errors.join('\n'));
    const id = route.startsWith('/experiment/') ? route.slice(12) : query.get('experiment');
    const selected = catalog.experiments.find(e => e.id === (id || catalog.home)) || catalog.experiments[0];
    if (id && selected?.id !== id) throw Error('Experiment unavailable. ' + catalog.errors.join('\n'));
    const single = catalog.experiments.length === 1 && !catalog.page;
    showingViewer = route === '/view' || (route === '/' && (catalog.start === 'viewer' ||
                    (!catalog.page && !selected?.page && selected?.comparisons.length)));
    if (route.startsWith('/read/')) page = route.slice(6);
    else if (route.startsWith('/experiment/') || showingViewer || single) active = selected;
    if (active) {
        currentRun = active.comparisons.find(r => r.id === query.get('run')) || active.comparisons[0];
        page = active.page;
    } else page ??= catalog.page;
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
    } else {
        await renderPage();
    }
    setTimeout(followSaves, 2500);
}

start().catch(e => notice(e.message));
