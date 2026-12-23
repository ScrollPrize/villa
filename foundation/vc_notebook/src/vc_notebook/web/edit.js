// Edit a page in place: every cell, or every section of a Markdown file, becomes a text box that saves itself.
// Blocks can be dragged, deleted and added. The page's order of blocks is the wanted one; sync() brings the file to it.

const HEADING = /^#{1,3} /;

// Split a Markdown file at its headings, never inside a code fence. The parts join to the same text.
export function sections(text) {
    const parts = [''];
    let fence = '';
    for (const line of text.split(/(?<=\n)/)) {
        const mark = line.match(/^ {0,3}(`{3,}|~{3,})/)?.[1];
        if (fence) {
            if (mark?.startsWith(fence)) fence = '';
        } else if (mark) fence = mark;
        else if (HEADING.test(line) && parts.at(-1)) parts.push('');
        parts[parts.length - 1] += line;
    }
    return parts;
}

// Which of the elements is at the top of the window, and how far it is scrolled. The same place is then found in another view.
const TOP = 90;
function place(list) {
    const tops = list.map(x => x.element.getBoundingClientRect().top);
    let i = tops.findLastIndex(top => top <= TOP);
    if (i < 0) i = 0;
    const height = (tops[i + 1] ?? list[i]?.element.getBoundingClientRect().bottom) - tops[i];
    return {start: scrollY < 10, key: list[i]?.key, top: tops[i], share: height > 0 ? (TOP - tops[i]) / height : 0};
}
function go(list, at) {
    if (at.start) return scrollTo(0, 0);
    const i = list.findIndex(x => x.key === at.key);
    if (i < 0) return;
    const top = list[i].element.getBoundingClientRect().top;
    const height = (list[i + 1]?.element.getBoundingClientRect().top ?? list[i].element.getBoundingClientRect().bottom) - top;
    scrollBy(0, at.top > 0 ? top - at.top : top + Math.min(at.share, 1) * height - TOP);
}


const headings = text => sections(text).filter(part => HEADING.test(part)).length;

function rendered(doc, markdown) {
    if (markdown) return [...doc.querySelectorAll('h1,h2,h3')].map((element, key) => ({element, key}));
    const seen = new Set(), list = [];
    for (const element of doc.querySelectorAll('section.cell, summary')) {
        if (!element.getClientRects().length) continue;
        const cell = element.matches('summary') ? element.parentElement.querySelector('section.cell') : element;
        const key = Number(cell?.dataset.cellIndex);
        if (!cell || seen.has(key)) continue;
        seen.add(key);
        list.push({element, key});
    }
    return list;
}

function button(text, title, act) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = text;
    b.title = title;
    b.setAttribute('aria-label', title);
    b.addEventListener('click', act);
    return b;
}

export async function edit({doc, path, request, post, status}) {
    const cells = await request('source', {path}), markdown = !path.endsWith('.ipynb'), what = markdown ? 'section' : 'cell';
    const grow = !CSS.supports('field-sizing', 'content');
    const at = place(rendered(doc, markdown));
    const outputs = new Map([...doc.querySelectorAll('section.cell.code')].map(s => [Number(s.dataset.cellIndex), [...s.querySelectorAll(':scope > .output')]]));
    const list = document.createElement('div'), blocks = new Map();
    list.className = 'editList';

    // The blocks in their order on the page. A new one counts once something is written in it.
    const items = () => [...list.children].map(el => blocks.get(el)).filter(Boolean);
    const wanted = () => items().filter(i => !i.fresh || i.area.value.trim());

    // What the file holds: for a notebook, the items in their saved order; for Markdown, one text.
    let disk = [], file = null, tail = '\n';
    const joined = () => wanted().map((item, i, all) => item.area.value + (i === all.length - 1 ? tail : item.next === all[i + 1] ? item.end : '\n\n')).join('');
    const moved = () => { const now = wanted(); return now.length !== disk.length || now.some((x, i) => x !== disk[i]); };
    const changed = item => item.area && item.area.value !== item.saved;
    const dirty = () => markdown ? joined() !== file.saved : moved() || disk.some(changed);

    let error = '', closed = false, timer = 0, running = null, again = false;
    function show() {
        if (!closed) status(error ? 'Not saved. ' + error : running || dirty() ? 'Saving…' : 'All changes saved', !!error);
    }
    async function arrange() {
        const now = wanted(), text = now.map(i => i.area?.value);
        const order = now.map((item, i) => disk.includes(item) ? disk.indexOf(item) : item.token ? {restore: item.token} : {kind: item.kind, source: text[i]});
        const result = await post('cells', {path, was: disk.map(({id, digest}) => ({id, digest})), cells: order});
        for (const [i, token] of Object.entries(result.removed)) disk[i].token = token;
        now.forEach((item, i) => {
            if (!disk.includes(item) && !item.token) item.saved = text[i];
            Object.assign(item, result.cells[i]);
        });
        for (const item of now) item.token = null;
        disk = now;
    }
    async function push() {
        let failed = '';
        const attempt = async job => { try { await job(); } catch (e) { failed ||= e.message; } };
        if (markdown) {
            const source = joined();
            if (source !== file.saved) await attempt(async () => {
                file.digest = (await post('edit', {path, cell: 0, was: file.digest, source})).digest;
                file.saved = source;
            });
        } else {
            if (moved()) await attempt(arrange);
            const now = new Set(wanted());
            for (const [cell, item] of disk.entries()) if (now.has(item) && changed(item)) await attempt(async () => {
                const source = item.area.value;
                item.digest = (await post('edit', {path, cell, was: item.digest, source})).digest;
                item.saved = source;
            });
        }
        error = failed;
    }
    // One save at a time. What changes meanwhile is saved right after; what fails is tried again.
    function sync() {
        clearTimeout(timer);
        if (running) {
            again = true;
            return running;
        }
        if (!dirty()) error = '';
        else {
            running = (async () => {
                do {
                    again = false;
                    await push();
                } while (again);
            })().finally(() => {
                running = null;
                if (error && !closed) timer = setTimeout(sync, 4000);
                show();
            });
        }
        show();
        return running;
    }
    function later() {
        clearTimeout(timer);
        timer = setTimeout(sync, 600);
        show();
    }

    function adder(after) {
        const row = document.createElement('div');
        row.className = 'adders';
        const add = (kind, label) => row.append(button('+ ' + label, `Add ${kind === 'code' ? 'a code cell' : 'text'} here`, () => {
            const item = block({kind, source: '', fresh: true});
            if (after) after.after(item.element);
            else list.prepend(item.element);
            item.area.focus();
        }));
        add('markdown', 'Text');
        if (!markdown) add('code', 'Code');
        return row;
    }
    function remove(item) {
        const note = document.createElement('div');
        note.className = 'deleted';
        const undo = button('Undo', `Bring this ${what} back`, () => {
            note.replaceWith(item.element);
            sync();
            item.element.querySelector('.grip').focus();
        });
        note.append(`Deleted “${title(item)}” `, undo, ' until you click Done');
        item.element.replaceWith(note);
        undo.focus({preventScroll: true});
        sync();
    }
    const title = item => {
        const line = (item.area?.value ?? item.source).split('\n').find(l => l.trim())?.trim() || 'empty ' + what;
        return line.length > 60 ? line.slice(0, 60) + '…' : line;
    };
    function block({kind, source, id = null, digest = '', end = '', fresh = false, results = []}) {
        const element = document.createElement('div'), item = {element, kind, source, id, digest, end, fresh, saved: null, token: null, area: null};
        element.className = 'editing';
        const tools = document.createElement('div');
        tools.className = 'tools';
        const grip = button('⠿', `Drag to move this ${what}, or press ↑ or ↓`, () => {});
        grip.className = 'grip';
        grip.addEventListener('pointerdown', event => drag(event, item));
        grip.addEventListener('keydown', event => {
            const up = event.key === 'ArrowUp', near = up ? element.previousElementSibling : element.nextElementSibling;
            if (!up && event.key !== 'ArrowDown') return;
            event.preventDefault();
            if (!near) return;
            if (up) near.before(element);
            else near.after(element);
            grip.focus();
            element.scrollIntoView({block: 'nearest'});
            later();
        });
        tools.append(grip);
        if (kind !== 'rule') tools.append(button('✕', `Delete this ${what}`, () => remove(item)));
        element.append(tools);
        if (kind === 'rule') {
            const pre = document.createElement('pre');
            pre.textContent = source;
            pre.title = 'The pass/fail rule has its own Edit button: leave editing first';
            element.append(pre);
        } else {
            const area = item.area = document.createElement('textarea');
            area.value = source;
            area.rows = 1;
            area.className = kind;
            area.placeholder = kind === 'markdown' ? 'Text, in Markdown' : 'Code';
            area.spellcheck = kind === 'markdown';
            area.setAttribute('aria-label', kind === 'markdown' ? 'Text' : 'Code');
            item.fit = () => {
                if (!grow) return;
                const y = scrollY;
                area.style.height = 'auto';
                area.style.height = area.scrollHeight + 2 + 'px';
                scrollTo(scrollX, y);
            };
            area.addEventListener('input', () => {
                item.fit();
                later();
            });
            area.addEventListener('blur', sync);
            item.saved = area.value;      // as the browser holds it, with its own line ends: opening a page changes nothing
            element.append(area);
        }
        element.append(...results, adder(element));
        blocks.set(element, item);
        return item;
    }

    // While a block is dragged every block shows only its first lines, so that a long page is a short list.
    function drag(event, item) {
        if (event.button) return;
        event.preventDefault();
        event.currentTarget.focus({preventScroll: true});
        const from = event.clientY, line = document.createElement('div');
        let y = from, frame = 0, target;
        line.className = 'dropLine';
        const hold = () => scrollBy(0, item.element.getBoundingClientRect().top + 14 - y);      // keep the block at the pointer
        const aim = () => {
            const others = [...list.children].filter(el => el !== line);
            target = others.find(el => { const r = el.getBoundingClientRect(); return y < (r.top + r.bottom) / 2; }) || null;
            const r = (target || others.at(-1)).getBoundingClientRect(), top = list.getBoundingClientRect().top;
            line.style.top = (target ? r.top : r.bottom) - top - 4 + 'px';
        };
        const tick = () => {
            const edge = 90, speed = y < edge ? y - edge : y > innerHeight - edge ? y - innerHeight + edge : 0;
            if (speed) scrollBy(0, speed / 5);
            aim();
            frame = requestAnimationFrame(tick);
        };
        const move = e => {
            y = e.clientY;
            if (frame || Math.abs(y - from) < 5) return;
            list.classList.add('arranging');
            item.element.classList.add('dragged');
            list.append(line);
            hold();
            tick();
        };
        const stop = drop => {
            for (const [name, act] of Object.entries(events)) removeEventListener(name, act, true);
            if (!frame) return;
            cancelAnimationFrame(frame);
            aim();
            line.remove();
            if (drop && target !== item.element) {
                if (target) target.before(item.element);
                else list.append(item.element);
            }
            list.classList.remove('arranging');
            item.element.classList.remove('dragged');
            hold();
            sync();
        };
        const events = {
            pointermove: move, pointerup: () => stop(true), pointercancel: () => stop(false), blur: () => stop(false),
            keydown: e => {
                if (e.key !== 'Escape') return;
                e.preventDefault();
                stop(false);
            },
        };
        for (const [name, act] of Object.entries(events)) addEventListener(name, act, true);
    }

    if (markdown) {
        const made = sections(cells[0].source).map(part => {
            const end = part.match(/\n*$/)[0];
            return block({kind: 'markdown', source: part.slice(0, part.length - end.length), end});
        });
        made.forEach((item, i) => { item.next = made[i + 1]; });
        tail = made.at(-1).end;
        list.append(...made.map(i => i.element));
        file = {digest: cells[0].digest, saved: joined()};
    } else {
        disk = cells.map((cell, i) => block({...cell, results: outputs.get(i)}));
        list.append(...disk.map(i => i.element));
    }
    doc.replaceChildren(adder(null), list);
    for (const item of items()) item.fit?.();
    // The blocks by the place that they have on the finished page.
    const places = () => {
        let before = 0;
        return items().map(item => {
            if (!markdown) return {element: item.element, key: disk.indexOf(item)};
            const starts = HEADING.test(item.area.value), key = before - (starts ? 0 : 1);
            before += headings(item.area.value);
            return {element: item.element, key};
        });
    };
    go(places(), at);
    show();

    const keys = event => {
        if (event.key.toLowerCase() === 's' && (event.ctrlKey || event.metaKey)) {
            event.preventDefault();
            sync();
        }
    };
    const leaving = event => {
        if (!running && !dirty()) return;
        sync();
        event.preventDefault();
    };
    const hidden = () => { if (document.hidden) sync(); };
    addEventListener('keydown', keys);
    addEventListener('beforeunload', leaving);
    document.addEventListener('visibilitychange', hidden);

    return {
        flush: async () => { await sync(); }, dirty,
        find(name) {
            items().find(i => i.area?.value.split('\n').some(l => HEADING.test(l) && l.replace(/^#+ /, '').trim() === name))?.element.scrollIntoView();
        },
        // Stop editing. The result scrolls the page, once it is drawn again, to where the editor was.
        close() {
            const now = place(places());
            closed = true;
            clearTimeout(timer);
            removeEventListener('keydown', keys);
            removeEventListener('beforeunload', leaving);
            document.removeEventListener('visibilitychange', hidden);
            return () => {
                if (!markdown) for (let d = doc.querySelector(`section.cell[data-cell-index="${now.key}"]`)?.closest('details'); d; d = d.parentElement.closest('details')) d.open = true;
                go(rendered(doc, markdown), now);
            };
        },
    };
}
