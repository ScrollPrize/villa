// Edit a page in place: every cell, or every section of a Markdown file, becomes a text box that saves itself.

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
    return {key: list[i]?.key, top: tops[i], share: height > 0 ? (TOP - tops[i]) / height : 0};
}
function go(list, at) {
    const i = list.findIndex(x => x.key === at.key);
    if (i < 0) return;
    const top = list[i].element.getBoundingClientRect().top;
    const height = (list[i + 1]?.element.getBoundingClientRect().top ?? list[i].element.getBoundingClientRect().bottom) - top;
    scrollBy(0, at.top > 0 ? top - at.top : top + Math.min(at.share, 1) * height - TOP);
}

function rendered(doc, markdown, offset = 0) {
    if (markdown) return [...doc.querySelectorAll('h1,h2,h3')].map((element, i) => ({element, key: i + offset}));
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

export async function edit({doc, path, request, post, status}) {
    const cells = await request('source', {path}), markdown = !path.endsWith('.ipynb');
    const entries = [], boxes = [], grow = !CSS.supports('field-sizing', 'content');
    const parts = markdown ? sections(cells[0].source) : [];
    const offset = markdown && !HEADING.test(parts[0]) ? 1 : 0;
    const at = place(rendered(doc, markdown, offset));
    const outputs = new Map([...doc.querySelectorAll('section.cell.code')].map(s => [Number(s.dataset.cellIndex), [...s.querySelectorAll(':scope > .output')]]));

    const text = entry => entry.boxes.map((b, i) => b.area.value + (b.end || (i < entry.boxes.length - 1 ? '\n\n' : ''))).join('');
    const dirty = () => entries.some(e => e.busy || text(e) !== e.saved);
    let closed = false;
    function show() {
        if (closed) return;
        const error = entries.find(e => e.error)?.error;
        status(error ? 'Not saved. ' + error : dirty() ? 'Saving…' : 'All changes saved', !!error);
    }
    async function save(entry) {
        clearTimeout(entry.timer);
        while (entry.busy) await entry.busy;
        const source = text(entry);
        if (source === entry.saved) {
            entry.error = '';
            return show();
        }
        entry.busy = post('edit', {path, cell: entry.index, was: entry.digest, source}).then(r => {
            entry.digest = r.digest;
            entry.saved = source;
            entry.error = '';
        }, e => { entry.error = e.message; });
        await entry.busy;
        entry.busy = null;
        show();
    }
    function box(entry, value, end, kind) {
        const area = document.createElement('textarea');
        area.value = value;
        area.rows = 1;
        area.className = kind;
        area.spellcheck = kind === 'markdown';
        area.setAttribute('aria-label', kind === 'markdown' ? 'Text' : 'Code');
        const fit = () => {
            if (!grow) return;
            const y = scrollY;
            area.style.height = 'auto';
            area.style.height = area.scrollHeight + 2 + 'px';
            scrollTo(scrollX, y);
        };
        area.addEventListener('input', () => {
            fit();
            clearTimeout(entry.timer);
            entry.timer = setTimeout(() => save(entry), 600);
            show();
        });
        area.addEventListener('blur', () => save(entry));
        entry.boxes.push({area, end});
        boxes.push({element: area, key: markdown ? boxes.length : entry.index, fit});
        return area;
    }

    const view = document.createDocumentFragment();
    cells.forEach((cell, index) => {
        const entry = {index, digest: cell.digest, saved: cell.source, boxes: [], error: '', busy: null, timer: 0};
        const block = document.createElement('div');
        block.className = 'editing';
        if (cell.kind === 'rule') {
            const pre = document.createElement('pre');
            pre.textContent = cell.source;
            pre.title = 'The pass/fail rule has its own Edit button: leave editing first';
            block.append(pre);
        } else {
            entries.push(entry);
            if (markdown) for (const part of parts) {
                const end = part.match(/\n*$/)[0];
                block.append(box(entry, part.slice(0, part.length - end.length), end, 'markdown'));
            } else block.append(box(entry, cell.source, '', cell.kind));
            entry.saved = text(entry);      // as the browser holds it, with its own line ends: opening a page changes nothing
        }
        block.append(...(outputs.get(index) || []));
        view.append(block);
    });
    doc.replaceChildren(view);
    for (const b of boxes) b.fit();
    go(boxes, at);
    show();

    const flush = () => Promise.all(entries.map(save));
    const keys = event => {
        if (event.key.toLowerCase() === 's' && (event.ctrlKey || event.metaKey)) {
            event.preventDefault();
            flush();
        }
    };
    const leaving = event => {
        if (!dirty()) return;
        flush();
        event.preventDefault();
    };
    const hidden = () => { if (document.hidden) flush(); };
    addEventListener('keydown', keys);
    addEventListener('beforeunload', leaving);
    document.addEventListener('visibilitychange', hidden);

    return {
        flush, dirty,
        find(title) {
            boxes.find(b => b.element.value.split('\n').some(l => HEADING.test(l) && l.replace(/^#+ /, '').trim() === title))?.element.scrollIntoView();
        },
        // Stop editing. The result scrolls the page, once it is drawn again, to where the editor was.
        close() {
            const now = place(boxes);
            closed = true;
            removeEventListener('keydown', keys);
            removeEventListener('beforeunload', leaving);
            document.removeEventListener('visibilitychange', hidden);
            for (const e of entries) clearTimeout(e.timer);
            return () => {
                if (!markdown) for (let d = doc.querySelector(`section.cell[data-cell-index="${now.key}"]`)?.closest('details'); d; d = d.parentElement.closest('details')) d.open = true;
                go(rendered(doc, markdown, offset), now);
            };
        },
    };
}
