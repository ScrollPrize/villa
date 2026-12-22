// Blind pairwise voting. The server sends each pair under opaque names, so this
// page learns which image is which only when the voter asks for the results.
import {viewer, measurements} from './viewer.js';

const $ = id => document.getElementById(id);
const percent = x => x == null ? '–' : Math.round(x*100) + '%';

function summary(r) {
    const name = id => r.images.find(i => i.id === id).label;
    return [{
        heading:'Results',
        columns:['Image','Score','Votes','Won','Lost',"Can't tell"],
        rows:r.images.map(i => [i.label + (i.cut ? ' (cut)' : ''), percent(i.score), i.votes, i.wins, i.votes-i.wins-i.ties, i.ties]),
        text:['Score is the share of its votes an image won. "Can\'t tell" counts as half. ' +
              (r.decided ? `Image 1 was picked in ${r.first} of ${r.decided} decided votes; about half is expected.` : ''),
              'Saved in ' + r.file + ' in the votes directory.'],
    }, {
        heading:'Pairs',
        columns:['Image A','Image B','A won','B won',"Can't tell"],
        rows:r.pairs.map(p => [name(p.a), name(p.b), p.a_wins, p.b_wins, p.ties]),
    }];
}

export async function blind(query, experiment, run, {request, post, notice}) {
    const pool = {experiment:experiment.id, run:run.id};
    const chosen = [...query.getAll('image').map(v => ['image',v]), ...query.getAll('spot').map(v => ['spot',v])];
    const draw = after => request('blind', [...Object.entries(pool), ...chosen, ...(after ? [['after',after]] : [])]);
    let trial = await draw(), progress = trial.progress, seen = new Set(), busy = false, next = null;

    const button = (text, title, action) => {
        const b = Object.assign(document.createElement('button'), {type:'button', textContent:text, title});
        b.onclick = action;
        return b;
    };
    const status = document.createElement('span'), count = document.createElement('span');
    const picks = [['1','Image 1 is better',1], ['S',"Can't tell",0], ['2','Image 2 is better',2]].map(([key, text, choice]) => {
        const b = button(text, 'Press ' + key, () => vote(choice));
        b.prepend(Object.assign(document.createElement('kbd'), {textContent:key}));
        return b;
    });
    const undoBtn = button('Previous', 'Undo last vote (U)', () => undo());
    undoBtn.prepend(Object.assign(document.createElement('kbd'), {textContent:'U'}));
    const cuts = Object.assign(document.createElement('div'), {id:'cuts'}), cutText = document.createElement('span');
    const cut = button('', 'Their names stay hidden', () => change(false));
    const restore = button('Bring them back', 'Return every cut image to the vote', () => change(true));
    cuts.append(cutText, cut, restore);
    const ballot = Object.assign(document.createElement('div'), {id:'ballot'});
    status.setAttribute('role','status');
    count.id = 'ballotProgress';
    ballot.append(status, ...picks, undoBtn, count, cuts);
    document.body.classList.add('blind');
    $('stage').after(ballot);
    $('details').lastElementChild.textContent =
        'Space to switch · 1 or 2 to vote · S to skip · U to undo · Wheel to zoom · Drag to pan';
    const reveal = button('Show results','Shows which image is which', async () => {
        try {
            const tables = summary(await request('blind/results', [...Object.entries(pool), ...chosen]));
            $('results').replaceChildren();
            for (const table of tables) if (table.rows.length) measurements({table});
            $('results').scrollIntoView({behavior:'smooth'});
        } catch (e) { notice(e.message); }
    });
    const note = document.createElement('span');
    note.textContent = 'Shows which image is which. Finish voting first.';
    $('extension').append(reveal, note);

    function refresh() {
        const ready = seen.size === 2 && !busy;
        for (const b of picks) b.disabled = !ready;
        undoBtn.disabled = busy || !progress.votes;
        status.textContent = busy ? 'Saving…' : ready ? trial.question :
            seen.size ? `Now look at image ${seen.has(0) ? 2 : 1}` : 'Loading both images…';
        const {votes, round, done, pairs, losing} = progress;
        count.textContent = `${votes} vote${votes === 1 ? '' : 's'} · round ${round}: ${done} of ${pairs} pair${pairs === 1 ? '' : 's'}`;
        cuts.hidden = !losing && !progress.cut;
        cut.hidden = !losing;
        restore.hidden = !progress.cut;
        cut.disabled = restore.disabled = busy;
        cut.textContent = losing === 1 ? 'Cut it' : 'Cut them';
        cutText.textContent = [losing && (losing === 1 ? '1 image keeps losing.' : losing + ' images keep losing.'),
                               progress.cut && progress.cut + ' cut so far.'].filter(Boolean).join(' ');
    }

    async function show(pending) {
        trial = await pending;
        next = null;
        seen = new Set();
        $('results').replaceChildren();
        trial.images.forEach((image, i) => api.replaceImage(i, image));
        api.choose(0);
        api.selectRegion(trial.region ?? '');
        $('slice').focus({preventScroll:true});
    }

    async function step(action) {
        busy = true;
        refresh();
        try { await action(); } catch (e) { notice(e.message); }
        busy = false;
        refresh();
    }

    function vote(choice) {
        if (busy || seen.size < 2) return;
        step(async () => {
            try {
                progress = await post('blind/vote', {trial:trial.trial, choice, region:api.state().region?.id ?? null});
                notice('');
            } catch (e) {
                // A restarted server has forgotten this pair. Say so and draw another.
                notice('That vote was not saved: ' + e.message);
                next = null;
            }
            const drawn = await next;
            await show(drawn || draw());
            if (!drawn) progress = trial.progress;
        });
    }

    function change(back) {
        if (busy) return;
        step(async () => {
            progress = await post('blind/cut', {trial:trial.trial, restore:back});
            await show(draw());
        });
    }

    function undo() {
        if (busy || !progress.votes) return;
        step(async () => {
            const prev = await post('blind/undo', {
                ...pool,
                images: query.getAll('image'),
                regions: query.getAll('spot'),
            });
            notice('');
            progress = prev.progress;
            await show(prev);
        });
    }

    $('question').textContent = trial.question;
    const api = await viewer(trial, [], experiment, run);
    api.onDraw((_, {index, ready}) => {
        if (ready && !seen.has(index)) {
            seen.add(index);
            refresh();
            // The pair is complete: fetch the next one while this one is judged.
            if (!next) {
                const current = trial, drawn = draw(trial.trial).catch(() => null);
                next = drawn;
                drawn.then(t => {if (t && trial === current) api.preload(t.images, t.region);});
            }
        }
    });
    api.onKey((key, {index}) => {
        const at = document.activeElement;
        if (key === '1' || key === '2') vote(Number(key));
        else if (key === 's') vote(0);
        else if (key === 'u') undo();
        // Space still presses a focused button.
        else if (key === ' ' && (at === document.body || at.id === 'slice' || at.getAttribute('role') === 'tab')) api.choose(index + 1);
        else return false;
        return true;
    });
    // Return the keys to the vote after a slider is moved.
    for (const id of ['level','width','sharp']) $(id).onchange = () => $(id).blur();
    api.selectRegion(trial.region ?? '');
    refresh();
}
