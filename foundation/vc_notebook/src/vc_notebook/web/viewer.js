import {saved, at, here} from './site.js';
import {Rasters, isTiff, autoWindow, windowLut} from './raster.js';

const $ = id => document.getElementById(id);
const clamp = (v, a, b) => Math.max(a,Math.min(b,v));

export function measurements(data, summary) {
    const root = $('results'), table = data.table;
    function text(tag,value) {
        if (value) root.append(Object.assign(document.createElement(tag), {textContent:value}));
    }
    text('h2', table?.heading || 'About this comparison');
    text('p', summary);
    if (table) {
        const wrap = document.createElement('div'), grid = document.createElement('table');
        wrap.className = 'tableWrap';
        root.append(wrap);
        wrap.append(grid);
        for (const [i, row] of [table.columns, ...table.rows].entries()) {
            const tr = grid.insertRow();
            for (const v of row) {
                const col = document.createElement(i ? 'td' : 'th');
                col.textContent = v;
                tr.append(col);
            }
        }
        for (const line of [].concat(table.text || [])) text('p',line);
    }
    text('p', data.description);
    text('p', data.caveat);
    text('p', data.note);
}

const modes = ct => ct?.tiffModes || ct?.variants;
const adjustable = ct => ct?.adjust || ct?.correction || ct?.tiffModes?.aligned?.correction;

const sharedCache = new Rasters(() => {});

export async function viewer(data, allowed, experiment, run) {
    const params = new URLSearchParams(here.search);
    const images = data.images, regions = data.regions || [];
    const canvas = $('slice'), ctx = canvas.getContext('2d', {alpha:false});
    const scratch = data.blind && new OffscreenCanvas(1,1).getContext('2d');
    const handlers = {draw:[], change:[], key:[]};
    const imageParam = params.get('image');
    const byImage = imageParam ? images.findIndex(im => im.id === imageParam) : -1;
    let index = byImage >= 0 ? byImage : clamp(Number.parseInt(params.get('tab'),10) || data.start || 1, 1, images.length)-1;
    let region = regions.find(r => r.id === params.get('spot'));
    let mode = 'aligned', frame, defaults, tone, lut, pending, upcoming, world = data.size;
    const camera = {x:0, y:0, zoom:1};
    const cache = sharedCache;
    cache.redraw = redraw;
    const pointers = new Map();
    const state = () => ({image:images[index], index, region, mode, tone, camera, frame,
                          ready:!cache.missing && !cache.error});
    const change = () => {for (const fn of handlers.change) fn(state());};
    const cleanTabLabel = img => img.id && img.label.startsWith(img.id + ' · ') ? img.label.slice(img.id.length + 3) : img.label;
    const url = () => {
        if (data.blind) return;
        const q = new URLSearchParams({experiment:experiment.id, run:run.id, tab:index+1});
        if (images[index]?.id) q.set('image', images[index].id);
        if (region) q.set('spot',region.id);
        history.replaceState(null,'',at('/view?' + q));
    };
    function redraw() {
        if (!pending) pending = requestAnimationFrame(draw);
    }

    function viewport() {
        const w = canvas.clientWidth, h = canvas.clientHeight;
        const dpr = Math.min(devicePixelRatio || 1, 3);
        return {w, h, dpr, fit:world ? Math.min(w/world[0], h/world[1]) : 1};
    }

    function aim(target) {
        const {w,h,fit} = viewport();
        const [x,y,width,height] = target?.box || [world[0]/2,world[1]/2,...world];
        return {x, y, zoom: Math.min(w/width,h/height)/fit};
    }

    function focus() {
        if (!world) return;
        Object.assign(camera, aim(region));
        redraw();
    }

    function selectRegion(id) {
        region = regions.find(r => r.id === id);
        $('region').value = region?.id || '';
        $('guide').textContent = region?.guide || '';
        focus();
        change();
        url();
    }

    function zoomAt(factor,x,y) {
        const {w,h,fit} = viewport();
        const before = camera.zoom;
        camera.zoom = clamp(before * factor, .25, 1024);
        const shift = (1/before - 1/camera.zoom)/fit;
        camera.x += ((x ?? w/2)-w/2)*shift;
        camera.y += ((y ?? h/2)-h/2)*shift;
        redraw();
    }

    function move(dx,dy) {
        const scale = viewport().fit*camera.zoom;
        camera.x -= dx/scale;
        camera.y -= dy/scale;
        redraw();
    }

    function controls() {
        const image = images[index], quantitative = !!image.ct?.file || isTiff(image);
        $('modeField').hidden = !modes(image.ct);
        $('sharpField').hidden = !adjustable(image.ct) || tone?.sharpness === undefined;
        $('sharp').disabled = mode === 'raw' && !!modes(image.ct);
        for (const id of ['levelField','widthField','reset']) $(id).hidden = !quantitative;
        $('regionField').hidden = !regions.length;
        if (tone) {
            for (const name of ['level','width','sharp']) {
                const value = tone[name === 'sharp' ? 'sharpness' : name];
                if (value === undefined) continue;
                const input = $(name);
                input.value = value;
                const text = name === 'sharp' ? value + '%' : Number(value.toPrecision(4)).toString();
                input.nextElementSibling.textContent = text;
                input.title = text + ' ' + (tone.unit || '');
            }
        }
    }

    function setTone(next) {
        tone = next;
        lut = windowLut(tone);
        controls();
        redraw();
    }

    function setupTone(window) {
        defaults = {level:0, width:1, ...window};
        const {width,level} = defaults;
        const span = width*2;
        const step = width/1000;
        Object.assign($('level'), {min:level-span, max:level+span, step});
        Object.assign($('width'), {min:step, max:width*5, step});
        for (const id of ['level','width','sharp']) {
            $(id).oninput = () => setTone({...tone, [id === 'sharp' ? 'sharpness' : id]:Number($(id).value)});
        }
        $('reset').onclick = () => setTone({...defaults});
        setTone({...defaults});
    }

    function choose(n) {
        index = (n + images.length) % images.length;
        const image = images[index];
        for (const [i, tab] of [...$('tabs').children].entries()) {
            tab.setAttribute('aria-selected', String(index === i));
            tab.tabIndex = i === index ? 0 : -1;
            if (index === i) {
                const box = tab.getBoundingClientRect(), parent = $('tabs').getBoundingClientRect();
                if (box.left < parent.left || box.right > parent.right)
                    $('tabs').scrollLeft += box.left-parent.left-(parent.width-box.width)/2;
            }
        }
        $('imageLabel').textContent = (index+1) + (image.id ? ' · [' + image.id + '] ' : ' · ') + cleanTabLabel(image);
        $('info').textContent = image.info || '';
        $('caption').textContent = image.caption || '';
        $('original').hidden = !!saved && isTiff(image);
        $('original').href = image.original || image.src;
        $('original').textContent = /\.tiff?$/i.test($('original').href) ? 'TIFF ↓' : 'PNG ↓';
        canvas.setAttribute('aria-label', image.label + (image.info ? ' · '+image.info : ''));
        controls();
        change();
        url();
        redraw();
    }

    function message(text, error = false) {
        $('progress').textContent = text;
        $('progress').hidden = !text;
        $('progress').classList.toggle('error',error);
    }

    // Where an image of the given overview sits on the canvas for a camera.
    function place(image, source, view, camera) {
        const grid = image.ct || {}, [ox,oy] = grid.origin || [0,0], ratio = grid.ratio || 1;
        const iw = grid.width || source.meta?.width || source.width;
        const ih = grid.height || source.meta?.height || source.height;
        const scale = view.fit*camera.zoom;
        const left = view.w/2-camera.x*scale, top = view.h/2-camera.y*scale;
        return {left, top, scale, rect:{left:left+ox*scale, top:top+oy*scale, scale:scale*ratio,
                                        width:iw*scale*ratio, height:ih*scale*ratio}};
    }

    function draw() {
        pending = null;
        const view = viewport(), {w,h,dpr} = view;
        if (!w || !h) return;
        const W = Math.round(w*dpr), H = Math.round(h*dpr);
        if (canvas.width !== W || canvas.height !== H) {
            canvas.width = W;
            canvas.height = H;
        }
        ctx.setTransform(dpr,0,0,dpr,0,0);
        ctx.fillStyle = '#030507';
        ctx.fillRect(0,0,w,h);
        const image = images[index], grid = image.ct || {};
        cache.begin();
        const source = cache.overview(image,mode);
        if (!source) {
            canvas.dataset.ready = 'false';
            cache.end();
            message(cache.error || 'Loading image…',!!cache.error);
            $('resolution').textContent = '';
            return;
        }
        if (source.pixels && !tone) setupTone(autoWindow(source));
        const iw = grid.width || source.meta?.width || source.width;
        const ih = grid.height || source.meta?.height || source.height;
        if (!world) {
            world = [iw,ih];
            focus();
        }
        view.fit = viewport().fit;
        const {left, top, scale, rect} = place(image, source, view, camera);
        frame = {left, top, scale, rect, ...view};
        const detail = cache.draw(ctx,image,source,lut,rect,view);
        // A blind pair is loaded together: neither its order nor its load time may show.
        if (data.blind) for (const other of images) {
            const overview = other !== image && cache.overview(other,mode);
            if (overview?.pixels && !tone) setupTone(autoWindow(overview));
            if (overview) cache.draw(scratch,other,overview,lut,place(other,overview,view,camera).rect,view);
        }
        for (const fn of handlers.draw) {
            ctx.save();
            fn(ctx, state());
            ctx.restore();
        }
        const {missing, error} = cache;
        if (upcoming && !missing && !error) {
            for (const next of upcoming.images) {
                const overview = cache.overview(next,mode);
                if (overview) cache.draw(scratch,next,overview,lut,place(next,overview,view,aim(upcoming.region)).rect,view);
            }
            if (!cache.missing) upcoming = null;
            Object.assign(cache, {missing, error});
        }
        cache.end();
        $('resolution').textContent = (grid.pitch && !data.blind ? grid.pitch + ' µm · ' : '') +
            (cache.missing ? 'Resolving ' + cache.missing + '…' : data.blind ? '' : detail);
        $('fit').textContent = Math.round(camera.zoom*100)+'%';
        $('fit').setAttribute('aria-label','Fit whole field');
        if (grid.pitch) {
            const target = 92*grid.pitch/rect.scale;
            const power = 10**Math.floor(Math.log10(target));
            const length = [1,2,5,10].map(n => n*power).find(n => n >= target) || target;
            $('measure').style.width = length*rect.scale/grid.pitch + 'px';
            $('measure').textContent = length >= 1000 ? (length/1000).toPrecision(2)+' mm' : Number(length.toPrecision(3))+' µm';
        }
        $('measure').hidden = !grid.pitch;
        message(cache.error || '',!!cache.error);
        canvas.dataset.ready = String(!cache.missing && !cache.error);
        canvas.dataset.tab = index+1;
    }

    const local = e => {
        const box = canvas.getBoundingClientRect();
        return {x:e.clientX-box.left,y:e.clientY-box.top};
    };
    canvas.onwheel = e => {
        e.preventDefault();
        const {x,y} = local(e);
        zoomAt(Math.exp(-clamp(e.deltaY*(e.deltaMode ? 16 : 1),-280,280)*.002),x,y);
    };
    canvas.onpointerdown = e => {
        if (e.button !== 0) return;
        canvas.setPointerCapture(e.pointerId);
        pointers.set(e.pointerId, local(e));
    };
    canvas.onpointermove = e => {
        const {x,y} = local(e);
        const prior = pointers.get(e.pointerId);
        if (prior) {
            if (pointers.size === 2) {
                const other = [...pointers.values()].find(p => p !== prior);
                const before = Math.hypot(prior.x-other.x,prior.y-other.y);
                if (before) zoomAt(Math.hypot(x-other.x,y-other.y)/before,other.x,other.y);
            } else move(x-prior.x,y-prior.y);
            pointers.set(e.pointerId, {x,y});
        }
        if (!frame) return;
        const px = Math.floor((x-frame.rect.left)/frame.rect.scale);
        const py = Math.floor((y-frame.rect.top)/frame.rect.scale);
        $('coords').textContent = 'x '+px+' · y '+py;
    };
    canvas.onlostpointercapture = e => pointers.delete(e.pointerId);
    canvas.onpointerleave = () => $('coords').textContent = '';
    canvas.ondblclick = e => zoomAt(2, local(e).x, local(e).y);
    $('zoomIn').onclick = () => zoomAt(1.5);
    $('zoomOut').onclick = () => zoomAt(1/1.5);
    $('fit').onclick = () => selectRegion('');
    $('full').onclick = () => {
        if (document.fullscreenElement) document.exitFullscreen();
        else if ($('workspace').requestFullscreen) $('workspace').requestFullscreen();
        else $('workspace').classList.toggle('expanded');
    };
    $('region').add(new Option('Whole slice',''));
    for (const r of regions) $('region').add(new Option(r.name,r.id));
    $('region').onchange = () => {selectRegion($('region').value); $('region').blur();};
    for (const id of new Set(images.flatMap(i => Object.keys(modes(i.ct) || {}))))
        $('mode').add(new Option(id[0].toUpperCase()+id.slice(1), id));
    $('mode').onchange = () => {
        mode = $('mode').value;
        $('mode').blur();
        controls();
        change();
        redraw();
    };
    function tabs() {
        $('tabs').replaceChildren();
        for (const [i, image] of images.entries()) {
            const tab = document.createElement('button');
            tab.type = 'button';
            tab.append(Object.assign(document.createElement('kbd'),{textContent:i+1}));
            if (image.id) {
                const badge = document.createElement('span');
                badge.className = 'imgId';
                badge.textContent = image.id;
                tab.append(badge);
                tab.dataset.imageId = image.id;
            }
            tab.append(cleanTabLabel(image));
            tab.setAttribute('role','tab');
            tab.title = (image.id ? `[${image.id}] ` : '') + cleanTabLabel(image) + (image.info ? ' · ' + image.info : '');
            tab.onclick = () => choose(i);
            $('tabs').append(tab);
        }
    }
    document.addEventListener('keydown', event => {
        if (event.target.matches('input,select,textarea,[contenteditable]') ||
            event.metaKey || event.ctrlKey || event.altKey) return;
        const key = event.key.toLowerCase();
        if (handlers.key.some(fn => fn(key,state()))) return event.preventDefault();
        if (key >= '1' && key <= '9' && Number(key) <= images.length) choose(Number(key)-1);
        else if (key === '0') selectRegion('');
        else if (key === 'arrowright' || key === 'arrowleft') {
            choose(index + (key==='arrowright' ? 1 : -1));
            if (event.target.getAttribute('role') === 'tab') $('tabs').children[index].focus();
        } else if (key === '+' || key === '=') zoomAt(1.5);
        else if (key === '-') zoomAt(1/1.5);
        else if (key === 'f') $('full').click();
        else if (key === 'r' && defaults) $('reset').click();
        else if (key === 's' && adjustable(images[index].ct))
            setTone({...tone, sharpness:tone.sharpness === 100 ? defaults.sharpness : 100});
        else return;
        event.preventDefault();
    });

    if (data.window?.width) setupTone(data.window);
    if (!data.blind) measurements(data,experiment.summary);
    tabs();
    const api = {
        controls:$('extra'), panel:$('extension'), canvas, state, redraw, choose, selectRegion, regions,
        onDraw:fn => handlers.draw.push(fn), onChange:fn => handlers.change.push(fn),
        onKey:fn => handlers.key.push(fn),
        replaceImage(i, image) {
            images[i] = image;
            tabs();
            choose(i);
        },
        // Load images for a region once the ones on screen are complete.
        preload(images, id) {
            upcoming = {images, region:regions.find(r => r.id === id)};
            redraw();
        }
    };
    // Notebook metadata may configure an explicitly registered module. It can
    // never supply a path, code string or arbitrary import URL.
    for (const [name, config] of Object.entries(data.extensions || {})) {
        if (!allowed.includes(name)) continue;
        const extension = await import('/extensions/'+encodeURIComponent(name));
        await extension.mount(api,config);
    }
    new ResizeObserver(redraw).observe(canvas);
    selectRegion(region?.id || '');
    choose(index);
    return api;
}
