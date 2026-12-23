// Data of an exported folder. A page opened from disk cannot fetch files, so
// every document and image chunk is a script that calls vcData(name, …).
// export.py describes the image format.
'use strict';
(() => {
    const TILE = 512, PER = 8, CHUNK = TILE*PER, KEEP = 512*1024*1024;
    const waiting = new Map(), chunks = new Map(), rasters = new Map();
    let index, held = 0;

    window.vcData = (name, ...values) => {
        if (name === 'catalog') index = values[0];
        else waiting.get(name)?.(values);
    };

    // Each byte of a chunk is one windows-1252 character. Undo the 27 that differ.
    const byte = new Uint8Array(65536);
    const text1252 = new TextDecoder('windows-1252').decode(Uint8Array.from({length:256}, (_, i) => i));
    for (let i = 0; i < 256; ++i) byte[text1252.charCodeAt(i)] = i;

    function load(name, folder) {
        return new Promise((resolve, reject) => {
            const url = 'content/' + folder + '/' + name.split('/').map(encodeURIComponent).join('/') + '.js';
            const fail = () => {waiting.delete(name); reject(Error('Missing file ' + url));};
            waiting.set(name, values => {waiting.delete(name); resolve(values);});
            if (location.protocol.startsWith('http')) {
                // A web server may declare UTF-8 for scripts, which would garble the bytes.
                fetch(url).then(r => r.ok ? r.arrayBuffer() : Promise.reject())
                    .then(data => (0, eval)(new TextDecoder('windows-1252').decode(data))).catch(fail);
                return;
            }
            const script = document.createElement('script');
            script.charset = 'windows-1252';
            script.src = url;
            script.onload = () => {script.remove(); if (waiting.has(name)) fail();};
            script.onerror = () => {script.remove(); fail();};
            document.head.append(script);
        });
    }

    function chunk(name) {
        let entry = chunks.get(name);
        if (entry) chunks.delete(name);
        else {
            entry = {size:0};
            entry.data = load(name, 'images').then(([tiles, text]) => {
                held += entry.size = text.length;
                for (const [key, old] of chunks) {
                    if (held <= KEEP) break;
                    if (old === entry || !old.size) continue;
                    chunks.delete(key);
                    held -= old.size;
                }
                return {tiles, text};
            });
            entry.data.catch(() => chunks.delete(name));
        }
        chunks.set(name, entry);
        return entry.data;
    }

    // Undo the median predictor on zigzag residuals.
    function decode(data, rows, cols) {
        const out = new Int32Array(rows*cols), view = new DataView(data.buffer, data.byteOffset);
        let wide = rows*cols;
        for (let y = 0, i = 0; y < rows; ++y) for (let x = 0; x < cols; ++x, ++i) {
            let z = data[i];
            if (z === 255) {
                z = view.getUint32(wide, true);
                wide += 4;
            }
            let p = 0;
            if (!y) p = x ? out[i-1] : 0;
            else if (!x) p = out[i-cols];
            else {
                const a = out[i-1], b = out[i-cols], c = out[i-cols-1];
                const low = a < b ? a : b, high = a < b ? b : a;
                p = a+b-c;
                p = p < low ? low : p > high ? high : p;
            }
            out[i] = p + (z & 1 ? -(z+1)/2 : z/2);
        }
        return out;
    }

    // The gray levels of a JPEG as values. One from a page's own bytes may be read back, unlike a picture file.
    async function shades(data, [zero, level], rows, cols) {
        const image = await createImageBitmap(new Blob([data], {type:'image/jpeg'}), {colorSpaceConversion:'none'});
        const canvas = document.createElement('canvas');
        canvas.width = cols;
        canvas.height = rows;
        const context = canvas.getContext('2d', {willReadFrequently:true});
        context.drawImage(image, 0, 0);
        image.close();
        const rgba = context.getImageData(0, 0, cols, rows).data, out = new Float32Array(rows*cols);
        for (let i = 0; i < out.length; ++i) out[i] = zero + level*rgba[4*i];
        return out;
    }

    async function tile(info, step, ty, tx, rows, cols) {
        const cy = Math.floor(ty/PER), cx = Math.floor(tx/PER);
        const {tiles, text} = await chunk(info.folder + '/' + [step, cy, cx].join('-'));
        const across = Math.ceil(Math.min(CHUNK, Math.ceil(info.width/step) - cx*CHUNK)/TILE);
        const [start, length, missing, jpeg] = tiles[(ty%PER)*across + tx%PER];
        const packed = new Uint8Array(length);
        for (let i = 0; i < length; ++i) packed[i] = byte[text.charCodeAt(start+i)];
        if (jpeg) return shades(packed, info.gray, rows, cols);
        const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream('deflate'));
        const values = decode(new Uint8Array(await new Response(stream).arrayBuffer()), rows, cols);
        return missing == null ? values : Float32Array.from(values, v => v === missing ? NaN : v);
    }

    // Values of a stored level in units of info.scale, from a tile corner.
    async function area(info, step, x0, y0, width, height) {
        const W = Math.ceil(info.width/step), H = Math.ceil(info.height/step);
        const cols = Math.min(width, W-x0), rows = Math.min(height, H-y0), jobs = [];
        for (let y = y0; y < y0+rows; y += TILE) for (let x = x0; x < x0+cols; x += TILE) {
            const w = Math.min(TILE, W-x), h = Math.min(TILE, H-y);
            jobs.push(tile(info, step, y/TILE, x/TILE, h, w).then(values => ({x:x-x0, y:y-y0, w, h, values})));
        }
        const parts = await Promise.all(jobs);
        if (parts.length === 1) return {pixels:parts[0].values, rows, cols};
        const pixels = parts.some(p => p.values instanceof Float32Array) ? new Float32Array(rows*cols) : new Int32Array(rows*cols);
        for (const p of parts) for (let y = 0; y < p.h; ++y)
            pixels.set(p.values.subarray(y*p.w, (y+1)*p.w), (p.y+y)*cols + p.x);
        return {pixels, rows, cols};
    }

    function halve({pixels, rows, cols}) {
        const h = Math.ceil(rows/2), w = Math.ceil(cols/2), out = new Float32Array(h*w);
        for (let y = 0; y < h; ++y) {
            const a = 2*y*cols, b = Math.min(2*y+1, rows-1)*cols;
            for (let x = 0; x < w; ++x) {
                const l = 2*x, r = Math.min(l+1, cols-1);
                let mean = (pixels[a+l] + pixels[a+r] + pixels[b+l] + pixels[b+r])/4;
                if (mean !== mean) {  // average the pixels that have a value
                    let sum = 0, n = 0;
                    for (const i of [a+l, a+r, b+l, b+r]) if (pixels[i] === pixels[i]) {sum += pixels[i]; ++n;}
                    mean = sum/n;
                }
                out[y*w+x] = mean;
            }
        }
        return {pixels:out, rows:h, cols:w};
    }

    // What the server answers for a TIFF: the overview, or a 512 x 512 tile at a step.
    async function raster(src, place) {
        const info = rasters.get(src);
        const step = place ? place.step : info.steps.at(-1);
        let from = step;
        while (!info.steps.includes(from)) from /= 2;
        const by = step/from, size = place ? TILE*by : Infinity;
        let part = await area(info, from, place ? place.x/from : 0, place ? place.y/from : 0, size, size);
        for (let k = by; k > 1; k /= 2) part = halve(part);
        const meta = {width:info.width, height:info.height, rows:part.rows, cols:part.cols, step, scale:info.scale, offset:0};
        return {width:part.cols, height:part.rows, pixels:part.pixels, meta};
    }

    async function request(path, params) {
        if (path === 'catalog') return index.catalog;
        const name = path === 'page' ? index.pages[params.path] : index.comparisons[params.experiment + '\n' + params.run];
        if (!name) throw Error('This part of the study was not exported.');
        const [data] = await load(name, 'data');
        for (const [src, info] of Object.entries(data.rasters || {})) rasters.set(src, info);
        return data;
    }

    window.vcStatic = {request, raster, home:() => index.home};
    window.addEventListener('hashchange', () => location.reload());
    document.addEventListener('click', event => {
        const target = event.target.closest?.('a')?.getAttribute('href');
        if (!target?.startsWith('#') || target.startsWith('#/')) return;
        event.preventDefault();
        document.getElementById(decodeURIComponent(target.slice(1)))?.scrollIntoView();
    });
})();
