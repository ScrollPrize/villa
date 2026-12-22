// Image transport and display. The cache retains the original samples so that
// moving a slider never requires downloading or decoding a source file again.
import {saved} from './site.js';

const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const textureUrl = file => '/textures/' + encodeURIComponent(file);

async function get(url) {
    const response = await fetch(url);
    if (!response.ok) throw Error('Cannot load ' + url + ' (' + response.status + ')');
    return response;
}

async function bitmap(url) {
    const image = new Image();
    image.src = url;
    await image.decode();
    return {image, width:image.naturalWidth, height:image.naturalHeight};
}

async function samples(file, compressed = false) {
    const data = await (await get(textureUrl(file))).arrayBuffer();
    const header = new DataView(data);
    const width = header.getUint32(0,true), height = header.getUint32(4,true);
    let pixels;
    if (compressed) {
        const stream = new Blob([new Uint8Array(data,8)]).stream().pipeThrough(new DecompressionStream('deflate'));
        pixels = new Uint16Array(await new Response(stream).arrayBuffer());
    } else pixels = new Uint16Array(data, 8);
    if (!width || !height || pixels.length !== width * height) throw Error('Invalid texture ' + file);
    return {pixels, width, height};
}

function sameShape(a,b) {
    if (a.width !== b.width || a.height !== b.height) throw Error('Mismatched CT raster sizes');
}

async function texture(file, ct, baseFile) {
    const adjust = ct.adjust && !file.endsWith('_raw.bin');
    const [raw, base, correction] = await Promise.all([
        samples(file, !!baseFile),
        baseFile && samples(baseFile),
        adjust && samples(file.replace(/^wl-/, 'wl-adjust-'), true)
    ]);
    if (base) {
        // Row-wise, zig-zag delta coding against another image in the same grid.
        sameShape(raw, base);
        for (let row=0; row<raw.pixels.length; row+=raw.width) {
            let delta = 0;
            for (let i=row; i<row+raw.width; ++i) {
                const v = raw.pixels[i];
                delta += (v >>> 1) ^ -(v & 1);
                raw.pixels[i] = base.pixels[i] + delta;
            }
        }
    }
    if (correction) {
        sameShape(raw, correction);
        raw.correction = new Int16Array(correction.pixels.buffer);
    }
    return raw;
}

const arrays = {'|u1':Uint8Array, '|i1':Int8Array, '<u2':Uint16Array, '<i2':Int16Array,
                '<u4':Uint32Array, '<i4':Int32Array, '<f4':Float32Array, '<f8':Float64Array};

async function tiff(url, tile) {
    if (saved) return saved.raster(url, tile);
    const response = await get(url + '?raster=1' + (tile ? '&' + new URLSearchParams(tile) : ''));
    const meta = JSON.parse(response.headers.get('X-Raster'));
    if (!arrays[meta.dtype]) throw Error('Unsupported display type ' + meta.dtype);
    const pixels = new arrays[meta.dtype](await response.arrayBuffer());
    if (pixels.length !== meta.cols*meta.rows) throw Error('Short TIFF read');
    return {width:meta.cols, height:meta.rows, pixels, meta};
}

// TIFF companions live alongside the main slice. Keep the selected source
// and its correction together so zoom tiles always use the overview's mode.
function companion(src, name) {
    if (!/^[\w.-]+\.(?:tiff?|png)$/i.test(name)) throw Error('Invalid image companion');
    return src.slice(0, src.lastIndexOf('/') + 1) + name;
}

async function plane(src, correction, tile) {
    if (!correction) return tiff(src, tile);
    const [image, change] = await Promise.all([tiff(src, tile), tiff(correction, tile)]);
    sameShape(image, change);
    if (!(image.pixels instanceof Uint16Array)) throw Error('TIFF corrections require a uint16 slice');
    image.correction = change.pixels;
    // The change is a physical difference. Only its own offset applies.
    const scale = change.meta.scale ?? 1;
    image.correctionScale = scale / (image.meta.scale ?? 1);
    image.correctionZero = -(change.meta.offset ?? 0) / scale;
    return image;
}

export function autoWindow({pixels, meta}) {
    const scale = meta?.scale ?? 1, offset = meta?.offset || 0;
    let min = Infinity, max = -Infinity;
    for (const v of pixels) if (Number.isFinite(v)) {
        if (v < min) min = v;
        if (v > max) max = v;
    }
    if (!(max >= min)) return {level:0, width:1};
    const pmin = min * scale + offset, pmax = max * scale + offset;
    return {level:(pmin+pmax)/2, width:pmax-pmin || 1};
}

export function isTiff(item) {
    return !item.ct?.file && /\.tiff?$/i.test(item.src);
}

// Evaluate the same linear window on every registered image, including tiles.
// For unsigned 16-bit input one lookup table suffices for the whole viewport.
function buildLut(level, width, scale, offset) {
    const lo = (level - width/2 - offset) / scale;
    const span = width / scale;
    const color = v => 0xff000000 | 0x010101 * clamp(Math.round((v-lo)*255/span), 0, 255);
    const lut = new Uint32Array(65536);
    for (let i=0; i<lut.length; ++i) lut[i] = color(i);
    return {lut, color};
}

export function windowLut(tone) {
    const scale = tone.scale ?? 1, offset = tone.offset || 0;
    const {lut, color} = buildLut(tone.level, tone.width, scale, offset);
    return {lut, color, amount:100 - (tone.sharpness ?? 100), tone, byScale:new Map()};
}

function lutForItem(item, window) {
    const s = item.meta?.scale, o = item.meta?.offset ?? 0;
    if (s == null && item.meta?.offset == null) return window;
    const scale = s ?? (window.tone.scale ?? 1);
    const offset = item.meta?.offset ?? (window.tone.offset || 0);
    const key = scale + ':' + offset;
    let cached = window.byScale.get(key);
    if (!cached) {
        cached = buildLut(window.tone.level, window.tone.width, scale, offset);
        window.byScale.set(key, cached);
    }
    return cached;
}

function windowed(item, window) {
    if (!item.pixels || item.window === window) return item.image;
    const {pixels, width, height, correction} = item;
    if (!item.image) {
        item.image = document.createElement('canvas');
        item.image.width = width;
        item.image.height = height;
    }
    const ctx = item.image.getContext('2d', {alpha:false});
    const {lut, color} = lutForItem(item, window);
    const {amount} = window;
    const rows = Math.min(height, 128);
    const block = ctx.createImageData(width,rows);
    const rgba = new Uint32Array(block.data.buffer);
    for (let row=0; row<height; row+=rows) {
        const n = Math.min(rows,height-row)*width, base = row*width;
        if (correction && amount) {
            const factor = (item.correctionScale ?? 1) * amount;
            const zero = item.correctionZero ?? 0;
            for (let i=0; i<n; ++i) {
                const j = base+i;
                const delta = Math.round((correction[j]-zero)*factor/100);
                rgba[i] = lut[clamp(pixels[j]+delta,0,65535)];
            }
        } else if (pixels instanceof Uint16Array || pixels instanceof Uint8Array) {
            for (let i=0; i<n; ++i) rgba[i] = lut[pixels[base+i]];
        } else {
            for (let i=0; i<n; ++i) rgba[i] = color(pixels[base+i]);
        }
        ctx.putImageData(block,0,row);
    }
    item.window = window;
    return item.image;
}

export class Rasters {
    constructor(redraw) {
        this.redraw = redraw;
        this.cache = new Map();
        this.pending = 0;
        this.bytes = 0;
    }

    // No old request paints directly to the canvas. Every completion draws the
    // currently selected tab, camera and tone. Keep active tiles through a frame.
    begin() {
        this.used = new Set();
        this.missing = 0;
        this.error = null;
    }

    fetch(key, loader, priority = false) {
        this.used.add(key);
        let entry = this.cache.get(key);
        if (!entry) {
            ++this.missing;
            if (this.pending >= (priority ? 8 : 6)) return;
            ++this.pending;
            entry = {};
            this.cache.set(key, entry);
            loader().then(value => {
                entry.value = value;
                entry.size = value.width*value.height*4 + (value.pixels?.byteLength||0) + (value.correction?.byteLength||0);
                this.bytes += entry.size;
            }).catch(error => {entry.error = error.message;}).finally(() => {
                --this.pending;
                this.redraw();
            });
            return;
        }
        if (entry.error) this.error = entry.error;
        else if (!entry.value) ++this.missing;
        this.cache.delete(key);
        this.cache.set(key,entry);
        return entry.value;
    }

    end() {
        for (const [key, item] of this.cache) {
            if (this.cache.size <= 600 && this.bytes <= 768*1024*1024) break;
            if (this.used.has(key) || !(item.value || item.error)) continue;
            this.cache.delete(key);
            this.bytes -= item.size || 0;
        }
    }

    overview(image, mode) {
        const ct = image.ct || {};
        const file = ct.variants?.[mode] || ct.file;
        if (file) return this.fetch(file, () => texture(file, ct), true);
        const key = image.cacheKey || image.src;
        if (isTiff(image)) {
            const variant = ct.tiffModes?.[mode] ?? ct;
            const src = variant === ct || !variant.src ? image.src : companion(image.src, variant.src);
            const correction = variant.correction && companion(src, variant.correction);
            if (src === image.src && !correction) return this.fetch(key, () => tiff(src), true);
            const id = [key, src, correction].join(':');
            return this.fetch(id, async () => {
                const result = await plane(src, correction);
                result.plane = {id, src, correction};
                return result;
            }, true);
        }
        return this.fetch(key, () => bitmap(image.src), true);
    }

    draw(ctx, image, source, tone, rect, viewport) {
        const ct = image.ct || {};
        const {left, top, width, height, scale} = rect;
        const {w, h, dpr} = viewport;
        const size = scale*dpr;
        ctx.imageSmoothingEnabled = width*dpr < source.width;
        ctx.imageSmoothingQuality = 'medium';
        ctx.drawImage(windowed(source,tone),left,top,width,height);
        const outline = ct.overlays || ct.outline;
        if (outline) {
            const file = size < .55 ? outline.wide : outline.zoom;
            const url = ct.overlays ? companion(image.src, file) : textureUrl(file);
            const layer = this.fetch(url, () => bitmap(url));
            if (layer) ctx.drawImage(layer.image,left,top,width,height);
        }
        const overviewStep = source.meta?.step ?? (ct.tiles ? 4 : 1);
        if (overviewStep === 1) return 'Native';
        let step = 1;
        while (step*size <= .52 && step < overviewStep && step < 16) step *= 2;
        if (step >= overviewStep || step*size <= .26) return 'Overview';
        const side = 512*step;
        const x0 = Math.max(0, Math.floor(-left/scale/side));
        const y0 = Math.max(0, Math.floor(-top/scale/side));
        const x1 = Math.ceil(Math.min(width,w-left)/scale/side);
        const y1 = Math.ceil(Math.min(height,h-top)/scale/side);
        const round = v => Math.round(v*dpr)/dpr;
        ctx.imageSmoothingEnabled = size*step < 1;
        for (let j=y0; j<y1; ++j) for (let i=x0; i<x1; ++i) {
            const x = i*side, y = j*side;
            const name = tag => 'wl-tile-' + tag + '-' + step + '-' + i + '-' + j + '.bin';
            const tileKey = source.plane?.id || image.cacheKey || image.src;
            const tile = ct.tiles ?
                this.fetch(name(ct.tiles), () => texture(name(ct.tiles), ct, ct.deltaBase && name(ct.deltaBase))) :
                this.fetch([tileKey,step,x,y].join(':'), () =>
                    plane(source.plane?.src || image.src, source.plane?.correction, {step,x,y}));
            if (!tile) continue;
            const l = round(left+x*scale), t = round(top+y*scale);
            const r = round(left+(x+step*tile.width)*scale), b = round(top+(y+step*tile.height)*scale);
            ctx.drawImage(windowed(tile,tone),l,t,r-l,b-t);
        }
        return step === 1 ? 'Native' : '1/' + step + ' sampling';
    }
}
