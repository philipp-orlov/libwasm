// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// Converts a WebAssembly spec test script (.wast) to the output of wabt's wast2json: one JSON command file and one
// .wasm file for each module. A command that uses a construct out of scope becomes {"type":"skip"}.
//
//     node wast2json.js INPUT.wast -o OUTDIR/NAME.json
'use strict';
const fs = require('fs');
const path = require('path');

const fail = (msg) => { throw new Error(msg); };
const isList = Array.isArray;
const head = (x) => (isList(x) && x.length && x[0].a !== undefined ? x[0].a : undefined);
const show = (x) =>
    x === undefined ? 'end of list' : isList(x) ? '(' + (head(x) || '') + ' ...)' : x.a !== undefined ? x.a : 'string';
const utf8 = (s) => Buffer.from(s, 'latin1').toString('utf8');

// ------------------------------------------------------------ reader ---
// The source is a latin1 string: one character for each byte. A list is an array with a .line, an atom is {a, line},
// a string is {s, line}.
function read(src) {
    const n = src.length;
    let i = 0, line = 1;
    const root = [], stack = [root];
    let cur = root;
    const string = () => {
        let s = '';
        i++;
        for (;;) {
            if (i >= n) fail('unterminated string');
            const c = src[i++];
            if (c === '"') return s;
            if (c === '\n') line++;
            if (c !== '\\') { s += c; continue; }
            const e = src[i++];
            if (e === 't') s += '\t';
            else if (e === 'n') s += '\n';
            else if (e === 'r') s += '\r';
            else if (e === '"' || e === "'" || e === '\\') s += e;
            else if (e === 'u') {
                const j = src.indexOf('}', i);
                const code = parseInt(src.slice(i + 1, j).replace(/_/g, ''), 16);
                s += Buffer.from(String.fromCodePoint(code)).toString('latin1');
                i = j + 1;
            } else s += String.fromCharCode(parseInt(e + src[i++], 16));
        }
    };
    while (i < n) {
        const c = src[i];
        if (c === '\n') { line++; i++; }
        else if (c === ' ' || c === '\t' || c === '\r') i++;
        else if (c === ';' && src[i + 1] === ';') { while (i < n && src[i] !== '\n' && src[i] !== '\r') i++; }
        else if (c === '(' && src[i + 1] === ';') {
            let depth = 1;
            i += 2;
            while (depth) {
                if (i >= n) fail('unterminated comment');
                if (src[i] === '(' && src[i + 1] === ';') { depth++; i += 2; }
                else if (src[i] === ';' && src[i + 1] === ')') { depth--; i += 2; }
                else { if (src[i] === '\n') line++; i++; }
            }
        } else if (c === '(') {
            if (src[i + 1] === '@') fail('annotation');
            const l = [];
            l.line = line;
            cur.push(l);
            stack.push(l);
            cur = l;
            i++;
        } else if (c === ')') {
            stack.pop();
            if (!stack.length) fail('unbalanced )');
            cur = stack[stack.length - 1];
            i++;
        } else if (c === '"') {
            const l = line;
            cur.push({ s: string(), line: l });
        } else if (c === '$' && src[i + 1] === '"') {
            const l = line;
            i++;
            cur.push({ a: '$' + string(), line: l });
        } else {
            let j = i;
            while (j < n && !' \t\r\n()";'.includes(src[j])) j++;
            cur.push({ a: src.slice(i, j), line });
            i = j;
        }
    }
    if (stack.length !== 1) fail('unbalanced (');
    return root;
}

class Cur {
    constructor(items, i = 0) { this.items = items; this.i = i; }
    peek() { return this.items[this.i]; }
    done() { return this.i >= this.items.length; }
    next() { if (this.done()) fail('unexpected end of list'); return this.items[this.i++]; }
    atom() { const x = this.peek(); return x && !isList(x) ? x.a : undefined; }
    isHead(h) { return head(this.peek()) === h; }
    isIdx() { const a = this.atom(); return a !== undefined && /^[0-9$]/.test(a); }
    id() { const a = this.atom(); if (a !== undefined && a[0] === '$') { this.i++; return a; } return undefined; }
    str() { const x = this.next(); if (x.s === undefined) fail('expected a string, found ' + show(x)); return x.s; }
    strs() { let s = ''; while (!this.done()) s += this.str(); return s; }
    list() { const x = this.next(); if (!isList(x)) fail('expected a list, found ' + show(x)); return x; }
    end() { if (!this.done()) fail('unexpected ' + show(this.peek())); }
}

// ----------------------------------------------------------- numbers ---
// Returns the value as an unsigned BigInt of the given width.
function parseInteger(t, bits) {
    const m = /^([+-]?)(0x[0-9a-fA-F]+(?:_[0-9a-fA-F]+)*|[0-9]+(?:_[0-9]+)*)$/.exec(t || '');
    if (!m) fail('bad integer ' + t);
    const v = BigInt(m[2].replace(/_/g, ''));
    return BigInt.asUintN(bits, m[1] === '-' ? -v : v);
}

const HEX_FLOAT = /^0x[0-9a-fA-F]+(_[0-9a-fA-F]+)*(\.([0-9a-fA-F]+(_[0-9a-fA-F]+)*)?)?([pP][+-]?[0-9]+(_[0-9]+)*)?$/;
const DEC_FLOAT = /^[0-9]+(_[0-9]+)*(\.([0-9]+(_[0-9]+)*)?)?([eE][+-]?[0-9]+(_[0-9]+)*)?$/;

// Returns the bit pattern of the float nearest to the literal (ties to even), as a BigInt.
function parseFloatBits(t, bits) {
    const p = bits === 32 ? 24 : 53, emax = bits === 32 ? 127 : 1023;
    let s = t || '', sign = 0n;
    if (s[0] === '+' || s[0] === '-') {
        if (s[0] === '-') sign = 1n << BigInt(bits - 1);
        s = s.slice(1);
    }
    const inf = ((1n << BigInt(bits - p)) - 1n) << BigInt(p - 1);
    if (s === 'inf') return sign | inf;
    if (s === 'nan') return sign | inf | (1n << BigInt(p - 2));
    if (/^nan:0x[0-9a-fA-F_]+$/.test(s)) return sign | inf | BigInt(s.slice(4).replace(/_/g, ''));
    if (!HEX_FLOAT.test(s) && !DEC_FLOAT.test(s)) fail('bad float ' + t);
    s = s.replace(/_/g, '');
    let num, den = 1n, m;
    if ((m = /^0x([0-9a-f]+)\.?([0-9a-f]*)(?:p([+-]?\d+))?$/i.exec(s))) {
        num = BigInt('0x' + m[1] + m[2]);
        const e = Number(m[3] || 0) - 4 * m[2].length;
        if (e >= 0) num <<= BigInt(e); else den <<= BigInt(-e);
    } else {
        m = /^(\d+)\.?(\d*)(?:e([+-]?\d+))?$/i.exec(s);
        num = BigInt(m[1] + m[2]);
        const e = Number(m[3] || 0) - m[2].length;
        if (e >= 0) num *= 10n ** BigInt(e); else den = 10n ** BigInt(-e);
    }
    if (num === 0n) return sign;
    const len = (x) => x.toString(2).length;
    let e = len(num) - len(den);  // 2^e <= num/den < 2^(e+1)
    if (e >= 0 ? num < den << BigInt(e) : num << BigInt(-e) < den) e--;
    let q = Math.max(e - (p - 1), 2 - emax - p);  // the exponent of the last mantissa bit
    const a = q < 0 ? num << BigInt(-q) : num, b = q > 0 ? den << BigInt(q) : den;
    let mant = a / b;
    const rem2 = (a % b) * 2n;
    if (rem2 > b || (rem2 === b && mant & 1n)) mant++;
    if (mant === 1n << BigInt(p)) { mant >>= 1n; q++; }
    if (q + p - 1 > emax) return sign | inf;
    if (mant < 1n << BigInt(p - 1)) return sign | mant;  // subnormal
    return sign | (BigInt(q + p - 1 + emax) << BigInt(p - 1)) | (mant - (1n << BigInt(p - 1)));
}

// ------------------------------------------------------------ binary ---
function uleb(out, v) {
    v = BigInt(v);
    do {
        const b = Number(v & 0x7fn);
        v >>= 7n;
        out.push(v ? b | 0x80 : b);
    } while (v);
}
function sleb(out, v) {
    v = BigInt(v);
    for (;;) {
        const b = Number(v & 0x7fn);
        v >>= 7n;
        if ((v === 0n && !(b & 0x40)) || (v === -1n && b & 0x40)) { out.push(b); return; }
        out.push(b | 0x80);
    }
}
function append(out, bytes) { for (let i = 0; i < bytes.length; i++) out.push(bytes[i]); }
function bytesOf(out, s) { uleb(out, s.length); for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i)); }
function section(out, id, count, body) {
    if (!count) return;
    const head = [];
    uleb(head, count);
    out.push(id);
    uleb(out, head.length + body.length);
    append(out, head);
    append(out, body);
}

const VT = { i32: 0x7f, i64: 0x7e, f32: 0x7d, f64: 0x7c, funcref: 0x70, externref: 0x6f };
function valtype(x) {
    let v = x && !isList(x) ? VT[x.a] : undefined;
    // (ref null func) is funcref, (ref null extern) is externref.
    if (head(x) === 'ref' && x.length === 3 && x[1].a === 'null') v = { func: 0x70, extern: 0x6f }[x[2].a];
    if (!v) fail('unsupported value type ' + show(x));
    return v;
}
function reftype(x) {
    const v = valtype(x);
    if (v !== 0x70 && v !== 0x6f) fail('expected a reference type, found ' + show(x));
    return v;
}

const OPS = new Map();
const def = (names, code, imm = '', prefix = []) => names.split(' ').forEach((n, i) => OPS.set(n, [[...prefix, code + i], imm]));
const pre = (p, names) => names.split(' ').map((n) => p + '.' + n).join(' ');
const ICMP = 'eqz eq ne lt_s lt_u gt_s gt_u le_s le_u ge_s ge_u', FCMP = 'eq ne lt gt le ge';
const IARITH = 'clz ctz popcnt add sub mul div_s div_u rem_s rem_u and or xor shl shr_s shr_u rotl rotr';
const FARITH = 'abs neg ceil floor trunc nearest sqrt add sub mul div min max copysign';
def('unreachable nop', 0x00);
def('br br_if', 0x0c, 'label');
def('br_table', 0x0e, 'br_table');
def('return', 0x0f);
def('call', 0x10, 'func');
def('call_indirect', 0x11, 'call_indirect');
def('drop', 0x1a);
def('select', 0x1b, 'select');
def('local.get local.set local.tee', 0x20, 'local');
def('global.get global.set', 0x23, 'global');
def('table.get table.set', 0x25, 'table');
def('i32.load i64.load f32.load f64.load i32.load8_s i32.load8_u i32.load16_s i32.load16_u i64.load8_s i64.load8_u ' +
    'i64.load16_s i64.load16_u i64.load32_s i64.load32_u i32.store i64.store f32.store f64.store i32.store8 ' +
    'i32.store16 i64.store8 i64.store16 i64.store32', 0x28, 'memarg');
def('memory.size memory.grow', 0x3f, 'memory');
def('i32.const i64.const f32.const f64.const', 0x41, 'const');
def(pre('i32', ICMP), 0x45);
def(pre('i64', ICMP), 0x50);
def(pre('f32', FCMP), 0x5b);
def(pre('f64', FCMP), 0x61);
def(pre('i32', IARITH), 0x67);
def(pre('i64', IARITH), 0x79);
def(pre('f32', FARITH), 0x8b);
def(pre('f64', FARITH), 0x99);
def('i32.wrap_i64 i32.trunc_f32_s i32.trunc_f32_u i32.trunc_f64_s i32.trunc_f64_u i64.extend_i32_s i64.extend_i32_u ' +
    'i64.trunc_f32_s i64.trunc_f32_u i64.trunc_f64_s i64.trunc_f64_u f32.convert_i32_s f32.convert_i32_u ' +
    'f32.convert_i64_s f32.convert_i64_u f32.demote_f64 f64.convert_i32_s f64.convert_i32_u f64.convert_i64_s ' +
    'f64.convert_i64_u f64.promote_f32 i32.reinterpret_f32 i64.reinterpret_f64 f32.reinterpret_i32 ' +
    'f64.reinterpret_i64 i32.extend8_s i32.extend16_s i64.extend8_s i64.extend16_s i64.extend32_s', 0xa7);
def('ref.null', 0xd0, 'heaptype');
def('ref.is_null', 0xd1);
def('ref.func', 0xd2, 'func');
def('i32.trunc_sat_f32_s i32.trunc_sat_f32_u i32.trunc_sat_f64_s i32.trunc_sat_f64_u i64.trunc_sat_f32_s ' +
    'i64.trunc_sat_f32_u i64.trunc_sat_f64_s i64.trunc_sat_f64_u', 0, '', [0xfc]);
def('memory.init', 8, 'memory.init', [0xfc]);
def('data.drop', 9, 'data', [0xfc]);
def('memory.copy', 10, 'memory.copy', [0xfc]);
def('memory.fill', 11, 'memory', [0xfc]);
def('table.init', 12, 'table.init', [0xfc]);
def('elem.drop', 13, 'elem', [0xfc]);
def('table.copy', 14, 'table.copy', [0xfc]);
def('table.grow table.size table.fill', 15, 'table', [0xfc]);

// --------------------------------------------------------- assembler ---
// The registered modules, by name. Each is {skipped}. A module that imports from a skipped module is skipped too.
const registrations = new Map();

// Assembles the fields of one text module. Returns the bytes of the binary module.
function assemble(fields) {
    const types = [];
    const spaces = { type: {}, func: {}, table: {}, memory: {}, global: {}, elem: {}, data: {} };
    const counts = { func: 0, table: 0, memory: 0, global: 0, elem: 0, data: 0 };
    const imports = [], funcs = [], tables = [], memories = [], globals = [], exports = [], elems = [], datas = [];
    let start, usesDataCount = false;

    const resolve = (space, x) => {
        if (!x || isList(x) || x.a === undefined) fail('expected a ' + space + ' index, found ' + show(x));
        if (x.a[0] !== '$') return Number(parseInteger(x.a, 32));
        const idx = spaces[space][x.a];
        if (idx === undefined) fail('unknown ' + space + ' ' + x.a);
        return idx;
    };
    const define = (space, id) => {
        const idx = counts[space]++;
        if (id) spaces[space][id] = idx;
        return idx;
    };
    const memidx = (x) => { if (resolve('memory', x) !== 0) fail('multi-memory'); };
    const typeIndex = (params, results) => {
        const key = params.join() + '>' + results.join();
        let idx = types.findIndex((t) => t.key === key);
        if (idx < 0) idx = types.push({ params, results, key }) - 1;
        return idx;
    };
    const signature = (c) => {
        const params = [], results = [], names = [];
        while (c.isHead('param')) {
            const l = c.next();
            if (l[1] && !isList(l[1]) && l[1].a[0] === '$') {
                if (l.length !== 3) fail('bad param');
                names[params.length] = l[1].a;
                params.push(valtype(l[2]));
            } else for (let i = 1; i < l.length; i++) params.push(valtype(l[i]));
        }
        while (c.isHead('result')) {
            const l = c.next();
            for (let i = 1; i < l.length; i++) results.push(valtype(l[i]));
        }
        return { params, results, names };
    };
    const typeuse = (c) => {
        let idx;
        if (c.isHead('type')) idx = resolve('type', c.next()[1]);
        const sig = signature(c);
        if (idx === undefined) return { idx: typeIndex(sig.params, sig.results), ...sig };
        const t = types[idx] || { params: [], results: [] };
        return { idx, params: t.params, results: t.results, names: sig.names };
    };
    const limits = (c, out) => {
        if (!c.isIdx()) fail('unsupported table or memory type ' + show(c.peek()));
        const min = parseInteger(c.next().a, 64);
        const max = c.isIdx() ? parseInteger(c.next().a, 64) : undefined;
        out.push(max === undefined ? 0 : 1);
        uleb(out, min);
        if (max !== undefined) uleb(out, max);
    };
    const tableType = (c) => {
        const lim = [];
        limits(c, lim);
        return [reftype(c.next()), ...lim];
    };
    const globalType = (x) => (head(x) === 'mut' ? [valtype(x[1]), 1] : [valtype(x), 0]);

    // ---- instructions
    const blockType = (c, out) => {
        if (c.isHead('type')) { sleb(out, typeuse(c).idx); return; }
        const sig = signature(c);
        if (!sig.params.length && sig.results.length <= 1) out.push(sig.results.length ? sig.results[0] : 0x40);
        else sleb(out, typeIndex(sig.params, sig.results));
    };
    const expect = (c, a) => { if (c.atom() !== a) fail('expected ' + a + ', found ' + show(c.peek())); c.i++; };
    const instrs = (c, x) => {
        while (!c.done()) {
            const t = c.peek();
            if (isList(t)) { c.i++; folded(t, x); }
            else if (t.a === 'end' || t.a === 'else') return;
            else plain(c, x);
        }
    };
    const body = (items, x) => {
        const c = new Cur(items, 1);
        instrs(c, x);
        c.end();
    };
    const plain = (c, x) => {
        const op = c.next().a;
        if (op === 'block' || op === 'loop' || op === 'if') {
            const label = c.id();
            x.out.push(op === 'block' ? 2 : op === 'loop' ? 3 : 4);
            blockType(c, x.out);
            x.labels.push(label);
            instrs(c, x);
            if (op === 'if' && c.atom() === 'else') {
                c.i++;
                c.id();
                x.out.push(5);
                instrs(c, x);
            }
            expect(c, 'end');
            c.id();
            x.out.push(0x0b);
            x.labels.pop();
        } else simple(op, c, x);
    };
    const folded = (l, x) => {
        const op = head(l);
        if (op === undefined) fail('expected an instruction, found ' + show(l));
        const c = new Cur(l, 1);
        if (op === 'block' || op === 'loop') {
            const label = c.id();
            x.out.push(op === 'block' ? 2 : 3);
            blockType(c, x.out);
            x.labels.push(label);
            instrs(c, x);
            c.end();
        } else if (op === 'if') {
            const label = c.id(), bt = [];
            blockType(c, bt);
            while (!c.done() && !c.isHead('then')) folded(c.next(), x);
            x.out.push(4, ...bt);
            x.labels.push(label);
            if (!c.isHead('then')) fail('expected (then ...)');
            body(c.next(), x);
            if (c.isHead('else')) {
                x.out.push(5);
                body(c.next(), x);
            }
            c.end();
        } else {
            const saved = x.out;
            x.out = [];
            simple(op, c, x);
            const own = x.out;
            x.out = saved;
            while (!c.done()) folded(c.next(), x);
            append(x.out, own);
            return;
        }
        x.out.push(0x0b);
        x.labels.pop();
    };
    const label = (t, x) => {
        if (t.a[0] !== '$') return parseInteger(t.a, 32);
        const i = x.labels.lastIndexOf(t.a);
        if (i < 0) fail('unknown label ' + t.a);
        return x.labels.length - 1 - i;
    };
    const simple = (op, c, x) => {
        const entry = OPS.get(op);
        if (!entry) fail('unsupported instruction ' + op);
        const out = x.out, imm = entry[1];
        if (imm !== 'select' && imm !== 'call_indirect') append(out, entry[0]);
        switch (imm) {
        case '':
            break;
        case 'label':
            uleb(out, label(c.next(), x));
            break;
        case 'br_table': {
            const labels = [];
            while (c.isIdx()) labels.push(label(c.next(), x));
            uleb(out, labels.length - 1);
            for (const l of labels) uleb(out, l);
            break;
        }
        case 'func': case 'global': case 'elem':
            uleb(out, resolve(imm, c.next()));
            break;
        case 'data':
            usesDataCount = true;
            uleb(out, resolve('data', c.next()));
            break;
        case 'local': {
            const t = c.next();
            if (isList(t) || t.a === undefined) fail('expected a local index');
            const idx = t.a[0] === '$' ? x.locals[t.a] : parseInteger(t.a, 32);
            if (idx === undefined) fail('unknown local ' + t.a);
            uleb(out, idx);
            break;
        }
        case 'table':
            uleb(out, c.isIdx() ? resolve('table', c.next()) : 0);
            break;
        case 'table.copy': {
            const dst = c.isIdx() ? resolve('table', c.next()) : 0;
            uleb(out, dst);
            uleb(out, c.isIdx() ? resolve('table', c.next()) : 0);
            break;
        }
        case 'table.init': {
            const first = c.next(), second = c.isIdx() ? c.next() : undefined;
            uleb(out, resolve('elem', second || first));
            uleb(out, second ? resolve('table', first) : 0);
            break;
        }
        case 'call_indirect': {
            const table = c.isIdx() ? resolve('table', c.next()) : 0;
            out.push(0x11);
            uleb(out, typeuse(c).idx);
            uleb(out, table);
            break;
        }
        case 'select': {
            const ts = [];
            let typed = false;
            while (c.isHead('result')) {
                typed = true;
                const l = c.next();
                for (let i = 1; i < l.length; i++) ts.push(valtype(l[i]));
            }
            if (typed) { out.push(0x1c); uleb(out, ts.length); append(out, ts); } else out.push(0x1b);
            break;
        }
        case 'heaptype': {
            const t = c.next().a;
            if (t !== 'func' && t !== 'extern') fail('unsupported heap type ' + t);
            out.push(t === 'func' ? 0x70 : 0x6f);
            break;
        }
        case 'memory':
            if (c.isIdx()) memidx(c.next());
            out.push(0);
            break;
        case 'memory.copy':
            if (c.isIdx()) { memidx(c.next()); memidx(c.next()); }
            out.push(0, 0);
            break;
        case 'memory.init': {
            let d = c.next();
            if (c.isIdx()) { memidx(d); d = c.next(); }
            usesDataCount = true;
            uleb(out, resolve('data', d));
            out.push(0);
            break;
        }
        case 'memarg': {
            if (c.isIdx()) memidx(c.next());
            const m = /(8|16|32)?(_[su])?$/.exec(op);
            let align = m[1] ? { 8: 0, 16: 1, 32: 2 }[m[1]] : op[1] === '3' ? 2 : 3, offset = 0n;
            if ((c.atom() || '').startsWith('offset=')) offset = parseInteger(c.next().a.slice(7), 64);
            if ((c.atom() || '').startsWith('align=')) {
                const v = Number(parseInteger(c.next().a.slice(6), 64));
                align = Math.log2(v);
                if (!Number.isInteger(align)) fail('bad alignment');
            }
            uleb(out, align);
            uleb(out, offset);
            break;
        }
        case 'const': {
            const t = c.next().a;
            if (op === 'i32.const') sleb(out, BigInt.asIntN(32, parseInteger(t, 32)));
            else if (op === 'i64.const') sleb(out, BigInt.asIntN(64, parseInteger(t, 64)));
            else {
                const size = op === 'f32.const' ? 4 : 8;
                let v = parseFloatBits(t, size * 8);
                for (let i = 0; i < size; i++, v >>= 8n) out.push(Number(v & 0xffn));
            }
            break;
        }
        }
    };
    // A constant expression: (offset instr*), (item instr*) or one folded instruction.
    const constExpr = (node, wrapper) => {
        const x = { out: [], locals: {}, labels: [] };
        if (head(node) === wrapper) body(node, x); else folded(node, x);
        x.out.push(0x0b);
        return x.out;
    };

    // ---- pass 0: the explicit types
    for (const f of fields) {
        if (head(f) !== 'type') continue;
        const c = new Cur(f, 1), id = c.id(), d = c.list();
        c.end();
        if (head(d) !== 'func') fail('unsupported type ' + show(d));
        const dc = new Cur(d, 1), sig = signature(dc);
        dc.end();
        if (id) spaces.type[id] = types.length;
        types.push({ params: sig.params, results: sig.results, key: sig.params.join() + '>' + sig.results.join() });
    }

    // ---- pass 1: the index spaces, the imports and the types of the definitions
    const KIND = { func: 0, table: 1, memory: 2, global: 3 };
    const addImport = (kind, id, mod, name, c) => {
        if ((registrations.get(utf8(mod)) || {}).skipped) fail('imports from a skipped module');
        const desc = [KIND[kind]];
        if (kind === 'func') uleb(desc, typeuse(c).idx);
        else if (kind === 'table') append(desc, tableType(c));
        else if (kind === 'memory') limits(c, desc);
        else if (kind === 'global') append(desc, globalType(c.next()));
        else fail('unsupported import ' + kind);
        c.end();
        imports.push({ mod, name, desc });
        return define(kind, id);
    };
    for (const f of fields) {
        const kind = head(f);
        if (!isList(f) || kind === undefined) fail('expected a module field, found ' + show(f));
        const c = new Cur(f, 1);
        if (kind === 'type') continue;
        if (kind === 'import') {
            const mod = c.str(), name = c.str(), d = c.list(), dc = new Cur(d, 1);
            c.end();
            addImport(head(d), dc.id(), mod, name, dc);
        } else if (kind in KIND) {
            const id = c.id(), names = [];
            while (c.isHead('export')) names.push(new Cur(c.next(), 1).str());
            let idx;
            if (c.isHead('import')) {
                const ic = new Cur(c.next(), 1);
                idx = addImport(kind, id, ic.str(), ic.str(), c);
            } else {
                idx = define(kind, id);
                if (kind === 'func') funcs.push({ tu: typeuse(c), c });
                else if (kind === 'global') globals.push({ type: globalType(c.next()), c });
                else if (kind === 'table') {
                    if (!c.isIdx()) {
                        const rt = reftype(c.next()), l = c.list(), n = l.length - 1;
                        if (head(l) !== 'elem') fail('expected (elem ...)');
                        const lim = [1];
                        uleb(lim, n);
                        uleb(lim, n);
                        tables.push([rt, ...lim]);
                        elems.push({ c: new Cur(l, 1), table: idx, rt });
                        define('elem');
                    } else tables.push(tableType(c));
                    c.end();
                } else {
                    const lim = [];
                    if (c.isHead('data')) {
                        const bytes = new Cur(c.next(), 1).strs(), pages = Math.ceil(bytes.length / 65536);
                        lim.push(1);
                        uleb(lim, pages);
                        uleb(lim, pages);
                        datas.push({ bytes });
                        define('data');
                    } else limits(c, lim);
                    c.end();
                    memories.push(lim);
                }
            }
            for (const name of names) exports.push({ name, kind, idx });
        } else if (kind === 'export') {
            const name = c.str(), d = c.list();
            c.end();
            if (!(head(d) in KIND) || d.length !== 2) fail('unsupported export ' + show(d));
            exports.push({ name, kind: head(d), ref: d[1] });
        } else if (kind === 'start') {
            start = c.next();
            c.end();
        } else if (kind === 'elem') {
            elems.push({ c, id: c.id() });
            define('elem', elems[elems.length - 1].id);
        } else if (kind === 'data') {
            datas.push({ c, id: c.id() });
            define('data', datas[datas.length - 1].id);
        } else fail('unsupported module field ' + kind);
    }
    if (counts.memory > 1) fail('multi-memory');

    // ---- pass 2: the bodies
    const i32zero = [0x41, 0, 0x0b];
    for (const g of globals) {
        const x = { out: [], locals: {}, labels: [] };
        instrs(g.c, x);
        g.c.end();
        g.init = [...x.out, 0x0b];
    }
    for (const e of elems) {
        const c = e.c, out = [];
        let mode = e.table === undefined ? 'passive' : 'active', table = e.table || 0, offset = i32zero;
        let rt = e.rt || 0x70, items, isExprs;
        if (e.table !== undefined) {
            isExprs = c.items.slice(1).some(isList);
        } else {
            if (c.atom() === 'declare') { c.i++; mode = 'declare'; }
            else if (isList(c.peek())) {
                mode = 'active';
                if (c.isHead('table')) table = resolve('table', c.next()[1]);
                offset = constExpr(c.next(), 'offset');
            }
            if (c.atom() === 'func') c.i++;
            else if (VT[c.atom()]) { rt = reftype(c.next()); isExprs = true; }
            else if (isList(c.peek())) fail('unsupported element type ' + show(c.peek()));
        }
        items = c.items.slice(c.i).map((t) => (isExprs ? constExpr(t, 'item') : resolve('func', t)));
        const active = mode === 'active';
        if (!isExprs) {
            if (active && !table) { out.push(0); append(out, offset); }
            else if (active) { out.push(2); uleb(out, table); append(out, offset); out.push(0); }
            else out.push(mode === 'passive' ? 1 : 3, 0);
            uleb(out, items.length);
            for (const i of items) uleb(out, i);
        } else {
            if (active && !table && rt === 0x70) { out.push(4); append(out, offset); }
            else if (active) { out.push(6); uleb(out, table); append(out, offset); out.push(rt); }
            else out.push(mode === 'passive' ? 5 : 7, rt);
            uleb(out, items.length);
            for (const i of items) append(out, i);
        }
        e.bytes = out;
    }
    for (const d of datas) {
        const out = [];
        let bytes = d.bytes;
        if (bytes !== undefined) { out.push(0); append(out, i32zero); }
        else {
            const c = d.c;
            if (isList(c.peek())) {
                if (c.isHead('memory')) memidx(c.next()[1]);
                out.push(0);
                append(out, constExpr(c.next(), 'offset'));
            } else out.push(1);
            bytes = c.strs();
        }
        bytesOf(out, bytes);
        d.out = out;
    }
    for (const f of funcs) {
        const c = f.c, locals = {}, localTypes = [];
        let n = f.tu.params.length;
        f.tu.names.forEach((name, i) => { locals[name] = i; });
        while (c.isHead('local')) {
            const l = c.next();
            if (l[1] && !isList(l[1]) && l[1].a[0] === '$') {
                if (l.length !== 3) fail('bad local');
                locals[l[1].a] = n++;
                localTypes.push(valtype(l[2]));
            } else for (let i = 1; i < l.length; i++, n++) localTypes.push(valtype(l[i]));
        }
        const x = { out: [], locals, labels: [] };
        instrs(c, x);
        c.end();
        const runs = [];
        for (const t of localTypes) {
            if (runs.length && runs[runs.length - 1][1] === t) runs[runs.length - 1][0]++;
            else runs.push([1, t]);
        }
        const code = [];
        uleb(code, runs.length);
        for (const [count, t] of runs) { uleb(code, count); code.push(t); }
        append(code, x.out);
        code.push(0x0b);
        f.code = code;
    }

    // ---- the sections
    const out = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    let b = [];
    for (const t of types) {
        b.push(0x60);
        uleb(b, t.params.length);
        append(b, t.params);
        uleb(b, t.results.length);
        append(b, t.results);
    }
    section(out, 1, types.length, b);
    b = [];
    for (const i of imports) { bytesOf(b, i.mod); bytesOf(b, i.name); append(b, i.desc); }
    section(out, 2, imports.length, b);
    b = [];
    for (const f of funcs) uleb(b, f.tu.idx);
    section(out, 3, funcs.length, b);
    section(out, 4, tables.length, tables.flat());
    section(out, 5, memories.length, memories.flat());
    b = [];
    for (const g of globals) { append(b, g.type); append(b, g.init); }
    section(out, 6, globals.length, b);
    b = [];
    for (const e of exports) {
        bytesOf(b, e.name);
        b.push(KIND[e.kind]);
        uleb(b, e.ref ? resolve(e.kind, e.ref) : e.idx);
    }
    section(out, 7, exports.length, b);
    if (start) {
        b = [];
        uleb(b, resolve('func', start));
        out.push(8);
        uleb(out, b.length);
        append(out, b);
    }
    b = [];
    for (const e of elems) append(b, e.bytes);
    section(out, 9, elems.length, b);
    if (usesDataCount) {
        b = [];
        uleb(b, datas.length);
        out.push(12);
        uleb(out, b.length);
        append(out, b);
    }
    b = [];
    for (const f of funcs) { uleb(b, f.code.length); append(b, f.code); }
    section(out, 10, funcs.length, b);
    b = [];
    for (const d of datas) append(b, d.out);
    section(out, 11, datas.length, b);
    return Buffer.from(out);
}

// ------------------------------------------------------------ script ---
const FIELDS = new Set(['type', 'import', 'func', 'table', 'memory', 'global', 'export', 'start', 'elem', 'data', 'tag', 'rec']);

function convert(input, output) {
    const dir = path.dirname(output), base = path.basename(output, '.json');
    const commands = [];
    const named = {};  // the named modules, each is {skipped}
    let current = { skipped: false }, files = 0;
    registrations.clear();

    const checkModule = (name) => {
        const m = name ? named[name] : current;
        if (m && m.skipped) fail('uses a skipped module');
    };
    const addModule = (name, definition, skipped) => {
        const m = { skipped };
        if (!definition) current = m;
        if (name) named[name] = m;
    };
    // A skipped module can change a table, a memory or a global that it imports: the exporter counts as skipped.
    const taint = (node, parent) => {
        if (!isList(node)) return;
        if (head(node) === 'import' && node[1] && node[1].s !== undefined) {
            const m = registrations.get(utf8(node[1].s));
            if (m && (isList(node[3]) ? head(node[3]) : head(parent)) !== 'func') m.skipped = true;
        }
        for (const x of node) taint(x, node);
    };
    // Returns {name, definition, bytes} or {name, definition, quote} or {instance, module}.
    const parseModule = (node, keepQuote) => {
        if (head(node) !== 'module') fail('expected a module, found ' + show(node));
        const c = new Cur(node, 1);
        const definition = c.atom() === 'definition';
        if (definition) c.i++;
        if (c.atom() === 'instance') {
            c.i++;
            const m = { instance: c.id(), module: c.id() };
            c.end();
            return m;
        }
        const name = c.id();
        if (c.atom() === 'binary') {
            c.i++;
            return { name, definition, bytes: Buffer.from(c.strs(), 'latin1') };
        }
        if (c.atom() === 'quote') {
            c.i++;
            const text = c.strs();
            if (keepQuote) return { name, definition, quote: text };
            const fields = read(text);
            if (fields.length === 1 && head(fields[0]) === 'module') return { ...parseModule(fields[0]), name, definition };
            return { name, definition, bytes: assemble(fields) };
        }
        return { name, definition, bytes: assemble(node.slice(c.i)) };
    };
    const writeModule = (m) => {
        const filename = base + '.' + files++ + (m.quote === undefined ? '.wasm' : '.wat');
        fs.writeFileSync(path.join(dir, filename), m.quote === undefined ? m.bytes : Buffer.from(m.quote, 'latin1'));
        return filename;
    };
    const value = (node, expected) => {
        const op = head(node), a = node[1] && node[1].a;
        if (node.length > 2 && op !== 'either') fail('unsupported value ' + show(node));
        switch (op) {
        case 'i32.const': return { type: 'i32', value: String(parseInteger(a, 32)) };
        case 'i64.const': return { type: 'i64', value: String(parseInteger(a, 64)) };
        case 'f32.const': case 'f64.const': {
            const type = op.slice(0, 3);
            if (expected && (a === 'nan:canonical' || a === 'nan:arithmetic')) return { type, value: a };
            return { type, value: String(parseFloatBits(a, type === 'f32' ? 32 : 64)) };
        }
        case 'ref.null':
            if (a === 'func' || a === 'extern') return { type: a + 'ref', value: 'null' };
            if (a === undefined && expected) return { type: 'refnull', value: 'null' };
            break;
        case 'ref.extern':
            if (a !== undefined) return { type: 'externref', value: String(parseInteger(a, 32)) };
            if (expected) return { type: 'externref' };
            break;
        case 'ref.func':
            if (a === undefined && expected) return { type: 'funcref' };
            break;
        case 'either':
            if (expected) return { type: 'either', values: node.slice(1).map((v) => value(v, true)) };
            break;
        }
        return fail('unsupported value ' + show(node));
    };
    const action = (node) => {
        const type = head(node), c = new Cur(node, 1), module = c.id();
        if (type !== 'invoke' && type !== 'get') fail('expected an action, found ' + show(node));
        checkModule(module);
        const a = { type };
        if (module) a.module = module;
        a.field = utf8(c.str());
        if (type === 'invoke') a.args = c.items.slice(c.i).map((v) => value(v, false));
        else c.end();
        return a;
    };
    const command = (node, fields) => {
        const type = fields ? 'module' : head(node), line = node.line;
        switch (type) {
        case 'module': {
            const m = fields ? { bytes: assemble(fields) } : parseModule(node);
            if ('instance' in m) {
                if (!m.instance || !m.module) fail('unsupported module instance');
                checkModule(m.module);
                addModule(m.instance, false, false);
                return { type: 'module_instance', line, name: m.instance, module: m.module };
            }
            const cmd = { type: m.definition ? 'module_definition' : 'module', line };
            if (m.name) cmd.name = m.name;
            cmd.filename = writeModule(m);
            addModule(m.name, m.definition, false);
            return cmd;
        }
        case 'register': {
            const c = new Cur(node, 1), as = utf8(c.str()), name = c.id();
            c.end();
            registrations.set(as, (name ? named[name] : current) || { skipped: false });
            checkModule(name);
            return name ? { type, line, name, as } : { type, line, as };
        }
        case 'invoke': case 'get':
            return { type: 'action', line, action: action(node), expected: [] };
        case 'assert_return':
            return { type, line, action: action(node[1]), expected: node.slice(2).map((v) => value(v, true)) };
        case 'assert_trap': case 'assert_exhaustion': {
            const text = utf8(new Cur(node, 2).str());
            if (head(node[1]) !== 'module') return { type, line, action: action(node[1]), text, expected: [] };
            const m = parseModule(node[1]);
            if (!m.bytes) fail('unsupported module in ' + type);
            return { type: 'assert_uninstantiable', line, filename: writeModule(m), text, module_type: 'binary' };
        }
        case 'assert_invalid': case 'assert_malformed': case 'assert_unlinkable': {
            const text = utf8(new Cur(node, 2).str());
            const m = parseModule(node[1], type === 'assert_malformed');
            if (!m.bytes && m.quote === undefined) fail('unsupported module in ' + type);
            return { type, line, filename: writeModule(m), text, module_type: m.quote === undefined ? 'binary' : 'text' };
        }
        }
        return fail('unsupported command ' + type);
    };

    let top;
    try {
        top = read(fs.readFileSync(input, 'latin1'));
    } catch (e) {
        top = [];
        commands.push({ type: 'skip', line: 1, reason: e.message });
    }
    for (let i = 0; i < top.length; i++) {
        const node = top[i];
        let fields;
        if (FIELDS.has(head(node))) {  // module fields with no (module ...) around them
            fields = [node];
            while (FIELDS.has(head(top[i + 1]))) fields.push(top[++i]);
        }
        try {
            commands.push(command(node, fields));
        } catch (e) {
            commands.push({ type: 'skip', line: node.line || 1, reason: e.message });
            if (fields) addModule(undefined, false, true);
            else if (head(node) === 'module') {
                const c = new Cur(node, 1);
                const definition = c.atom() === 'definition';
                if (definition || c.atom() === 'instance') c.i++;
                addModule(c.id(), definition, true);
            }
            if (fields || head(node) === 'module' || head(node) === 'assert_trap') taint(fields || node);
        }
    }
    const lines = commands.map((c) => '  ' + JSON.stringify(c));
    fs.writeFileSync(output, '{"source_filename": ' + JSON.stringify(path.basename(input)) + ',\n "commands": [\n' +
        lines.join(',\n') + ']}\n');
}

const args = process.argv.slice(2);
if (args.length !== 3 || args[1] !== '-o') {
    console.error('usage: node wast2json.js INPUT.wast -o OUTDIR/NAME.json');
    process.exit(2);
}
convert(args[0], args[2]);
