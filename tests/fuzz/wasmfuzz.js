// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// A differential fuzzer: random valid modules, each export run natively, with explicit bounds, in the interpreter and
// with no inlining through the wasm tool. The four give the same result or the same trap; a module where they do not
// stays in OUTDIR.
//
//     node wasmfuzz.js WASM_TOOL COUNT SEED [OUTDIR]
'use strict';
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');

const [tool, countArg, seedArg, outArg] = process.argv.slice(2);
const outDir = outArg || fs.mkdtempSync(path.join(require('os').tmpdir(), 'wasmfuzz-'));
fs.mkdirSync(outDir, { recursive: true });

let seed = BigInt(seedArg || 1) | 1n;
function rnd() {  // xorshift64*
    seed ^= seed >> 12n; seed ^= (seed << 25n) & 0xFFFFFFFFFFFFFFFFn; seed ^= seed >> 27n;
    return Number(((seed * 0x2545F4914F6CDD1Dn) & 0xFFFFFFFFFFFFFFFFn) >> 33n);
}
const R = (n) => rnd() % n;
const pick = (a) => a[R(a.length)];
const chance = (p) => rnd() / 2147483648 < p;

const I32 = 0x7f, I64 = 0x7e, F32 = 0x7d, F64 = 0x7c;
const TYPES = [I32, I64, F32, F64];

function uleb(n) { const o = []; n = BigInt(n); do { let b = Number(n & 0x7fn); n >>= 7n; if (n) b |= 0x80; o.push(b); } while (n); return o; }
function sleb(n) {
    const o = []; n = BigInt(n);
    for (;;) { const b = Number(n & 0x7fn); n >>= 7n; if ((n === 0n && !(b & 0x40)) || (n === -1n && (b & 0x40))) { o.push(b); return o; } o.push(b | 0x80); }
}
const f32b = (v) => { const b = Buffer.alloc(4); b.writeFloatLE(v); return [...b]; };
const f64b = (v) => { const b = Buffer.alloc(8); b.writeDoubleLE(v); return [...b]; };
const section = (id, body) => [id, ...uleb(body.length), ...body];
const vec = (items) => [...uleb(items.length), ...items.flat()];

const I32K = [0, 1, -1, 2, 7, 31, 32, 33, 63, 64, 255, 256, 0x7fff, 0x8000, 0xffff, 0x7fffffff, -0x80000000, -2, 1000, 0x55555555];
const I64K = [0n, 1n, -1n, 2n, 63n, 64n, 0xffffffffn, 0x100000000n, 0x7fffffffffffffffn, -0x8000000000000000n, -2n, 0x123456789abcdefn, 0x80000000n];
const FK = [0, -0, 1, -1, 0.5, -0.5, 1.5, -2.5, 3.75, Infinity, -Infinity, NaN, 2147483647, 2147483648, -2147483648, -2147483649, 4294967295,
    4294967296, 9223372036854775807, 9223372036854775808, -9223372036854775808, 18446744073709551615, 18446744073709551616, 1e10, -1e10, 1e-40, 5e-324, 0.1];

function constOf(t) {
    if (t === I32) return [0x41, ...sleb(chance(0.6) ? pick(I32K) : (rnd() - 1073741824) | 0)];
    if (t === I64) return [0x42, ...sleb(chance(0.6) ? pick(I64K) : BigInt(rnd()) * BigInt(rnd()) - 0x100000000n)];
    const v = chance(0.7) ? pick(FK) : (rnd() / 1000 - 1000000);
    return t === F32 ? [0x43, ...f32b(v)] : [0x44, ...f64b(v)];
}

function makeModule() {
    const nWorkers = 2 + R(5);
    const sigs = [];
    for (let i = 0; i < nWorkers; i++) {
        const np = chance(0.3) ? 6 + R(8) : R(5);
        const params = Array.from({ length: np }, () => pick(TYPES));
        const results = chance(0.85) ? [pick(TYPES)] : [];
        sigs.push({ params, results });
    }
    // The function index space: the workers, then a run function for each (exported as run0, run1, ...).
    const bodies = [];
    for (let fi = 0; fi < nWorkers; fi++) bodies.push(makeWorker(fi, sigs, nWorkers));
    const runs = [];
    for (let k = 0; k < nWorkers; k++) runs.push(makeRun(k, sigs));
    return { sigs, bodies, runs, nWorkers };
}

function makeWorker(fi, sigs, nWorkers) {
    const sig = sigs[fi];
    const locals = [...sig.params];
    const extra = [];
    const nExtra = R(10) + (chance(0.2) ? 12 : 0);
    for (let i = 0; i < nExtra; i++) extra.push(pick(TYPES));
    locals.push(...extra);
    // scratch: f32 temp, f64 temp, then loop counters (i32) at the end
    const tF32 = locals.length; locals.push(F32); extra.push(F32);
    const tF64 = locals.length; locals.push(F64); extra.push(F64);
    const counters = [locals.length, locals.length + 1, locals.length + 2];
    locals.push(I32, I32, I32); extra.push(I32, I32, I32);
    const user = locals.slice(0, counters[0] - 2).map((t, i) => ({ t, i }));
    // A small worker is small enough to be inlined into its callers.
    let budget = chance(0.5) ? 3 + R(15) : 400;
    let loopDepth = 0;

    const canon = (t, e) => {
        // a float with any NaN made the one NaN, as the integer bits
        if (t === F32) return [0x43, ...f32b(NaN), ...e, 0x22, ...uleb(tF32), 0x20, ...uleb(tF32), 0x20, ...uleb(tF32), 0x5c, 0x1b, 0xbc];
        return [0x44, ...f64b(NaN), ...e, 0x22, ...uleb(tF64), 0x20, ...uleb(tF64), 0x20, ...uleb(tF64), 0x62, 0x1b, 0xbd];
    };
    const addr = () => {
        if (chance(0.002)) return expr(I32, 2);  // may be out of bounds
        return [...expr(I32, 2), 0x41, ...sleb(0xffc0), 0x71];
    };
    const memarg = (align) => [align, ...uleb(R(48))];
    const callable = (t) => {
        const c = [];
        for (let j = fi + 1; j < nWorkers; j++) if (sigs[j].results.length === 1 && sigs[j].results[0] === t) c.push(j);
        return c;
    };
    const callArgs = (j) => sigs[j].params.flatMap((pt) => expr(pt, 2));

    function expr(t, depth) {
        budget--;
        if (depth <= 0 || budget <= 0 || chance(0.15)) {
            const ls = user.filter((l) => l.t === t);
            if (ls.length && chance(0.6)) return [0x20, ...uleb(pick(ls).i)];
            return constOf(t);
        }
        const d = depth - 1;
        const r = R(100);
        if (r < 4) {
            const ls = user.filter((l) => l.t === t);
            if (ls.length) return [...expr(t, d), 0x22, ...uleb(pick(ls).i)];
        }
        if (r < 8) return [...expr(t, d), ...expr(t, d), ...expr(I32, d), 0x1b];  // select
        if (r < 11) return [...expr(I32, d), 0x04, t, ...expr(t, d), 0x05, ...expr(t, d), 0x0b];  // if/else
        if (r < 15) {
            const c = callable(t);
            if (c.length) {
                const j = pick(c);
                if (chance(0.3)) {
                    // call_indirect through the table (index j), sometimes a wrong index
                    const idx = chance(0.05) ? R(nWorkers + 2) : j;
                    return [...callArgs(j), 0x41, ...sleb(idx), 0x11, ...uleb(j), 0x00];
                }
                return [...callArgs(j), 0x10, ...uleb(j)];
            }
        }
        if (r < 17) return [0x23, ...uleb(t === I64 ? 0 : t === I32 ? 1 : t === F32 ? 2 : 3)];
        if (t === I32) {
            const k = R(12);
            if (k < 4) {
                const op = 0x6a + R(15);
                const div = op >= 0x6d && op <= 0x70 && chance(0.9);
                return [...expr(I32, d), ...expr(I32, d), ...(div ? [0x41, 1, 0x72] : []), op];
            }
            if (k < 5) return [...expr(I32, d), ...expr(I32, d), 0x46 + R(10)];
            if (k < 6) return [...expr(I64, d), ...expr(I64, d), 0x51 + R(10)];
            if (k < 7) return chance(0.5) ? [...expr(F32, d), ...expr(F32, d), 0x5b + R(6)] : [...expr(F64, d), ...expr(F64, d), 0x61 + R(6)];
            if (k < 8) return [...expr(I32, d), pick([0x45, 0x67, 0x68, 0x69, 0xc0, 0xc1])];
            if (k < 9) return chance(0.5) ? [...expr(I64, d), pick([0x50, 0xa7])] : chance(0.5) ? canon(F32, expr(F32, d)) : [...expr(I32, d), 0x41, ...sleb(R(32)), 0x74];
            if (k < 10) {
                const ft = chance(0.5) ? F32 : F64;
                if (chance(0.85)) return [...expr(ft, d), 0xfc, ...uleb((ft === F32 ? 0 : 2) + R(2))];
                return [...expr(ft, d), (ft === F32 ? 0xa8 : 0xaa) + R(2)];
            }
            const op = pick([[0x28, 2], [0x2c, 0], [0x2d, 0], [0x2e, 1], [0x2f, 1]]);
            return [...addr(), op[0], ...memarg(op[1])];
        }
        if (t === I64) {
            const k = R(11);
            if (k < 4) {
                const op = 0x7c + R(15);
                const div = op >= 0x7f && op <= 0x82 && chance(0.9);
                return [...expr(I64, d), ...expr(I64, d), ...(div ? [0x42, 1, 0x84] : []), op];
            }
            if (k < 5) return [...expr(I64, d), pick([0x79, 0x7a, 0x7b, 0xc2, 0xc3, 0xc4])];
            if (k < 6) return [...expr(I32, d), pick([0xac, 0xad])];
            if (k < 7) return chance(0.3) ? [...canon(F64, expr(F64, d))] : [...expr(I64, d), 0x42, ...sleb(R(64)), pick([0x86, 0x87, 0x88, 0x89, 0x8a])];
            if (k < 8) {
                const ft = chance(0.5) ? F32 : F64;
                if (chance(0.85)) return [...expr(ft, d), 0xfc, ...uleb(4 + (ft === F32 ? 0 : 2) + R(2))];
                return [...expr(ft, d), (ft === F32 ? 0xae : 0xb0) + R(2)];
            }
            if (k < 9) return [...expr(I64, d), ...expr(I64, d), 0x7c + pick([0, 1, 2, 7, 8, 9])];
            const op = pick([[0x29, 3], [0x30, 0], [0x31, 0], [0x32, 1], [0x33, 1], [0x34, 2], [0x35, 2]]);
            return [...addr(), op[0], ...memarg(op[1])];
        }
        const dbl = t === F64;
        const k = R(10);
        if (k < 4) return [...expr(t, d), ...expr(t, d), (dbl ? 0xa0 : 0x92) + R(7)];
        if (k < 6) return [...expr(t, d), (dbl ? 0x99 : 0x8b) + R(7)];
        if (k < 8) {
            const it = chance(0.5) ? I32 : I64;
            return [...expr(it, d), (dbl ? 0xb7 : 0xb2) + (it === I64 ? 2 : 0) + R(2)];
        }
        if (k < 9) return dbl ? [...expr(F32, d), 0xbb] : [...expr(F64, d), 0xb6];
        if (chance(0.3)) return dbl ? [...expr(I64, d), 0xbf] : [...expr(I32, d), 0xbe];
        return [...addr(), dbl ? 0x2b : 0x2a, ...memarg(dbl ? 3 : 2)];
    }

    function stmts(n, depth) {
        const out = [];
        for (let i = 0; i < n && budget > 0; i++) out.push(...stmt(depth));
        return out;
    }
    function stmt(depth) {
        budget--;
        if (depth > 0 && chance(0.04)) {
            // an early return, from inside whatever is open
            const value = sig.results.length ? expr(sig.results[0], 2) : [];
            return [...expr(I32, 2), 0x04, 0x40, ...value, 0x0f, 0x0b];
        }
        const r = R(100);
        if (r < 35 && user.length) {
            const l = pick(user);
            return [...expr(l.t, 3 + R(3)), 0x21, ...uleb(l.i)];
        }
        if (r < 55) {
            const st = pick([[I32, 0x36, 2], [I64, 0x37, 3], [F32, 0x38, 2], [F64, 0x39, 3], [I32, 0x3a, 0], [I32, 0x3b, 1], [I64, 0x3c, 0], [I64, 0x3d, 1], [I64, 0x3e, 2]]);
            let v = expr(st[0], 3);
            if (st[0] === F32) v = [...canon(F32, v), 0xbe];
            if (st[0] === F64) v = [...canon(F64, v), 0xbf];
            return [...addr(), ...v, st[1], ...memarg(st[2])];
        }
        if (r < 62) {
            const g = R(4);
            const t = [I64, I32, F32, F64][g];
            return [...expr(t, 3), 0x24, ...uleb(g)];
        }
        if (r < 72 && depth > 0 && loopDepth < 3) {
            const c = counters[loopDepth];
            loopDepth++;
            const body = stmts(1 + R(4), depth - 1);
            loopDepth--;
            return [0x41, ...sleb(1 + R(6)), 0x21, ...uleb(c), 0x03, 0x40, ...body,
                0x20, ...uleb(c), 0x41, 1, 0x6b, 0x22, ...uleb(c), 0x0d, 0, 0x0b];
        }
        if (r < 80 && depth > 0) return [...expr(I32, 2), 0x04, 0x40, ...stmts(1 + R(3), depth - 1), 0x05, ...stmts(R(3), depth - 1), 0x0b];
        if (r < 86 && depth > 0) {
            // block block block br_table
            const inner = [0x02, 0x40, 0x02, 0x40, 0x02, 0x40, ...expr(I32, 2), 0x0e, 3, 0, 1, 2, 0, 0x0b, ...stmts(1 + R(2), depth - 1), 0x0b,
                ...stmts(1 + R(2), depth - 1), 0x0b];
            return inner;
        }
        if (r < 88) return [0x41, R(2), 0x40, 0x00, 0x1a];  // memory.grow 0 or 1, dropped
        if (r < 92 && depth > 0) {
            // a block left early by br_if
            return [0x02, 0x40, ...stmts(1 + R(2), depth - 1), ...expr(I32, 2), 0x0d, 0, ...stmts(1 + R(2), depth - 1), 0x0b];
        }
        const t = pick(TYPES);
        return [...expr(t, 3), 0x1a];
    }

    let body = stmts(3 + R(8), 3);
    if (sig.results.length) body.push(...expr(sig.results[0], 4));
    if (chance(0.03)) body = [0x00, ...body];  // unreachable at the start: a trap
    // locals: runs of one type
    const groups = [];
    for (const t of extra) {
        if (groups.length && groups[groups.length - 1][1] === t) groups[groups.length - 1][0]++;
        else groups.push([1, t]);
    }
    const code = [...vec(groups.map((g) => [...uleb(g[0]), g[1]])), ...body, 0x0b];
    return code;
}

function makeRun(k, sigs) {
    // run_k(): i64 — the worker's result (a float with its NaNs made one), the globals and a few words of memory, xored
    const sig = sigs[k];
    const locals = vec([[...uleb(1), F32], [...uleb(1), F64]]);
    const body = [...sig.params.flatMap((t) => constOf(t)), 0x10, ...uleb(k)];
    const t = sig.results[0];
    if (t === undefined) body.push(0x42, 0);
    else if (t === I32) body.push(0xad);
    else if (t === F32) body.push(0x21, 0, 0x43, ...f32b(NaN), 0x20, 0, 0x20, 0, 0x20, 0, 0x5c, 0x1b, 0xbc, 0xad);
    else if (t === F64) body.push(0x21, 1, 0x44, ...f64b(NaN), 0x20, 1, 0x20, 1, 0x20, 1, 0x62, 0x1b, 0xbd);
    body.push(0x23, 0, 0x85, 0x23, 1, 0xad, 0x85);
    for (const a of [0, 8, 64, 1000, 4088, 0xfff0]) body.push(0x41, ...sleb(a), 0x29, 3, 0, 0x85);
    return [...locals, ...body, 0x0b];
}

function encode(mod) {
    const types = [];
    const typeIndex = [];
    for (const s of mod.sigs) {
        typeIndex.push(types.length);
        types.push([0x60, ...vec(s.params.map((t) => [t])), ...vec(s.results.map((t) => [t]))]);
    }
    const runType = types.length;
    types.push([0x60, 0, 1, I64]);
    const funcs = [...typeIndex, ...mod.runs.map(() => runType)];
    const n = mod.nWorkers;
    const name = (s) => [...uleb(s.length), ...Buffer.from(s)];
    const exportsSec = vec(mod.runs.map((_, k) => [...name('run' + k), 0, ...uleb(n + k)]));
    const globals = vec([[I64, 1, 0x42, 0, 0x0b], [I32, 1, 0x41, 0, 0x0b], [F32, 1, 0x43, ...f32b(0), 0x0b], [F64, 1, 0x44, ...f64b(0), 0x0b]]);
    const table = vec([[0x70, 0x00, ...uleb(n + 2)]]);
    const elem = vec([[0x00, 0x41, 0, 0x0b, ...vec(Array.from({ length: n }, (_, i) => uleb(i)))]]);
    const code = vec([...mod.bodies, ...mod.runs].map((b) => [...uleb(b.length), ...b]));
    const data = vec([[0x00, 0x41, ...sleb(16), 0x0b, ...vec(Array.from({ length: 64 }, (_, i) => [(i * 37 + 11) & 255]))]]);
    return new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0, ...section(1, vec(types)), ...section(3, vec(funcs.map((f) => uleb(f)))),
        ...section(4, table), ...section(5, vec([[0x01, 1, 2]])), ...section(6, globals), ...section(7, exportsSec),
        ...section(9, elem), ...section(10, code), ...section(11, data)]);
}

function run(args) {
    try {
        return execFileSync(tool, args, { encoding: 'utf8', timeout: 20000, stdio: ['ignore', 'pipe', 'pipe'] });
    } catch (e) {
        if (e.signal === 'SIGTERM') return 'TIMEOUT';
        if (e.status === 1 && String(e.stdout).startsWith('error:')) return String(e.stdout);
        return 'CRASH status=' + e.status + ' signal=' + e.signal + ' ' + (e.stdout || '') + (e.stderr || '');
    }
}

const trapKinds = {};
let bad = 0, total = 0, invalid = 0, traps = 0;
const count = +countArg || 100;
for (let m = 0; m < count; m++) {
    const mod = makeModule();
    const bytes = encode(mod);
    const file = path.join(outDir, 'm' + m + '.wasm');
    fs.writeFileSync(file, bytes);
    const v = run(['validate', file]);
    if (!v.includes(': ok')) {
        invalid++;
        if (invalid < 5) console.log('INVALID', file, v.trim());
        continue;
    }
    let ok = true;
    for (let k = 0; k < mod.nWorkers; k++) {
        total++;
        const a = run(['invoke', file, 'run' + k]);
        const b = run(['--interpreter', 'invoke', file, 'run' + k]);
        const c = run(['--explicit', 'invoke', file, 'run' + k]);
        const d = run(['--no-inline', 'invoke', file, 'run' + k]);
        if (a.startsWith('error')) { traps++; trapKinds[a.trim()] = (trapKinds[a.trim()] || 0) + 1; }
        if (a === 'TIMEOUT' && b === 'TIMEOUT') continue;
        if (a !== b || a !== c || a !== d) {
            bad++;
            ok = false;
            console.log('MISMATCH', file, 'run' + k, JSON.stringify({ native: a.trim(), interp: b.trim(), explicit: c.trim(), noInline: d.trim() }));
        }
    }
    if (ok)
        fs.unlinkSync(file);
}
console.log(JSON.stringify(trapKinds));
console.log(`modules ${count}, invalid ${invalid}, runs ${total}, traps ${traps}, mismatches ${bad}`);
