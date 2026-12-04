// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// Runs the output of wast2json.js against the WebAssembly implementation of Node. It proves that the converter is right.
//
//     node run_node.js OUTDIR/NAME.json
'use strict';
const fs = require('fs');
const path = require('path');

const file = process.argv[2];
if (!file) {
    console.error('usage: node run_node.js OUTDIR/NAME.json');
    process.exit(2);
}
const dir = path.dirname(file);
const script = JSON.parse(fs.readFileSync(file, 'utf8'));

const registry = {
    spectest: {
        print: () => {},
        print_i32: () => {},
        print_i64: () => {},
        print_f32: () => {},
        print_f64: () => {},
        print_i32_f32: () => {},
        print_f64_f64: () => {},
        global_i32: new WebAssembly.Global({ value: 'i32' }, 666),
        global_i64: new WebAssembly.Global({ value: 'i64' }, 666n),
        global_f32: new WebAssembly.Global({ value: 'f32' }, 666.6),
        global_f64: new WebAssembly.Global({ value: 'f64' }, 666.6),
        table: new WebAssembly.Table({ element: 'anyfunc', initial: 10, maximum: 20 }),
        memory: new WebAssembly.Memory({ initial: 1, maximum: 2 }),
    },
};
const instances = {}, definitions = {}, hostRefs = {};
let current = null, lastDefinition = null;

const load = (cmd) => new WebAssembly.Module(fs.readFileSync(path.join(dir, cmd.filename)));
const instanceOf = (name) => {
    const i = name ? instances[name] : current;
    if (!i) throw new Error('no instance ' + (name || ''));
    return i;
};
const hostRef = (n) => hostRefs[n] || (hostRefs[n] = { host: n });

const buf = new DataView(new ArrayBuffer(8));
const NUMERIC = { i32: 0x7f, i64: 0x7e, f32: 0x7d, f64: 0x7c };
// The bit pattern of a JavaScript value of a numeric type, as an unsigned BigInt.
function bitsOf(type, v) {
    if (type === 'i32') return BigInt.asUintN(32, BigInt(v));
    if (type === 'i64') return BigInt.asUintN(64, v);
    if (type === 'f32') { buf.setFloat32(0, v); return BigInt(buf.getUint32(0)); }
    buf.setFloat64(0, v);
    return buf.getBigUint64(0);
}
function toArg(v) {
    switch (v.type) {
    case 'i32': return Number(v.value) | 0;
    case 'i64': return BigInt.asIntN(64, BigInt(v.value));
    case 'f32': buf.setUint32(0, Number(v.value)); return buf.getFloat32(0);
    case 'f64': buf.setBigUint64(0, BigInt(v.value)); return buf.getFloat64(0);
    case 'externref': return v.value === 'null' ? null : hostRef(v.value);
    case 'funcref': if (v.value === 'null') return null;
    }
    throw new Error('bad argument ' + JSON.stringify(v));
}
// "got" is a bit pattern for a numeric type and a JavaScript value for a reference type.
function matches(v, got) {
    switch (v.type) {
    case 'either': return v.values.some((x) => matches(x, got));
    case 'i32': case 'i64': return got === BigInt(v.value);
    case 'f32':
        if (v.value === 'nan:canonical') return (got & 0x7fffffffn) === 0x7fc00000n;
        if (v.value === 'nan:arithmetic') return (got & 0x7fc00000n) === 0x7fc00000n;
        return got === BigInt(v.value);
    case 'f64':
        if (v.value === 'nan:canonical') return (got & 0x7fffffffffffffffn) === 0x7ff8000000000000n;
        if (v.value === 'nan:arithmetic') return (got & 0x7ff8000000000000n) === 0x7ff8000000000000n;
        return got === BigInt(v.value);
    case 'refnull': return got === null;
    case 'externref':
        return v.value === undefined ? got !== null : got === (v.value === 'null' ? null : hostRef(v.value));
    case 'funcref': return v.value === 'null' ? got === null : typeof got === 'function';
    }
    return false;
}
const typeOf = (v) => (v.type === 'either' ? v.values[0].type : v.type);

function uleb(out, v) {
    do {
        const b = v & 0x7f;
        v >>>= 7;
        out.push(v ? b | 0x80 : b);
    } while (v);
}
function sleb(out, v) {
    for (;;) {
        const b = Number(v & 0x7fn);
        v >>= 7n;
        if ((v === 0n && !(b & 0x40)) || (v === -1n && b & 0x40)) { out.push(b); return; }
        out.push(b | 0x80);
    }
}
// Calls a function through a module that has the arguments as constants and that returns the bit patterns of the
// results. JavaScript does not keep the payload of a NaN, this module does.
function invokeExact(fn, args, resultTypes) {
    const section = (id, body) => { const s = [id]; uleb(s, body.length); return s.concat(body); };
    const bitTypes = resultTypes.map((t) => (t === 'f32' ? 'i32' : t === 'f64' ? 'i64' : t));
    const funcType = (params, results) =>
        [0x60, params.length, ...params.map((t) => NUMERIC[t]), results.length, ...results.map((t) => NUMERIC[t])];
    const code = [resultTypes.length, ...resultTypes.flatMap((t) => [1, NUMERIC[t]])];
    for (const a of args) {
        const v = BigInt(a.value);
        if (a.type === 'i32') { code.push(0x41); sleb(code, BigInt.asIntN(32, v)); }
        else if (a.type === 'i64') { code.push(0x42); sleb(code, BigInt.asIntN(64, v)); }
        else {
            code.push(a.type === 'f32' ? 0x43 : 0x44);
            for (let i = 0, n = a.type === 'f32' ? 4 : 8; i < n; i++) code.push(Number((v >> BigInt(8 * i)) & 0xffn));
        }
    }
    code.push(0x10, 0);
    for (let i = resultTypes.length - 1; i >= 0; i--) code.push(0x21, i);
    resultTypes.forEach((t, i) => {
        code.push(0x20, i);
        if (t === 'f32') code.push(0xbc);
        if (t === 'f64') code.push(0xbd);
    });
    code.push(0x0b);
    const body = [];
    uleb(body, code.length);
    const bytes = [0, 0x61, 0x73, 0x6d, 1, 0, 0, 0].concat(
        section(1, [2, ...funcType(args.map((a) => a.type), resultTypes), ...funcType([], bitTypes)]),
        section(2, [1, 1, 0x6d, 1, 0x66, 0, 0]),  // (import "m" "f" (func (type 0)))
        section(3, [1, 1]),
        section(7, [1, 1, 0x72, 0, 1]),  // (export "r" (func 1))
        section(10, [1, ...body, ...code]));
    const wrapper = new WebAssembly.Instance(new WebAssembly.Module(new Uint8Array(bytes)), { m: { f: fn } });
    const r = wrapper.exports.r();
    const list = resultTypes.length === 0 ? [] : resultTypes.length === 1 ? [r] : r;
    return list.map((v, i) => bitsOf(bitTypes[i], v));
}

// Returns the results: a bit pattern for each numeric type, a JavaScript value for each reference type.
function perform(action, expected, exact) {
    const exports = instanceOf(action.module).exports;
    if (!(action.field in exports)) throw new Error('no export ' + action.field);
    const types = expected.map(typeOf);
    if (action.type === 'get') {
        const v = exports[action.field].value;
        return [types[0] in NUMERIC ? bitsOf(types[0], v) : v];
    }
    const all = types.concat(action.args.map((a) => a.type));
    if (exact && all.every((t) => t in NUMERIC) && all.some((t) => t[0] === 'f')) {
        return invokeExact(exports[action.field], action.args, types);
    }
    const r = exports[action.field](...action.args.map(toArg));
    const list = types.length === 1 ? [r] : r === undefined ? [] : r;
    return list.map((v, i) => (types[i] in NUMERIC ? bitsOf(types[i], v) : v));
}

function expectError(fn, ...classes) {
    try {
        fn();
    } catch (e) {
        if (classes.some((c) => e instanceof c)) return;
        throw new Error('unexpected ' + e);
    }
    throw new Error('no error');
}

function run(cmd) {
    switch (cmd.type) {
    case 'module':
        current = null;
        current = new WebAssembly.Instance(load(cmd), registry);
        if (cmd.name) instances[cmd.name] = current;
        break;
    case 'module_definition':
        lastDefinition = load(cmd);
        if (cmd.name) definitions[cmd.name] = lastDefinition;
        break;
    case 'module_instance':
        current = null;
        current = instances[cmd.name] = new WebAssembly.Instance(definitions[cmd.module], registry);
        break;
    case 'register':
        registry[cmd.as] = instanceOf(cmd.name).exports;
        break;
    case 'action':
        perform(cmd.action, []);
        break;
    case 'assert_return': {
        const got = perform(cmd.action, cmd.expected, true);
        if (got.length !== cmd.expected.length) throw new Error('got ' + got.length + ' results');
        cmd.expected.forEach((v, i) => {
            if (!matches(v, got[i])) throw new Error('result ' + i + ': got ' + String(got[i]) + ', expected ' + JSON.stringify(v));
        });
        break;
    }
    case 'assert_trap':
        expectError(() => perform(cmd.action, []), WebAssembly.RuntimeError);
        break;
    case 'assert_exhaustion':
        expectError(() => perform(cmd.action, []), RangeError);
        break;
    case 'assert_invalid': case 'assert_malformed':
        expectError(() => load(cmd), WebAssembly.CompileError);
        break;
    case 'assert_unlinkable': {
        const module = load(cmd);
        expectError(() => new WebAssembly.Instance(module, registry), WebAssembly.LinkError, TypeError);
        break;
    }
    case 'assert_uninstantiable': {
        const module = load(cmd);
        expectError(() => new WebAssembly.Instance(module, registry), WebAssembly.RuntimeError);
        break;
    }
    default:
        throw new Error('unknown command ' + cmd.type);
    }
}

let passed = 0, skipped = 0;
const failures = [];
for (const cmd of script.commands) {
    if (cmd.type === 'skip' || cmd.module_type === 'text') { skipped++; continue; }
    try {
        run(cmd);
        passed++;
    } catch (e) {
        failures.push('  line ' + cmd.line + ': ' + cmd.type + ': ' + (e && e.message));
    }
}
console.log(path.basename(file, '.json') + ': ' + passed + ' passed, ' + failures.length + ' failed, ' + skipped + ' skipped');
for (const f of failures) console.log(f);
process.exitCode = failures.length ? 1 : 0;
