// node tests/regress.js WASM_TOOL: modules that showed a bug once. Each runs in every mode and must give its result.
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawnSync } = require('child_process');

const tool = process.argv[2];
if (!tool) {
    console.log('usage: node tests/regress.js WASM_TOOL');
    process.exit(2);
}

const leb = (n) => {
    const out = [];
    do {
        let b = n & 0x7f;
        n >>>= 7;
        if (n) b |= 0x80;
        out.push(b);
    } while (n);
    return out;
};
const section = (id, bytes) => [id, ...leb(bytes.length), ...bytes];
// A module with one function "f" of type [] -> [i32] and the given body (locals and code, without the size).
const moduleOf = (body) => {
    const parts = [
        [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00],
        section(1, [0x01, 0x60, 0x00, 0x01, 0x7f]),
        section(3, [0x01, 0x00]),
        section(7, [0x01, 0x01, 0x66, 0x00, 0x00]),
    ];
    const code = [0x01, ...leb(body.length)];
    const head = Buffer.from([...parts.flat(), 10, ...leb(code.length + body.length), ...code]);
    return Buffer.concat([head, Buffer.from(body)]);
};

const cases = [
    {
        // A br_table keeps its count of targets where other nodes keep an operand. The graph's passes read the count as
        // a node number: with more targets than nodes, they read and wrote past their arrays (seen in JetStream's tsf).
        name: 'br_table with more targets than the function has nodes',
        module: () => {
            const n = 16000000;
            const body = Buffer.alloc(n + 32);
            let at = 0;
            for (const b of [0x00, 0x02, 0x40, 0x41, 0x00, 0x0e, ...leb(n)]) body[at++] = b;
            at += n;  // n targets of depth 0, then the default, also 0
            for (const b of [0x00, 0x0b, 0x41, 0x07, 0x0b]) body[at++] = b;
            return moduleOf(body.subarray(0, at));
        },
        want: 'i32:7',
    },
];

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'wasm-regress-'));
let failed = 0;
for (const c of cases) {
    const file = path.join(dir, 'case.wasm');
    fs.writeFileSync(file, c.module());
    for (const mode of [[], ['--interpreter'], ['--explicit'], ['--eager'], ['--no-inline']]) {
        const r = spawnSync(tool, [...mode, 'invoke', file, 'f'], { encoding: 'utf8' });
        const got = r.status === 0 ? r.stdout.trim() : `exit ${r.status ?? r.signal} ${r.stdout.trim()} ${r.stderr.trim()}`;
        if (got !== c.want) {
            failed++;
            console.log(`FAIL ${c.name} ${mode.join(' ') || '(native)'}: ${got}, want ${c.want}`);
        }
    }
}
fs.rmSync(dir, { recursive: true, force: true });
console.log(`${cases.length} cases, ${failed ? failed + ' failed' : 'all modes pass'}`);
process.exitCode = failed ? 1 : 0;
