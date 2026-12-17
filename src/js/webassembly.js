// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// WebAssembly: the JavaScript API of the WebAssembly standard, on libwasm. The script is a function of the natives
// (src/js/natives.cpp) that gives the WebAssembly object.
// The engine's objects are handles. Each has one JavaScript object while that object lives: native code finds it again
// from any handle (N.find), so that a memory, a table, a global or a function that comes out a second time is the same
// object, and the handle from a function (N.handle). Nothing holds those objects for that: a WeakRef here would hold its
// target for good (and every instance with it), and a WeakMap until a collection.
(function (N) {
    'use strict';

    class CompileError extends Error {}
    class LinkError extends Error {}
    class RuntimeError extends Error {}
    for (const C of [CompileError, LinkError, RuntimeError])
        Object.defineProperty(C.prototype, 'name', { value: C.name, writable: true, configurable: true, enumerable: false });

    const kFunction = 0, kTable = 1, kMemory = 2, kGlobal = 3;
    const kAdopt = Symbol('adopt');  // `new Memory(kAdopt, handle)`: the object of a memory that came out of an instance

    // The handle of a Module, Memory, Table or Global (each keeps it in a private field, so that it goes with its object
    // at once: a WeakMap here keeps what it maps until a collection, and the 8 GiB a memory reserves with it), or undefined.
    let moduleHandle, memoryHandle, tableHandle, globalHandle, dropBuffer;
    const isObject = (v) => v !== null && (typeof v === 'object' || typeof v === 'function');

    function need(handle, Class, who) {
        if (handle === undefined) throw new TypeError(`${who}: the receiver is not a ${Class.name}`);
        return handle;
    }

    /// The handle of a funcref value from JavaScript: null, or a function that WebAssembly exported.
    function funcHandle(value, who) {
        if (value === null) return null;
        const handle = typeof value === 'function' ? N.handle(value) : undefined;
        if (!handle) throw new TypeError(`${who}: a funcref must be null or a function that WebAssembly exported`);
        return handle;
    }

    function makeFunction(handle) {
        // Without a funcref the native function is the object (N.callable adopts it); with one, the wrapper below is.
        if (!N.funcrefs(handle)) return N.callable(handle, true);
        const call = N.callable(handle, false);
        // The type has a funcref: functions go in as handles and come out as handles.
        const out = (r) => (r !== null && typeof r === 'object' && N.isFunction(r) ? fromHandle(kFunction, r) : r);
        const f = function (...args) {
            for (let i = 0; i < args.length; i++)
                if (typeof args[i] === 'function') args[i] = N.handle(args[i]) ?? args[i];
            const r = call(...args);
            return Array.isArray(r) ? r.map(out) : out(r);
        };
        Object.defineProperty(f, 'name', { value: call.name, configurable: true });
        Object.defineProperty(f, 'length', { value: call.length, configurable: true });
        N.adopt(handle, f);
        return f;
    }

    function fromHandle(kind, handle) {
        const have = N.find(handle);
        if (have !== undefined) return have;
        switch (kind) {
            case kFunction: return makeFunction(handle);
            case kTable: return new Table(kAdopt, handle);
            case kMemory: return new Memory(kAdopt, handle);
            default: return new Global(kAdopt, handle);
        }
    }

    function toBytes(source, who) {
        if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) return source;
        throw new TypeError(`${who}: the first argument must be an ArrayBuffer or a view of one`);
    }

    function descriptor(value, who) {
        if (value === null || typeof value !== 'object') throw new TypeError(`${who}: the descriptor must be an object`);
        return value;
    }

    function size(value, name, who, optional) {
        if (value === undefined) {
            if (optional) return -1;
            throw new TypeError(`${who}: the descriptor needs '${name}'`);
        }
        const n = Number(value);
        if (!(n >= 0 && n <= 0xffffffff)) throw new TypeError(`${who}: '${name}' must be a count below 2^32`);
        return Math.trunc(n);
    }

    // ---- Module ----

    class Module {
        #handle;
        constructor(bytes) {
            this.#handle = N.compile(toBytes(bytes, 'WebAssembly.Module()'));
        }
        static {
            moduleHandle = (m) => (isObject(m) && #handle in m ? m.#handle : undefined);
        }
        static imports(module) {
            const list = N.moduleImports(need(moduleHandle(module), Module, 'WebAssembly.Module.imports()'));
            const out = [];
            for (let i = 0; i < list.length; i += 3) out.push({ module: list[i], name: list[i + 1], kind: list[i + 2] });
            return out;
        }
        static exports(module) {
            const list = N.moduleExports(need(moduleHandle(module), Module, 'WebAssembly.Module.exports()'));
            const out = [];
            for (let i = 0; i < list.length; i += 2) out.push({ name: list[i], kind: list[i + 1] });
            return out;
        }
        static customSections(module, name) {
            if (name === undefined) throw new TypeError('WebAssembly.Module.customSections(): the section name is missing');
            return N.customSections(need(moduleHandle(module), Module, 'WebAssembly.Module.customSections()'), String(name));
        }
    }

    // ---- Instance ----

    function instantiate(module, importObject) {
        const handle = need(moduleHandle(module), Module, 'WebAssembly.Instance()');
        const wants = N.moduleImports(handle);
        if (importObject !== undefined && (importObject === null || (typeof importObject !== 'object' && typeof importObject !== 'function')))
            throw new TypeError('WebAssembly.Instance(): the imports must be an object');
        if (wants.length && importObject === undefined)
            throw new TypeError('WebAssembly.Instance(): the module has imports, and no imports object was given');
        const values = [];
        for (let i = 0; i < wants.length; i += 3) {
            const from = wants[i], name = wants[i + 1], kind = wants[i + 2];
            const space = importObject[from];
            if (space === null || (typeof space !== 'object' && typeof space !== 'function'))
                throw new TypeError(`WebAssembly.Instance(): import module '${from}' must be an object`);
            const value = space[name];
            if (kind === 'function') {
                if (typeof value !== 'function') throw new LinkError(`import ${from}:${name} must be a function`);
                values.push(N.handle(value) ?? value);
            } else if (kind === 'memory') {
                if (!(value instanceof Memory)) throw new LinkError(`import ${from}:${name} must be a WebAssembly.Memory`);
                values.push(memoryHandle(value));
            } else if (kind === 'table') {
                if (!(value instanceof Table)) throw new LinkError(`import ${from}:${name} must be a WebAssembly.Table`);
                values.push(tableHandle(value));
            } else if (value instanceof Global) {
                values.push(globalHandle(value));
            } else {
                values.push(typeof value === 'function' ? N.handle(value) ?? value : value);
            }
        }
        const out = N.instantiate(handle, values);
        const exports = Object.create(null);
        for (let i = 0; i < out.length; i += 3) exports[out[i]] = fromHandle(out[i + 1], out[i + 2]);
        return Object.freeze(exports);
    }

    class Instance {
        #exports;
        constructor(module, importObject) {
            this.#exports = instantiate(module, importObject);
        }
        get exports() {
            if (!isObject(this) || !(#exports in this)) throw new TypeError('WebAssembly.Instance.exports: the receiver is not an Instance');
            return this.#exports;
        }
    }

    // ---- Memory ----

    class Memory {
        #handle;
        #buffer = null;  // the buffer it gave out
        constructor(desc, handle) {
            if (desc === kAdopt) {
                this.#handle = handle;
            } else {
                const who = 'WebAssembly.Memory()';
                descriptor(desc, who);
                if (desc.shared) throw new TypeError(`${who}: shared memories are not supported`);
                this.#handle = N.memoryNew(size(desc.initial, 'initial', who), size(desc.maximum, 'maximum', who, true));
            }
            N.adopt(this.#handle, this);
        }
        static {
            memoryHandle = (m) => (isObject(m) && #handle in m ? m.#handle : undefined);
            dropBuffer = (m) => {
                const had = m.#buffer;
                if (!had) return;
                m.#buffer = null;
                had.transfer(0);  // detaches it
            };
        }
        get buffer() {
            const handle = need(memoryHandle(this), Memory, 'WebAssembly.Memory.buffer');
            return this.#buffer ??= N.memoryBuffer(handle);
        }
        grow(delta) {
            const who = 'WebAssembly.Memory.grow()';
            return N.memoryGrow(need(memoryHandle(this), Memory, who), size(delta, 'delta', who));
        }
    }

    // A memory grew (the program itself may have grown it): the buffer it gave out is detached, as the standard has it.
    N.init(CompileError, LinkError, RuntimeError, (memory) => dropBuffer(memory));

    // ---- Table ----

    class Table {
        #handle;
        #funcs;  // whether it holds funcrefs
        constructor(desc, value) {
            if (desc === kAdopt) {
                this.#handle = value;
                this.#funcs = N.tableFuncs(value);
            } else {
                const who = 'WebAssembly.Table()';
                descriptor(desc, who);
                const element = String(desc.element);
                if (element !== 'anyfunc' && element !== 'externref') throw new TypeError(`${who}: 'element' must be 'anyfunc' or 'externref'`);
                const funcs = element === 'anyfunc';
                const first = funcs ? funcHandle(value === undefined ? null : value, who) : value;
                this.#handle = N.tableNew(element, size(desc.initial, 'initial', who), size(desc.maximum, 'maximum', who, true), first);
                this.#funcs = funcs;
            }
            N.adopt(this.#handle, this);
        }
        static {
            tableHandle = (t) => (isObject(t) && #handle in t ? t.#handle : undefined);
        }
        get length() {
            return N.tableSize(need(tableHandle(this), Table, 'WebAssembly.Table.length'));
        }
        get(index) {
            const who = 'WebAssembly.Table.get()';
            const handle = need(tableHandle(this), Table, who);
            const value = N.tableGet(handle, size(index, 'index', who));
            return value !== null && this.#funcs ? fromHandle(kFunction, value) : value;
        }
        set(index, value) {
            const who = 'WebAssembly.Table.set()';
            const handle = need(tableHandle(this), Table, who);
            const at = size(index, 'index', who);
            N.tableSet(handle, at, this.#funcs ? funcHandle(value === undefined ? null : value, who) : value);
        }
        grow(delta, value) {
            const who = 'WebAssembly.Table.grow()';
            const handle = need(tableHandle(this), Table, who);
            const by = size(delta, 'delta', who);
            return N.tableGrow(handle, by, this.#funcs ? funcHandle(value === undefined ? null : value, who) : value);
        }
    }

    // ---- Global ----

    class Global {
        #handle;
        #funcs;  // whether its type is funcref
        constructor(desc, value) {
            if (desc === kAdopt) {
                this.#handle = value;
                this.#funcs = N.globalType(value)[0] === 'anyfunc';
            } else {
                const who = 'WebAssembly.Global()';
                descriptor(desc, who);
                const type = String(desc.value);
                const funcs = type === 'anyfunc' || type === 'funcref';
                this.#handle = N.globalNew(type, !!desc.mutable, funcs ? funcHandle(value === undefined ? null : value, who) : value);
                this.#funcs = funcs;
            }
            N.adopt(this.#handle, this);
        }
        static {
            globalHandle = (g) => (isObject(g) && #handle in g ? g.#handle : undefined);
        }
        get value() {
            const value = N.globalGet(need(globalHandle(this), Global, 'WebAssembly.Global.value'));
            return value !== null && this.#funcs ? fromHandle(kFunction, value) : value;
        }
        set value(value) {
            const who = 'WebAssembly.Global.value';
            const handle = need(globalHandle(this), Global, who);
            N.globalSet(handle, this.#funcs ? funcHandle(value, who) : value);
        }
        valueOf() {
            return this.value;
        }
    }

    // ---- the namespace ----

    const WebAssembly = {};
    const members = {
        Module, Instance, Memory, Table, Global, CompileError, LinkError, RuntimeError,
        validate(bytes) {
            return N.validate(toBytes(bytes, 'WebAssembly.validate()'));
        },
        compile(bytes) {
            try {
                return Promise.resolve(new Module(bytes));
            } catch (error) {
                return Promise.reject(error);
            }
        },
        instantiate(source, importObject) {
            try {
                if (source instanceof Module) return Promise.resolve(new Instance(source, importObject));
                const module = new Module(source);
                return Promise.resolve({ module, instance: new Instance(module, importObject) });
            } catch (error) {
                return Promise.reject(error);
            }
        },
        async compileStreaming(source) {
            return new Module(await (await source).arrayBuffer());
        },
        async instantiateStreaming(source, importObject) {
            const module = new Module(await (await source).arrayBuffer());
            return { module, instance: new Instance(module, importObject) };
        },
    };
    for (const name of Object.keys(members))
        Object.defineProperty(WebAssembly, name, { value: members[name], writable: true, configurable: true, enumerable: false });
    Object.defineProperty(WebAssembly, Symbol.toStringTag, { value: 'WebAssembly', configurable: true });
    for (const C of [Module, Instance, Memory, Table, Global])
        Object.defineProperty(C.prototype, Symbol.toStringTag, { value: `WebAssembly.${C.name}`, configurable: true });
    return WebAssembly;
})
