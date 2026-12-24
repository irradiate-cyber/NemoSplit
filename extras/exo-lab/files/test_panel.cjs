// Exercise the shipped panel script with a simulated DOM. The Python test
// forwards fetch payloads to the real EXO ASGI routes without opening sockets.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const readline = require("node:readline");

const html = fs.readFileSync(__dirname+"/dashboard/static/nemosplit.html","utf8");
const fields = new Map();
function element() {
  return {
    children: [], dataset: {}, value: "", offsetTop: 0,
    get valueAsNumber() { return Number(this.value); },
    get lastElementChild() { return this.children.at(-1); },
    append(...elements) { this.children.push(...elements); },
    focus() {}, reportValidity() { return true; }
  };
}
for (const [,id] of html.matchAll(/\bid="([\w-]+)"/g)) {
  assert(!fields.has(id));
  fields.set(id, element());
}
const field = id => fields.get(id);
field("model").textContent = html.match(/id="model">([^<]+)</)[1];
const document = {getElementById: field, createElement: element};
const lines = readline.createInterface({input:process.stdin})[Symbol.asyncIterator]();
let pending = Promise.resolve();
function fetch(path, opts) {
  assert.equal(opts.mode, "same-origin");
  assert.equal(opts.redirect, "error");
  pending = pending.then(async () => {
    process.stdout.write(JSON.stringify({path, method:opts.method || "GET", body:opts.body, headers:opts.headers})+"\n");
    const line = await lines.next();
    assert(!line.done);
    const {status, data} = JSON.parse(line.value);
    return {status, ok: status===200, json: async () => data};
  });
  return pending;
}
async function run() {
  await vm.runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],
                           {document, fetch, AbortSignal}, {timeout: 3000});
  assert.equal(field("state").textContent, "Model ready");
  assert.equal(field("context").textContent.replace(/\D/g,""), "65536");
  assert.equal(field("split").textContent, "21 / 19");
  assert.equal(field("lifetime").textContent, "Manual");
  assert.equal(field("prefill").textContent, "Pipelined");
  field("temperature").value = "0.45";
  field("temperature").oninput();
  assert(!field("topP").disabled);
  field("topP").value = "0.92";
  field("effort").value = "medium";
  field("limit").value = "320";
  async function send(text) {
    field("question").value = text;
    await field("chat").onsubmit({preventDefault(){}});
    assert.equal(field("question").value, "", field("feedback").textContent);
    assert(field("usage").textContent.includes("tok/s"));
    assert.equal(field("history").lastElementChild.children[1].textContent, "ok");
  }
  await send("first");
  field("temperature").value = "0";
  field("temperature").oninput();
  assert(field("topP").disabled);
  await send("follow-up");
  field("reset").onclick();
  await send("fresh");
  await field("unload").onclick();
  assert.equal(field("state").textContent,"Shutdown requested");
  assert(field("send").disabled);
}
run().then(()=>process.exit(0)).catch(e=>{console.error(e);process.exit(1);});
