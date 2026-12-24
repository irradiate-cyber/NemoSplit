# EXO NemoLab

This optional controller add-on serves a small chat panel and EXO's text and benchmark routes for one NemoChonk model. A private copy of EXO 1.0.71 talks to the standard NemoSplit worker over Thunderbolt Bridge TCP. The stock EXO app, its model picker and automatic placement stay unchanged. Use the [standalone benchmark runner](../../README.md) for RDMA and long-context speed comparisons.

## Install on the controller

Follow the [two-Mac setup](../../README.md) first. For a fresh controller, run `bash setup.sh controller --with-exo-lab` from the checkout root. If the matching base runtime is already installed, add just the lab from that root.

```zsh
zsh -f extras/exo-lab/setup.zsh
```

The lab uses the model path saved by the controller installer. Both Macs need the same complete checkpoint and runtime revision. Setup verifies the local files, downloads pinned EXO source and uv, installs additional Python wheels into the lab folder and checks the card and route imports. It leaves any existing `~/Applications/EXO-NemoLab` directory untouched. An interrupted setup may leave a partial directory. Setup prints the command to move it aside before you retry.

## Start a session

Run `ipconfig getifaddr bridge0` on each Mac. At each prompt, enter the **other** Mac's address. Use a trusted direct connection. The worker accepts one peer on TCP 52416. This link has no authentication or encryption.

1. On the worker, run `~/Applications/NemoSplit/Start-Worker.command --context 32768`.
2. Within four minutes, run `~/Applications/EXO-NemoLab/Start-EXO-Nemo.command` on the controller. Keep both terminals open.
3. After both stages load, open [http://127.0.0.1:52417/](http://127.0.0.1:52417/) on the controller. Use this exact address. The local launcher accepts requests only on loopback. See [Query from another computer](../../README.md#query-from-another-computer) for remote use.
4. Choose **Unload both** when finished. The controller also stops after 165 seconds of inactivity. Restart both stages after a shutdown or a lost peer.

The panel holds the conversation in the open tab. It resends the full history on each turn and starts fresh after **New chat** or a reload. Model time to first token comes from prompt tokens divided by prefill throughput. Decode speed excludes the first token. The API waits for the worker's final acknowledgement before returning any text, even for SSE. Only one generation can run at a time. Concurrent requests return HTTP 409.

## Keep the model loaded

Start the worker first. The first positional argument can be the peer's bridge address. Omit it to use the prompt.

```zsh
# Worker
~/Applications/NemoSplit/Start-Worker.command --keep-loaded --context 65536 --cut 20 --prefill pipeline
```

```zsh
# Controller
~/Applications/EXO-NemoLab/Start-EXO-Nemo.command --keep-loaded --context 65536 --cut 20 --prefill pipeline --tools
```

Use matching launch settings on both Macs. The optional `--tools` switch belongs on the controller only. `--keep-loaded` removes the idle deadline while both foreground processes are running. **Unload both** or Control-C on the controller ends the session. Memory pressure, swap activity, a stage failure or loss of the peer can also stop it. There is no automatic restart. A retry requires launching both halves again.

| Launch setting | Default | Available choices |
| --- | --- | --- |
| `--context` | 32768 | 32768 or 65536 total tokens. Formatted input limits are 30,720 or 63,488 after the 2,048 output reservation. |
| `--cut` | 20 | 18 through 22 controller layers. The worker handles all remaining layers, each layer exactly once. |
| `--prefill` | serial | `pipeline` overlaps work on successive prompt chunks. |

The panel displays the active settings. Use `GET /v1/models` to check the real session context. Start with defaults if memory is tight. The runtime checks the chosen layout and local memory budget before the session.

## Set generation options

Use the panel or send plain-text Chat Completions. Include an optional initial system message, then alternate user and assistant turns ending in a user message. Each request may contain up to 1 MiB. The full history, template and tool definitions all consume input tokens. Oversized requests fail without truncation.

| Request field | Default | Values |
| --- | --- | --- |
| `max_tokens` | 512 | 1–2048, including reasoning |
| `temperature` | 0 | 0–2. Zero selects greedy decoding. |
| `top_p` | 1 | Greater than zero through 1. Used when sampling. |
| `reasoning_effort` | low | low, medium or high. Unsupported template settings fail explicitly. |

With `--tools`, a client may submit 1–64 Chat Completions function definitions with object parameters. Use automatic selection and disable parallel calls. The model may propose **one** call per turn. The client must validate the complete schema, approve any action, run the tool and return its result. The server only checks the call structure, name and declared keys. It never runs a tool. Send the original messages, the returned assistant message and a `tool` message with matching `tool_call_id` and text `content`, together with the same tools, to continue. Strict schemas, forced tool selection, images and prefix caching are unsupported.

For a harmless dry run, add the following fields to a chat request asking for the status of build 73. Return a fabricated status such as `GREEN` for a matching proposal without executing any commands.

```json
{
  "tool_choice": "auto",
  "parallel_tool_calls": false,
  "tools": [{"type": "function", "function": {
    "name": "get_build_status",
    "parameters": {"type": "object", "properties": {"build": {"type": "integer"}},
                   "required": ["build"], "additionalProperties": false}
  }}]
}
```

## Check the real run

```sh
curl -fsS http://127.0.0.1:52417/v1/models
curl -fsS http://127.0.0.1:52417/bench/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp","messages":[{"role":"user","content":"What is 17 times 23? Reply with just the integer."}],"temperature":0,"reasoning_effort":"low","max_tokens":256}'
```

Check the answer (`391`), `generation_stats` and the peer acknowledgement in the controller terminal. For a longer automated test, start the worker again and run the controller launcher with `--test` in place of the interactive session. This exercises the panel, chat, benchmark, streaming response format and rejection cases on the real model, then exits.

For simulated tests, stop the lab first and leave port 52417 free. These checks use a local HTTP listener and synthetic answers or failures. They measure no model performance.

```zsh
cd ~/Applications/EXO-NemoLab
../NemoSplit/venv/bin/python -Bs -m unittest -v test_controls test_access test_lan
../NemoSplit/venv/bin/python -Bs offline_test.py
../NemoSplit/venv/bin/python -Bs test_disconnect.py
```

`test_controls` and `test_access` exercise the real EXO HTTP adapters in process with a simulated model and peer. The optional panel test runs the shipped JavaScript with Node.js 20+ and a simulated DOM. `test_lan` exercises loopback HTTPS. Hardware validation of this integrated version remains separate.

## Source and scope

The [EXO source](https://github.com/exo-explore/exo/tree/fd707de30b42db4211d15da96b9052e1dc280ed1) carries the [Apache 2.0 license](LICENSE-EXO). [The local edits](edits.json) factor text routes out of `api/main.py`, defer imports in `routing/connection_message.py` and `worker/runner/bootstrap.py`, and support the tested AnyIO version in `utils/channels.py`. The installer copies the verified runtime unchanged. The lab uses the controller's ready callback to serve the loaded model.
