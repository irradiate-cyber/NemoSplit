# EXO NemoLab

This optional controller add-on serves a small chat panel and EXO's text and benchmark routes for one NemoChonk model. A private copy of EXO 1.0.71 talks to the standard NemoSplit worker over Thunderbolt Bridge TCP. The stock EXO app, its model picker and automatic placement stay unchanged. Use the [standalone benchmark runner](../../README.md) for RDMA and long-context speed comparisons.

## Install on the controller

Follow the [two-Mac setup](../../README.md) first. For a fresh controller, run `bash setup.sh controller --with-exo-lab` from the checkout root. If the matching base runtime is already installed, add just the lab from that root.

```zsh
zsh -f extras/exo-lab/setup.zsh
```

Use the default model folder on the controller, `~/.lmstudio/models/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`. Both Macs need the same complete checkpoint. Setup verifies the local files, downloads pinned EXO source and uv, installs additional Python wheels into the lab folder and checks the card and route imports. It leaves any existing `~/Applications/EXO-NemoLab` directory untouched. An interrupted setup may leave a partial directory. Setup prints the command to move it aside before you retry.

## Start a session

Run `ipconfig getifaddr bridge0` on each Mac. At each prompt, enter the **other** Mac's address. Use a trusted direct connection. The worker accepts one peer on TCP 52416. This link has no authentication or encryption.

1. On the worker, run `NEMO_CONTEXT=32768 ~/Applications/NemoSplit/Start-Worker.command`.
2. Within four minutes, run `~/Applications/EXO-NemoLab/Start-EXO-Nemo.command` on the controller. Keep both terminals open.
3. After both stages load, open [http://127.0.0.1:52417/](http://127.0.0.1:52417/) on the controller. Use this exact address. The local launcher accepts requests only on loopback. See [Query from another computer](../../README.md#query-from-another-computer) for remote use.
4. Choose **Unload both** when finished. The controller also stops after 165 seconds of inactivity. Restart both stages after a shutdown or a lost peer.

The panel sends one question per request. The API accepts plain text, an optional system message and alternating user and assistant turns ending with a user message. Each request has a 1 MiB limit. The fixed 32,768-token budget allows 30,720 formatted input tokens and reserves 2,048 for generation, including reasoning. Set `max_tokens` from 1 to 2,048. Decoding uses temperature zero and low reasoning. The server buffers each reply until the worker acknowledges completion, including in streaming mode. A concurrent generation returns HTTP 409.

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
../NemoSplit/venv/bin/python -Bs offline_test.py
../NemoSplit/venv/bin/python -Bs test_disconnect.py
```

## Source and scope

The [EXO source](https://github.com/exo-explore/exo/tree/fd707de30b42db4211d15da96b9052e1dc280ed1) carries the [Apache 2.0 license](LICENSE-EXO). [The local edits](edits.json) factor text routes out of `api/main.py`, defer imports in `routing/connection_message.py` and `worker/runner/bootstrap.py`, and support the tested AnyIO version in `utils/channels.py`. The installer adds a callback to a private copy of NemoSplit's `split.py`. The panel, adapter and pipeline come from the two-Mac experiment. A fresh install with this packaging still needs independent hardware validation.
