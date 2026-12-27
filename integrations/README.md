# Optional oMLX and EXO source builds

The two patch files in this directory contain the changes we submitted upstream, including the tests. Each pin records the base commit, proposed commit and expected Git tree. The installer fetches that proposed commit from our fork, checks the revision and tree, and verifies the bundled patch in reverse without modifying the checkout. It never applies the changes twice. An upstream merge or a new commit on a branch cannot change a pinned install.

| Project | PR and revision | Evidence |
| --- | --- | --- |
| oMLX | [#6981](https://github.com/jundot/omlx/pull/6981) · [adadb51](https://github.com/irradiate-cyber/omlx/tree/adadb510f820abbd6400947fe1bf75160cbd7dbe) | [64K dashboard API trials](../benchmarks/dashboard/README.md) ran on `63b80ab`. [Public prefix tests](../benchmarks/dashboard/public-prefix/README.md) ran on `50f93a7`. [Prediction tests](../benchmarks/dashboard/prediction/README.md) cover this revision. |
| EXO | [#2656](https://github.com/exo-explore/exo/pull/2656) · [d98e83c](https://github.com/irradiate-cyber/exo/tree/d98e83c6292b36a228700f3d1b6f86de9a9c6865) | [Two-Mac decoder test](../benchmarks/exo-native/README.md). [EXO Lab](../extras/exo-lab/README.md) has a separate installer and runtime. |

## Install on each Mac

Use a native Apple silicon terminal as your normal user. Both builds need Git, Xcode Command Line Tools, [uv](https://docs.astral.sh/uv/getting-started/installation/), internet access and room for a separate checkout and virtual environment. EXO also needs Xcode with the Metal toolchain, recent stable Rust and Cargo, Node 22.13+ and npm. Run from the NemoSplit checkout root.

For oMLX on macOS 15 or later with the cluster dependencies and Python 3.12, run

```bash
bash setup.sh omlx --check
bash setup.sh omlx
```

For EXO with the dashboard, native Rust extension and Python 3.13, run

```bash
bash setup.sh exo --check
bash setup.sh exo
```

To review either checkout before a build, use `bash setup.sh omlx --source-only` or `bash setup.sh exo --source-only`. This requires Git only. Then run the matching install command without flags. EXO uses its locked Python and npm dependencies. oMLX resolves the fork’s Python requirements at install time. Its optional custom Metal kernels are off. The first build can take several minutes.

The installer checks Metal and imports each fork’s Nano loader. It leaves both servers stopped. It does not pair Macs, modify login or firewall settings, change model directories, enable RDMA or fetch weights. Keep the [same checkpoint](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp) on both Macs for inference.

## Inspect the installation

Run the command for your selected build. The oMLX command is an offline planning example. It uses sample capacities and does not load the model.

```bash
"$HOME/Applications/NemoSplit-Forks/omlx-adadb510f820/.venv/bin/omlx" cluster plan \
  --model-size 54GB --layers 40 --node coordinator=36GiB --node worker=36GiB --reserve 4GiB --json
```

```bash
"$HOME/Applications/NemoSplit-Forks/exo-d98e83c6292b/.venv/bin/exo" --version
```

Review network settings before launching either server. EXO can bind its API on all interfaces and use LAN discovery. oMLX pairing and worker startup can use SSH and write to the login account’s cluster configuration. Use the [oMLX trial notes](../benchmarks/dashboard/README.md) for the tested settings. For the direct EXO trial, the installed checkout can replace the clone step in the [test guide](../benchmarks/exo-native/README.md).

## Configure NemoChonk in oMLX

Run the installed fork on both Macs. In **Settings → Advanced**, enable **Distributed Inference** and restart oMLX on each Mac if the Cluster tab is missing. Pair the Macs and select the same Nano checkpoint. On the coordinator, open **Cluster → NemoChonk Nano · Experimental** in a new plan or an existing deployment. The following options start off. For this experimental session, omit temperature or use `0`.

### Tune two-token prediction

Select **Fixed two-token prediction**. The advanced controls apply to one deployed model. The predicting Mac still checks the proposed text against the main model.

- **Keep input weights in memory** asks Metal to retain more weights on the Mac that runs the first 21 layers. This may leave less memory for other apps. The worker checks its budget and leaves the default in place if it cannot retain a 2 GB reserve. The request is local to the process. No system memory settings change.
- **Update only the prediction cache** saves what the next step needs for confirmed tokens and skips the rest of that draft computation.
- **Reuse the first draft step** keeps the entry already computed from confirmed history. Later entries still depend on verification. You can combine this with the cache update option.

For a running deployment, wait for requests to finish. On a tight memory budget choose **Unload weights** first. Choose **Preview changes**, confirm the split, then **Apply signed re-plan**. Both workers reload. Wait for **Ready**. A positive `nano_input_wired_limit_bytes` on the input worker reports the process limit applied in bytes. Actual residency can be lower. To restore the previous settings, clear the new options and repeat the preview and apply steps.

[View the controls and compare measured results on two Macs](../benchmarks/dashboard/prediction/README.md).

### Reduce prediction memory

Enable **Fixed two-token prediction**, then **4-bit prediction table**. For a single request, the prediction head proposes tokens and the main model verifies them. This changes only the table used to draft tokens. The installed checkpoint stays intact. Check the proposed **21/19** split. The first stage runs layers 0–20 and the other Mac runs layers 21–39 plus the prediction head. To keep an even 20/20 split, leave prediction off.

### Reuse a public opening

Choose **Shared prefix in RAM → Set up public prefix**. The cache holds one approved opening per deployment. **Every client shares it.** Supply your own public instructions. Keep untrusted messages, private repositories, credentials and personal data out of this field. Incoming prompts cannot nominate a new prefix. The coordinator tokenizes your opening and stores its length and fingerprint in the plan. The shared cache excludes each request’s remaining text.

1. For example, paste the beginning of a public coding guide as **Public opening text**. Choose **User**, **Low** effort and a **Token limit** of `1024`. Use enough text to fill at least 128 tokens. The coordinator applies the chat template, then rounds down to a multiple of 128. The maximum prefix is 65,408 tokens, always shorter than the reserved context. Leave room for the question and answer.
2. For a near-64K prefix with prediction, set **Cache per Mac** to **512 MiB**. The default is 384 MiB. The cap limits cache storage on each Mac separately. Start with **300 seconds** and **2,048 MiB** of free reserve per Mac. If either worker lacks headroom or reports memory pressure, reuse is skipped. Expired or unsafe entries are discarded. This cache stays in RAM and is independent of the general SSD prompt cache setting.
3. Choose **Use public prefix**. Check the prepared token count. For an existing deployment choose **Preview changes** and **Apply signed re-plan**. Applying reloads both workers, so let active requests finish first. For a new deployment, approve the proposed placement.
4. Send two requests one at a time, each starting with the same guide and ending with a different question. The first matching request can populate the cache. Check the worker’s `nano_last_batch` record for `cached_tokens` on the second request. The client must reproduce the exact starting tokens and add at least one more token. Changes to the chat template, role, effort or tool definitions can cause a miss. A cache hit reduces work before the first token. Measure generation speed separately.

If your agent uses a custom template, choose **Token fingerprint for a custom template**. Supply the aligned length and lowercase SHA-256 of the public token IDs encoded as consecutive unsigned 32-bit big-endian integers. Hashing the raw text produces a different value. To stop sharing, select **Disable reuse**, preview the change and apply it.

## Recovery and provenance

Each destination includes the revision. Rerunning the same command checks the existing source and imports. If a build was interrupted or the checkout has edits, inspect it and move the entire folder aside before trying again. Keep the old folder until you have saved any changes. The standalone runner and installed macOS apps stay in place.

On the two M4 Max Mac Studios, the current oMLX source-only setup fetched the pinned commit and matched its Git tree. Repeating the setup reused the checkout. The package smoke checks passed with the existing Python 3.12 environment. A fresh dependency build remains unverified.

On the earlier oMLX pin and the EXO pin, both source-only commands fetched the pinned Git revisions in temporary home directories and passed a second time on the same checkouts. The build checks stopped at a missing `uv` on the test shells’ paths. We also reconstructed both trees from their base commits and bundled patches. The 27 offline setup tests on each Mac used temporary fixtures and substitute build tools. A full build from these installers and subsequent dashboard startup remain unverified.

The patches modify [oMLX](https://github.com/jundot/omlx) and [EXO](https://github.com/exo-explore/exo). See [LICENSE-omlx](LICENSE-omlx), [NOTICE-omlx](NOTICE-omlx) and [LICENSE-exo](LICENSE-exo) for attribution and licensing.
