# Optional oMLX and EXO source builds

The two patch files in this directory contain the changes we submitted upstream, including the tests. Each pin records the base commit, proposed commit and expected Git tree. The installer fetches that proposed commit from our fork, checks the revision and tree, and verifies the bundled patch in reverse without modifying the checkout. It never applies the changes twice. An upstream merge or a new commit on a branch cannot change a pinned install.

| Project | PR and revision | Evidence |
| --- | --- | --- |
| oMLX | [#6981](https://github.com/jundot/omlx/pull/6981) · [72fcdb6](https://github.com/irradiate-cyber/omlx/tree/72fcdb6a86802adc1cce42e47039ad80d804f164) | [64K dashboard API trials](../benchmarks/dashboard/README.md) ran on `63b80ab`. The next commit changed only tests. |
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
"$HOME/Applications/NemoSplit-Forks/omlx-72fcdb6a8680/.venv/bin/omlx" cluster plan \
  --model-size 54GB --layers 40 --node coordinator=36GiB --node worker=36GiB --reserve 4GiB --json
```

```bash
"$HOME/Applications/NemoSplit-Forks/exo-d98e83c6292b/.venv/bin/exo" --version
```

Review network settings before launching either server. EXO can bind its API on all interfaces and use LAN discovery. oMLX pairing and worker startup can use SSH and write to the login account’s cluster configuration. Use the [oMLX trial notes](../benchmarks/dashboard/README.md) for the tested settings. For the direct EXO trial, the installed checkout can replace the clone step in the [test guide](../benchmarks/exo-native/README.md).

## Recovery and provenance

Each destination includes the revision. Rerunning the same command checks the existing source and imports. If a build was interrupted or the checkout has edits, inspect it and move the entire folder aside before trying again. Keep the old folder until you have saved any changes. The standalone runner and installed macOS apps stay in place.

On two M4 Max Mac Studios running macOS 27.3.1, both source-only commands fetched the pinned Git revisions in temporary home directories and passed a second time on the same checkouts. The build checks stopped at a missing `uv` on the test shells’ paths. We also reconstructed both trees from their base commits and bundled patches. The 27 offline setup tests on each Mac used temporary fixtures and substitute build tools. A full build from these installers and subsequent dashboard startup remain unverified.

The patches modify [oMLX](https://github.com/jundot/omlx) and [EXO](https://github.com/exo-explore/exo). See [LICENSE-omlx](LICENSE-omlx), [NOTICE-omlx](NOTICE-omlx) and [LICENSE-exo](LICENSE-exo) for attribution and licensing.
