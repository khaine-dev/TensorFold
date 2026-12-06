# Mac Studio M5 Ultra (512 GB) Handoff Guide

This branch (`m5-ultra-512gb-local`) contains all M5 Ultra 512 GB improvements combined for immediate local use, while each upstream-ready change is split onto its own single-purpose branch (excluding the 3 changes already covered by open upstream PRs `#4969`, `#6403`, and `#6484`).

## 1. One-Time Mac Studio Setup

```sh
# Confirm Zig matches .zig-version (0.17.0) and full Xcode (not only CLT) is active
zig version
xcode-select -p   # must be /Applications/Xcode.app/Contents/Developer
xcrun metal --version

# Clone from your fork and add upstream
git clone https://github.com/khaine-dev/TensorFold.git
cd TensorFold
git remote add upstream https://github.com/ashhart/TensorFold.git
git fetch --all

# Verify Git identity (TensorFold requires GitHub noreply email, no AI co-author lines)
git config user.name "Khaine"
git config user.email "346952575+khaine-dev@users.noreply.github.com"
```

## 2. Build & Use the Combined Local Branch Immediately

```sh
git checkout m5-ultra-512gb-local

# Build main native binary + standalone DeepSeek-V4.1 Metal binary for M5 Ultra
zig build native -Dcpu=apple_m5
zig build dsv41-metal-serve -Dcpu=apple_m5

# Example: GLM-5.3 EXLR8 on ONE 512 GB Mac (pull with --node 0/1)
./zig-out/bin/tensorfold-native pull kindlingai/glm-5.3-exlr8-k2-k3-k4 \
  --exlr8 home --node 0/1 --dir ~/models/glm-5.3-exlr8-home
./zig-out/bin/tensorfold-native serve ~/models/glm-5.3-exlr8-home --context 32768 --parallel 4

# Example: DeepSeek-V4.1-Flash-1017 (auto-sizes Engram & prompt caches on 512 GB)
TF_EXPERIMENTAL=deepseek ./zig-out/bin/tensorfold-dsv41 serve ~/models/DeepSeek-V4.1-Flash-1017

# Example: Qwen 4 34B with Metal 4 queue
TF_METAL4=1 ./zig-out/bin/tensorfold-native serve ~/models/Qwen4-34B
```

---

## 3. Upstream PR Branches (Ordered Easiest -> Largest)

Every branch below is based on `upstream/main` (`f60740121`) unless a parent branch is listed under **Stacked on**.

### Bucket 1 — Pure Host Fixes (No Mac GPU / No Checkpoints Required)

| Branch | Scope | Matching Issue | Commands Before `gh pr create` |
| --- | --- | --- | --- |
| `fix/cli-m5-gen-hub-titles` | Multi-digit Apple Silicon generation parsing (`M10+`, `m5 >= 5`) in `cli/models.zig` + missing `qwen4`/`qwen4_text`/`glm_moe_dsa`/`deepseek_v41` titles in `cli/hub.zig` | None | `zig build test-cli-host && zig fmt --check zig/src/cli` |
| `fix/metal4-queue-registry` | Expand `metal4.zig` lock-free queue registry from 8 to 64 slots | None | `zig build test-metal-residency-host && zig build native -Dcpu=apple_m1` |
| `fix/dsv41-engram-verify-and-clamp` | Fix `TF_DSV41_ENGRAM_VERIFY` (`sample`/`full` vs `u32` mismatch) in `boot.zig` and clamp `poolThreads()` to `<= 32` in `engram_rows_darwin.zig` | None | `zig build test-dsv41-metal-host` |
| `fix/dsv41-snapshot-logits-cap` | Enforce `st.cap` when attaching `logits` to an existing snapshot entry in `snapshots.zig` | None | `zig build test-dsv41-metal-host` |

### Bucket 2 — Mac Studio Fast Synthetic Tests (No Model Checkpoints Required)

| Branch | Scope | Matching Issue | Commands Before `gh pr create` |
| --- | --- | --- | --- |
| `fix/glm-dsa-index-block-grid` | Fix `glm_dsa` `indexScoresBlock` grid width past 2,048 tokens (`last_pos / 512 + 1` -> `/ 256 + 1`, matching `BLOCK=2 * THREADS=128`) | None (silent correctness bug) | `zig build test` + run synthetic Metal check comparing `indexScoresBlock` vs `indexScoresRows` at `last_pos = 2048, 4096, 8192` |
| `feat/dsv41-metal-telemetry-and-chip` | Track true peak memory + `reset_peak` in `dsv41/metal/serve.zig`, report Apple chip in `entry.zig`, and gate M5+ (`>= 17`) in `experts_mma.zig` | None | `zig build test-dsv41-metal-host test-dsv41-metal-serve` |
| `perf/qwen4-batch-embed-staging` | Collapse `qwen4` `embed()` from `rows * streams` staging blits to 1 contiguous write (drops `lexicalRows`, already in PR `#6484`) | None | `zig build test-qwen4-host test-qwen4-metal` |

### Bucket 3 — Mac Studio + Real Checkpoints (Served Receipts / Kernel Contract)

| Branch | Stacked On | Scope | Matching Issue / Notes | Commands Before `gh pr create` |
| --- | --- | --- | --- | --- |
| `feat/dsv41-dspark-keepalive` | `main` | Include DSpark's ~8.5 GiB residency set in `dsv41-metal` idle keepalive (`serve.zig`) | None | `zig build test-dsv41-metal-serve` + idle-gap TTFT receipt on DeepSeek-V4.1-Flash-1017 |
| `feat/dsv41-512gb-auto-caches` | `fix/dsv41-engram-verify-and-clamp` | Auto-size Engram RAM cache and prompt cache on 512 GB unified memory (`boot.zig`, `entry.zig`, `serve.zig`) | Refs `#3547` | `zig build test-dsv41-metal-host` + 512 GB memory profile & Engram cache hit receipt |
| `feat/qwen4-metal-host-wiring` | `main` | Wire `TF_METAL4=1`, `/v1/memory`, idle keepalive, `decode_share`, and 64 GiB prompt-cache cap for Qwen 4 Metal (`qwen4_metal.zig`, `native_host.zig`) | None | `zig build test-qwen4-host test-qwen4-metal` + served exactness receipt |
| `feat/glm-dsa-single-mac` | `fix/glm-dsa-index-block-grid` | Single-Mac (`ranks = 1`) GLM-5.3 EXLR8 serving, `glm_argmax`, `exlr8-node.json` profile auto-discovery, narrow `lm_head`, `GLM_LOAD_LIMIT_GB` | Refs `#5795` (check `atc overlap --json` vs PRs `#5687`, `#6318`) | Register `glm_argmax` in `zig/tests/contract/metal_main.zig` + `registry.zig` (with planted control), run `zig build kernel-contract -Dcpu=apple_m1`, attach single-Mac 512 GB served exactness receipt |
| `feat/glm-512gb-cache-and-formats` | `main` | Room-scaled `cache_fit.defaultBudget` prompt cache in `glm_host.zig`, full MLX affine formats in `metal.zig`, and 384+ GiB single-Mac `catalog.zig` fit for GLM-5.3-Flash | Refs `#743`, `#3152` | Attach single-Mac 512 GB GLM-5.3-Flash served receipt before keeping the `catalog.zig` hunk |

---

## 4. Standard Pre-Flight Before Opening Any PR (`docs/pr/SKILL.md`)

Run this on each PR branch after rebasing onto `upstream/main`:

```sh
# 1. Check formatting, whitespace, and commit identity
zig fmt --check build.zig zig
git diff --check
git log --format='%an %ae | %cn %ce' upstream/main..HEAD

# 2. Run host suite & dev tools
zig build test test-golden
zig build dev-tools

# 3. Run lean checker against merge-base (must show 0 new findings)
git worktree add --detach ../lean-base "$(git merge-base HEAD upstream/main)"
cp tools/zig/lean_check.py ../lean-base/tools/zig/lean_check.py
(cd ../lean-base && python3 tools/zig/lean_check.py > ../lean-base.txt || true)
python3 tools/zig/lean_check.py > ../lean-head.txt || true
python3 tools/zig/lean_new.py ../lean-base.txt ../lean-head.txt
git worktree remove ../lean-base

# 4. Run ATC overlap check (pass --local unless opting into public radar)
atc overlap --json

# 5. For inference-touching PRs (Bucket 3), capture exactness + decode receipts
python3 tools/bench_concurrent.py http://127.0.0.1:8080 local-model \
  --tokens 256 --reps 3 --temperatures 0 --levels 1,4 --alone --serial --output concurrent.json
python3 tools/bench_openai.py http://127.0.0.1:8080 local-model \
  --tokens 256 --reps 3 --temperatures 0 --label candidate --output decode.json
```
