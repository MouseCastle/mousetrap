# MouseTrap Python LUT Authoring Guide (`mousetrap-lut/1`)

MouseTrap's core engine contains **zero hardcoded third-party library rules** for Python.
Instead, hardware/driver-level profilers (C++/CUDA/PTX/Nsight, Kineto, `torch._dynamo`, Scalene, `py-spy`, stdlib `cProfile`, `mousetrap_probe.py`) run out of the box on any codebase, and each project supplies its own **declarative JSON LUT** without modifying MouseTrap itself.

---

## Quick Setup (Per Project)

1. Generate a starter `.mousetrap.lut.json` in your project root:
   ```bash
   # Blank custom service/SDK skeleton
   node path/to/mousetrap/src/cli.mjs init-lut .mousetrap.lut.json --template minimal

   # Optional domain starter templates (customize freely for your codebase)
   node path/to/mousetrap/src/cli.mjs init-lut .mousetrap.lut.json --template pytorch
   node path/to/mousetrap/src/cli.mjs init-lut .mousetrap.lut.json --template data-etl
   ```
2. Run MouseTrap — it automatically discovers `.mousetrap.lut.json` (or `mousetrap.lut.json`) walking up from the target `.py` file to the git root, or accepts one or more explicit `--lut <file.json>` paths:
   ```bash
   node src/cli.mjs analyze service/pipeline.py --profile-cpu
   node src/cli.mjs analyze model.py --kineto trace.json --lut .mousetrap.lut.json
   node src/cli.mjs analyze pipeline.py --lut rules/sdk.lut.json --lut rules/etl.lut.json
   ```

---

## Schema Reference (`mousetrap-lut/1`)

```json
{
  "schema": "mousetrap-lut/1",
  "name": "my-service-rules",
  "description": "Mechanical cost rules for my service/framework",
  "rules": [
    {
      "id": "my_sdk.blocking_call_in_loop",
      "lib": "my_sdk",
      "trait": "SERIAL_HOST_IO_GIL",
      "severity": "high",
      "domain": "host-py",
      "effect": "sync",
      "domainTransition": "host->device",
      "requireLibs": ["my_sdk"],
      "requireClassBases": [],
      "allowIfNoImports": false,
      "match": {
        "nodeType": "call",
        "resolvedCalleeIn": ["my_sdk.fetch"],
        "minLoopDepth": 1
      },
      "confirmedBy": ["python_self_time", "gpu_idle_gap"],
      "explanation": "Why this call is mechanically expensive in the matched context.",
      "fixPattern": "Concrete 1-line replacement pattern."
    }
  ]
}
```

### Mechanical Cost Traits (`trait`, required)

| Trait | Mechanical Cost Class | Verdict Mapping |
| :--- | :--- | :--- |
| `IMPLICIT_GPU_SYNC` | Device-to-host synchronization / pipeline bubble | `PY_IMPLICIT_GPU_SYNC` |
| `HIDDEN_COPY_LAYOUT` | Redundant copy, layout materialization, blocking transfer, unintended state retention | `PY_PAGEABLE_OR_HIDDEN_COPY` |
| `LOOP_ALLOC_DISPATCH` | Per-iteration allocation, O(N^2) buffer growth, tiny dispatch flood | `PY_LAUNCH_OVERHEAD` |
| `GRAPH_BREAK_BLOCKER` | Compiler/tracer graph break or recompile blocker | `PY_GRAPH_BREAK` |
| `PY_ROW_LOOP` | Pure-Python interpreter row/element iteration | `PY_INTERPRETER_LOOP_BOUND` |
| `SERIAL_HOST_IO_GIL` | Synchronous host I/O, serialization, or GIL contention | `PY_CPU_STARVATION` |

### File-Level Context Gates (optional, prevents cross-project false positives)

- `requireLibs`: Rule activates only if the scanned `.py` file imports at least one listed top-level module.
- `requireClassBases`: Rule activates if the file defines a class inheriting one of these base names (OR-combined with `requireLibs`).
- `allowIfNoImports`: If `true`, also activates on standalone snippets with zero import statements.

### Site-Level `match` Predicates (all specified fields are AND-combined)

- `nodeType`: `"call" | "subscript" | "for_loop" | "aug_assign"` (or array of types)
- `resolvedCalleeIn` / `resolvedCalleeRegex`: Matches alias-resolved callee (e.g., `import my_sdk as sdk; sdk.run()` -> `"my_sdk.run"`).
- `rawCalleeIn`: Matches unaliased raw callee text.
- `wildcardCalleeIn`: `{ "lib": "<module>", "names": ["fn1", "fn2"] }` — matches bare calls when `from <module> import *` is present.
- `attrIn` / `attrRegex`: Matches attribute name on a call/subscript/aug-assign (e.g., `"item"`, `"apply"`, `"iloc"`, `"+="`).
- `argCount` / `minArgCount` / `maxArgCount`: Positional argument count constraints.
- `hasKwargs` / `missingKwargs`: Arrays of keyword argument names that must be present / absent on a `call` site.
- `minLoopDepth` / `maxLoopDepth`: Enclosing loop/comprehension depth (comprehension outermost iterables are evaluated at outer depth).
- `inMethodNames` / `inMethodClassBases`: Restrict to methods with given names (and optional class bases).
- `hotContext`: `{ "minLoopDepth": 1, "methodNames": ["forward"], "methodClassBases": ["Module"] }` — matches inside a loop OR inside a named hot method.
- `inBranch`: `true` if the site sits inside an `if`/`elif`/`while` condition test expression.
- `inAsyncFunc`: `true` if the site sits inside an `async def` coroutine.
- `isAwaited`: `false` / `true` — pair `inAsyncFunc: true` with `isAwaited: false` to catch synchronous event-loop blocking calls.
- `notInContexts`: Array of `with` context manager or decorator names that must NOT be active around the site (matches exact or dotted suffix, e.g., `"no_grad"`).
- `kwargRegex`: `{ "<kwarg>": "<regex>" }` (case-insensitive).
- `kwargNotEquals`: `{ "<kwarg>": "<value>" }` (case-insensitive).
- `arg0OrKwargRegex`: `{ "kwarg": "<name>", "pattern": "<regex>" }` — matches positional arg 0 or named kwarg.
- `sliceKind`: `"compare_mask" | "index"` for `subscript` sites (`x[-1]` is `"index"`, never `"compare_mask"`).
- `isRangeLen` / `hasSubscriptArith`: Structural booleans on `for_loop` sites (`for i in range(len(x)): s += x[i] * y[i]`).
- `ownerCalledMethodInFunc`: Matches when the receiver variable (`site.owner`) had the specified method called anywhere in the same function.
- `funcNotCallingMethod`: Matches when NO variable in the same function called the specified method.
- `posArg0CalledMethodInFunc`: Matches when the variable passed as `posArg0` (or RHS of `aug_assign`) had the specified method called in the same function.
- `anyOf`: Array of sub-match objects (OR-combined).

> **Strict `match` Validation (`v0.9.1+`)**: `validateLutDocument()` strictly validates every rule's `match` object (and nested `anyOf`, `hotContext`, `wildcardCalleeIn`, and `arg0OrKwargRegex` specs) against the exact supported key set (`VALID_MATCH_KEYS`). Unknown keys (such as `"method"`), empty `match: {}`, or ineffective matchers (e.g. `anyOf: []`) immediately throw a validation error instead of silently acting as wildcards.

### Op-Chain Fast-Route Metadata (Optional)

- `domain`: `"host-py" | "host-native" | "device-gpu" | "serialized"`
- `effect`: `"alloc_copy" | "view" | "inplace" | "sync"`
- `domainTransition`: `"host->device" | "device->host" | "copy" | "view" | "inplace" | "sync"`
- `channelRole`: `"send" | "recv"` — marks async/thread channel boundaries (`queue.put`/`get`, `asyncio.Queue`, `executor.submit`, internal MQ) to trace **Cross-Boundary Producer -> Channel -> Consumer** chains (`CHAIN_CROSS_BOUNDARY_PINGPONG`, `CHAIN_CROSS_BOUNDARY_COPY`) and automatically block unsafe in-place mutation on shared channel buffers (`BLOCK_SHARED_BOUNDARY_ESCAPE`).
- **Context Enforcement, Provenance & Static Ordering (`v0.9.0`–`v0.9.3`)**:
  - Op-Chain tagging enforces the same site-level context predicates (`minLoopDepth`, `maxLoopDepth`, `inMethodNames`, `inBranch`, `inAsyncFunc`, `hotContext`) as standalone LUT matching so top-level cold calls (`loopDepth=0`) do not emit false chains.
  - Rules loaded from explicit `--lut <file.json>` flags are tagged with `provenance: "local-pinned"` across static, `cProfile`, and Kineto findings to distinguish project-pinned rules from built-in/profiler facts.
  - Standalone defensive, live-out snapshot, and escaping caller-parameter copies (`.clone()` / `.copy()`) are automatically protected as `DEFENSIVE_COPY_PROTECTED` (`staticSafety: "BLOCK_DEFENSIVE_COPY"`) in `agentPlan.safetyBlocks` instead of recommending unsafe removal.
  - Unprofiled `--static` candidates are deterministically ordered by `(severity desc, hotContext desc, loopDepth desc, line asc)` while keeping `confidence: "static-heuristic"`, `causeConfirmed: false`, and `agentPlan.status = "VERIFY_CAUSE"`.

---

## Recommended Baseline Workflow

1. **Measure first (no LUT edits required)**: Run `--profile-cpu` (merges main + `threading.Thread` / `ThreadPoolExecutor` worker threads automatically), `--kineto`, `--scalene`, `--pyspy`, or `mousetrap_probe.py` (`with` and `async with` stage scopes).
2. **Add project rules & domain/effect/channel tags**: Put project/SDK-specific hot-path patterns in `.mousetrap.lut.json` to enable single-function and cross-channel **Op-Chain Fast-Route** detection plus **Static In-place Safety Pre-Check** (`BLOCK_SHARED_BOUNDARY_ESCAPE`, `BLOCK_SIDE_EFFECT`, `BLOCK_LIVE_OUT_ALIAS`, `BLOCK_DEFENSIVE_COPY`, `WARN_PARAM_ALIAS`, `PASS_LOCAL_ONLY`).
3. **Gate every fast-route / in-place / async rewrite with Runtime Equivalence + `mousetrap diff`**:
   ```python
   import mousetrap_probe as mt

   # Sync or multi-threaded pipeline (supports unordered completion & repeat_runs race checks)
   eq = mt.verify_equivalence(
       baseline_fn=slow_route,
       candidate_fn=fast_route,
       test_cases=[sample_a, sample_b, edge_case_empty],
       rtol=1e-5,
       atol=1e-6,
       check_input_immutability=True,   # catches unsafe in-place mutation of caller inputs
       downstream_fn=serialize_response, # optional downstream delivery contract check
       unordered=False,                 # set True + sort_key=... for out-of-order worker pools
       repeat_runs=1,                   # set >=3 to catch intermittent CONCURRENCY_FLAKE races
   )
   # Async coroutine pipelines: use mt.verify_equivalence_async(...) or await mt.verify_equivalence_coro(...)
   run.attach_equivalence(eq)
   ```
   Save IR JSON with `--out base.json` / `--out head.json` and run `node src/cli.mjs diff base.json head.json`. Even if the candidate is 10x faster, `mousetrap diff` rejects any `INPUT_MUTATION_VIOLATION`, `CONTRACT_MISMATCH`, `VALUE_DRIFT`, `DOWNSTREAM_DRIFT`, or `CONCURRENCY_FLAKE` as **`SEMANTIC_DRIFT`** (exit code `2`).
   > For C++17 benchmarks, the exact same `verify_equivalence()` / `verify_buffers()` / `run.attach_equivalence()` gate is built into [`include/mousetrap_probe.h`](../include/mousetrap_probe.h).

