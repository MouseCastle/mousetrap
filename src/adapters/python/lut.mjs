/**
 * mousetrap · Python Mechanical Trait LUT (6 Traits, ~50 High-Impact Anchors)
 * Maps alias-resolved Python AST call/subscript/pattern sites into concrete mechanical cost classes:
 *   1. IMPLICIT_GPU_SYNC      (.item(), .cpu(), .numpy(), .tolist(), torch.nonzero, mask indexing)
 *   2. HIDDEN_COPY_LAYOUT     (.to('cuda') w/o non_blocking, .contiguous(), torch.tensor(x), .clone(), eval w/o no_grad, loss graph leak)
 *   3. LOOP_ALLOC_DISPATCH    (loop torch.cat/stack/zeros/empty/np.concatenate/pd.concat, incl. wildcard imports)
 *   4. GRAPH_BREAK_BLOCKER    (forward() data-dependent branch, print(), numpy/logging in forward)
 *   5. PY_ROW_LOOP            (pandas .iterrows()/.apply(axis=1|'columns'), loop iloc/loc, scalar range(len) arithmetic loop)
 *   6. SERIAL_HOST_IO_GIL     (loop json.loads/pickle/cv2.imread/PIL.Image.open/re.compile/open)
 *
 * Library-context gating prevents false positives on pure-Python/web codebases (e.g. Django `query.clone()`
 * or `Middleware.__call__` logging), while still catching both Pro and Noob ML/ETL scripts.
 * Static-only hits are ALWAYS emitted as `static-heuristic` until confirmed by a profiler.
 */

const TORCH_ECOSYSTEM_LIBS = new Set([
  'torch', 'torchvision', 'torchaudio', 'transformers', 'timm', 'diffusers',
  'accelerate', 'lightning', 'pytorch_lightning', 'vllm', 'peft', 'bitsandbytes',
  'triton', 'deepspeed', 'megatron', 'flash_attn', 'xformers'
]);

const ARRAY_ECOSYSTEM_LIBS = new Set([
  'numpy', 'scipy', 'cupy', 'jax', 'tensorflow', 'mlx', 'sklearn', 'scikit'
]);

const PANDAS_ECOSYSTEM_LIBS = new Set([
  'pandas', 'polars', 'dask', 'modin', 'cudf', 'geopandas'
]);

function isCudaTarget(site) {
  const a0 = String(site.posArg0 || '').toLowerCase();
  const dev = String(site.keywords?.device || '').toLowerCase();
  return /cuda|gpu|device/.test(a0) || /cuda|gpu|device/.test(dev);
}

function isExplicitCudaLiteral(site) {
  const a0 = String(site.posArg0 || '').toLowerCase();
  const dev = String(site.keywords?.device || '').toLowerCase();
  return /^cuda(?::\d+)?$/.test(a0) || /^cuda(?::\d+)?$/.test(dev);
}

function hasNonBlockingTrue(site) {
  return String(site.keywords?.non_blocking || '').toLowerCase() === 'true';
}

function isHotContext(site) {
  return site.loopDepth >= 1 || site.inForward;
}

function buildContext(scanResult) {
  const imported = new Set(scanResult?.importedLibs || []);
  const wildcards = new Set(scanResult?.wildcardLibs || []);
  const hasTorch = Boolean(scanResult?.hasTorchModuleClass) || [...imported].some(l => TORCH_ECOSYSTEM_LIBS.has(l));
  const hasArray = [...imported].some(l => ARRAY_ECOSYSTEM_LIBS.has(l));
  const hasPandas = [...imported].some(l => PANDAS_ECOSYSTEM_LIBS.has(l));
  return {
    imported,
    wildcards,
    hasTorch,
    hasArray,
    hasPandas,
    hasNumeric: hasTorch || hasArray || hasPandas
  };
}

export const PYTHON_TRAIT_LUT = [
  // =========================================================================
  // 1. IMPLICIT_GPU_SYNC — Forces host-device cudaStreamSynchronize bubble
  // =========================================================================
  {
    id: 'torch.tensor.item',
    lib: 'torch',
    trait: 'IMPLICIT_GPU_SYNC',
    severity: 'high',
    contextTrigger: 'loop_or_forward',
    confirmedBy: ['cudaStreamSynchronize', 'cudaDeviceSynchronize', 'aten::_local_scalar_dense'],
    match: (s, ctx) => (ctx.hasTorch || ctx.hasArray) && s.nodeType === 'call' && s.attr === 'item' && s.argCount === 0 && isHotContext(s),
    explanation: '`.item()` transfers a scalar from GPU/array to Python host and forces an implicit `cudaStreamSynchronize` host stall on GPU tensors.',
    fixPattern: 'Accumulate loss/metrics as GPU tensors inside the loop and call `.item()` once outside the loop (or every N steps).'
  },
  {
    id: 'torch.tensor.tolist',
    lib: 'torch',
    trait: 'IMPLICIT_GPU_SYNC',
    severity: 'high',
    contextTrigger: 'loop_or_forward',
    confirmedBy: ['cudaStreamSynchronize', 'Memcpy DtoH'],
    match: (s, ctx) => ctx.hasTorch && s.nodeType === 'call' && s.attr === 'tolist' && s.argCount === 0 && isHotContext(s),
    explanation: '`.tolist()` copies tensor data back to host Python objects, forcing a blocking D2H transfer + sync on GPU.',
    fixPattern: 'Keep computations in vectorized tensor form and defer `.tolist()` until the end of the batch/epoch.'
  },
  {
    id: 'torch.tensor.cpu_or_numpy',
    lib: 'torch',
    trait: 'IMPLICIT_GPU_SYNC',
    severity: 'high',
    contextTrigger: 'loop_or_forward',
    confirmedBy: ['cudaStreamSynchronize', 'Memcpy DtoH', 'aten::_to_copy'],
    match: (s, ctx) => ctx.hasTorch && s.nodeType === 'call' && (s.attr === 'cpu' || s.attr === 'numpy') && s.argCount === 0 && isHotContext(s),
    explanation: '`.cpu()` / `.numpy()` inside a hot loop or `forward()` stalls the GPU pipeline on synchronous D2H copy.',
    fixPattern: 'Keep intermediate tensors on GPU or copy asynchronously into pinned host buffers (`non_blocking=True`) outside hot steps.'
  },
  {
    id: 'torch.nonzero_or_unique',
    lib: 'torch',
    trait: 'IMPLICIT_GPU_SYNC',
    severity: 'high',
    contextTrigger: 'loop_or_forward',
    confirmedBy: ['cudaStreamSynchronize', 'aten::nonzero', 'aten::_unique'],
    match: (s, ctx) => s.nodeType === 'call' && (
      /^torch\.(?:nonzero|unique|unique_consecutive)$/.test(s.resolvedCallee) ||
      (ctx.wildcards.has('torch') && /^(?:nonzero|unique|unique_consecutive)$/.test(s.rawCallee)) ||
      (ctx.hasTorch && s.attr === 'nonzero')
    ) && isHotContext(s),
    explanation: '`torch.nonzero()` / `torch.unique()` has data-dependent output shape, forcing host-GPU synchronization.',
    fixPattern: 'Replace dynamic-shape `nonzero()` with fixed-shape masked ops (`torch.where(cond, a, b)`) where possible.'
  },
  {
    id: 'torch.cuda.synchronize',
    lib: 'torch',
    trait: 'IMPLICIT_GPU_SYNC',
    severity: 'high',
    contextTrigger: 'loop_or_forward',
    confirmedBy: ['cudaDeviceSynchronize', 'cudaStreamSynchronize', 'cudaEventSynchronize'],
    match: (s, ctx) => s.nodeType === 'call' && (
      /^torch\.cuda\.synchronize$/.test(s.resolvedCallee) ||
      (ctx.hasTorch && s.attr === 'synchronize' && isHotContext(s))
    ),
    explanation: 'Explicit `synchronize()` inside a loop serializes host dispatch and GPU execution.',
    fixPattern: 'Remove per-iteration `synchronize()` calls; record CUDA events asynchronously and sync once after the measured window.'
  },
  {
    id: 'torch.boolean_mask_index',
    lib: 'torch',
    trait: 'IMPLICIT_GPU_SYNC',
    severity: 'medium',
    contextTrigger: 'loop_or_forward',
    confirmedBy: ['cudaStreamSynchronize', 'aten::nonzero', 'aten::index'],
    match: (s, ctx) => ctx.hasTorch && s.nodeType === 'subscript' && s.attr === 'compare_mask' && isHotContext(s),
    explanation: 'Boolean mask indexing (`tensor[tensor > 0]`) internally calls `nonzero()` with dynamic output length, causing implicit GPU sync.',
    fixPattern: 'Use fixed-shape `torch.where(mask, tensor, fill_value)` or pre-masked reductions to keep shapes static and async.'
  },
  {
    id: 'torch.equal_or_allclose',
    lib: 'torch',
    trait: 'IMPLICIT_GPU_SYNC',
    severity: 'medium',
    contextTrigger: 'loop_or_forward',
    confirmedBy: ['cudaStreamSynchronize', 'aten::equal'],
    match: (s, ctx) => s.nodeType === 'call' && (
      /^torch\.(?:equal|allclose)$/.test(s.resolvedCallee) ||
      (ctx.wildcards.has('torch') && /^(?:equal|allclose)$/.test(s.rawCallee))
    ) && isHotContext(s),
    explanation: '`torch.equal()` / `torch.allclose()` returns a Python `bool`, synchronizing device to host.',
    fixPattern: 'Remove runtime equality checks from the hot path or guard them behind debug-only flags.'
  },

  // =========================================================================
  // 2. HIDDEN_COPY_LAYOUT — Pageable H2D, redundant copies, eval w/o no_grad, autograd leak
  // =========================================================================
  {
    id: 'torch.to_blocking_h2d',
    lib: 'torch',
    trait: 'HIDDEN_COPY_LAYOUT',
    severity: 'high',
    contextTrigger: 'loop_or_forward',
    confirmedBy: ['Memcpy HtoD', 'cudaMemcpy', 'aten::_to_copy'],
    match: (s, ctx) => s.nodeType === 'call' && (s.attr === 'to' || s.attr === 'cuda') && isHotContext(s) && (
      s.attr === 'cuda' ||
      (ctx.hasTorch && isCudaTarget(s)) ||
      isExplicitCudaLiteral(s)
    ) && !hasNonBlockingTrue(s),
    explanation: '`.to(device)` / `.cuda()` without `non_blocking=True` blocks host execution on synchronous/pageable H2D transfer.',
    fixPattern: 'Use `DataLoader(..., pin_memory=True)` paired with `.to(device, non_blocking=True)` to overlap H2D copy with GPU compute.'
  },
  {
    id: 'torch.eval_without_no_grad',
    lib: 'torch',
    trait: 'HIDDEN_COPY_LAYOUT',
    severity: 'high',
    contextTrigger: 'eval_loop',
    confirmedBy: ['aten::empty', 'cudaMalloc', 'autograd'],
    match: (s, ctx) => ctx.hasTorch && s.nodeType === 'eval_without_nograd',
    explanation: 'Model inference loop after `.eval()` runs without `torch.no_grad()` or `torch.inference_mode()`, building unneeded autograd graphs and wasting VRAM/compute.',
    fixPattern: 'Wrap the evaluation loop in `with torch.inference_mode():` (or `@torch.inference_mode()` / `with torch.no_grad():`).'
  },
  {
    id: 'torch.loss_graph_retention',
    lib: 'torch',
    trait: 'HIDDEN_COPY_LAYOUT',
    severity: 'high',
    contextTrigger: 'train_loop',
    confirmedBy: ['cudaMalloc', 'memory'],
    match: (s, ctx) => ctx.hasTorch && s.nodeType === 'grad_graph_retention',
    explanation: 'Accumulating a backward-tracked loss tensor directly (`+= loss` / `.append(loss)`) inside a loop retains the entire autograd graph across steps, causing OOM and allocator thrash.',
    fixPattern: 'Detach before accumulating (`total_loss += loss.detach()`) and call `.item()` only outside the inner loop.'
  },
  {
    id: 'torch.contiguous_in_hot',
    lib: 'torch',
    trait: 'HIDDEN_COPY_LAYOUT',
    severity: 'medium',
    contextTrigger: 'loop_or_forward',
    confirmedBy: ['aten::copy_', 'aten::contiguous'],
    match: (s, ctx) => ctx.hasTorch && s.nodeType === 'call' && s.attr === 'contiguous' && s.argCount === 0 && isHotContext(s),
    explanation: '`.contiguous()` allocates a fresh tensor and executes a full device memory copy whenever input is non-contiguous.',
    fixPattern: 'Prefer `.reshape()` or keep tensors in native memory layout (`channels_last` / contiguous once before the loop).'
  },
  {
    id: 'torch.tensor_copy_ctor',
    lib: 'torch',
    trait: 'HIDDEN_COPY_LAYOUT',
    severity: 'medium',
    contextTrigger: 'loop_or_forward',
    confirmedBy: ['aten::copy_', 'Memcpy HtoD'],
    match: (s, ctx) => s.nodeType === 'call' && (
      s.resolvedCallee === 'torch.tensor' ||
      (ctx.wildcards.has('torch') && s.rawCallee === 'tensor')
    ) && isHotContext(s),
    explanation: '`torch.tensor(...)` always allocates and copies data from Python/NumPy/Tensor input inside the hot loop.',
    fixPattern: 'Use `torch.as_tensor()` / `torch.from_numpy()` (zero-copy view) or hoist constant tensor creation out of the loop.'
  },
  {
    id: 'torch.clone_in_hot',
    lib: 'torch',
    trait: 'HIDDEN_COPY_LAYOUT',
    severity: 'medium',
    contextTrigger: 'loop_or_forward',
    confirmedBy: ['aten::clone', 'aten::copy_'],
    match: (s, ctx) => ctx.hasTorch && s.nodeType === 'call' && s.attr === 'clone' && s.argCount === 0 && isHotContext(s),
    explanation: '`.clone()` triggers full VRAM allocation and D2D copy on every iteration.',
    fixPattern: 'Eliminate defensive `.clone()` calls unless required by autograd in-place version checks.'
  },
  {
    id: 'numpy.array_copy_in_loop',
    lib: 'numpy',
    trait: 'HIDDEN_COPY_LAYOUT',
    severity: 'medium',
    contextTrigger: 'loop',
    confirmedBy: ['PyArray_CopyInto', 'python_self_time'],
    match: (s, ctx) => s.nodeType === 'call' && (
      s.resolvedCallee === 'numpy.array' ||
      (ctx.wildcards.has('numpy') && s.rawCallee === 'array')
    ) && s.loopDepth >= 1 && String(s.keywords?.copy || '').toLowerCase() !== 'false',
    explanation: '`np.array(...)` defaults to copying input buffers on every loop iteration.',
    fixPattern: 'Use `np.asarray(...)` to avoid unnecessary host copies when input is already an ndarray.'
  },

  // =========================================================================
  // 3. LOOP_ALLOC_DISPATCH — Tiny kernel flood / repeated allocation in loop
  // =========================================================================
  {
    id: 'torch.cat_stack_in_loop',
    lib: 'torch',
    trait: 'LOOP_ALLOC_DISPATCH',
    severity: 'high',
    contextTrigger: 'loop',
    confirmedBy: ['cudaLaunchKernel', 'aten::cat', 'aten::stack'],
    match: (s, ctx) => s.nodeType === 'call' && (
      /^torch\.(?:cat|concat|concatenate|stack)$/.test(s.resolvedCallee) ||
      (ctx.wildcards.has('torch') && /^(?:cat|concat|concatenate|stack)$/.test(s.rawCallee))
    ) && s.loopDepth >= 1,
    explanation: 'Calling `torch.cat` / `torch.stack` inside a loop causes O(N^2) reallocation/copy traffic and repeated small kernel launches.',
    fixPattern: 'Collect tensors in a Python list and call `torch.cat`/`torch.stack` once after the loop, or write into a pre-allocated buffer.'
  },
  {
    id: 'torch.alloc_in_loop',
    lib: 'torch',
    trait: 'LOOP_ALLOC_DISPATCH',
    severity: 'medium',
    contextTrigger: 'loop',
    confirmedBy: ['cudaLaunchKernel', 'cudaMalloc', 'aten::empty', 'aten::zeros'],
    match: (s, ctx) => s.nodeType === 'call' && (
      /^torch\.(?:zeros|ones|empty|full|randn|rand|arange|linspace)$/.test(s.resolvedCallee) ||
      (ctx.wildcards.has('torch') && /^(?:zeros|ones|empty|full|randn|rand|arange|linspace)$/.test(s.rawCallee))
    ) && s.loopDepth >= 1,
    explanation: 'Allocating fresh tensors (`torch.zeros`/`empty`/`arange`) inside a loop adds allocator and tiny-kernel launch overhead.',
    fixPattern: 'Pre-allocate reusable scratch buffers outside the loop and reset with `.zero_()` / in-place ops (or capture in a CUDA Graph).'
  },
  {
    id: 'numpy.concat_in_loop',
    lib: 'numpy',
    trait: 'LOOP_ALLOC_DISPATCH',
    severity: 'high',
    contextTrigger: 'loop',
    confirmedBy: ['numpy.concatenate', 'python_self_time'],
    match: (s, ctx) => s.nodeType === 'call' && (
      /^numpy\.(?:concatenate|vstack|hstack|append|stack)$/.test(s.resolvedCallee) ||
      (ctx.wildcards.has('numpy') && /^(?:concatenate|vstack|hstack|append|stack)$/.test(s.rawCallee))
    ) && s.loopDepth >= 1,
    explanation: 'Repeated `np.concatenate`/`np.append` inside a loop reallocates and copies the growing array on every step (O(N^2)).',
    fixPattern: 'Append slices to a Python list and call `np.concatenate` once after the loop, or pre-allocate the output array.'
  },
  {
    id: 'pandas.concat_in_loop',
    lib: 'pandas',
    trait: 'LOOP_ALLOC_DISPATCH',
    severity: 'high',
    contextTrigger: 'loop',
    confirmedBy: ['pandas.concat', 'python_self_time'],
    match: (s, ctx) => s.nodeType === 'call' && (
      s.resolvedCallee === 'pandas.concat' ||
      (ctx.wildcards.has('pandas') && s.rawCallee === 'concat')
    ) && s.loopDepth >= 1,
    explanation: '`pd.concat()` inside a loop copies all accumulated DataFrame blocks every iteration (O(N^2)).',
    fixPattern: 'Collect DataFrames in a list and invoke `pd.concat(frames)` a single time outside the loop.'
  },

  // =========================================================================
  // 4. GRAPH_BREAK_BLOCKER — Breaks torch.compile / Inductor fusion
  // =========================================================================
  {
    id: 'torch.compile.branch_tensor_cond',
    lib: 'torch',
    trait: 'GRAPH_BREAK_BLOCKER',
    severity: 'high',
    contextTrigger: 'forward_branch',
    confirmedBy: ['graph_break', 'cudaStreamSynchronize'],
    match: (s, ctx) => ctx.hasTorch && s.nodeType === 'call' && s.inForward && s.inBranch && /^(?:sum|any|all|mean|max|min|item|numel)$/.test(s.attr),
    explanation: 'Data-dependent tensor condition inside `if`/`while` in `forward()` causes a `torch.compile` graph break and implicit sync.',
    fixPattern: 'Rewrite branchless using `torch.where(cond, true_branch, false_branch)` or `torch.cond` to keep a single compiled graph.'
  },
  {
    id: 'torch.compile.print_or_log_in_forward',
    lib: 'python',
    trait: 'GRAPH_BREAK_BLOCKER',
    severity: 'medium',
    contextTrigger: 'forward',
    confirmedBy: ['graph_break'],
    match: (s, ctx) => ctx.hasTorch && s.nodeType === 'call' && s.inForward && (s.resolvedCallee === 'print' || /^logging\./.test(s.resolvedCallee)),
    explanation: '`print()` / `logging.*` inside `forward()` triggers a `torch._dynamo` graph break and host I/O overhead.',
    fixPattern: 'Remove `print()`/`logging` from `forward()` or guard with `if not torch.compiler.is_compiling():`.'
  },
  {
    id: 'torch.compile.numpy_in_forward',
    lib: 'numpy',
    trait: 'GRAPH_BREAK_BLOCKER',
    severity: 'high',
    contextTrigger: 'forward',
    confirmedBy: ['graph_break', 'cudaStreamSynchronize'],
    match: (s, ctx) => ctx.hasTorch && s.nodeType === 'call' && s.inForward && /^numpy\./.test(s.resolvedCallee),
    explanation: 'Calling NumPy ops inside `nn.Module.forward()` breaks `torch.compile` fusion and forces CPU fallback.',
    fixPattern: 'Replace NumPy operations inside `forward()` with equivalent `torch.*` tensor ops.'
  },

  // =========================================================================
  // 5. PY_ROW_LOOP — Pure-Python interpreter row/element iteration
  // =========================================================================
  {
    id: 'pandas.iterrows',
    lib: 'pandas',
    trait: 'PY_ROW_LOOP',
    severity: 'high',
    contextTrigger: 'any',
    confirmedBy: ['python_self_time'],
    match: (s) => s.nodeType === 'call' && (s.attr === 'iterrows' || s.attr === 'iteritems'),
    explanation: '`.iterrows()` boxes every row into a Python `Series` object per iteration (10x-100x slower than vectorized column ops).',
    fixPattern: 'Use vectorized column expressions (`df["a"] * df["b"]`), NumPy arrays (`df["a"].to_numpy()`), or `.itertuples(index=False)`.'
  },
  {
    id: 'pandas.apply_axis1',
    lib: 'pandas',
    trait: 'PY_ROW_LOOP',
    severity: 'high',
    contextTrigger: 'any',
    confirmedBy: ['python_self_time'],
    match: (s, ctx) => (ctx.hasPandas || !ctx.imported.size) && s.nodeType === 'call' && s.attr === 'apply' && /^(?:1|columns)$/i.test(String(s.keywords?.axis || '')),
    explanation: '`.apply(..., axis=1)` / `axis="columns"` invokes a Python callback once per row with heavy Series boxing overhead.',
    fixPattern: 'Replace row-wise `.apply(axis=1)` with vectorized pandas/NumPy column arithmetic or `np.where` / `np.select`.'
  },
  {
    id: 'pandas.iloc_loc_in_loop',
    lib: 'pandas',
    trait: 'PY_ROW_LOOP',
    severity: 'medium',
    contextTrigger: 'loop',
    confirmedBy: ['python_self_time'],
    match: (s, ctx) => (ctx.hasPandas || !ctx.imported.size) && s.nodeType === 'subscript' && /^(?:iloc|loc|iat|at)$/.test(s.attr) && s.loopDepth >= 1,
    explanation: 'Per-row `df.iloc[i]` / `df.loc[i]` indexing inside a loop pays Python/pandas index dispatch on every element.',
    fixPattern: 'Extract underlying NumPy arrays once before the loop or vectorize the whole column operation.'
  },
  {
    id: 'numpy.scalar_range_loop',
    lib: 'numpy',
    trait: 'PY_ROW_LOOP',
    severity: 'high',
    contextTrigger: 'loop',
    confirmedBy: ['python_self_time'],
    match: (s, ctx) => ctx.hasNumeric && s.nodeType === 'scalar_index_loop',
    explanation: 'Element-wise `for i in range(len(...)):` scalar arithmetic loop runs in pure Python bytecode instead of vectorized C/BLAS kernels.',
    fixPattern: 'Vectorize using NumPy/PyTorch array expressions (`np.dot(x, y)`, `x * y`, ufuncs) or compile the loop with Numba/Cython/C++.'
  },

  // =========================================================================
  // 6. SERIAL_HOST_IO_GIL — Host CPU/IO/GIL bottleneck starving GPU / pipeline
  // =========================================================================
  {
    id: 'host.json_pickle_in_loop',
    lib: 'python',
    trait: 'SERIAL_HOST_IO_GIL',
    severity: 'medium',
    contextTrigger: 'loop_or_forward',
    confirmedBy: ['gpu_idle_gap', 'python_self_time'],
    match: (s) => s.nodeType === 'call' && /^(?:json\.(?:loads|dumps|load|dump)|pickle\.(?:loads|dumps|load|dump))$/.test(s.resolvedCallee) && isHotContext(s),
    explanation: 'Synchronous `json`/`pickle` serialization inside a hot loop holds the GIL and can starve GPU execution.',
    fixPattern: 'Move parsing into multi-worker DataLoader (`num_workers > 0`, `persistent_workers=True`), pre-tokenize offline, or use `orjson`.'
  },
  {
    id: 'host.image_decode_in_loop',
    lib: 'vision',
    trait: 'SERIAL_HOST_IO_GIL',
    severity: 'medium',
    contextTrigger: 'loop_or_forward',
    confirmedBy: ['gpu_idle_gap', 'python_self_time'],
    match: (s) => s.nodeType === 'call' && (/^(?:PIL\.Image\.open|cv2\.imread|cv2\.imdecode|imageio\.imread)$/.test(s.resolvedCallee) || (s.attr === 'imread' && isHotContext(s))) && isHotContext(s),
    explanation: 'Synchronous image I/O & decode inside the main loop causes CPU starvation and GPU idle bubbles.',
    fixPattern: 'Offload image decoding to async DataLoader workers (`num_workers`, `prefetch_factor`) or GPU decode (nvJPEG / DALI / torchvision.io).'
  },
  {
    id: 'host.re_compile_in_loop',
    lib: 'python',
    trait: 'SERIAL_HOST_IO_GIL',
    severity: 'low',
    contextTrigger: 'loop',
    confirmedBy: ['python_self_time'],
    match: (s) => s.nodeType === 'call' && s.resolvedCallee === 're.compile' && s.loopDepth >= 1,
    explanation: 'Recompiling regex patterns inside a loop wastes CPU time on every iteration.',
    fixPattern: 'Hoist `re.compile(...)` to module scope or outside the loop.'
  },
  {
    id: 'host.file_open_in_loop',
    lib: 'python',
    trait: 'SERIAL_HOST_IO_GIL',
    severity: 'medium',
    contextTrigger: 'loop_or_forward',
    confirmedBy: ['gpu_idle_gap', 'python_self_time'],
    match: (s) => s.nodeType === 'call' && s.resolvedCallee === 'open' && isHotContext(s),
    explanation: 'Repeated synchronous `open()` filesystem I/O inside a hot loop/forward pass stalls the host thread.',
    fixPattern: 'Batch/prefetch I/O asynchronously in worker processes or memory-map (`mmap`) pre-packed shards.'
  }
];

export function matchPythonLut(scanResult) {
  const sites = Array.isArray(scanResult?.sites) ? scanResult.sites : [];
  const ctx = buildContext(scanResult);
  const candidates = [];
  const seenKey = new Set();

  for (const site of sites) {
    for (const rule of PYTHON_TRAIT_LUT) {
      if (!rule.match(site, ctx)) continue;
      const dedupKey = `${rule.id}::${site.line}`;
      if (seenKey.has(dedupKey)) continue;
      seenKey.add(dedupKey);
      candidates.push({
        ruleId: rule.id,
        lib: rule.lib,
        trait: rule.trait,
        severity: rule.severity,
        confidence: 'static-heuristic',
        line: site.line,
        endLine: site.endLine || site.line,
        func: site.func,
        loopDepth: site.loopDepth,
        inForward: site.inForward,
        inBranch: site.inBranch,
        callee: site.resolvedCallee || site.rawCallee,
        code: site.code,
        confirmedBy: rule.confirmedBy,
        explanation: rule.explanation,
        fixPattern: rule.fixPattern
      });
    }
  }

  const summaryByTrait = {};
  for (const c of candidates) {
    summaryByTrait[c.trait] = (summaryByTrait[c.trait] || 0) + 1;
  }

  return { candidates, summaryByTrait };
}
