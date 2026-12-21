# Known issues — Warp v1.20.1 on ROCm / gfx1151

Scope: the HIP/ROCm port of Warp v1.20.1 on gfx1151 (Radeon 8060S, Strix
Halo, RDNA 3.5, wave32). Each entry gives the symptom, what it affects, the
workaround if one exists, and its status.

- Status **open**: a defect not yet fixed in the port.
- Status **platform limitation**: a property of the hardware, driver, ROCm
  runtime or a third-party package; not fixable in Warp.

## 1. Behaviour differences on HIP (by design)

### Conditional graph nodes are emulated on HIP

HIP has no conditional graph nodes. Inside a capture, `wp.capture_while()`
and `wp.capture_if()` split it: the running capture ends as one graph, each
body is captured as its own graph, and capture continues into the same
`wp.Graph`. `wp.capture_launch()` replays the pieces and reads each condition
back to the host. `wp.is_conditional_graph_supported()` returns `True`.

Differences from CUDA:

- Every stream forked from the capturing stream must be joined back into it
  before a conditional is recorded. Otherwise the call raises a
  `RuntimeError` stating that forked streams "must be joined back into it
  before capture_while()/capture_if() is called", and the streams are left
  capturing.
- A graph containing conditionals that was saved with `wp.capture_save()`
  loads on HIP, but its first `wp.capture_launch()` raises: the launch
  rebuilds the graph with native conditional nodes.
- Launching a split graph blocks the host at each condition read (one small
  stream synchronization per loop iteration or branch). Condition reads from
  concurrent host threads are serialized through one pinned buffer.
- `wp.capture_debug_dot_print()` of a split graph writes one `digraph` per
  piece, in launch order, each preceded by a `//` comment naming the piece.
  The host-side condition reads are not graph nodes and do not appear.

### External events in replayed graphs

On ROCm, an external event-record node in a replayed graph updates the event
only when the node executes; the event is not marked pending at graph launch
as on CUDA. Warp covers the host side: an event recorded with the external
flag during capture falls back to a device synchronize when the host
synchronizes on it. This is a stronger wait than CUDA's, but correct.

The device side is not covered: a captured wait on another graph's replayed
external record can proceed before that record runs. This is a property of
ROCm with no workaround, and `cuda/test_streams`
`test_event_elapsed_time_graph` and `test_event_external` fail because of it.

### cuBQL BVH constructor replaced by SAH

cuBQL is CUDA-only and the HIP build defines `WP_DISABLE_CUBQL`.
`wp.is_cubql_available()` returns `False`. Requesting the `"cubql"`
constructor for `wp.Mesh` or `wp.Bvh` on a HIP device builds the tree
with the `"sah"` constructor instead and emits one warning per process.
The restrictions of the cuBQL constructor (no groups, no winding
numbers) still apply to such a request, and a leaf size of 0 selects
the SAH default. `wp.Bvh.rebuild(constructor="cubql")` is treated like
a rebuild with `"sah"`: on the device it rebuilds in place with LBVH,
as every in-place device rebuild does. MuJoCo-Warp's ray and render
paths request cuBQL and run on the SAH tree.

### OpenGL interop always copies

`cuGraphicsGLRegisterBuffer` / `...Image` are not wired to their HIP
equivalents, so `wp.RegisteredGLBuffer` never obtains a graphics resource and
always takes its `fallback_to_copy` path. `cuStreamGetCtx` has no HIP
equivalent and returns `CUDA_ERROR_NOT_SUPPORTED`.

### Graph memory-allocation nodes

HIP capture-time asynchronous allocation does not surface a `MemAllocNode`;
`wp_cuda_graph_insert_alloc_node` returns null. Graph-free nodes are off by
default (see "Illegal memory access during graph replay" in section 2).

### float32 atomic adds use the hardware instruction

Every float32 `atomic_add` (including `atomic_sub` and the vector, matrix,
quaternion and transform overloads) is lowered to the hardware
`global_atomic_add_f32` instruction. `atomic_max`, `atomic_min`, float64,
float16 and integer atomics are unaffected.

The hardware instruction **silently discards** updates to host-coherent
memory, returning zero with no error. Warp's own allocations are safe,
including the UMA hybrid allocator and `ReadbackBuffer`. Managed memory Warp
did not allocate, such as `CudaManagedAllocator` arrays, is not. For kernels
that accumulate into such memory, opt out with
`warp.config.hip_fast_fp_atomics = False`, `WARP_HIP_FAST_FP_ATOMICS=0`, or
the `"hip_fast_fp_atomics"` module option.

### 64 KB shared memory (LDS)

gfx1151 LDS is a hard 64 KB; CUDA devices from sm_75 can opt into more. Tile
kernels whose tiles plus framework overhead exceed 64 KB cannot run. Such a
launch is rejected with a diagnostic naming the shortfall, as on CUDA.

### Lockstep wavefronts

RDNA executes a wavefront in lockstep without independent thread scheduling.
Spinlocks built from `wp.atomic_cas`, where one lane must release a lock while
its wave-mates spin on it, deadlock. `wp.atomic_cas` itself is correct.

### Out-of-bounds accesses fault instead of being masked

An out-of-bounds device access that goes unnoticed on CUDA raises
`CUDA error 700: an illegal memory access` on HIP and poisons the context.
Known trigger: batched MuJoCo-Warp under graph capture with the auto-sized
`njmax`/`nconmax`, where a world exceeding the constraint limit writes out of
bounds. Workaround: pass larger limits (for example `--njmax 4096
--nconmax 16384`). The underlying MuJoCo-Warp defect (a partially dropped
contact leaves `efc_address == -1`, which the solver then indexes) belongs
upstream in MuJoCo-Warp.

### Graph launches inside a capture

- A `wp.capture_launch()` called while another capture is active runs the
  graph immediately. It is not recorded in the outer graph, so replaying the
  outer graph does not replay it.
- A launch on a stream that is capturing in relaxed mode succeeds on HIP;
  CUDA rejects it.

### Other

- Profiler start/stop is unsupported: `hipProfilerStart` is deprecated and
  returns `hipErrorNotSupported`. Use roctracer or rocTX.
- PTX output, `entry_point_abi='external_constant_params'`, IPC and the
  CUDA arch-suffix feature are CUDA-only.
- HIP's context API cannot represent "no current context".

## 2. Open bugs

### Illegal memory access during graph replay

- **Symptom:** intermittent `RuntimeError` from `wp.capture_launch` with
  `CUDA error 700: an illegal memory access`, followed at exit by error 700
  from `wp_cuda_graph_destroy` and error 3 from
  `wp_cuda_context_pop_current` (the sticky-error tail, not the defect).
- **Affects:** graphs that allocate inside the captured region and are
  replayed many times; seen in Newton examples (`selection_*`, `sensor_imu`,
  `basic_plotting`, `basic_multi_solver_overlay`, `recording`, `robot_h1`,
  `sensor_contact`, `cable_pile`) and MuJoCo-Warp `forward_test`. The
  faulting kernel is MuJoCo-Warp's `primitive_narrowphase`. A single passing
  run is not evidence of stability.
- **Cause:** capture-time allocations get graph allocation nodes but no
  matching free nodes, so every replay re-executes allocations that are never
  released.
- **Workaround:** run eagerly (no capture). Or set
  `WARP_HIP_GRAPH_FREE_NODES=1`, which adds free nodes and instantiates
  without `AutoFreeOnLaunch`; this removes the fault class but breaks graphs
  whose capture allocations outlive the capture (relaunch fails with
  `invalid argument`). Keeping `AutoFreeOnLaunch` together with free nodes
  faults inside `hipGraphLaunch` on ROCm.
- **Status:** open.

### Intermittent wrong BVH query result

- **Symptom:** a device AABB query misses an intersection that the host finds
  (`host_intersected 1 != device 0`), with no memory fault.
- **Affects:** `geometry/test_bvh` `test_bvh_aabb`; the aabb, capsule,
  sphere and ray query tests can also flip under the pooled test runner.
- **Cause:** writes to freshly sub-allocated small blocks are lost inside the
  ROCm runtime's fragment sub-allocator; a BVH descriptor or
  `primitive_indices` reads back as zeros.
- **Workaround:** none recommended. `HSA_DISABLE_FRAGMENT_ALLOCATOR=1` removes
  the lost writes but makes the first `wp.utils.radix_sort_pairs` call in a
  process fail with `hipErrorInvalidValue` from hipCUB `SortPairs`; Warp logs
  that error and continues, so the first LBVH build in the process is silently
  corrupt.
- **Status:** open (ROCm runtime).

### Device-to-host readback inside a capture is not refused

- **Symptom:** on unified-memory devices, reading a device array back to the
  host (for example `.numpy()`) while a stream is capturing does not fail as
  on CUDA (error 906); it executes, corrupts the capture state, and
  `hipStreamEndCapture` then crashes.
- **Affects:** code that captures a step containing a host readback, such as
  `SolverImplicitMPM`'s host-side convergence loop.
- **Workaround:** do not read back to the host inside a capture.
- **Status:** open (Warp-side guard needed on the UMA readback path).

### Tile-path array reduction is slow

On gfx1151 the tile implementation of a whole-array sum is markedly slower
than the SIMT implementation of the same computation. Not caused by wavefront
width, shuffle lowering or LDS capacity. Status: open (performance).

## 3. Platform, driver and ROCm-version limitations

### Scratch allocation limit

A kernel whose scratch need exceeds ROCm's `HSA_SCRATCH_SINGLE_LIMIT` gets a new
scratch allocation on every dispatch, which delays each of its dispatches. Large
kernels that spill registers on gfx1151 cross the default limit. When the
variable is unset, Warp sets it to 1 GiB in the process environment before it
initializes HIP; child processes that inherit that environment see the value. If
PyTorch initialized ROCm first, the runtime has already read the limit and Warp
logs a warning; set `HSA_SCRATCH_SINGLE_LIMIT=1073741824` in the environment
before starting Python.

### Look-back kernels hang on freshly mapped pool memory

rocPRIM's look-back kernels behind `warp.utils.array_scan` and
`warp.utils.runlength_encode` can spin forever when their scratch buffer is
memory the stream-ordered pool has just mapped; the next synchronous call
then waits with the GPU at full load. Warp avoids it in two ways: the scratch
of both functions comes from the plain allocator outside graph capture, and
on HIP the pool's release threshold is set to the maximum at initialization,
unless `warp.config.mempool_release_threshold`,
`WARP_MEMPOOL_RELEASE_THRESHOLD` or another library set one first. Lowering
the threshold brings the risk back. The cause in the driver is not
established.

### Mipmapped arrays

`hipMipmappedArrayCreate` returns "operation not supported" (error 801) on
gfx1151. Mipmapped textures are unavailable; the tests skip.

### Maximum grid size

A 2^33-thread launch exceeds the maximum grid size the driver accepts on
gfx1151 and is rejected with "invalid argument".

### Lost GPU completion signal (host state)

A process can spin indefinitely in a HIP synchronization path (synchronous
free, device-to-host readback, `capture_launch`) at full CPU with the GPU
idle. Observed with a degraded driver state in which GPU interrupt delivery
is broken from boot. Check with
`journalctl -k -b 0 | grep -c "Fence fallback timer expired"`: a nonzero,
rising count identifies that state; reboot. `HSA_ENABLE_INTERRUPT=0` masks it.
Affects `test_examples` `optim.example_fluid_checkpoint` intermittently.

### Interop packages

- torch for gfx1151 comes from `https://rocm.nightlies.amd.com/v2/gfx1151/`.
- When torch's bundled ROCm and the system ROCm share a process, import torch
  before warp. If loading still fails with
  `libamd_comgr.so.3: undefined symbol ... LLVM_23.0`, set
  `LD_LIBRARY_PATH=<site-packages>/_rocm_sdk_core/lib`.
- jax 0.11.0 nightly aborts inside XLA during Warp interop; use 0.10.2.

### usd-core 26.3 heap corruption

`UsdPhysics.LoadUsdPhysicsFromRange` in the usd-core 26.3 wheel corrupts the
glibc heap in its parallel collision-finalize phase (`double free or
corruption (fasttop)`, `malloc(): unaligned tcache chunk`). Not GPU-related;
affects Newton USD imports. Use usd-core 26.11, or set
`PXR_WORK_THREAD_LIMIT=1` before any `pxr` work starts.

## 4. Tests

The tests that are skipped or expected to fail on HIP are listed in
[TESTS-AMD.md](TESTS-AMD.md).
