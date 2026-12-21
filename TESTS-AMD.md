# Tests on HIP — Warp v1.20.1 on ROCm / gfx1151

Section numbers refer to [KNOWN_ISSUES-AMD.md](KNOWN_ISSUES-AMD.md).

## Running the suite

Under `-s autodetect`, test files run concurrently. A genuine fault in one
file aborts the GPU queue and fails unrelated files running at that moment.
Count only failures that reproduce with one test file per process.

## Tests skipped or expected to fail

Expected to fail:

- `cuda/test_streams` `test_event_elapsed_time_graph`,
  `test_event_external` — external events in replayed graphs (section 1).
- `matrix/test_mat` `test_inverse_float16` — fp16 result differs from the
  expected value by 4 ULP against the test's `atol=0.05`; tolerance deliberately
  not widened.
- `cuda/test_streams` `test_stream_priority_timings` — intermittent; the
  timing assertion reads zero elapsed time for a very short kernel.
- `geometry/test_bvh` `test_bvh_aabb` — intermittent; lost writes (section 2).
- `test_examples` `optim.example_fluid_checkpoint` — intermittent wedge in
  `capture_launch` (section 3).

Skipped on HIP:

- `test_graph` `test_graph_fill_drives_capture_while` — written for native
  conditional nodes.
- `test_graph` graph memory-node tests — no `MemAllocNode` on HIP.
- `test_apic` loaded-conditional-graph rebuild — needs native conditional
  nodes.
- `test_apic_utility_algorithms` the saved-and-loaded `capture_while` scan
  graph (`test_save_load_array_scan_temp_storage_capture_while`) — needs
  native conditional nodes; the live replay of that capture runs.
- `test_linear_solvers` `test_solver_capture_replay`, the saved-and-loaded
  replay of the `use_graph=True` subtests — needs native conditional
  nodes; the direct replay of those graphs runs.
- `tile/test_tile_shared_memory` `test_tile_shared_memory_supports_64_kib_allocation`,
  `tile/test_tile_view` `test_tile_assign_2d`, `tile/test_tile_reduce` 3D
  axis-reduce backward, `tile/test_tile_cholesky_no_mathdx`
  `test_cholesky_storage_and_blocks` out-of-place 64x64 float64 cases,
  `tile/test_tile_ldlt` `test_ldlt_forward` 64x64 float64 cases —
  exceed 64 KB LDS.
- `tile/test_tile_reduce` cases that require 96 KiB of shared memory per
  block — exceed 64 KB LDS.
- `tile/test_tile_reduce` NVRTC diagnostics case — HIP compiles with HIPRTC.
- `deterministic/test_deterministic_scatter`
  `test_atomic_bfloat16_deterministic` — bfloat16 atomics need CUDA
  architecture 80 or later.
- `tile/test_tile_fft`, `tile/test_tile_solve`, `tile/test_tile_mlp` MathDx cases —
  libmathdx is CUDA-only.
- `cuda/test_texture` mipmapped-array tests — error 801.
- `test_large` `test_large_launch_large_kernel` — grid-size limit.
- `test_atomic_cas` spinlock tests — lockstep wavefronts.
- `test_cuda_profiler` start/stop — `hipProfilerStart` unsupported.
- `cuda/test_kernel_attributes` external-constant-params case — CUDA-only.
- `test_fast_math` PTX verification, `aot/test_module_aot` PTX target and
  PTX artifact (`test_ptx_artifact_has_no_nul`) — CUDA-only; `use_ptx=True`
  compiles a binary code object on HIP.
- `cuda/test_ipc`, `cuda/test_cuda_arch_suffix`, `cuda/test_clang_cuda` —
  CUDA-only.
- `test_module_parallel_load` no-current-context postcondition — not
  representable in HIP's context API.
- `cuda/test_utils_device` device tests, the `cuda/test_capture_release`
  secondary-context tests and the `test_apic` `test_apic_cuda_fill_*` and
  `test_apic_cuda_memory_ops_*` other-device tests — they stand a second
  context on the same GPU in for another device; HIP has one context per
  device.
- `cuda/test_async`
  `test_copy_s2s_d2d_SrcPoolOff_DstPoolOff_NoStream_Grad_NoGraph_AccessSrcDst`
  — flaky in serial full-suite runs (HSA signal-pool state); passes in
  isolation.
