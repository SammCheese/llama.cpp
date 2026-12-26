# MoE Cache Prefill VRAM Borrowing (`--moe-cache-borrow`) & Physical P-Core Pinning (`-cpc` / `--cpu-p-cores`)

[Back to Fork Differences Index](../fork-differences.md)

Two low-VRAM and hybrid-CPU throughput optimizations inspired by Strata's engine design, targeting large-prompt prefill speed alongside `--moe-cache-mib` and CPU MoE miss computation on hybrid Intel/ARM/SMT processors.

- **MoE cache VRAM borrowing during prefill (`src/llama-moe-cache.{h,cpp}`, `src/llama-context.cpp`):**
  - When `--moe-cache-borrow` is enabled alongside `--moe-cache-mib`, `llama_context::sched_reserve()` reserves only the small decode compute buffer (`n_tokens <= moe_cache->max_cached_tokens()`, e.g. `~25 MiB` instead of `550-2200 MiB`), leaving more VRAM for hot decode experts and allowing large `-b 2048 -ub 2048` prefill chunks without OOMing small GPUs.
  - When a large prefill ubatch arrives (`ubatch.n_tokens > moe_cache->max_cached_tokens()`), `llama_context::process_ubatch()` syncs the scheduler, calls `llama_moe_cache::borrow_release()` to free the device cache bank while keeping host slot maps and `moe_cache_lru` intact, and lets `ggml_backend_sched` allocate the large prefill compute buffer inside the freed VRAM.
  - On return to decode (`ubatch.n_tokens <= max_cached_tokens()`), it frees the large prefill compute buffer first, restores the MoE cache bank via `llama_moe_cache::borrow_restore()`, and warm-refills previously occupied LRU slots via batched async transfers (`ggml_backend_tensor_set_batch_async` or direct I/O) so multi-turn chats stay warm. Short follow-up turns (`<= max_cached_tokens()`) never borrow or evict.
  - Measured on an RTX 2070 (8 GB) with `Gemma4-26B-A4B` (`-cmoe --moe-cache-mib 4200 --moe-cache-cpu-share 0.85`): prefill rises from `398.5 t/s` (`-ub 512`) to `667.0 t/s` (`-ub 2048`, +67% at 8K tokens; `379.1` -> `581.3 t/s`, +53% at 3.5K tokens) while cutting startup compute VRAM from `556.8 MiB` to `25.0 MiB`.
- **Physical P-core detection & thread confinement (`common/common.{h,cpp}`, `common/arg.cpp`):**
  - Adds `common_cpu_get_p_cores()` and `common_cpu_apply_p_cores()` using `GetLogicalProcessorInformationEx(RelationProcessorCore)` (`EfficiencyClass` + primary logical processor per core) on Windows and `/sys/devices/cpu_core/cpus` / `cpu_capacity` / `CPUID 0x1A` + `(physical_package_id, core_id)` SMT deduplication on Linux.
  - Upgrades Windows `common_cpu_get_num_math()` to return the true physical P-core count instead of mixing in E-cores.
  - `-cpc` / `--cpu-p-cores` (`LLAMA_ARG_CPU_P_CORES`) confines `ggml`'s CPU worker mask to physical P-cores only (excluding E-cores and SMT siblings while keeping `strict_cpu = false` so workers avoid lockstep stalls around OS/driver interrupts; combine with `--cpu-strict 1` for 1-to-1 pinning).
- **New CLI options & environment variables:**
  - `--moe-cache-borrow` (`LLAMA_ARG_MOE_CACHE_BORROW`) - borrow `--moe-cache-mib` VRAM during large prefills and warm-restore for decode (default: disabled).
  - `-cpc, --cpu-p-cores` (`LLAMA_ARG_CPU_P_CORES`) - restrict CPU threads to physical performance cores (default: disabled).
- **New C API fields (`include/llama.h`):**
  - `llama_context_params::moe_cache_borrow` (default `false`)
- **Modified files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `src/llama-context.cpp`, `common/common.h`, `common/common.cpp`, `common/arg.cpp`.
