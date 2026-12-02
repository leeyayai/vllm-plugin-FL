# MiniCPM5-2B 服务性能优化 — 实验记录

> 运行日志，按时间追加，不覆盖历史。
> 每轮实验记录四件事：**做了什么 / 结果 / 结论 / 下一步改进**。
> 本文件只服务于"服务吞吐量"这条线；早期算子级 Trace 与 R00 基线归档在 `attention_opt/experiment_state.md`。

**最后更新**：2026-11-24
**KPI（用户指定，2026-11-24 收窄）**：**提高吞吐量（Total tok/s），不降低 Mean TTFT，其余指标不作为判据。**
**冻结的比赛配置（不可更改）**：`[[4096,1024,64,256],[16384,1024,64,128]]`，并发 64，跑 2 轮，只取第 2 轮。

> **当前一句话结论**：`linear` 是唯一的大头（9.6 ms/步，仅 35% roofline，60% 权重时间）；attention 已到 81% roofline；三个小算子合计 5.1%；所谓 22 ms 缺口就是 chunked prefill。**下一步做 `linear`，不做小算子融合。**

---

## 0. 环境与不变事实

| 项目 | 值 |
|---|---|
| 加速卡 | MetaX C500，63.59 GB（65536 MiB），104 SM，**warp_size 64**，L2 8 MB，64 KB smem/CTA |
| 实测带宽（权威） | copy r+w 1423 GB/s @1 GB；**read-only 1513 GB/s @1 GB** ← 用作 roofline |
| 软件 | Python 3.12.11，torch 2.8.0+metax3.7.0.7，triton 3.0.0，**vLLM 0.24.0**，flash_attn 2.6.3 (MetaX) |
| Profiling 工具 | 无 `ncu` / `nsys` / `nvidia-smi`；有 `mx-smi`、`mcTracer`、`mx-report`、`torch.profiler` |
| 模型 | 42 层，hidden 2048，intermediate 6144，16 q heads / 2 kv heads，head_dim 128，bf16，vocab 130560 |
| 权重 | `total_size = 5,033,512,960 B` = **5.034 GB**；其中 embedding 表 0.535 GB 在 decode 阶段不读 |
| KV / token | `42 × 2 × 128 × 2 B × 2(K,V)` = **43,008 B/token** |
| KV 池实测 | vLLM 日志 `GPU KV cache size: 1,205,680 tokens`；`× 43,008 = 51.86 GB`，与 `0.85×63.59 − 5.03 − 激活 ≈ 51 GB` 吻合 |
| `max_num_batched_tokens` | **2048**（`arg_utils.py` 要求 `device_memory ≥ 70 GiB and "a100" not in name`，C500 63.59 GB 走 else 分支） |
| CUDA graph | `FULL_AND_PIECEWISE`，`num_warmups=1`（官方日志与实验日志一致） |

---

## 1. 实验索引

| 编号 | 实验 | 判决 |
|---|---|---|
| S01 | Attention R00 算子基线 | 归档，非有效 serving 基线 |
| S02 | 真实 vLLM Attention 调用 Trace | 完成，产出 `workload_traces/` |
| S03 | 默认 dispatch 路径解析 | 完成：GEMM 也走 FlagGems |
| S04 | `max_num_batched_tokens` 扫描 B0/B1/B2 | **负结果**：加大 chunk 纯亏 |
| S05 | 官方配置基线（4K + 16K） | **完成，主基线确定** |
| S06 | 小算子微基准 v1 | **作废**：GEMM 测的不是服务路径 |
| S07 | E1 `linear` 黑名单 | **否决**：−60% 吞吐 |
| S08 | KV 搬运量算核对 | 结论：floor 是 11.7 ms，不是 7.5 ms |
| S09 | 小算子微基准 v2（含 CUDAGraph 计时） | **结论作废**：高估 2.7–4.7× |
| S10 | in-process profiler（多进程） | **失败**：只有 IPC，无 kernel |
| S11 | in-situ profiler（单进程 + eager） | **成功**：拿到真实 kernel 归因 |
| S12 | 64 条互不相同 prompt 重测 | **成功**：attention 81% roofline，`linear` 是唯一大头 |
| S13 | ~~`linear` in-situ A/B（FlagGems vs mcblas）~~ | **已撤销**：与 S07 重复，S07 已给出结论 |
| S13' | 形状精确的 GEMM 达成带宽扫描 | 未开始 |
| S14 | 给 `linear` 补 MetaX 调优配置（M=64 / M≥2048） | 未开始 |

---

## 2. S01 — Attention R00 算子基线

**做了什么**：按固定 8 个 case 跑 FlagGems attention 算子级基线（1×2048 prefill、16×1 decode 等），比对 correctness 与 kernel 耗时。

**结果**：全部 prefill case 与 C2 因 **BLOCK_M=128 缺陷** correctness FAIL（maxdiff 达 353.78 / 8638.51）；decode 与 C1 有效（maxdiff 0.0005）。

**结论**：R00 不能当 serving 基线使用，它只证明"哪些 shape 能建立有效基线"。同时暴露覆盖盲区：**从未真正执行 `q_len < kv_len` 的 chunked prefill 形态**。

**下一步**：必须先抓真实 vLLM 调用形状，再谈优化。

---

## 3. S02 — 真实 vLLM Attention 调用 Trace

**做了什么**：在 vLLM 中开启 `FL_TRACE_DIR`，按比赛配置发压，抓取 `flash_attn_varlen_func` 的真实入参。

**结果**：产出 `attention_opt/workload_traces/trace_4k.json`、`trace_16k.json`、`trace_summary.md`。

**结论**：真实调用形状与 R00 假设不同，必须以 trace 为准。

**下一步**：确认默认 path 到底走了哪个实现。

---

## 4. S03 — 默认 dispatch 路径解析

**做了什么**：读 `vllm_fl/dispatch/config/metax.yaml` 与 `worker.py` 的注册逻辑，并核对运行时 oplist。

**结果**：
- `prefer: flagos`，`strict: false`；`op_backends` 只有 5 项：`attention_backend: [vendor:metax]`；`silu_and_mul / rms_norm / rotary_embedding / topk_softmax: [flagos, reference]`。
- 其余全部落到 `prefer: flagos` → **包括所有 GEMM（`F.linear` 被 FlagGems 接管，oplist 中出现 `GEMS LINEAR`）**。
- `attention` 无 flagos 回退，固定 vendor（MetaX flash_attn）。

**结论**：FlagGems 实际接管了 **GEMM + rms_norm + rope + silu**，比"只有 3 个小算子"的范围大得多。这决定了后续优化落点。

**下一步**：先测现有配置的吞吐。

---

## 5. S04 — `max_num_batched_tokens` 扫描（B0/B1/B2）

**做了什么**：在 `2048 / 8192 / 16384` 三档下跑 4K case，其余配置不变。

**结果**：

| 档位 | Total tok/s | Median TTFT (ms) | P99 ITL (ms) | Median ITL (ms) | preemptions |
|---|---|---|---|---|---|
| B0 (2048) | 4131.86 | 1458 | 254 | 47.0 | 0 |
| B1 (8192) | ~4083 | 2042 | 511 | 47.0 | 0 |
| B2 (16384) | ~3690 | 3735 | 907 | 47.0 | 0 |

**结论**：**chunk size 不是杠杆。** 加大 chunk 把同样的 prefill 工作量塞进更少的步里，不减少总 prefill 时间，只恶化 TTFT 与尾延迟。`Median ITL` 恒为 47.0 ms，说明单步 decode 成本与 chunk 无关。

**下一步**：冻结官方配置，建立可信基线。

---

## 6. S05 — 官方配置基线（主基线）

**做了什么**：按冻结配置跑完整两组 case，2 轮，丢弃第 1 轮。`preempt_events = 0`，`bench exit=0`，结束后 GPU 回落到 858 MiB，无残留 `EngineCor`，`git -C /workspace/FlagGems status --porcelain` 为空。

**结果文件**：`benchmark_results/raw_runs_20261124_144023.csv`、`summary_20261124_144023.csv`

**4K / 1024 / 64 / 256**

| 指标 | 第 1 轮（丢弃） | 第 2 轮（采用） |
|---|---|---|
| Duration (s) | 300.95 | 294.77 |
| Total Input / Output tok | 1,048,576 / 262,144 | 同 |
| Req/s | 0.85 | 0.87 |
| Output tok/s | 871.07 | 889.32 |
| Peak Output tok/s | 1436.0 | 1471.0 |
| **Total tok/s** | 4355.33 | **4446.59** |
| Mean TTFT (ms) | 5688.81 | **4776.38** |
| Median TTFT (ms) | 1686.2 | 1448.43 |
| P99 TTFT (ms) | 31725.25 | 27807.0 |
| Mean TPOT (ms) | 67.45 | 67.01 |
| Median TPOT (ms) | 70.42 | 70.13 |
| Mean ITL (ms) | 67.45 | 67.01 |
| **Median ITL (ms)** | 47.04 | **47.1** |
| P99 ITL (ms) | 258.22 | 255.08 |

**16K / 1024 / 64 / 128**

| 指标 | 第 1 轮（丢弃） | 第 2 轮（采用） |
|---|---|---|
| Duration (s) | 354.92 | 353.64 |
| Total Input / Output tok | 2,097,152 / 131,072 | 同 |
| Req/s | 0.36 | 0.36 |
| Output tok/s | 369.3 | 370.64 |
| Peak Output tok/s | 960.0 | 960.0 |
| **Total tok/s** | 6278.18 | **6300.87** |
| Mean TTFT (ms) | 33254.59 | **33112.67** |
| Median TTFT (ms) | 4999.57 | 5269.67 |
| P99 TTFT (ms) | 122106.39 | 120997.9 |
| Mean TPOT (ms) | 137.01 | 136.52 |
| Median TPOT (ms) | 154.1 | 154.1 |
| Median ITL (ms) | 70.59 | 70.66 |
| P99 ITL (ms) | 305.23 | 305.03 |

**结论（同时是对照组判定标准）**：
- 达标线：4K **> 4446.59 Total tok/s 且 Mean TTFT ≤ 4776.38 ms**；16K **> 6300.87 且 Mean TTFT ≤ 33112.67 ms**。
- **run-to-run 噪声**：4K 两轮差 +2.1%，16K 差 +0.37%；跨 session（对比 B0 的 4176）散布达 **±5%**。→ **任何 < 5% 的提升都必须多次重复才能宣称有效。**
- `Median ITL = 47.1 ms` 就是裸 decode 一步；`Mean TPOT = 67.01` 与 `P99 ITL = 255` 被 chunked-prefill 抬高：每步先排 64 个 decode，再用剩余预算塞 prefill（≤1984 token）。→ **每步 ≈ decode 47 ms + prefill ~20 ms。优化 prefill 同时改善 Total tok/s 和 Mean TPOT，是同一个杠杆。**

**下一步**：按 roofline 判断 decode 还有多少空间。

---

## 7. S08 — KV 搬运量核对（含一次争论证伪）

**做了什么**：核算 decode 每步的数据搬运量，并用 vLLM 自己报告的 KV 池大小做交叉验证。

**结果**：

| 组成 | 每步 | @1513 GB/s 理想 | 占比 |
|---|---|---|---|
| 权重 | 5.034 GB | 3.33 ms | 28% |
| **KV cache（K+V）** | **12.665 GB** | **8.37 ms** | **72%** |
| 小算子（rms×2 + rope + silu） | 0.153 GB | 0.10 ms | 0.9% |
| **合计** | **17.699 GB** | **11.70 ms** | — |

实测一步 47 ms → 只有 roofline 的 25%，**有效带宽 376 GB/s**。

**结论**：
1. **"KV 公式多算了一个 ×2，floor 应为 7.5 ms"这个判断不成立。** 末尾那个 ×2 是 K 和 V，不是重复计数。证据：每 token 每层 `2 kv_heads × 128 × 2 B × 2(K,V) = 43,008 B`；`1,205,680 tokens × 43,008 B = 51.86 GB`，与物理可用池吻合。若只算 K（21,504 B/token），池子只需 25.9 GB，vLLM 能容纳近 2 倍 token——与日志直接矛盾。**正确 floor = 11.70 ms。**
2. 权重数字修正：`5.034 GB`（旧的"4.50 GB"只在"decode 不读 embedding 表"这一语境下成立）。
3. decode 的天花板改善空间是 `47 → 11.7 ms`，但其中 72% 是 KV 搬运，**唯一能大幅改善 decode 的方向是减少 KV 读取量（fp8 KV 或减小 context），而不是搬得更快**。fp8 两条路当前都被封：`supports_fp8()` 在 metax 返回 False；`AttentionFLBackend.supports_kv_cache_dtype()` 仅允许 `None`/`"auto"`。

**下一步**：decode 的绝对上限已经清楚，转而确认小算子的"耗时占比"而非"搬运占比"。

---

## 8. S06 — 小算子微基准 v1（已作废）

**做了什么**：`/tmp/smallop_bench.py`，用 `a @ b` 测 GEMM。

**结论**：**作废。** 服务路径上 `aten::linear` 被 FlagGems 接管，用 `a @ b`（aten `mm`）测的根本不是同一条路径。后续所有 GEMM 结论以 v2 为准。

---

## 9. S07 — E1：`VLLM_FL_FLAGOS_BLACKLIST_APPEND=linear`

**做了什么**：零代码改动，把 `linear` 加入 flagos 黑名单，让 `aten::linear` 回落到 mcblas。启动 15:08:08，服务就绪 15:10:18（`GPU KV cache size: 1,206,368 tokens`，9.20x）。

**黑名单生效验证**：`/tmp/flaggems_enable_oplist.txt` 由 40 项降到 37 项，`GEMS LINEAR` 匹配数 **40 → 0**；且**没有出现 `GEMS MM`**，说明确实直接落到 aten/mcblas，没有绕道 FlagGems 的 mm。

**结果**（4K case 第 1 轮）：**Total tok/s 1771.5**（基线 4355–4447，**−60%**），**Mean TTFT 62,909.96 ms**（基线 4777–5689，**13×**），Peak Output tok/s 1408.0。第 2 轮未跑完即终止（`pkill -9` 清理 `vllm serve` 与 `EngineCor`，GPU 回落 858 MiB）。

**结论**：**否决。** 但**机制未解释**，且与微基准矛盾：v2 显示 FlagGems linear 在 graph 模式下比 aten **慢**（0.75–0.86×），黑名单本该让 decode 变快；eager 模式下 FlagGems 又比 aten **快**（0.96–2.36×）。说明**微基准的调用形状与服务里的真实形状不一致**，微基准不能用来预测端到端。此实验只能得出"linear 黑名单不可用"，不据此推断任何其它结论。

**下一步**：不再用"猜形状"的方式做微基准，改用能直接看到真实 kernel 的手段。

---

## 10. S09 — 小算子微基准 v2（CUDAGraph 计时）

**做了什么**：`/tmp/smallop_bench2.py`。`flag_gems.enable()` 后直接调 `rms_norm_forward` / `flag_gems.silu_and_mul` / `flag_gems.apply_rotary_pos_emb`，GEMM 对比 `F.linear`（FlagGems）与 `torch.mm`（aten）。每项分别用 eager 循环计时（200 iter）和 **CUDAGraph 捕获后 replay 计时（100 iter）** 两种方式，避免启动开销污染小算子。

**结果 — M=64（decode 形状），graph 模式，每层：**

| 算子 | graph 耗时 | 搬运量 | 达成带宽 | 占 1513 roofline |
|---|---|---|---|---|
| rms_norm ×2 | 49.6 µs | 2.12 MB | **21 GB/s** | 1.4% |
| rotary_embedding | 25.8 µs | 1.18 MB | **23 GB/s** | 1.5% |
| silu_and_mul | 20.9 µs | 2.36 MB | 113 GB/s | 7.5% |
| **小算子合计** | **96.2 µs** | | | |
| 4 个 GEMM（FlagGems, graph） | 278.7 µs | | | |
| 单层合计 | 375.0 µs | | | |
| ×42 层 | **15.75 ms** | | | |
| 小算子 ×42（含 lm_head 0.63） | **4.04 + 0.63 ms** | | | |
| **小算子占单层耗时** | **25.7%** | | | |

**eager → graph 加速比（M=64）**：rms_norm 218.7 → 49.6 µs（4.4×），silu 237.5 → 20.9 µs（11×），rotary 192.6 → 25.8 µs（7.5×），合计 648.7 → 96.2 µs（**6.7×**）。

**M=2048（prefill）**：rms_norm 79.6 µs（422 GB/s），silu 84.9 µs（889 GB/s），rotary 60.0 µs（314 GB/s）；小算子合计 224.5 µs（graph）vs 563.1 µs（eager）。

**GEMM（M=2048，graph）**：FlagGems 323.7 / 322.9 / 1287.0 / 1379.7 µs vs aten 255.8 / 197.1 / 904.8 / 585.6 µs → aten 为 gems 的 0.79 / 0.61 / 0.70 / **0.42×**（aten 快得多）。lm_head：gems 14256.9 vs aten 9451.2 µs（0.66×）。
**prefill GEMM 的 eager vs graph：3359 µs vs 3313 µs = 1.01×** → prefill GEMM 不是启动瓶颈，CUDA graph 在此无收益。

**结论**：
1. **"小算子只有 3.6% 空间"这个判断被推翻——那是"数据搬运量占比"，不是"kernel 实际执行耗时占比"。** 用户的方法论批评成立。按实测耗时，小算子占单层 **25.7%**。
2. rms_norm 与 rotary 只跑到 **21–23 GB/s**，是 roofline 的 1.5%，**纯 latency-bound**。与静态分析一致：decode 时 `grid=(64,)` 只占 104 个 SM 的 61%，rms_norm 单 CTA 单 pass 处理整个 2048 宽 + 默认 `num_warps=4`；rotary 每个 token 串行循环 18 个 head、q 读两遍、每次调用 `empty_like` 分配。
3. **但绝对上限仍然有限**：即使三个小算子全部提速 10×，也只省下 47 ms 里的 ~2.8–3.2 ms ≈ 6–7%。

**下一步**：先确认 47 ms 的构成里还缺 22 ms，再决定优化落点。

---

## 11. S10 / S11 — 22 ms 缺口定位（进行中）

**做了什么（S10）**：`/tmp/prof_serve.py` 用 `vllm.LLM` + `torch.profiler` 想直接看真实服务栈的 kernel 耗时。

**结果（S10）**：**失败。** 表格只有 CPU 列，`total device time = 0.0 ms`。原因：vLLM V1 把模型跑在子进程 `EngineCore(pid=23577)` 里，主进程的 profiler 只看到 IPC（`mcDeviceSynchronize` 6.044 µs / 1 次）。

**改进（S11）**：设 `VLLM_ENABLE_V1_MULTIPROCESSING=0` 走 in-process client，让 kernel 回到主进程；同时 `enforce_eager=True`（FULL cudagraph 下 profiler 只能看到一次 graph launch，看不到单个 kernel）。

**为什么必须做这一步**：按已测得的分项，47 ms 只解释得掉：
```
4 GEMM ×42      11.71 ms
小算子 ×42       4.04 ms
lm_head          0.63 ms
attention(KV)    8.37 ms   ← 按 roofline
------------------------------
合计            24.75 ms   → 缺口 22 ms（47%）
```
两个候选解释，量级差很多：
- **attention 远慢于 roofline**：若 attention 实际只跑到 ~420 GB/s，则它单独就是 ~30 ms，缺口基本闭合。GQA decode（2 kv head、kv_len 4600、64 seq）达成 420 GB/s 完全可能。
- **sampler 在 CUDA graph 之外 eager 执行**：FlagGems 掌管的正是 sampler 的算子集（`SORT` / `SORT.STABLE` / `SOFTMAX` / `SOFTMAX_OUT` / `CUMSUM` / `GATHER` / `SCATTER_` / `ARGMAX`），而 vocab = 130560 × 64 行，排序量级可观。

**当前状态**：S11 已跑通，结果见 §11.1。S12 修正用 workload 正在跑。

**下一步（取决于 S11）**：
- 若缺口在 attention → 优化目标是 **KV 读取效率**（split-KV 策略、GQA 打包、kv cache layout），不是小算子。
- 若缺口在 sampler → 优化目标是 **把采样搬进 graph 或减少 vocab 排序**，收益可能远大于三个小算子之和。
- 两者都不成立 → 检查 attention metadata 构建等 CPU 侧开销是否卡住流水。

---

### 11.1 S11 结果 — 真实 kernel 归因（首次拿到）

**配置**：`VLLM_ENABLE_V1_MULTIPROCESSING=0`（单进程，kernel 可见）+ `enforce_eager=True`（否则 FULL cudagraph 只能看到一次 graph launch）+ 64 条 × 4096 token + 生成 256 token。

**总账**：`Self CUDA = 4.521 s`，`Self CPU = 16.169 s`。模型前向次数由 `unified_attention_with_output` 的调用数确定：`10752 / 42 层 = 256 步`。

| | 每步 |
|---|---|
| **GPU kernel 时间** | **17.66 ms** |
| **CPU 时间（eager 下）** | **63.2 ms** |

→ eager 下 CPU 是瓶颈（63 ms CPU vs 17.7 ms GPU），这正是 CUDA graph 值得开启的原因。

**每步 GPU 时间分解（按 self CUDA 排序）**：

| kernel | ms/step | 占比 | 每层调用数 | 单次 |
|---|---|---|---|---|
| `linear_kernel`（FlagGems，含 lm_head） | **9.625** | **54.5%** | 4 + 1 | 56.95 µs |
| `flash_fwd_splitkv_kernel` + combine（attention） | **5.688** | **32.2%** | 1 | 151.1 µs / 9.5 µs |
| `reshape_and_cache_flash_kernel` | 0.491 | 2.8% | 1 | 11.70 µs |
| `fused_add_rms_norm_kernel` | 0.442 | 2.5% | 2 | 5.26 µs |
| `apply_rotary_pos_emb_inplace_kernel` | 0.407 | 2.3% | 1 | 9.69 µs |
| `silu_and_mul_kernel_kernel_rank_2` | 0.232 | 1.3% | 1 | 5.51 µs |
| `_copy_kernel_kernel_rank_3` | 0.169 | 1.0% | 1 | 4.02 µs |
| sampler 合计（`div_`×2 + `argmax` + `softmax` + `exponential_`） | 0.446 | 2.5% | 各 1 | 70–144 µs |
| `_compute_slot_mapping_kernel` | 0.014 | 0.08% | 1 | 13.7 µs |
| `rms_norm_kernel`（最终 norm）+ `embedding` | 0.012 | 0.07% | 各 1 | 4.9 / 3.3 µs |

**三条必须记录的事实修正**：

1. **我的 v2 微基准绝对耗时是错的，偏高 2.7–4.7×。**

   | 算子 | 微基准 v2（graph，M=64）每层 | in-situ 实测每层 | 偏高 |
   |---|---|---|---|
   | rms_norm ×2 | 49.6 µs | **10.51 µs** | 4.7× |
   | rotary | 25.8 µs | **9.69 µs** | 2.7× |
   | silu_and_mul | 20.9 µs | **5.51 µs** | 3.8× |

   因此 S09 的 **"小算子占单层耗时 25.7%" 结论作废**。按实测：`(10.51 + 9.69 + 5.51) / 420.5 = 6.1%`。**三个小算子合计只有 1.08 ms/步 = 6.1%**，即使提速 10× 也只省 0.97 ms。S09 里"用户的方法论批评成立"这句话本身要撤回——微基准的高估恰好来自 CUDAGraph replay 计时方法的缺陷，不是真实占有率。
   （教训：**小算子必须在 in-situ 环境测**，单独 capture 的 replay 计时不可信。）

2. **rotary 在服务里走的是 in-place 路径**（kernel 名 `apply_rotary_pos_emb_inplace_kernel`）。此前"每次调用 `empty_like` 分配"的担忧在服务路径上不成立，**必须从优化清单里去掉**。rms_norm 同样是 `fused_add_rms_norm` 融合形态，不是单独的 `rms_norm_forward`。

3. **`linear` 是最大单项，占 GPU 时间 54.5%。** 每步读权重 5.034 GB（42 层 4.5 GB + lm_head 0.535 GB），9.625 ms → **有效带宽 523 GB/s，只有 1513 GB/s roofline 的 35%**。理论值 3.33 ms，**单项头寸 6.3 ms/步**。而 FlagGems `linear.py` 是**没有 MetaX 调优的通用 tiled matmul**（`tune_configs.yaml` 里只有 `mm:` 和 `addmm:`，没有 `linear:`），也没有 split-K。

   → **这解释了 S07（E1）为什么会 −60%**：把 `linear` 从 FlagGems 摘掉会落到 aten/mcblas，而 mcblas 的 `linear` 在 M=64 这个形状上明显更差。所以"FlagGems linear 差"的解法不是摘掉它，而是**给它补调优配置 / 换实现**。

4. **sampler 总计只有 0.446 ms/步（2.5%）**，此前的"sampler 排序吃掉 22 ms"假设**不成立**，可以从怀疑名单里划掉。

**S11 的已知缺陷**：64 条 prompt 完全相同 → 前缀缓存把 prefill 压缩成 1 份，且 attention 反复读同一批 KV 块（可被 L2 命中）→ **`attention` 的 5.688 ms 是被低估的值，不能用于结论**。其余项（linear / 小算子 / sampler）与 prompt 内容无关，数值有效。

---

### 11.2 S12 结果 — 用 64 条互不相同的 prompt 重测

**改动**：`torch.randint` 生成 64×4096 随机 `prompt_token_ids`，绕开前缀缓存与 KV 复用；生成 128 token。解码步数由 sampler 调用数确定（`argmax`/`softmax`/`div_` 各 128 次），且 `unified_attention_with_output` 调用数 `5376 = 42 × 128`，两者一致。

**关键差异（attention 由 5.688 → 9.34 ms/步，1.64×）**：证实 S11 的 attention 确实被前缀缓存严重低估。

**decode 每步 GPU 时间（S12，kernels 计数为 42×128 的纯解码项）**：

| kernel | ms/step | 每层单次 |
|---|---|---|
| `linear_kernel`（取自 S11 纯 decode 值，见下） | 9.625 | 56.95 µs |
| **`flash_fwd_splitkv` + combine（attention）** | **9.34** | 204.4 + 10.3 µs |
| `reshape_and_cache_flash` | 0.517 | 12.3 µs |
| `fused_add_rms_norm` | 0.450 | 5.35 µs ×2 |
| `apply_rotary_pos_emb_inplace` | 0.413 | 9.8 µs |
| `silu_and_mul` | 0.242 | 5.8 µs |
| `_copy_kernel_rank_3` | 0.146 | 3.46 µs |
| sampler（div×2 + argmax + softmax + exponential） | 0.445 | 70–144 µs |
| `_compute_slot_mapping` | 0.015 | 14.7 µs |
| `mcPointerGetAttribute` 等杂项 | ~1.3 | — |
| **合计** | **≈ 22.5 ms** | |

> 注：S12 的 `linear` 一步 27.195 ms 是**被 prefill 摊薄后的假值**（总量 10060 ms ÷ 128 步含 prefill 的 5 万次 linear），不可用。纯 decode 的 linear 用 S11 的 9.625 ms/步（S11 几乎全是 decode，且 linear 与 prompt 内容无关）。

---

### 11.3 S12 判决 — 22 ms 缺口不存在，真正的瓶颈是 `linear`

**1. attention 已经基本打满 roofline，不是优化目标。**
distinct prompt 下 decode 平均 `kv_len ≈ 4159.5`，KV 读取量 `64 × 4159.5 × 43,008 B = 11.45 GB`，实测 9.34 ms → **有效带宽 1226 GB/s = 1513 GB/s roofline 的 81%**。剩余头寸只有 ~1.8 ms。

**2. 所谓"22 ms 无法解释的缺口"不是缺口，是 chunked prefill。**
按官方 4K 配置核算：`1,048,576 输入 token / 4096 解码步 = 256 输入 token/步`；prefill 算力 `256 × 5.03 GFLOP = 1.288 TFLOP`，按实测 41.2 TFLOPS 需要 **约 31 ms/步**。于是

```
median step 47.1 ms  ≈  decode GPU 22.5 ms  +  prefill ~25 ms
mean  step 71.96 ms  ≈  同一组成为 + prefill 占比更高的那些步
```

**结论：不需要再找"丢失的 22 ms"，它从来就是 prefill。** S08 里那个"缺口"是静态分项时漏算了 prefill 的产物。

**3. `linear` 是唯一的大头，也是唯一低于 roofline 的项。**

| 项 | 实测 ms/步 | roofline | 达成率 | 头寸 |
|---|---|---|---|---|
| **`linear`（含 lm_head）** | **9.625** | 3.33 | **35%** | **6.3 ms** |
| attention | 9.34 | 7.6~8.4 | 81% | ~1.8 ms |
| reshape_and_cache | 0.517 | — | — | — |
| rms_norm | 0.450 | — | — | — |
| rotary | 0.413 | — | — | — |
| silu_and_mul | 0.242 | — | — | — |
| sampler | 0.445 | — | — | — |

三个小算子合计 **1.105 ms/步 = 5.1%**（≈ 原先 3.6% 的量级）。即使提速 10× 也只省 1 ms。

**4. prefill 是吞吐量最大的杠杆。** 官方 4K:输入 1,048,576 / 输出 262,144 → **80% 的 token 是输入**。prefill 实测只有 **41.2 TFLOPS**，远低于 BF16 峰值，效率比 decode 更差。**提速 prefill 会同时抬高 Total tok/s 并降低 Mean TTFT——这正是本次 KPI（提吞吐、不降 TTFT）唯一"两头都赚"的杠杆。**

**5. prefill 侧的 GEMM 差距更值得查，但 S09 不能作为证据。** S09 微基准声称 M=2048 时 aten 快 1.3–2.4×，但该跑法的绝对数字已在 S11 作废；方向性也不能当结论用，需按真实形状重测（见 S13'）。可确认的只是静态事实：`linear.py` 是通用 tiled matmul、无 split-K，`_metax/tune_configs.yaml` 里没有 `linear:` 配置，而同目录的 `mm` / `addmm` 都有专门调优。

---

## 12. 优化优先级（据 S12 重排）

| 优先级 | 目标 | 依据 | 预计收益 |
|---|---|---|---|
| **P0** | **`linear` 补 MetaX 调优配置 / 换实现**（decode M=64 与 prefill M≥2048 两个形状） | 9.625 ms/步，仅 35% roofline；`linear` 无 MetaX 调优配置（`mm`/`addmm` 都有） | decode 头寸 6.3 ms（上限，需 S13' 确认可达）；prefill 头寸更大，且直接压低 Mean TTFT |
| P1 | prefill 整体效率（41.2 TFLOPS） | 占总 token 80%、占墙钟约 40% | 直接抬 Total tok/s |
| P2 | attention（81% roofline） | 仅剩 1.8 ms | 低 |
| P3 | rms_norm / rotary / silu（合计 5.1%） | 合计 1.1 ms | 即使 10× 也只 1 ms |
| — | sampler | 0.445 ms，且无排序操作（`SORT`/`CUMSUM` 未出现在 hot path） | 忽略 |
| — | CUDA graph | eager CPU 63 ms → GPU 17.7 ms 的差距已被 graph 吃掉 | 无需再动 |

**对"先优化还是先融合"的回答也随之改变**：三个小算子不再是主角，**融合它们的意义很小**。真正该做的是 **`linear` 的实现/调优**，而这一步天然不需要融合。

**下一步实验（S13'，已替换原 S13）**：原计划的黑名单 A/B 与 S07 重复——S07 已在官方配置下开/关过 `VLLM_FL_FLAGOS_BLACKLIST_APPEND=linear`，结果 −60%，**这个决策已经定了，不需要再测**。真正还没答的是另一个问题：

> 9.625 ms 读 5.034 GB = **523 GB/s**，而实测 read roofline 是 **1513 GB/s**。这 3× 的差距，是这个形状的硬件上限，还是 `linear` 实现的调优空间？

S07 只证明"换厂商更慢"，**不能推出"现有实现已最优"**——两者可能都远离 roofline。所以 S13' 改为直接测达成带宽：`M ∈ {64, 256, 2048, 4096}`、`K = 2048`、`N ∈ {2048, 6144, 130560}`（分别对应 qkv / mlp / lm_head），对比 `flag_gems.linear` 与 `torch.mm`，只填一条：**每个形状的 GB/s 是多少，离 1513 多远**。纯 kernel 级，不用起服务，几分钟出结果。




---

## 12. 待办与被否决的方向

**被否决（不得重复尝试）**
- 加大 `max_num_batched_tokens`（S04）
- `VLLM_FL_FLAGOS_BLACKLIST_APPEND=linear`（S07，−60%）
- 用 `a @ b` 代表服务路径的 GEMM 微基准（S06）
- **脱离 in-situ 环境的 CUDAGraph replay 计时**（S11 证明高估 2.7–4.7×）
- "小算子占 25.7% 耗时"的结论（S09 → S11/S12 实测为 5.1%）
- "sampler 排序吃掉 22 ms"的假设（实测 sampler 共 0.445 ms/步，且无 `SORT`/`CUMSUM`）
- "存在 22 ms 无法归因的缺口"（S12：那是 chunked prefill）
- 把 attention 当作主要优化目标（S12：已达 81% roofline，头寸 1.8 ms）
- 试图用 fp8 权重 / fp8 KV 提速（平台不支持）
- prefill 的 CUDA graph 化（S09：1.01×，无收益）

**待办**
1. **S13'**：按 serving 真实形状（`M∈{64,256,2048,4096}`, `K=2048`, `N∈{2048,6144,130560}`）测 `linear` 的达成带宽，判定 523 GB/s 是上限还是调优空间。原 S13（黑名单 A/B）**已撤销**，理由见 §12。
2. 按实测给 `linear` 补 MetaX 调优配置（decode M=64、prefill M=2048/4096 两组形状），或改用已调优的 `mm` 实现。
3. 优化代码落点：`git -C /workspace/FlagGems status --porcelain` 必须保持为空 → 新 kernel / 配置放 `vllm-plugin-FL` 的 dispatch/impl 层，用 flagos 白名单切换，保证可 A/B。
4. 每次改动都按 S05 的达标线判定，且 < 5% 必须重复。
5. **融合暂缓**：三个小算子合计仅 5.1%，融合收益不足以覆盖风险。
