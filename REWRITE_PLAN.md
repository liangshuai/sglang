# 重写方案：诊断、目录与覆盖表

源码基线不变：SGLang v1.0.0，提交 `168f85b3a1d85935da845cef2dd7fdd777329db1`。现有 3 章和草稿里的源码链接行号都已在该提交上核对过，没有错位；问题出在结构和行文。

## 一、问题诊断

### 结构

1. **同一条入口路径讲了四遍。** 第 1 章跟读 `_tokenize_one_request → _send_one_request → _wait_one_response`；第 3 章又从 `obj.text` 讲到 `_send_one_request`、`_dispatch_to_scheduler`；草稿 05 再从路由讲到 `handle_request`；目录里的第 11 章“API 进程如何把请求交给引擎”还要讲第四遍。每遍深浅不同，读者感觉是几篇文章拼起来的。
2. **概念先用后讲。** 第 1 章写“输入编号存在 `input_ids`”“分词后派发”，此时 token 和分词都还没出现（第 2、3 章才讲）。第 2 章直接跳进 `batch_result_processor.py` 和 `update_finish_state`，而调度器要到第 12 章才登场。
3. **主题重叠。** 第 2 章讲 `sampler_argmax`，第 9 章又讲采样；草稿 05 讲 SSE，第 18 章又讲流式输出。
4. **草稿与目录脱节。** 草稿 05 写“`sampling_params` 第 8 章会从几项手算数字解释”（目录里采样在第 9 章），“下一章先用自造编号解释生成为什么是一步接一步的”（这已经是第 2 章的内容），配图文件名 `01-request-path.svg` 却标成“图 5.1”。这是多轮调整顺序后留下的痕迹。

### 逻辑

5. **为什么要独立部署，没有论证。** 原第 1 章只说“多个应用可以共用模型和计算资源”，没有给出权重体积、加载时间、显存成本这些真正迫使模型独立成服务的理由。
6. **对着不存在的误解辩驳。** 例如“这个值不是网页随便定的”（没有人认为它是网页定的）；“如果把初始的「预计周五」改成「预计周六」，原来后半句碰巧还能用，不等于程序可以跳过重新计算”（前提含糊，读者不知道在反驳什么）。
7. **细节喧宾夺主。** 第 2 章停下来讨论“变量叫 `next_token_id`，这里实际却是一个列表”，这是读代码时的旁注，不是这一章要建立的概念。

### 行文

8. **防御性否定句过多。** “不是……而是”“不等于”“并不”在第 2 章出现 14 次、草稿 05 出现 11 次。如“这里的分数不是概率；分数为 8，不等于会被选中的机会是八成”，每个概念都先否定一个读者并没有的想法，读起来像在打补丁。
9. **句子围着链接转。** 原第 1 章一段话里有三个链接：“顺着[引擎启动代码]往下读……然后[HTTP 服务拿着这个管理器开始工作]”。第 3 章最后一节 3 段里有 9 个链接。读者不点链接就看不到代码，叙述也随之碎成一个个跳转。
10. **格言式加粗与模板化排版。** 如“**模型不是把一份写完的草稿拆开寄出；对于这条逐步生成路径，是已经生成的部分参与决定后面写什么。**”既拗口又是否定句式。草稿 05 用“## 1.”编号标题、三列名词表、“**检验理解：**”框，是课件格式，不是书的格式。

## 二、目录（第二版，38 章）

第一版 23 章只覆盖了请求入口、单机调度和少数高级功能，HiCache、混合架构缓存、模型加载、LoRA、多模态、流水线与数据并行、MoE、路由和可观测性都没有位置；第 7–10 章把张量和注意力当成独立的数学课来讲，和源码主线脱节。第二版按 v1.0.0 的 `python/sglang/srt/` 与 `sgl-router/` 逐目录梳理，让每个核心子系统都有一章或一节，模型数学并入第 7、8 章的读码过程。第 1–6 章已经写完，只更新了指向后续章节的章号。

主线不变：先从外面看一条请求，再看模型怎样执行一次前向，再看调度器怎样让许多请求共享显存和算力，然后是 GPU 执行优化、输出控制与加速、扩展能力，最后是多卡和多实例部署。每章的深度要求见 `AGENTS.md` 的“深度标准”。

**第一部 从外面看一条请求**

| 章 | 标题 | 内容 |
| --- | --- | --- |
| 1 | 认识 SGLang：从大模型推理到第一个请求 | 大模型、权重与推理；推理为何需要专门的系统；SGLang 的由来；安装与第一个请求；三个进程与一条请求的往返 |
| 2 | 一次只写一个 token | logits、贪心选择与自回归生成；采样器取最大值；output_ids 的追加与三种停止原因 |
| 3 | 从字符串到 token ID | 词表与 BPE 切分规则；长度为何按 token 计；TokenizerManager 的分词分支与两道长度检查 |
| 4 | 聊天模板：消息怎样变成一段输入 | 角色边界、特殊 token 与生成起点；不同模型的模板；SGLang 选用模板、渲染并在接口层分词 |
| 5 | 一条请求的完整旅程 | 按时间顺序串起入口路径：请求编号、内部请求对象、ZMQ 管道、ReqState 与唤醒、断连与中止、错误返回 |
| 6 | OpenAI 兼容接口与流式输出 | Chat Completions 的协议适配；SSE 事件；增量反分词；token、事件与字节三种边界 |

**第二部 模型怎样在 SGLang 里执行**

| 章 | 标题 | 内容 |
| --- | --- | --- |
| 7 | 顺读一个模型类：Qwen2 的前向 | models/qwen2.py 自上而下：词嵌入、解码层、RMSNorm、旋转位置编码、MLP 与输出层；张量形状在代码用到时讲；层的实现在 layers/ 下的位置 |
| 8 | RadixAttention：注意力怎样读写 KV | Q/K/V、缩放、softmax 与因果遮罩；layers/radix_attention.py 把 K、V 写进显存池再交给后端；AttentionBackend 的 init_forward_metadata、forward_extend、forward_decode 接口 |
| 9 | 模型加载：从权重文件到 GPU 参数 | model_loader/loader.py 的加载器选择；safetensors 的遍历与 weight_utils；模型类的 load_weights 与合并投影的参数映射；post_load、GGUF 与远程权重 |
| 10 | ModelRunner 与 ForwardBatch | 调度侧的 ScheduleBatch 怎样变成执行侧的 ForwardBatch；ForwardMode；tp_worker 与 model_runner.forward；LogitsProcessor 只取需要的位置 |
| 11 | 采样、惩罚与 logprob | 温度、top-k、top-p、min-p 的数学与实现；SamplingBatchInfo 怎样把一批请求的参数变成张量；penaltylib 的频率、存在、重复惩罚与 min_new_tokens；自定义 logits 处理器、停止正则与 logprob 的返回 |

**第三部 调度与显存**

| 章 | 标题 | 内容 |
| --- | --- | --- |
| 12 | Prefill、Decode 与 KV Cache | 重复计算如何消失；extend 与 decode 两种前向；按层、头数、头维和精度计算每个 token 的 KV 字节数；启动时怎样决定 KV 池的容量 |
| 13 | 调度主循环 | event_loop_normal 逐段：收请求、组批、执行、处理结果；Req 与 ScheduleBatch 的生命周期；running_batch 的合并与过滤；完成、流式输出与资源回收；循环的不变量 |
| 14 | KV 显存池与分配器 | ReqToTokenPool 与 TokenToKVPool 的两级映射；TokenToKVPoolAllocator 与 PagedTokenToKVPoolAllocator 的空闲链表；page_size 的取舍；分配失败时的路径 |
| 15 | Radix Cache：前缀树、锁与逐出 | RadixKey、TreeNode 与 match_prefix；节点分裂；inc_lock_ref/dec_lock_ref 保护正在使用的前缀；cache_finished_req 与 cache_unfinished_req；evict_policy 的 LRU、LFU 等策略；页对齐 |
| 16 | 准入与调度策略：PrefillAdder 与 Chunked Prefill | schedule_policy 的 LPM、DFS_WEIGHT、FCFS、LOF；PrefillAdder 怎样按显存和 token 预算决定一批收谁；new_token_ratio 的估计；长 prompt 分块与 chunked_req；动态分块与 prefill 延迟 |
| 17 | 显存不够时：撤回、延迟与中止 | decode 途中显存耗尽时 retract_decode 怎样挑请求退回队列；new_token_ratio 的回调；最小空闲槽位延迟；超长、超时与客户端断连的中止路径 |
| 18 | 重叠调度：CPU 与 GPU 同时工作 | event_loop_overlap 与 FutureMap：本轮的 token 还没算出就安排下一轮；异步拷回；重叠成立的条件与关闭它的情形 |
| 19 | 分层缓存 HiCache | GPU、主机内存与外部存储三层；memory_pool_host 与 cache_controller 的写回、预取；命中主机层时怎样换回 GPU；存储后端接口 |
| 20 | 混合架构的缓存：滑动窗口、线性注意力与统一缓存 | SWA 只保留最近窗口的 KV；Mamba 类层保存的是状态而非逐 token KV；swa/mamba 分配器、HybridReqToTokenPool 与 unified_cache 怎样让一棵前缀树管理几种缓存 |

**第四部 GPU 执行**

| 章 | 标题 | 内容 |
| --- | --- | --- |
| 21 | 注意力后端 | FlashInfer、FlashAttention、Triton、FlashMLA 等后端在同一接口下的差异；页表与 kv_indices 的构造；MLA 的压缩 KV；怎样选择后端 |
| 22 | CUDA Graph 与 torch.compile | 为什么小批 decode 受 CPU 启动开销限制；DecodeCudaGraphRunner 的 capture 与 replay、批大小分档与填充；full、breakable、piecewise 三种图后端；compilation/ 的分段编译 |

**第五部 控制输出与加速生成**

| 章 | 标题 | 内容 |
| --- | --- | --- |
| 23 | 结构化输出：语法约束解码 | JSON Schema、正则与 EBNF 怎样编译成 token 级的有限状态；GrammarManager 的异步编译；xgrammar、outlines、llguidance 后端；词表掩码在采样前的应用；与思考内容并存 |
| 24 | 工具调用与思考内容解析 | FunctionCallParser 与各模型的 detector；流式解析时的缓冲与边界；ReasoningParser 切分思考内容；harmony 格式 |
| 25 | 推测解码（一）：EAGLE | draft 与 verify 的分工；EAGLEWorkerV2 与 EagleDraftWorker；候选树、接受长度与 KV 的回收；draft 侧的 CUDA Graph；何时能省时间 |
| 26 | 推测解码（二）：N-gram、Standalone 与自适应 | NGRAMWorker 从已有文本找候选；独立小模型作 draft；按接受率动态调整步数；推测解码与约束解码、采样的配合 |
| 27 | 一次请求多条输出：并行采样、Beam Search 与会话 | n>1 怎样共享 prompt 的 KV；beam_search/ 的分支、打分与裁剪；session/ 的多轮续写 |

**第六部 扩展能力**

| 章 | 标题 | 内容 |
| --- | --- | --- |
| 28 | 量化：权重、激活与 KV Cache | 位宽与精度；QuantizationConfig 与 QuantizeMethod 怎样接管线性层；FP8、AWQ、GPTQ、compressed-tensors；KV Cache 的低精度存储 |
| 29 | LoRA：多适配器同批服务 | LoRAManager 与 lora_registry；适配器显存池与换入换出；一批里不同请求用不同适配器时的分段矩阵乘 |
| 30 | 多模态：图像怎样进入模型 | 处理器把图像和视频变成占位 token 与特征；mm_utils 在嵌入层替换占位；多模态位置编码；编码结果缓存 |
| 31 | Engine API、权重更新与非生成接口 | entrypoints/engine.py 的离线引擎；在线更新权重与刷新缓存（强化学习训练的用法）；embedding、rerank 与打分接口 |

**第七部 分布式与生产**

| 章 | 标题 | 内容 |
| --- | --- | --- |
| 32 | 张量并行与集合通信 | parallel_state 的进程组；列并行与行并行线性层、词表并行；all-reduce 的位置与 custom all-reduce；TP 对 KV 池容量的影响 |
| 33 | 流水线并行、数据并行与 DP Attention | SchedulerPPMixin 的微批流水；DataParallelController 的负载均衡；DP Attention：注意力按数据并行、MLP 按张量并行 |
| 34 | MoE 与专家并行 | 路由 top-k；fused_moe_triton 的分组矩阵乘；专家并行的 token 分发与收集；EPLB 的专家负载统计与重排；两批重叠 |
| 35 | PD 分离：KV 传输与两类调度 | 为什么把 prefill 和 decode 拆到不同实例；PrefillBootstrapQueue、DecodePreallocQueue 与 DecodeTransferQueue；mooncake、nixl 传输后端；失败与重试 |
| 36 | sgl-router：负载均衡与缓存感知路由 | Rust 实现的路由层；round robin、power of two、cache_aware 等策略；KV 事件与前缀索引；PD 模式下的配对与健康检查 |
| 37 | 可观测性：指标、追踪与性能剖析 | metrics_collector 暴露的 Prometheus 指标；每个请求的时间戳；trace 与 profiler；从指标判断瓶颈 |
| 38 | 用真实流量验证推理系统 | 负载构造；TTFT、TPOT、吞吐与失败率；过载时各组件的表现；全书读码图 |

## 三、覆盖表：子系统、章节与主要源码

路径相对于 `python/sglang/srt/`，另有说明的除外。

| 子系统 | 章 | 主要源码 |
| --- | --- | --- |
| HTTP 入口、OpenAI/Anthropic/Ollama 兼容接口 | 1、6 | `entrypoints/http_server.py`、`entrypoints/openai/`、`entrypoints/anthropic/`、`entrypoints/ollama/` |
| 分词与请求管理 | 3、5 | `managers/tokenizer_manager.py`、`managers/io_struct.py` |
| 聊天模板 | 4 | `parser/template_manager.py`、`parser/conversation.py`、`parser/jinja_template_utils.py` |
| 反分词与流式输出 | 6 | `managers/detokenizer_manager.py`、`managers/incremental_detokenize.py` |
| 模型类与基础层 | 7 | `models/qwen2.py`、`layers/linear.py`、`layers/vocab_parallel_embedding.py`、`layers/rotary_embedding/`、`layers/layernorm.py` |
| 注意力接口 | 8 | `layers/radix_attention.py`、`layers/attention/base_attn_backend.py` |
| 模型加载与权重格式 | 9 | `model_loader/loader.py`、`model_loader/weight_utils.py`、`model_loader/post_load.py`、`connector/` |
| 前向执行 | 10 | `model_executor/model_runner.py`、`model_executor/forward_batch_info.py`、`model_executor/forward_mode.py`、`managers/tp_worker.py`、`layers/logits_processor.py` |
| 采样、惩罚、logprob | 11 | `layers/sampler.py`、`sampling/sampling_params.py`、`sampling/sampling_batch_info.py`、`sampling/penaltylib/`、`sampling/custom_logit_processor.py`、`sampling/stop_regex.py` |
| KV 容量计算 | 12 | `mem_cache/allocation_sizing.py`、`mem_cache/capacity.py`、`model_executor/pool_configurator.py` |
| 调度主循环 | 13 | `managers/scheduler.py`、`managers/schedule_batch.py`、`managers/scheduler_components/` |
| 显存池与分配器 | 14 | `mem_cache/memory_pool.py`、`mem_cache/allocator/token.py`、`mem_cache/allocator/paged.py` |
| 前缀缓存与逐出 | 15 | `mem_cache/radix_cache.py`、`mem_cache/base_prefix_cache.py`、`mem_cache/evict_policy.py` |
| 调度策略、Chunked Prefill | 16 | `managers/schedule_policy.py`、`managers/prefill_delayer.py`、`managers/scheduler_components/dynamic_chunk_sizer.py`、`managers/scheduler_components/new_token_ratio_tracker.py` |
| 撤回、延迟、中止 | 17 | `managers/schedule_batch.py`（`ScheduleBatch.retract_decode`）、`managers/scheduler.py`、`managers/min_free_slots_delayer.py`、`managers/scheduler_components/request_retirer.py` |
| 重叠调度 | 18 | `managers/scheduler.py`（`event_loop_overlap`）、`managers/overlap_utils.py`、`managers/async_d2h_copy_worker.py` |
| 分层缓存 | 19 | `mem_cache/hicache_storage.py`、`mem_cache/memory_pool_host.py`、`mem_cache/pool_host/`、`managers/cache_controller.py` |
| 滑动窗口、线性注意力、统一缓存、稀疏注意力 | 20 | `mem_cache/swa_memory_pool.py`、`mem_cache/allocator/swa.py`、`mem_cache/allocator/mamba.py`、`mem_cache/unified_cache/`、`mem_cache/unified_radix_cache.py`、`mem_cache/sparsity/` |
| 注意力后端 | 21 | `layers/attention/flashinfer_backend.py`、`layers/attention/triton_backend.py` 及同目录其他后端 |
| CUDA Graph、torch.compile | 22 | `model_executor/runner/`、`model_executor/runner_backend/`、`compilation/` |
| 约束解码 | 23 | `constrained/grammar_manager.py`、`constrained/xgrammar_backend.py`、`constrained/outlines_backend.py`、`constrained/llguidance_backend.py` |
| 工具调用、思考内容 | 24 | `function_call/function_call_parser.py`、`function_call/base_format_detector.py`、`parser/reasoning_parser.py`、`parser/harmony_parser.py` |
| 推测解码 | 25、26 | `speculative/eagle_worker_v2.py`、`speculative/eagle_info.py`、`speculative/spec_info.py`、`speculative/ngram_worker.py`、`speculative/standalone_worker_v2.py`、`speculative/adaptive_spec_params.py` |
| 并行采样、Beam Search、会话 | 27 | `beam_search/`、`session/` |
| 量化 | 28 | `layers/quantization/base_config.py`、`layers/quantization/fp8.py`、`layers/quantization/awq/`、`layers/quantization/compressed_tensors/`、`mem_cache/kv_cache_dtype.py` |
| LoRA | 29 | `lora/lora_manager.py`、`lora/lora_registry.py`、`lora/mem_pool.py`、`lora/backend/` |
| 多模态 | 30 | `multimodal/processors/`、`managers/mm_utils.py`、`multimodal/mrope_rope_index.py`、`mem_cache/multimodal_cache.py` |
| 离线引擎、权重更新、非生成接口 | 31 | `entrypoints/engine.py`、`managers/scheduler_components/weight_updater.py`、`weight_sync/`、`entrypoints/openai/serving_embedding.py`、`entrypoints/openai/serving_rerank.py` |
| 张量并行与通信 | 32 | `distributed/parallel_state.py`、`distributed/communication_op.py`、`distributed/device_communicators/` |
| 流水线并行、数据并行、DP Attention | 33 | `managers/scheduler_pp_mixin.py`、`managers/data_parallel_controller.py`、`layers/dp_attention.py` |
| MoE、专家并行、EPLB | 34 | `layers/moe/topk.py`、`layers/moe/fused_moe_triton/`、`layers/moe/ep_moe/`、`layers/moe/moe_runner/`、`eplb/`、`batch_overlap/` |
| PD 分离 | 35 | `disaggregation/prefill.py`、`disaggregation/decode.py`、`disaggregation/mooncake/`、`disaggregation/nixl/` |
| 路由 | 36 | 仓库根目录 `sgl-router/src/policies/`、`managers/scheduler_components/kv_events_publisher.py` |
| 指标、追踪、剖析 | 37 | `observability/metrics_collector.py`、`observability/req_time_stats.py`、`observability/trace.py`、`managers/scheduler_components/profiler_manager.py` |
| 压测与验证 | 38 | `python/sglang/benchmark/`、仓库根目录 `benchmark/` |

**不单独成章的部分及原因：**

- `hardware_backend/`、`mindspore_runner.py` 等非 NVIDIA 平台适配：全书以 Linux + NVIDIA GPU 为环境，这些代码实现的是同一组接口，相关章节点到为止。
- `dllm/`（扩散式语言模型）、`sampling/watermarking/`：不属于自回归推理的主路径，用户面窄。
- `python/sglang/lang/` 前端语言：官方已标为弃用（`python/sglang/README.md`）。
- 各模型专用的缓存池、解析器和处理器（如 DeepSeek V4、Kimi 系列）：按通用机制讲一种，其余在对应章节说明差异。
- `rust/` 下的 Rust 服务端组件：v1.0.0 的推理主路径在 Python，路由层 `sgl-router` 在第 36 章讲。

## 四、开篇方式

第 1 章不用虚构的业务场景开头，直接从 SGLang 本身讲起：先说明它是什么、读者需要什么背景、读完能得到什么；然后用 `sglang serve` 启动一个服务，用 `curl` 向 `/generate` 发一个请求，看返回的 `text`、`output_ids` 和 `meta_info`；再从“为什么推理要做成常驻服务、共享 GPU 带来哪些问题”引出三个进程和一条请求的往返；最后给出全书路线。第 2 至 4 章沿用这条请求（“法国的首都是”）作为贯穿例子，不再借助应用场景。
