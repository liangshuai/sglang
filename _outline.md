### [第 1 部]{.part-number} 从外面看一条请求 {.unnumbered .outline-part}

::: {.outline}
1. [认识 SGLang：从大模型推理到第一个请求](chapters/01.md)  
   <small>大模型、权重与推理；推理为何需要专门的系统；SGLang 的由来；安装与第一个请求；三个进程与一条请求的往返；总体结构图与源码目录</small>
2. [一次只写一个 token](chapters/02.md)  
   <small>logits、贪心选择与自回归生成；采样器取最大值；output_ids 的追加与三种停止原因</small>
3. [从字符串到 token ID](chapters/03.md)  
   <small>词表与 BPE 切分规则；长度为何按 token 计；TokenizerManager 的分词分支与两道长度检查</small>
4. [聊天模板：消息怎样变成一段输入](chapters/04.md)  
   <small>角色边界、特殊 token 与生成起点；不同模型的模板；SGLang 选用模板、渲染并在接口层分词</small>
5. [一条请求的完整旅程](chapters/05.md)  
   <small>按时间顺序串起入口路径：请求编号、内部请求对象、ZMQ 管道、ReqState 与唤醒、断连与中止、错误返回</small>
6. [OpenAI 兼容接口与流式输出](chapters/06.md)  
   <small>Chat Completions 的协议适配；SSE 事件；增量反分词；token、事件与字节三种边界</small>
:::

### [第 2 部]{.part-number} 模型怎样在 SGLang 里执行 {.unnumbered .outline-part}

::: {.outline}
7. [顺读一个模型类：Qwen3.5 的前向](chapters/07.md)  
   <small>models/qwen3_5.py 自上而下：多模态外壳与文本主干；线性注意力层与全注意力层的排列；词嵌入、带门的全注意力与部分旋转位置编码、Gated DeltaNet 的投影与固定大小的状态、MLP、GemmaRMSNorm 与残差边界；共享权重的输出层</small>
8. [RadixAttention：注意力怎样读写 KV](chapters/08.md)  
   <small>Q/K/V、缩放、softmax 与因果遮罩；layers/radix_attention.py 把计算交给后端，后端先把 K、V 写进显存池再按请求读回；AttentionBackend 的 init_forward_metadata、forward_extend、forward_decode 接口；逐块 softmax</small>
9. [模型加载：从权重文件到 GPU 参数](chapters/09.md)  
   <small>DefaultModelLoader 怎样被选中；先在 GPU 上建空模型，再找 safetensors 文件、逐个读出张量；模型类的 load_weights 改写名字，合并投影的 weight_loader 按 shard_id 写进对应行段；加载后的处理与其他加载格式</small>
10. [ModelRunner 与 ForwardBatch](chapters/10.md)  
   <small>调度侧的 ScheduleBatch 怎样变成执行侧的 ForwardBatch：编号、位置与槽位首尾相接；预填充与解码两轮的字段；ForwardMode；ModelRunner 怎样选执行器，EagerRunner 怎样调用模型；LogitsProcessor 只取需要的行；新编号怎样回到请求</small>
11. [采样、惩罚与 logprob](chapters/11.md)  
   <small>温度、top-k、top-p、min-p 的数学与实现；SamplingBatchInfo 怎样把一批请求的参数变成张量；penaltylib 的频率、存在、重复惩罚与 min_new_tokens；自定义 logits 处理器、停止正则与 logprob 的返回</small>
:::

### [第 3 部]{.part-number} 调度与显存 {.unnumbered .outline-part}

::: {.outline}
12. [Prefill、Decode 与 KV Cache](chapters/12.md)  
   <small>重复计算如何消失；extend 与 decode 两种前向；按层、头数、头维和精度计算每个 token 的 KV 字节数；启动时怎样决定 KV 池的容量</small>
13. [调度主循环](chapters/13.md)  
   <small>event_loop_normal 逐段：收请求、组批、执行、处理结果；Req 与 ScheduleBatch 的生命周期；running_batch 的合并与过滤；完成、流式输出与资源回收；循环的不变量</small>
14. [KV 显存池与分配器](chapters/14.md)  
   <small>ReqToTokenPool 与 TokenToKVPool 的两级映射；TokenToKVPoolAllocator 与 PagedTokenToKVPoolAllocator 的空闲链表；page_size 的取舍；分配失败时的路径</small>
15. [Radix Cache：前缀树、锁与逐出](chapters/15.md)  
   <small>RadixKey、TreeNode 与 match_prefix；节点分裂；inc_lock_ref/dec_lock_ref 保护正在使用的前缀；cache_finished_req 与 cache_unfinished_req；evict_policy 的 LRU、LFU 等策略；页对齐</small>
16. [准入与调度策略：PrefillAdder 与 Chunked Prefill](chapters/16.md)  
   <small>schedule_policy 的 LPM、DFS_WEIGHT、FCFS、LOF；PrefillAdder 怎样按显存和 token 预算决定一批收谁；new_token_ratio 的估计；长 prompt 分块与 chunked_req；动态分块与 prefill 延迟</small>
17. [显存不够时：撤回、延迟与中止](chapters/17.md)  
   <small>decode 途中显存耗尽时 retract_decode 怎样挑请求退回队列；new_token_ratio 的回调；最小空闲槽位延迟；超长、超时与客户端断连的中止路径</small>
18. [重叠调度：CPU 与 GPU 同时工作](chapters/18.md)  
   <small>event_loop_overlap 与 FutureMap：本轮的 token 还没算出就安排下一轮；异步拷回；重叠成立的条件与关闭它的情形</small>
19. [分层缓存 HiCache](chapters/19.md)  
   <small>GPU、主机内存与外部存储三层；memory_pool_host 与 cache_controller 的写回、预取；命中主机层时怎样换回 GPU；存储后端接口</small>
20. [混合架构的缓存：滑动窗口、线性注意力与统一缓存](chapters/20.md)  
   <small>SWA 只保留最近窗口的 KV；Mamba 类层保存的是状态而非逐 token KV；swa/mamba 分配器、HybridReqToTokenPool 与 unified_cache 怎样让一棵前缀树管理几种缓存</small>
:::

### [第 4 部]{.part-number} GPU 执行 {.unnumbered .outline-part}

::: {.outline}
21. [注意力后端](chapters/21.md)  
   <small>FlashInfer、FlashAttention、Triton、FlashMLA 等后端在同一接口下的差异；页表与 kv_indices 的构造；MLA 的压缩 KV；怎样选择后端</small>
22. [CUDA Graph 与 torch.compile](chapters/22.md)  
   <small>为什么小批 decode 受 CPU 启动开销限制；DecodeCudaGraphRunner 的 capture 与 replay、批大小分档与填充；full、breakable、piecewise 三种图后端；compilation/ 的分段编译</small>
:::

### [第 5 部]{.part-number} 控制输出与加速生成 {.unnumbered .outline-part}

::: {.outline}
23. [结构化输出：语法约束解码](chapters/23.md)  
   <small>JSON Schema、正则与 EBNF 怎样编译成 token 级的有限状态；GrammarManager 的异步编译；xgrammar、outlines、llguidance 后端；词表掩码在采样前的应用；与思考内容并存</small>
24. [工具调用与思考内容解析](chapters/24.md)  
   <small>FunctionCallParser 与各模型的 detector；流式解析时的缓冲与边界；ReasoningParser 切分思考内容；harmony 格式</small>
25. [推测解码（一）：EAGLE](chapters/25.md)  
   <small>draft 与 verify 的分工；EAGLEWorkerV2 与 EagleDraftWorker；候选树、接受长度与 KV 的回收；draft 侧的 CUDA Graph；何时能省时间</small>
26. [推测解码（二）：N-gram、Standalone 与自适应](chapters/26.md)  
   <small>NGRAMWorker 从已有文本找候选；独立小模型作 draft；按接受率动态调整步数；推测解码与约束解码、采样的配合</small>
27. [一次请求多条输出：并行采样、Beam Search 与会话](chapters/27.md)  
   <small>n>1 怎样共享 prompt 的 KV；beam_search/ 的分支、打分与裁剪；session/ 的多轮续写</small>
:::

### [第 6 部]{.part-number} 扩展能力 {.unnumbered .outline-part}

::: {.outline}
28. [量化：权重、激活与 KV Cache](chapters/28.md)  
   <small>位宽与精度；QuantizationConfig 与 QuantizeMethod 怎样接管线性层；FP8、AWQ、GPTQ、compressed-tensors；KV Cache 的低精度存储</small>
29. [LoRA：多适配器同批服务](chapters/29.md)  
   <small>LoRAManager 与 lora_registry；适配器显存池与换入换出；一批里不同请求用不同适配器时的分段矩阵乘</small>
30. [多模态：图像怎样进入模型](chapters/30.md)  
   <small>处理器把图像和视频变成占位 token 与特征；mm_utils 在嵌入层替换占位；多模态位置编码；编码结果缓存</small>
31. [Engine API、权重更新与非生成接口](chapters/31.md)  
   <small>entrypoints/engine.py 的离线引擎；在线更新权重与刷新缓存（强化学习训练的用法）；embedding、rerank 与打分接口</small>
:::

### [第 7 部]{.part-number} 分布式与生产 {.unnumbered .outline-part}

::: {.outline}
32. [张量并行与集合通信](chapters/32.md)  
   <small>parallel_state 的进程组；列并行与行并行线性层、词表并行；all-reduce 的位置与 custom all-reduce；TP 对 KV 池容量的影响</small>
33. [流水线并行、数据并行与 DP Attention](chapters/33.md)  
   <small>SchedulerPPMixin 的微批流水；DataParallelController 的负载均衡；DP Attention：注意力按数据并行、MLP 按张量并行</small>
34. [MoE 与专家并行](chapters/34.md)  
   <small>路由 top-k；fused_moe_triton 的分组矩阵乘；专家并行的 token 分发与收集；EPLB 的专家负载统计与重排；两批重叠</small>
35. [PD 分离：KV 传输与两类调度](chapters/35.md)  
   <small>为什么把 prefill 和 decode 拆到不同实例；PrefillBootstrapQueue、DecodePreallocQueue 与 DecodeTransferQueue；mooncake、nixl 传输后端；失败与重试</small>
36. [sgl-router：负载均衡与缓存感知路由](chapters/36.md)  
   <small>Rust 实现的路由层；round robin、power of two、cache_aware 等策略；KV 事件与前缀索引；PD 模式下的配对与健康检查；路由、PD 分离与多卡的部署图</small>
37. [可观测性：指标、追踪与性能剖析](chapters/37.md)  
   <small>metrics_collector 暴露的 Prometheus 指标；每个请求的时间戳；trace 与 profiler；从指标判断瓶颈</small>
38. [用真实流量验证推理系统](chapters/38.md)  
   <small>负载构造；TTFT、TPOT、吞吐与失败率；过载时各组件的表现；全书读码图</small>
:::
