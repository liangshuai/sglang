# 从一条 Chat Completions 请求读懂 HTTP 入口

你在应用里加了一个聊天窗口。点击发送后，请求带着 `messages` 到了 `/v1/chat/completions`，几秒后页面开始出现文字。现在换个位置：如果这个端点是你自己部署的 SGLang，**按下发送键以后，服务端的哪一层先接手？模型真正收到的又是什么？**

这章不要求读者懂神经网络，也不要求装 GPU。我们先沿服务边界走一圈：**应用的消息 → API 接收的请求 → 引擎的生成请求 → 返回给应用的事件**。后面每章拆开其中一个箭头。

## 1. 同一个接口，背后不是同一个服务

一次最小的聊天请求，可以长这样。示例的模型名只是占位，连接真实服务时应换成它实际提供的模型 ID。

```json
{
  "model": "example-model",
  "messages": [
    {"role": "system", "content": "只回答一句话。"},
    {"role": "user", "content": "海水为什么是咸的？"}
  ],
  "stream": true
}
```

`model` 指定要请求的模型，`messages` 是应用用角色组织的输入，`stream` 表示希望边接收边处理结果。这里的 JSON 约定也叫**接口协议**：双方同意怎样传数据，并不要求双方用同样的语言实现，也不决定后端在哪台机器上计算。

把同一个客户端指向 SGLang，不是让 SGLang 向 OpenAI 转发请求。本书的主线是：**SGLang 的 Python HTTP 服务接收兼容请求，调用它自己的推理引擎，为已部署模型生成结果。** 兼容也不意味着所有模型、参数和边界行为都与另一家服务一样。本章不走独立的 Rust 前端、网关、多模态或工具调用分支。

第一次看源码，先把三个名词分开：

| 名词 | 这本书里的含义 | 对应的问题 |
| --- | --- | --- |
| 模型 | 一套已经学到的数值及使用这些数值计算的规则 | 给定目前的输入，接下来哪些符号更合适？ |
| 推理 | 使用现有模型做计算和生成，不在本次请求里训练模型 | 如何从输入得到输出？ |
| 推理框架 | 承接请求、安排计算和内存、回传结果的系统 | 多个请求怎样共用一台机器，还能正确返回给各自客户端？ |

把推理框架当成 Web 服务来读，比从 GPU 文件夹开始轻松。先看输入和输出，再看内部工作如何排队。

## 2. 找到入口：这里没有运行模型

打开 [HTTP 路由：`openai_v1_chat_completions`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/entrypoints/http_server.py#L1873-L1882)。Python 里，函数上面以 `@` 开头的那行是装饰器；在这里用来把函数登记到某个 HTTP 路径。它类似 Express 用 `router.post('/v1/chat/completions', handler)` 登记处理函数。

入口接到两份东西：

- `request` 是解析成 [`ChatCompletionRequest`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/entrypoints/openai/protocol.py#L976-L1015) 的业务数据。
- `raw_request` 是 HTTP 上下文。它不是第二份消息列表；服务可用它读取请求头或处理连接相关的行为。

路由把请求转给应用状态上注册的 `openai_serving_chat.handle_request`。接着看 [`OpenAIServingBase.handle_request`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/entrypoints/openai/serving_base.py#L80-L120)：它先校验，再转换成内部请求，然后根据 `stream` 选择响应路径。**路由负责接请求，协议适配器负责翻译，两者都不是执行矩阵运算的 GPU 代码。**

## 3. 为什么要有第二种请求对象

打开 [聊天请求的内部转换](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/entrypoints/openai/serving_chat.py#L1270-L1316)。先读函数里这三个动作，不需要理解它的每个参数：

1. 调用 `_process_messages` 处理消息。模型不是直接读取这份带 `role` 的 JSON；格式化规则会把角色和内容排成它训练时熟悉的输入形状。这个规则叫**聊天模板**，有不同模型自己的实现和特例，第 4 章展开。
2. 形成 `sampling_params`。它描述部分生成规则，例如选择下一个符号时有多随机、什么时候停止。第 8 章会从几项手算数字解释。
3. 组装 [`GenerateReqInput`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/io_struct.py#L219-L265)。内部入口可以接收文本或已经得到的编号等输入；不要把所有路径都简化成“先是字符串、一定到了管理器才切分”。

那些编号是什么？一个 **token** 是模型处理的离散单位，可能对应一个字、词的一部分、标点或特殊标记；**token ID** 是对应编号。把文字转换为编号的过程是分词。真实的切分依模型使用的分词器而定，不能根据中文字数或浏览器字符串长度猜测。下一章先用自造编号解释生成为什么是一步接一步的。

现在可以给调用链画一条只含本章内容的线：

![请求从客户端经 Python 路由和聊天协议适配层进入引擎；生成结果经适配层包装后返回客户端](assets/figures/01-request-path.svg "图 5.1 · 请求与响应的责任边界")
*图 5.1　绿线是请求，橙线是返回结果；图中省略引擎内部的调度和执行。*

这是一张责任图，不是完整调用栈。例如转换是在选择响应路径之前发生的；底层管理器之后还有队列和执行部件，不是“一个函数调 GPU”那么简单。

## 4. 流式返回的是事件，不是 token 数组

在同一份 [`serving_chat.py` 的流式处理](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/entrypoints/openai/serving_chat.py#L2383-L2403) 中，响应类型是 `text/event-stream`。生成结果由 [`generate_request` 迭代取得](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/entrypoints/openai/serving_chat.py#L2482-L2504)。默认兼容流的代码末尾有 [`data: [DONE]`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/entrypoints/openai/serving_chat.py#L2820-L2829)；非流式则组装一份 [完整响应](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/entrypoints/openai/serving_chat.py#L2844-L2874)。

SSE（Server-Sent Events）是一种在 HTTP 响应体里分隔事件的文本格式。下面只保留示例事件的关键字段；空行结束一个事件。工作中用 `fetch` 或 SDK 读这个 POST 的响应，并不是要求用浏览器只支持 GET 的 `EventSource` 接口来发聊天请求。

```text
data: {"choices":[{"delta":{"role":"assistant"}}]}

data: {"choices":[{"delta":{"content":"海水含有溶解的盐。"}}]}

data: {"choices":[{"delta":{},"finish_reason":"stop"}]}

data: [DONE]

```

三种边界要分清：**模型的 token、应用收到的 SSE 事件、客户端一次读到的网络字节**。一个事件可能只告诉你角色或结束原因；一个 UTF-8 字符甚至可能跨两次字节读取。因此不能把事件数当成模型生成的 token 数，也不能把某一次 `read()` 直接当 JSON。

![同一段输出的三种边界：模型 token、SSE 事件和网络字节段；汉字海的三个 UTF-8 字节可能分两次读到](assets/figures/01-stream-boundaries.svg "图 5.2 · 流式输出的三种边界")
*图 5.2　中层沿用上面的 SSE 示例，省略最后的 `[DONE]`；编号只作示意，不是实际分词结果。*

## 5. 动手：零模型、零 GPU，复现客户端看到的东西

从[实验源码](https://github.com/liangshuai/sglang/blob/main/examples/01_stream.py)所在的书稿目录运行：

```sh
python3 examples/01_stream.py --self-test
python3 examples/01_stream.py
```

第一条命令在内存里把同一条流切成不同长度的字节段，包含中文字符被切开的情况；预期每种切法都恢复出同一句话，并检查缺少结束标记时不会当成成功。第二条命令会打印这条 SSE 流的原文。它是**协议实验**，不调用 SGLang，也不能用来测推理速度。

**检验理解：**两个 SDK 回调各给你一段文本，是否说明 GPU 只生成了两个 token？不能。回调分段是客户端的可见协议行为，分词才定义 token 的数量。若中途连接断开，用户看见一段话，也不能仅凭“收到过文字”认定请求正常结束。

下一章补齐阅读模型源码需要的数学语言：向量、张量与矩阵乘法。
