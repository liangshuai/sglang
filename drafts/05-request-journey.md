# 一条请求的完整旅程

前四章分别从不同的角度看过同一条请求。第 1 章画出了它经过的三个进程；第 2 章看它在调度器里一轮一轮地生成；第 3 章看它的文字怎样变成编号；第 4 章看聊天消息怎样先排成一段文本。每一章只取了与本章主题有关的那一段，有些环节一笔带过，有些干脆没有提：请求的编号从哪里来，调度器怎样收下一条新请求，客户端中途断开时会发生什么，出错时错误信息怎样回到调用方。

这一章按时间顺序把整条路径走一遍，补上这些空白。仍以第 1 章那条非流式的 `/generate` 请求为例：`text` 是“法国的首都是”，`curl` 等待服务返回续写的结果。

![按时间顺序排列的八个阶段，左侧标出所在进程](assets/figures/05-request-journey.svg "图 5.1 · 一条请求的完整旅程")
*图 5.1　前三个阶段在主进程，中间三个在调度器进程，最后的回传经过反分词进程回到主进程。*

## 编号与登记

HTTP 层把请求交给 `TokenizerManager.generate_request` 后，第一件事是规范化请求对象。对单条请求，规范化时如果调用方没有给出 `rid`，就生成一个随机的十六进制字符串（[io_struct.py 第 642–643 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/io_struct.py#L642-L643)）：

```python
if self.rid is None:
    self.rid = uuid.uuid4().hex
```

`rid` 是这条请求在整个服务里的身份。主进程用它找到等待结果的那段代码，调度器用它标识队列里的请求，中止请求时也靠它指明目标。调用方可以自己指定 `rid`，比如为了把服务日志和自己的追踪系统对上，但这样做就要自己保证唯一。

接下来 `_init_req_state` 为请求登记状态（[tokenizer_manager.py 第 4147–4162 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tokenizer_manager.py#L4147-L4162)，省略了追踪相关的代码）：

```python
rids = set()
for rid, _, _ in items:
    if rid in self.rid_to_state or rid in rids:
        raise ValueError(f"Duplicate request ID detected: {rid}")
    rids.add(rid)

new_states = {}
for rid, sub_obj, bootstrap_room in items:
    time_stats = APIServerReqTimeStats(disagg_mode=self.disaggregation_mode)
    state = ReqState([], False, asyncio.Event(), sub_obj, time_stats)
    # ……
    new_states[rid] = state

self.rid_to_state.update(new_states)
```

`items` 是把单条请求和批量请求统一成的列表，单条请求时只有一项。如果某个 `rid` 已经在 `rid_to_state` 里，说明有一条同名的请求还没结束，新请求直接被拒绝。否则就创建一个 `ReqState`：空的输出列表，`finished` 为假，一个新的 `asyncio.Event`，以及请求对象本身。第 1 章说的“等待”，等的就是这个事件。

这里还有一个容易忽略的细节。第 1 章看到，结果是由 `handle_loop` 从反分词进程收回来的，可它是什么时候开始运行的？答案在 `generate_request` 的第一行 `self.auto_create_handle_loop()`（[第 2800–2809 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tokenizer_manager.py#L2800-L2809)）：

```python
def auto_create_handle_loop(self):
    if self.event_loop is not None:
        return
    loop = get_or_create_event_loop()
    self.asyncio_tasks.add(
        loop.create_task(print_exception_wrapper(self.handle_loop))
    )
    self.event_loop = loop
```

接收结果的循环是在第一条请求到来时才创建的，之后的请求发现 `event_loop` 已经存在，直接返回。这样做的原因是 TokenizerManager 在启动阶段创建，那时 HTTP 服务的事件循环可能还没有开始运行，接收循环必须挂在实际处理请求的那个事件循环上。

## 分词、校验与发送

登记完成后，请求进入第 3 章讲过的 `_tokenize_one_request`：有 `input_ids` 就直接用，否则分词；然后用 `_validate_one_request` 按 token 数检查长度。不合格的请求在这里抛出 `ValueError`，它会一路传回 HTTP 层，后面讲错误返回时再看。合格的请求被装进 `TokenizedGenerateReqInput`。

发送由 `_send_one_request` 完成（[第 1982–2012 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tokenizer_manager.py#L1982-L2012)）。它的前半部分为多模态数据做传输准备，对纯文字请求不起作用；真正的发送是最后几行：

```python
tokenized_obj.wrap_pickle_fields()
self._dispatch_to_scheduler(tokenized_obj)
self._mark_state_dispatched(tokenized_obj.rid)
```

`_dispatch_to_scheduler` 把对象写进通往调度器的 ZMQ 管道（[第 812–815 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tokenizer_manager.py#L812-L815)），写入时用 `sock_send` 序列化（[io_struct.py 第 3001–3006 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/io_struct.py#L3001-L3006)）：

```python
def sock_send(socket: zmq.Socket, obj: Any, flags: int = 0) -> None:
    if _USE_PICKLE_IPC:
        socket.send_pyobj(obj, flags=flags, protocol=pickle.HIGHEST_PROTOCOL)
        return

    socket.send(msgpack_encode(obj), flags=flags)
```

进程之间传的是序列化后的字节，默认用 Python 的 pickle（由环境变量 `SGLANG_USE_PICKLE_IPC` 控制，默认开启），也可以改用 msgpack。调度器收到后反序列化，得到一个内容相同的 `TokenizedGenerateReqInput` 对象。发送之后，`_mark_state_dispatched` 记下“这条请求已经交给调度器”，中止和清理时需要区分请求是否已经发出。

## 调度器收下请求

第 1 章看过调度器循环的第一步 `ingest_requests`。它从 ZMQ 管道里取消息的方式很关键（[request_receiver.py 第 149–156 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/scheduler_components/request_receiver.py#L149-L156)）：

```python
while True:
    try:
        if self.recv_limit_reached(len(recv_reqs)):
            break
        recv_req = sock_recv(self.recv_from_tokenizer, zmq.NOBLOCK)
    except zmq.ZMQError:
        break
    recv_reqs.append(recv_req)
```

`zmq.NOBLOCK` 表示不等待：管道里有消息就取，没有就立即抛出 `ZMQError`，循环随之结束。调度器每一轮都把这段时间里积攒的新请求一次取完（或者取到上限为止），然后马上去做本轮的计算。它绝不会因为暂时没有新请求而停在这里，否则正在生成中的请求就会被拖住。这和主进程用 `await` 等待结果形成对照：主进程里等待是常态，调度器里等待是浪费。

取到的消息交给 `process_input_requests`，由一张按类型分派的表决定每条消息由谁处理（[scheduler.py 第 1971–1981 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/scheduler.py#L1971-L1981)，节选）：

```python
self._request_dispatcher = TypeBasedDispatcher(
    [
        (TokenizedGenerateReqInput, self.handle_generate_request),
        (TokenizedEmbeddingReqInput, self.handle_embedding_request),
        # ……
        (AbortReq, self.abort_request),
        # ……
    ]
)
```

同一条管道上流过的不只是生成请求，还有中止请求、清空缓存、暂停服务等各种控制消息。`TypeBasedDispatcher` 按消息对象的类型找到处理函数，相当于一张路由表。我们的请求是 `TokenizedGenerateReqInput`，于是进入 `handle_generate_request`。

`handle_generate_request` 把消息转换成调度器内部的请求对象 `Req`（[第 3386–3390 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/scheduler.py#L3386-L3390)）。`TokenizedGenerateReqInput` 是两个进程之间的消息，只描述请求“是什么”；`Req` 则是调度器为这条请求维护的工作状态，第 2 章看到的 `output_ids`、`finished_reason` 都是它的字段，后面讲显存分配和前缀缓存时，它还会记录占用了哪些显存槽位、命中了多少缓存。

建好 `Req` 之后，调度器用第 3 章看过的 `validate_input_length` 做第二道长度检查，然后调用 `_add_request_to_queue`，把请求放进等待队列 `waiting_queue`（[第 3891–3913 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/scheduler.py#L3891-L3913)）。到这里，请求已经在调度器里有了位置，但还没有被计算。它什么时候被选中、和哪些请求组成一批，由循环的下一步 `get_next_batch_to_run` 决定，那是第 12 章的内容。

## 回程

请求被选中后，每一轮计算产生的新编号沿着第 1 章描述的路径返回：调度器发给反分词进程，反分词进程把编号转成文字发给主进程，`handle_loop` 收到后交给 `_handle_batch_output`，按 `rid` 找到 `ReqState`，追加输出并触发事件。

请求结束的那一轮有两处不同。一是输出里带有 `finished_reason`，`ReqState.finished` 被置为真；二是 `_handle_batch_output` 会把这个 `rid` 从 `rid_to_state` 里删除（[第 3137 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tokenizer_manager.py#L3137)）。删除之后，同一个 `rid` 可以被新请求再次使用；前面那条重复检查，防的正是两条同名请求同时在服务里的情况。等待中的代码被唤醒，看到 `finished` 为真，把最终结果交给 HTTP 层。

## 客户端断开

调用方不一定会等到结果。用户可能等得不耐烦关掉了页面，调用方的 HTTP 客户端也可能因为自己的超时设置而断开。如果服务对此一无所知，调度器会继续为这条请求计算，直到生成完毕，白白占用 GPU 和显存。所以服务必须发现断开，并且通知调度器停止。

对非流式请求，发现断开靠的是等待时的超时。第 1 章看过，等待写成了 `asyncio.wait_for(state.event.wait(), timeout=...)`，超时时间默认是 4 秒。超时并不意味着出错，只是给代码一个机会检查连接（[第 2261–2273 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tokenizer_manager.py#L2261-L2273)）：

```python
except asyncio.TimeoutError:
    if (
        request is not None
        and not obj.background
        and await request.is_disconnected()
    ):
        self.abort_request(obj.rid)
        raise ValueError(
            f"Request is disconnected from the client side (type 1). Abort request {obj.rid=}"
        )
    continue
```

如果客户端已经断开，就中止请求并抛出异常结束这段处理；否则 `continue`，回到循环开头继续等。请求在运行中时，循环末尾还有一处类似的检查，同样每隔一个超时周期查看一次连接。

流式请求的处理方式不同。第 1 章的 `/generate` 路由在流式分支里，给 `StreamingResponse` 挂了一个后台任务 `create_abort_task`（[http_server.py 第 1015 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/entrypoints/http_server.py#L1015)）。Starlette 在响应结束后运行这个任务，无论响应是正常发送完毕，还是因为客户端断开而中断（[tokenizer_manager.py 第 2787–2798 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tokenizer_manager.py#L2787-L2798)）：

```python
def create_abort_task(self, obj: GenerateReqInput):
    async def abort_request():
        await asyncio.sleep(2)
        rids = [obj.rid] if obj.is_single else obj.rid
        for rid in rids:
            if rid in self.rid_to_state:
                self.abort_request(rid)

    background_tasks = BackgroundTasks()
    background_tasks.add_task(abort_request)
    return background_tasks
```

任务先等 2 秒，再看这条请求是否还在 `rid_to_state` 里。正常结束的请求早已被删除，什么都不会发生；还在的，说明响应结束时生成尚未完成，也就是客户端提前走了，于是中止它。

两条路径最后都调用 `abort_request`（[第 2547–2566 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tokenizer_manager.py#L2547-L2566)）。它在 `ReqState` 上记下 `abort_sent`，避免重复发送，然后构造一个 `AbortReq(rid=rid)`，沿着发送请求的同一条管道交给调度器。

调度器的分派表把 `AbortReq` 交给它自己的 `abort_request`（[scheduler.py 第 6556–6579 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/scheduler.py#L6556-L6579)）。如果请求还在等待队列里，就从队列中移除；如果已经在运行的批次里，则调用 `req.request_finish(FINISH_ABORT())`。源码注释说明了为什么不直接把它从批次里拿掉：被标记结束的请求还会再跑一轮计算，这样就能沿用正常结束时的那套清理代码，释放它占用的显存。中止和正常结束走同一条收尾路径，比另写一套清理逻辑更不容易出错。

## 错误怎样回到调用方

请求可能在两个地方被判定为不合格，错误回传的方式也不同。

在主进程里发现的问题，比如第 3 章的输入超出上下文长度，以 `ValueError` 的形式抛出。异常沿调用栈传回 HTTP 层，`serve_generate_request` 捕获它，用 `_create_error_response` 构造响应（[http_server.py 第 2287–2291 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/entrypoints/http_server.py#L2287-L2291)）：

```python
def _create_error_response(e):
    return ORJSONResponse(
        {"error": {"message": str(e)}},
        status_code=getattr(e, "status_code", HTTPStatus.BAD_REQUEST),
    )
```

调用方收到一个状态码为 400 的 JSON，`message` 里是异常的文字。

在调度器里发现的问题，比如第 3 章的 `max_req_input_len` 检查失败，就不能抛异常了，因为调度器在另一个进程里，异常传不到 HTTP 层。调度器的做法是调用 `set_finish_with_abort`（[schedule_batch.py 第 1655–1671 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/schedule_batch.py#L1655-L1671)），把请求标记为以 `FINISH_ABORT` 结束，结束原因里带着错误信息和状态码 400。为了不在一个必然失败的请求上浪费计算，它还把输入替换成只有一个 token。然后请求照常进入队列，作为一条“已经结束”的请求走完正常的返回路径。

结果回到主进程后，等待中的代码检查结束原因，发现类型是 `abort` 且带有错误状态码，就交给 `_handle_abort_finish_reason` 处理（[tokenizer_manager.py 第 2183–2213 行](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/managers/tokenizer_manager.py#L2183-L2213)）。对非流式请求，它把错误信息重新包装成 `ValueError` 抛出（状态码不是 400 时则抛出带对应状态码的 `HTTPException`），接下来的事情就和主进程里发现的错误一样了。

这种设计把跨进程的错误变成了普通的数据：调度器不需要任何额外的错误通道，错误信息就装在结束原因里，沿着与正常结果相同的路径返回。到了主进程，再转换回异常，交给 HTTP 层统一处理。

到这里，`/generate` 这条路径上的每一个环节都已经交代清楚了。不过实际应用很少直接调用 `/generate`。它们大多使用 OpenAI 风格的 `/v1/chat/completions` 接口，并且希望文字边生成边显示。下一章看兼容接口在这条路径前后加了什么，以及流式输出是怎样一段一段送到客户端的。
