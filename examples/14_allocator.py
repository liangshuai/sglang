"""第 14 章的推演：逐 token 分配与按页分配，处理同一串请求。

分配与归还的顺序照搬 SGLang v1.0.0：
- python/sglang/srt/mem_cache/allocator/token.py 的 TokenToKVPoolAllocator；
- python/sglang/srt/mem_cache/allocator/paged.py 的 PagedTokenToKVPoolAllocator
  （alloc_extend_naive 与 alloc_decode_naive 的三段规则，need_sort 为假）；
- python/sglang/srt/mem_cache/memory_pool.py 的 ReqToTokenPool.alloc_rows。
张量换成了 Python 列表，不含前缀缓存。只用 Python 标准库。
"""
import argparse


class RowTable:
    def __init__(self, size):
        self.free = list(range(1, size + 1))       # 第 0 行留给填充请求

    def alloc(self):
        return self.free.pop()                     # 从末尾取

    def release(self, row):
        self.free.append(row)


class TokenAllocator:
    page_size = 1

    def __init__(self, size):
        self.free_pages = list(range(1, size + 1))  # 0 号槽位留给填充 token

    def available(self):
        return len(self.free_pages)

    def extend(self, row, n):
        if n > len(self.free_pages):
            return None
        out, self.free_pages = self.free_pages[:n], self.free_pages[n:]
        return out

    def release(self, row):
        self.free_pages = self.free_pages + row     # 接到末尾


class PagedAllocator:
    def __init__(self, size, page_size):
        self.page_size = page_size
        self.free_pages = list(range(1, size // page_size + 1))  # 0 号页留给填充 token

    def available(self):
        return len(self.free_pages) * self.page_size

    def extend(self, row, n):
        ps, start, end = self.page_size, len(row), len(row) + n
        ceil = lambda x: (x + ps - 1) // ps
        need = ceil(end) - ceil(start)
        if need > len(self.free_pages):
            return None
        fill = min(end, ceil(start) * ps) - start   # 第一段：填满旧页剩下的位置
        out = [row[-1] + 1 + i for i in range(fill)]
        pages, self.free_pages = self.free_pages[:need], self.free_pages[need:]
        for page in pages:                          # 后两段：整页，以及最后不满的一页
            out += [page * ps + i for i in range(ps)]
        return out[:n]

    def release(self, row):
        self.free_pages = [s // self.page_size for s in row[::self.page_size]] + self.free_pages


def run(allocator):
    rows, table, index, log = {}, RowTable(3), {}, []
    for name, op, n in [("A", "预填充", 5), ("B", "预填充", 3), ("A", "解码", 1),
                        ("B", "解码", 1), ("B", "释放", 0), ("C", "预填充", 6)]:
        if op == "释放":
            allocator.release(rows.pop(name))
            table.release(index.pop(name))
            log.append((name, op, [], allocator.available()))
            continue
        if op == "预填充":
            index[name] = table.alloc()
        out = allocator.extend(rows.get(name, []), n)
        rows[name] = rows.get(name, []) + out
        log.append((name, op, out, allocator.available()))
    assert index == {"A": 3, "C": 2}               # C 用上了 B 还回来的行
    return rows, log


def report():
    for title, allocator in (("每页 1 个 token", TokenAllocator(16)), ("每页 4 个 token", PagedAllocator(16, 4))):
        rows, log = run(allocator)
        print(title)
        for name, op, out, left in log:
            print(f"  {name} {op} 得到 {out}，剩余 {left}")
        print("  各行：", rows, " 空闲：", allocator.free_pages)
    ps, cell = 64, 12_288
    print(f"Qwen3.5-0.8B 每页 {ps} 个 token：一页 {ps * cell // 1024} KiB，末页最多浪费 {(ps - 1) * cell // 1024} KiB")


def self_test():
    a = TokenAllocator(16)
    rows, _ = run(a)
    assert rows == {"A": [1, 2, 3, 4, 5, 9], "C": [11, 12, 13, 14, 15, 16]}, rows
    assert a.free_pages == [6, 7, 8, 10]
    b = PagedAllocator(16, 4)
    rows, _ = run(b)
    assert rows == {"A": [4, 5, 6, 7, 8, 9], "C": [12, 13, 14, 15, 16, 17]}, rows
    assert b.free_pages == []
    assert b.extend(rows["A"], 2) == [10, 11]       # 仍在旧页里
    assert b.extend(rows["A"], 3) is None           # 需要新页，没有了
    # 三段都出现：前缀 6，长到 19，每页 4。
    c = PagedAllocator(40, 4)
    row = c.extend([], 6)
    assert row == [4, 5, 6, 7, 8, 9]
    assert c.extend(row, 13) == [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
    # 分出去的页加空闲页等于总数，没有重复。
    for alloc in (TokenAllocator(16), PagedAllocator(16, 4)):
        rows, _ = run(alloc)
        used = {s // alloc.page_size for r in rows.values() for s in r}
        assert len(used) + len(alloc.free_pages) == 16 // alloc.page_size
        assert not used & set(alloc.free_pages)
    t = RowTable(3)
    assert [t.alloc(), t.alloc()] == [3, 2]
    assert 64 * 12_288 == 768 * 1024
    print("OK: token and paged allocation, release order and conservation checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        report()
