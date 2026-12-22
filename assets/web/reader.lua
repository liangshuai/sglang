-- 网页版的两处排版处理。不改书稿，PDF 和 EPUB 不受影响。
--
-- 1. 给源码摘录加一行出处（仓库内的文件路径）。出处取自紧挨在代码前面的那一段：
--    摘录规范要求先用一句话引出代码并给出源码链接，多处链接时最后一处就是摘录所在的文件。
--    只有一处链接时，出处可以点到对应行号。
-- 2. 公式后面的标点不落到下一行开头。
local BLOB = "^https://github%.com/sgl%-project/sglang/blob/%x+/([^#]+)#L"
local LANGS = { python = true, cpp = true }

local function source_links(block)
  local found = {}
  pandoc.walk_block(block, {
    Link = function(el)
      local path = el.target:match(BLOB)
      if path then found[#found + 1] = { path = path, url = el.target } end
    end,
  })
  return found
end

-- 省去共同的 python/sglang/ 前缀；窄屏上路径太长时，只在斜杠后面换行。
local function path_inlines(path)
  path = path:gsub("^python/sglang/", "")
  local out = pandoc.List()
  for part in path:gmatch("[^/]+/?") do
    if #out > 0 then out:insert(pandoc.RawInline("html", "<wbr>")) end
    out:insert(pandoc.Str(part))
  end
  return out
end

function Blocks(blocks)
  if not quarto.doc.is_format("html:js") then return nil end
  local out = pandoc.List()
  local prev = nil
  for _, block in ipairs(blocks) do
    local lang = block.t == "CodeBlock" and block.classes[1]
    if lang and LANGS[lang] and prev and (prev.t == "Para" or prev.t == "Plain") then
      local links = source_links(prev)
      local last = links[#links]
      if last then
        local label = path_inlines(last.path)
        if #links == 1 then label = { pandoc.Link(label, last.url) } end
        out:insert(pandoc.Div({ pandoc.Para(label), block }, pandoc.Attr("", { "source-listing" })))
      else
        out:insert(block)
      end
    else
      out:insert(block)
    end
    prev = block
  end
  return out
end

local CLOSING = { ["，"] = true, ["。"] = true, ["、"] = true, ["；"] = true, ["："] = true, ["）"] = true, ["”"] = true, ["？"] = true, ["！"] = true }

function Inlines(inlines)
  if not quarto.doc.is_format("html:js") then return nil end
  local out = pandoc.List()
  local i = 1
  while i <= #inlines do
    local el, after = inlines[i], inlines[i + 1]
    local mark = nil
    if el.t == "Math" and after and after.t == "Str" then
      mark = after.text:sub(1, (utf8.offset(after.text, 2) or #after.text + 1) - 1)
    end
    if mark and CLOSING[mark] then
      out:insert(pandoc.Span({ el, pandoc.Str(mark) }, pandoc.Attr("", { "nowrap" })))
      local rest = after.text:sub(#mark + 1)
      if rest ~= "" then out:insert(pandoc.Str(rest)) end
      i = i + 2
    else
      out:insert(el)
      i = i + 1
    end
  end
  return out
end
