"""全系统唯一的中文分词器。三套各自一套的日子到此为止。

为什么要统一：同一条记忆在三个库里被切成不同的样子 ——
  · group_memory_store._tokens：jieba（**载她的专属词典 persona_dict.txt**）+ 停用词 + 汉字二元组
  · persona_store.tokenize：jieba 但**没载词典、没停用词**
  · knowledge_base._tok：只有二元组、**根本没有 jieba**（注释却写着「跟群记忆一致」）
后果就是「存了但搜不到」：专名「提弗洛斯」在 persona 库里被切成通用词，
在知识库里只能靠二元组碰运气；同一句话在不同库得分不同，排序互相打脸。

分词口径沿用群库那份（它有实测数据：二元组+词级混合 R@1 82.5%，
纯 jieba 75.0%，纯二元组 80.0%），其他两库向它对齐，而不是反过来。
"""
import os
import re

_JIEBA = {"tried": False, "mod": None}
_STOPWORDS = None

_CJK_RE = re.compile(r"[一-龥]+")
_LATIN_RE = re.compile(r"[A-Za-z0-9]{2,}")
_WORD_CHAR_RE = re.compile(r"[\w一-龥]", re.UNICODE)
_ASCII1_RE = re.compile(r"[A-Za-z0-9]")


def _here():
    return os.path.dirname(os.path.abspath(__file__))


def jieba_mod():
    """惰性加载 jieba 并载入她的专属词典；缺库就返回 None，上层自动退回二元组。"""
    if not _JIEBA["tried"]:
        _JIEBA["tried"] = True
        try:
            import jieba as _j
            path_ = os.path.join(_here(), "persona_dict.txt")
            if os.path.isfile(path_):
                try:
                    # 传文件对象而不是路径：jieba 自己 open 完不关，
                    # 每次进程启动都会留一个 ResourceWarning 的句柄泄漏
                    with open(path_, encoding="utf-8") as fh:
                        _j.load_userdict(fh)
                except Exception:
                    pass
            _JIEBA["mod"] = _j
        except Exception:
            _JIEBA["mod"] = None
    return _JIEBA["mod"]


def stopwords():
    global _STOPWORDS
    if _STOPWORDS is not None:
        return _STOPWORDS
    path_ = os.path.join(_here(), "hit_stopwords.txt")
    words = set()
    try:
        with open(path_, encoding="utf-8") as f:
            for line in f:
                w = line.strip()
                if w and not w.startswith("#"):
                    words.add(w)
    except Exception:
        pass
    _STOPWORDS = words
    return words


# 分词结果缓存：一轮里同一个查询串会被多个库反复切词（群事实/知识库/人格/去重
# 各切一遍），而 jieba.cut 是这段预处理里唯一明显的 CPU 成本。按原串缓存，
# 命中就跳过切词；返回副本，避免调用方就地改动污染缓存。
_TOK_CACHE = {}
_TOK_CNT_CACHE = {}
_CW_CACHE = {}
_CACHE_MAX = 4096


def token_counts(text):
    """与 tokens(text) 完全同口径的词频字典 {token: tf}，供 BM25 TF 饱和与长度归一化使用。"""
    t = str(text or "")
    if not t:
        return {}
    cached = _TOK_CNT_CACHE.get(t)
    if cached is not None:
        return dict(cached)
    stop = stopwords()
    counts = {}

    jb = jieba_mod()
    if jb is not None:
        for w in jb.cut(t):
            w = str(w).strip()
            if not w or w in stop:
                continue
            if not _WORD_CHAR_RE.search(w):
                continue
            if len(w) == 1 and not _ASCII1_RE.match(w):
                continue
            tok = w if _ASCII1_RE.match(w) else w.lower()
            counts[tok] = counts.get(tok, 0) + 1

    for seg in _CJK_RE.findall(t):
        if len(seg) == 1:
            counts[seg] = counts.get(seg, 0) + 1
        for k in range(len(seg) - 1):
            bg = seg[k:k + 2]
            if bg not in stop:
                counts[bg] = counts.get(bg, 0) + 1

    for w in _LATIN_RE.findall(t):
        lw = w.lower()
        if lw not in stop:
            counts[lw] = counts.get(lw, 0) + 1

    if len(_TOK_CNT_CACHE) > _CACHE_MAX:
        _TOK_CNT_CACHE.clear()
    _TOK_CNT_CACHE[t] = counts
    return dict(counts)


def tokens(text):
    """jieba 词 + 汉字二元组 + 英数整词，去停用词。

    单字一律丢（除非是字母/数字）—— 单字在中文里基本是虚词，
    留着只会让「的/了/是」这种高频字把分数摊平。
    """
    t = str(text or "")
    if not t:
        return set()
    cached = _TOK_CACHE.get(t)
    if cached is not None:
        return set(cached)
    stop = stopwords()
    out = set()

    jb = jieba_mod()
    if jb is not None:
        for w in jb.cut(t):
            w = str(w).strip()
            if not w or w in stop:
                continue
            if not _WORD_CHAR_RE.search(w):
                continue
            if len(w) == 1 and not _ASCII1_RE.match(w):
                continue
            out.add(w if _ASCII1_RE.match(w) else w.lower())

    for seg in _CJK_RE.findall(t):
        if len(seg) == 1:
            out.add(seg)
        for k in range(len(seg) - 1):
            bg = seg[k:k + 2]
            if bg not in stop:
                out.add(bg)

    for w in _LATIN_RE.findall(t):
        if w.lower() not in stop:
            out.add(w.lower())
    if len(_TOK_CACHE) > _CACHE_MAX:
        _TOK_CACHE.clear()
    _TOK_CACHE[t] = out
    return set(out)


def content_words(text):
    """只取「实词」：词级 + 英数，不含二元组。

    给写入端存 aliases 用 —— 别名要的是用户原话里真正的名词，
    二元组当别名会把「今天」「我们」这类也存进去。
    """
    t = str(text or "")
    if not t:
        return []
    cached = _CW_CACHE.get(t)
    if cached is not None:
        return list(cached)
    stop = stopwords()
    out = []
    jb = jieba_mod()
    if jb is not None:
        for w in jb.cut(t):
            w = str(w).strip()
            if len(w) < 2 or w in stop:
                continue
            if not _WORD_CHAR_RE.search(w):
                continue
            lw = w.lower()
            if lw not in out:
                out.append(lw)
    for w in _LATIN_RE.findall(t):
        lw = w.lower()
        if lw not in stop and lw not in out:
            out.append(lw)
    res = out[:8]
    if len(_CW_CACHE) > _CACHE_MAX:
        _CW_CACHE.clear()
    _CW_CACHE[t] = res
    return list(res)


def overlap(a, b):
    """两个词集的交集大小（打分函数们统一用它，别再各自写一遍）。"""
    if not a or not b:
        return 0
    return len(a & b)


# ── 查询去壳与核心主题聚焦（向量路与词法路共用同一口径） ──────────────

_QUERY_META_PREFIX_RE = re.compile(
    r"^(?:(?:那|那么|然后|顺便|另外|请问|话说|对了|哎呀?|诶呀?|嗯|你|我|咱俩|咱们)[，,、\s]*)*"
    r"(?:还?记(?:不记)?得|记不?清|还?有印象|能不能?想起(?:来)?|知不知道|考(?:考)?你(?:一下)?|问你(?:一下|个事)?)"
    r"(?:(?:我|你|咱俩|咱们|他|她)[，,、\s]*)?"
)
_QUERY_META_FILLER_RE = re.compile(
    r"(?:前段时间|前一阵子?|前几天|那阵子?|早先|早前|之前|以前|上次|上回|那回|那次|让你|叫你|麻烦你)"
)
_QUERY_INTERROGATIVE_RE = re.compile(
    r"(?:哪一款|哪款|哪一个|哪个|哪些|哪部|哪位|哪家|哪种|哪儿|哪里|什么|啥|那个|这个)"
)
_QUERY_TRAIL_RE = re.compile(r"[吗呢嘛呀啊吧啦咯？?！!。，,\s]+$")
_QUESTION_CUE_RE = re.compile(r"[吗呢嘛？?]|哪[个款部家位种]|什么|啥|是谁|几[个次岁点]")

# 高频提问外壳/泛化框架词（不作为核心实体主词，避免撞句式霸榜）
QUERY_FRAME_STOP_TERMS = frozenset({
    "那你", "你还", "还记", "记得", "记不", "不得", "得我", "得你", "我最", "你最",
    "咱俩", "咱们", "我们", "你们", "他们", "她们",
    "之前", "以前", "上次", "上回", "那回", "那次", "前段", "段时", "时间",
    "早先", "早前", "哪款", "哪个", "哪些", "哪部", "哪位", "哪家", "哪种",
    "什么", "那个", "这个", "一个", "一款", "一部", "一次", "一下", "一点",
    "特别", "非常", "真的", "最喜", "欢哪", "个电", "影吗", "游吗", "物吗",
    "略吗", "赌吗", "的哪", "的那", "我的", "你的", "让你", "叫你", "请问",
    "话说", "对了", "知道", "印象",
})

# 泛化态度/动作意图词：保留语义信号，但区分度权重低于核心主题实体词
QUERY_SOFT_INTENT_TERMS = frozenset({
    "喜欢", "最爱", "爱玩", "爱看", "想看", "想要", "想买", "想吃", "想去",
    "玩儿", "帮我", "送我", "打过", "看过", "聊过", "说过", "提过",
})

_EDGE_NOISE_LEAD = frozenset("的了着过吗呢呀啊吧个款台把那这")
_EDGE_NOISE_TAIL = frozenset("的了着过吗呢呀啊吧哪什啥")


def is_question_query(query):
    """判断用户输入是否为回忆/询问句式。"""
    return bool(_QUESTION_CUE_RE.search(str(query or "")))


def deframe_query(query):
    """去掉通用元回忆客套与时间外壳，保留语义主体；剥完过短则保留原句。"""
    s = str(query or "").strip()
    if not s:
        return ""
    s2 = _QUERY_META_PREFIX_RE.sub("", s)
    s2 = _QUERY_META_FILLER_RE.sub(" ", s2)
    s2 = _QUERY_TRAIL_RE.sub("", s2)
    s2 = re.sub(r"[，,、；;]+", " ", s2)
    s2 = re.sub(r"\s+", " ", s2).strip()
    return s2 if len(s2) >= 2 else s


def focus_query(query):
    """在去壳基础上进一步剥离泛化疑问指代词（哪款/哪个/那个/什么等），聚焦主题实体。"""
    s1 = deframe_query(query)
    if not s1:
        return ""
    s2 = _QUERY_INTERROGATIVE_RE.sub(" ", s1)
    s2 = re.sub(r"\s+", " ", s2).strip()
    return s2 if len(s2) >= 2 else s1


def _is_frame_noise_term(term):
    if term in QUERY_FRAME_STOP_TERMS:
        return True
    if len(term) == 2 and _CJK_RE.fullmatch(term):
        if term[0] in _EDGE_NOISE_LEAD or term[1] in _EDGE_NOISE_TAIL:
            return True
    return False


def query_terms_weighted(query):
    """返回 {term: weight}：核心实体词权重高（1.0~1.2），软意图词降权（0.55），外壳词剔除。

    若全部词都被剔除（极短口语），安全回退到原 tokens(query) 均权 1.0，绝不返回空集。
    """
    raw = str(query or "").strip()
    if not raw:
        return {}
    focused = focus_query(raw)
    toks = tokens(focused)
    stop = stopwords()
    weighted = {}
    for tok in toks:
        if not tok or tok in stop or _is_frame_noise_term(tok):
            continue
        if len(tok) == 1 and not _ASCII1_RE.match(tok):
            continue
        if _LATIN_RE.fullmatch(tok):
            weighted[tok] = 1.2
        elif tok in QUERY_SOFT_INTENT_TERMS:
            weighted[tok] = 0.55
        else:
            weighted[tok] = 1.0
    if weighted:
        return weighted
    # 安全兜底：回退原始分词
    return {tok: 1.0 for tok in tokens(raw)}


_GENERIC_NAMES = set("cli api http https www com cn qq dsh ai llm gpu cpu url json html app sdk mcp the and for you can how why is it in to of do that this model models 模型 项目 工具 服务 插件 接口 系统 软件".split())


def query_names(query):
    """Bound the number of literal probes independently of the 24 LIKE terms."""
    names = []
    for match in re.finditer(r"[a-z][a-z0-9_-]{1,39}|[「《“\x60]([^」》”\x60]{2,18})[」》”\x60]|反重力|清漪|深度求索|通义千问|豆包|文心一言|小米|华为|苹果", str(query).lower()):
        name = match[1] or match[0]
        if name not in _GENERIC_NAMES and name not in names:
            names.append(name)
    return sorted(names, key=lambda x: not x.isascii())[:2]


def display_terms(query):
    return list(dict.fromkeys(query_names(query) + query_core_terms(query, limit=24)))


def recovery_terms(query):
    if len(query.strip()) < 2:
        return []
    names = query_names(query)
    if names:
        return names
    return [t for t in query_core_terms(query, limit=24)
            if t not in _GENERIC_NAMES and not t.isascii() and t not in QUERY_SOFT_INTENT_TERMS
            and t not in {"那个", "怎么", "为什么", "不能", "能不", "能调", "今天", "现在", "继续", "刚才"}]


def recovery_match(text, terms):
    raw = str(text or "").lower()
    hits = [term for term in terms if term in raw]
    return bool(hits and (any(t.isascii() or len(t) >= 3 for t in hits) or
                          len(hits) >= min(2, len(terms))))


def query_core_terms(query, *, limit=16):
    """按核心度与词长降序返回去壳后的查询词列表（供 SQL 召回与 topic 查询使用）。"""
    weighted = query_terms_weighted(query)
    ranked = sorted(
        (t for t in weighted if len(t) >= 2),
        key=lambda t: (-weighted[t], -len(t), t),
    )
    if ranked:
        return ranked[: max(1, int(limit))]
    fallback = sorted(
        (t for t in tokens(query) if len(t) >= 2),
        key=lambda t: (-len(t), t),
    )
    return fallback[: max(1, int(limit))]


# ── 系统/宿主合成噪音前缀单一事实源（全模块共用，可通过 QINGYI_EXTRA_NOISE_PREFIXES 扩展） ──

SYNTHETIC_NOISE_PREFIXES = (
    "Time sampled while preparing",
    "<system-reminder>",
    "Current runtime context",
    "[model changed:",
    "[conversation so far]",
    "<goal_complete>",
    "A skill is a reusable set of task-specific instructions",
    "【自己醒的】",
    "【后台事实表巡检】",
    "【小脑刚瞄了一眼电脑屏幕】",
    "【状态判断",
    "（这台机器只把正文里",
    "(这台机器只把正文里",
    "[CURRENT REQUEST",
    "[SCHEDULE REMINDER BATCH]",
    "【定时提醒",
    "【闹钟提醒",
    "[ALARM",
    "[TIMER",
    "Scheduled task ",
    "Timer fired",
    "Agent ",
    "Background subagent ",
    "以下是共享人格与兴趣参考资料",
)

NOISE_RECEIPT_ONLY_RE = re.compile(
    r"^(?:[一二两三四五六七八九十\d]+条已发出（[^）]*）[。.\s]*)+$"
)

NOISE_CONTAINS_MARKERS = (
    "【小脑刚瞄了一眼电脑屏幕】",
    "【状态判断",
    "[CURRENT REQUEST",
    "这台机器只把正文里 [QQ]",
    "这台机器只把正文里[QQ]",
)

INTERNAL_EN_STATUS_RE = re.compile(
    r"\b(?:system|performed|optimally|hypothesis|verification|investigation|"
    r"reviewing|analysis|confirming|concluding|fallback|injected|plugin|"
    r"runtime|configuration|operational|discrepancy|context|instruction|"
    r"parameter|latency|timeout|protocol|code\s+section|log\s+indicates|"
    r"missing\s+chat\s+logs)\b",
    re.IGNORECASE,
)

_EN_ASCII_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_EN_SENT_END_RE = re.compile(r"[.!?](?:\s+|$)")


def extra_noise_prefixes():
    """读取环境变量 QINGYI_EXTRA_NOISE_PREFIXES（逗号/分号/换行分隔）追加自定义噪音前缀。"""
    raw = str(os.getenv("QINGYI_EXTRA_NOISE_PREFIXES") or "").strip()
    if not raw:
        return ()
    return tuple(p.strip() for p in re.split(r"[\r\n,;]+", raw) if p.strip())


def is_synthetic_noise_text(text):
    """统一判断文本是否为宿主遥测/提醒/调度/子代理回报等系统噪音。"""
    s = str(text or "").strip()
    if not s:
        return True
    if any(s.startswith(prefix) for prefix in SYNTHETIC_NOISE_PREFIXES):
        return True
    extras = extra_noise_prefixes()
    if extras and any(s.startswith(prefix) for prefix in extras):
        return True
    if NOISE_RECEIPT_ONLY_RE.match(s):
        return True
    if any(marker in s for marker in NOISE_CONTAINS_MARKERS):
        return True
    return False


def is_en_bridge_noise_filter_enabled():
    """可选开关 QINGYI_FILTER_EN_BRIDGE_NOISE（默认关闭 "0"），避免误杀正常英文对话。"""
    raw = str(os.getenv("QINGYI_FILTER_EN_BRIDGE_NOISE", "0")).strip().lower()
    return raw in ("1", "true", "on", "yes")


def is_en_bridge_noise_text(text):
    """仅当显式开启 QINGYI_FILTER_EN_BRIDGE_NOISE=1 时，按启发式拦截纯英文桥接状态摘要。"""
    if not is_en_bridge_noise_filter_enabled():
        return False
    s = str(text or "").strip()
    if not s or _CJK_RE.search(s):
        return False
    ascii_words = _EN_ASCII_WORD_RE.findall(s)
    if len(s) >= 40 and len(ascii_words) >= 6:
        if INTERNAL_EN_STATUS_RE.search(s):
            return True
        if len(_EN_SENT_END_RE.findall(s)) >= 2:
            return True
    return False


