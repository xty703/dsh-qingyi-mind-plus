"""Only replace unambiguous, single-valued configuration statements."""
import ipaddress
import re
from typing import NamedTuple


class StateSlot(NamedTuple):
    field: str
    subject: str
    value: ipaddress.IPv4Address | tuple[int, ...] | str
    previous: ipaddress.IPv4Address | tuple[int, ...] | None


_IP = re.compile(r"(?P<key>.+?)(?P<value>(?:\d{1,3}\.){3}\d{1,3})$")
_VERSION = re.compile(r"(?P<key>.+?)(?P<value>v?\d+(?:\.\d+){0,3})$")
_HOST = re.compile(r"vps|服务器|主机|server|host|节点|网关|router")
_TRANSITION = re.compile(
    r"(?:从|由|\b(?:(?:changed|updated|upgraded|moved) )?from\b)\s*"
    r"(?P<old>v?\d+(?:\.\d+){0,3})\s*(?:更新|改|更?换|升级|迁移)?(?:到|至|为|成|to)了?\s*$"
)
_UNCERTAIN = re.compile(
    r"可能|打算|计划|如果|以前|曾经|历史|建议|备选|将要|暂时|不是|尚未|或者|[?？,，;；。]"
    r"|喜欢|偏好|讨厌|\b(?:may|might|was|previous|planned|possible|if|not|or|likes?|prefers?)\b"
)
_UPDATE = re.compile(
    r"当前|现在|最新|目前|已经|已(?=更新|改|更?换|切换|升级|变更|迁移)"
    r"|\b(?:currently|current|now|latest|has been)\b"
)
_ASSIGN = re.compile(
    r"(?:更新(?:为|到|至|成)|改[为成到]|更?换[成为到]|切换[到至为]|升级[到至为]|"
    r"变更为|变成|迁移[到至]|使用|采用|是|为|[:：=]|"
    r"\b(?:(?:updated|changed|switched|upgraded|moved) to|is|uses|runs))了?\s*$"
)


# A role, project or configuration field is part of the key. Never strip
# words describing the task ("量化", "写代码" etc.) or infer them across turns.
_ATTRIBUTE = re.compile(
    r"(?P<subject>[\w -]{0,36}?)(?P<field>主力模型|默认模型|备用模型|备选模型|项目(?:的)?模型|"
    r"显卡|处理器|内存|cpu|gpu|服务端口|服务地址|服务配置|硬件配置|"
    r"长期偏好|长期首选|默认语言|回复语言|回复风格|编辑器|默认浏览器)"
    r"(?P<verb>改为|改成|改用|换成|切换到|切换为|使用|采用|设为|设置为|升级为|是|为|用|[:：=])"
    r"(?P<value>[\w.:-]{1,48})"
)
_DOUBT = re.compile(
    r"也许|大概|考虑|好像|似乎|据说|听说|猜|试试|临时|仅当|或|也用|同时|分别|"
    r"留给|负责|用于|分工|按需|只有|除非|要是|想用|能否|是否|吗|吧|不|没|未|之前|原来|曾用|"
    r"今天|明天|偶尔|有时|还用|继续保留|[、/和与]"
)


def mentions_attribute(text):
    return bool(re.search(r"主力模型|备用模型|默认模型|项目(?:的模型|使用|用)|长期偏好|服务配置|硬件配置", text))


def _attribute(text):
    if _DOUBT.search(text):
        return None
    clean = re.sub(r"\s+", "", text)
    clean = re.sub(r"^(?:我(?:的)?|以后|今后|确认|确定|决定|目前|当前|现在|已经|统一)+", "", clean)
    clean = re.sub(r"(?:已经|当前|目前|现在|已)(?=改|切换|换成|使用|是|用|为)", "", clean)
    clean = re.sub(r"项目(使用|采用|改用|用)(?:模型)?", r"项目模型\1", clean)
    clean = re.sub(r"长期偏好(?!改|换|是|为|用|使用|[:：=])", "长期偏好是", clean)
    match = _ATTRIBUTE.fullmatch(clean)
    if not match:
        return None
    subject = match["subject"].removesuffix("的")
    field = match["field"].replace("项目的模型", "项目模型")
    value = match["value"]
    if field.endswith("模型"):
        # A trailing use condition is not part of a model name.
        if re.search(r"做|写|跑|处理|负责|进行|当作|开发|任务|量化|翻译|编程|聊天|仅|临时|场景|时候|搭配", value):
            return None
        if re.search(r"[a-z0-9][一-龥]", value):
            return None
    if field in ("长期偏好", "长期首选") and not subject:
        # Unqualified preferences such as coffee and tea can coexist.
        return None
    if field == "项目模型" and not subject:
        return None
    if field == "服务端口" and (not value.isdecimal() or not 0 < int(value) <= 65535):
        return None
    if re.search(r"或者|还是|优先|偶尔|也可以|可能|的话|而且|时用|再用|再换|改用|改为|变成", value):
        return None
    return StateSlot("attribute:" + field, subject, value, None)


def state_slot(text: str) -> StateSlot | None:
    """Extract a single assignment while retaining host and role qualifiers."""
    text = text.strip().rstrip("。.").casefold()
    if len(text) >= 400 or _UNCERTAIN.search(text.replace("长期偏好", "")):
        return None
    attr = _attribute(text)
    if attr:
        return attr
    match = _IP.fullmatch(text) or _VERSION.fullmatch(text)
    if not match:
        return None
    field = "ip" if match.re is _IP else "version"

    def parse_value(raw):
        if field == "ip":
            return ipaddress.IPv4Address(raw)
        return tuple(map(int, raw.lstrip("v").split(".")))

    key = _UPDATE.sub("", match["key"]).strip()
    transition = _TRANSITION.search(key)
    try:
        value = parse_value(match["value"])
        previous = parse_value(transition["old"]) if transition else None
    except ValueError:
        return None
    if transition:
        key = key[:transition.start()].strip()
    # Keep the family name in "策略已升级到 SC_V2" while normalizing the verb.
    family = re.search(r"([a-z][a-z0-9]*[_-])$", key) if field == "version" else None
    if family:
        key = key[:family.start()].strip()
    key = _ASSIGN.sub("", key).strip()
    if family:
        key = (key + " " + family[1]).strip()
    key = re.sub(r"\s+", " ", key)
    if field == "ip":
        key = re.sub(r"(?:的\s*)?(?:ipv4|ip)(?:\s*(?:地址|address))?$", "", key).strip()
        if not _HOST.search(key):
            return None
    elif _HOST.search(key) and re.search(r"(?:端口号?|\bport)$", key):
        if not match["value"].isdigit() or not 0 < value[0] <= 65535:
            return None
        field = "port"
    else:
        # A bare number must be explicitly labelled as a version.
        labelled = re.search(r"(?:的\s*)?(?:版本号?|version)$", key)
        if not labelled and not match["value"].startswith("v"):
            return None
        if labelled:
            key = key[:labelled.start()].strip()
        # SC_V1 -> SC_V2, or SC_V1 策略版本 v1.2 -> v1.3.
        key = key.rstrip("_- ")
        if not key or not re.search(r"[a-z]{2,}|策略|系统|软件|模型|插件", key):
            return None
    return StateSlot(field, key, value, previous)


def supports_value(content: str, quote: str, *, partial=False, require_value=True) -> bool:
    """A real mention of a host alone cannot attest a new IP, port or version."""
    slot = state_slot(content)
    if not slot:
        return True
    source = state_slot(quote)
    if source:
        # A short excerpt may start at the field, omitting the subject.
        if partial and not source.subject:
            return (source.field, source.value) == (slot.field, slot.value)
        return source[:3] == slot[:3]
    if not require_value:
        return True
    if isinstance(slot.value, str):
        return slot.value in re.sub(r"\s+", "", quote.casefold())
    value = str(slot.value) if slot.field == "ip" else ".".join(map(str, slot.value))
    return bool(re.search(r"(?<![\d.])" + re.escape(value) + r"(?!\d|\.\d)", quote))


def replaces(new: StateSlot, old_text: str) -> bool:
    old = state_slot(old_text)
    if not old or new.field != old.field or new.subject != old.subject:
        return False
    if new.previous is not None and new.previous != old.value:
        return False
    # Rollbacks require an explicit target. Ignore duplicate values.
    return new.value > old.value if new.field == "version" else new.value != old.value
