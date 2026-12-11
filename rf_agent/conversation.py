"""Conversational specification and dimension editing for the native passive-device builders.

State contains only the bounded original user turns. Replaying them avoids trusting a
client-supplied IR, confirmation, or solver action. This module never starts a job.
"""

import json
import math
import re
import unicodedata
from decimal import Decimal

from . import builder, device_families as devices, short_archive


MAX_MESSAGE_CHARS = 1200
MAX_TURNS = 32
MAX_HISTORY_CHARS = 14000
# Leave room inside a 32 KiB request for the next turn and its enclosing fields.
MAX_STATE_BYTES = 24 * 1024
NUMBER = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[-+]?\d+)?"
FREQ = r"ghz|mhz|吉赫兹?|兆赫兹?"
LENGTH = r"mm|cm|um|μm|毫米|厘米|微米"
OHM = r"ohms?|ω|欧姆|欧"
SET = r"\s*(?:请|均|都|的|设置|改|设|调整|取|定|为|成|到|是|等于|[:=])*\s*"
DIGIT = {
    "零": 0,
    "一": 1,
    "两": 2,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}
COUNT = r"\d+|[零一两二三四五六七八九十]"
_DIVIDER = re.compile(r"功分器|功分网络|功率分配器|功率分配网络|wilkinson|威尔金森|威尔金逊|power[\s-]*divider|splitter")
_SPLIT_RATIO = rf"(?<![\d.])(?:1|一)\s*(?:分|比|:|→|->|[-_ ]?to[-_ ]?)\s*({COUNT})(?![\d.]|\s*(?:功率比|分配(?!器)|比例))"
_OUTPUT_COUNT = rf"({COUNT})\s*(?:个)?路(?:输出|等分|均分)?"
_PORT_COUNT = rf"({COUNT})\s*(?:个)?端口"
_POWER_RATIO = re.compile(r"(?<![\d.])\d+(?:\.\d+)?\s*[:比]\s*\d+(?:\.\d+)?\s*(?:功率比|分配(?!器)|比例)")
NAMES = {
    "single_stub": r"single[-_ ](?:open[-_ ](?:shunt[-_ ])?)?stub|单支节|单枝节",
    "wilkinson": r"wilkinson|威尔金森|威尔金逊",
    "rat_race": r"rat[-_ ]?race|hybrid ring|混合环|鼠笼电桥|环形(?:耦合器|混合器|电桥)",
    "branchline": r"branch[-_ ]?line|分支线",
    "quarter_wave_transformer": r"quarter[-_ ]wave[-_ ](?:transformer|matching)|四分之一(?:波长|波).*?(?:变换器|匹配段)",
}
DIMS = {
    "single_stub": {"feed_width_mm": r"主线宽度", "stub_width_mm": r"支节宽度",
                    "load_distance_mm": r"负载距离", "stub_length_mm": r"支节长度",
                    "input_length_mm": r"输入线长度"},
    "wilkinson": {
        "w70_mm": r"(?:支路|支臂|分支)(?:的)?(?:线宽|宽度|宽)",
        "w50_mm": r"馈线(?:的)?(?:线宽|宽度|宽)",
        "arm_end_x_mm": r"(?:支路|支臂)终点(?:的)?(?:横坐标|x坐标|位置|x)?",
        "ysep_mm": r"(?:支路|支臂)(?:的)?(?:半间距|纵向偏移)",
    },
    "wilkinson_1to4": {
        "feed_width_mm": r"馈线(?:的)?(?:线宽|宽度|宽)",
        "branch_width_mm": r"(?:支路|支臂|分支|变换臂)(?:的)?(?:线宽|宽度|宽)",
        "stage1_arm_length_mm": r"(?:第?[一1]级|stage[ _-]?1)\s*(?:支路|支臂|臂|变换臂)(?:的)?(?:长度|长)",
        "stage2_arm_length_mm": r"(?:第?[二2]级|stage[ _-]?2)\s*(?:支路|支臂|臂|变换臂)(?:的)?(?:长度|长)",
    },
    "rat_race": {
        "radius_mm": r"(?:环(?:形|中心线)?(?:的)?半径|中心线半径|半径)",
        "ring_width_mm": r"环(?:线|带)?(?:的)?(?:线宽|宽度|宽)",
        "feed_width_mm": r"馈线(?:的)?(?:线宽|宽度|宽)",
        "feed_length_mm": r"馈线(?:的)?(?:长度|长)",
    },
    "branchline": {
        "series_width_mm": r"串联(?:臂|支路)(?:的)?(?:线宽|宽度|宽)",
        "shunt_width_mm": r"并联(?:臂|支路)(?:的)?(?:线宽|宽度|宽)",
        "arm_length_mm": r"(?:支臂|支路|臂)(?:的)?(?:长度|长)",
        "feed_width_mm": r"馈线(?:的)?(?:线宽|宽度|宽)",
        "feed_length_mm": r"馈线(?:的)?(?:长度|长)",
    },
}
TURN_CLAUSES = r"[,，。！!；;\n]+|(?<!\d)\.|\.(?!\d)"
QUOTED = r"“[^”]*”|‘[^’]*’|「[^」]*」|『[^』]*』|\"[^\"]*\"|'[^']*'|`[^`]*`"
SOLVE = re.compile(
    r"(?:(?:请|好[的]?|可以|确认|现在|立即|直接|马上|本次|就|"
    r"按(?:当前|现有|以上)(?:尺寸|几何|方案|版本)|用(?:当前|这个|本次)(?:尺寸|几何|方案|版本))\s*)*"
    r"(?:(?:开始|执行|运行|启动|提交|进行)\s*)?"
    r"(?:hfss\s*)?(?:全波\s*)?(?:求解|仿真)\s*(?:吧|一次|一遍)?"
    rf"(?:\s*(?:并)?(?:最多|只|允许|至多|预算)?\s*(?:修正|修复|重算|迭代){SET}({COUNT})\s*(?:轮|次)?)?"
)
NO_SOLVE = re.compile(
    r"不要|不用|无需|不必|勿|先别|暂缓|取消|[?？吗]|如何|怎么|是否|能否|如果|假如|"
    r"等(?:我|用户|客户|人工|主管|确认|审核|看完)|等(?:待|到)[^，,。；;]{0,24}(?:确认|同意|批准)|"
    r"未确认|以后|稍后|过会儿|下次|明天|后天|示例|例句|(?:先不|暂不)(?:开始|求解|仿真)|"
    r"只(?:需|要|做|看)(?:预览|尺寸|候选|建模)"
)
LIMITED = re.compile(
    r"滤波器|巴伦|balun|天线|阵列|阵元|波导|过孔|盲孔|切角|挖槽|开槽|扇形|stagger|lange|魔t|魔法t|多层|双层|双频|三频|多频|渐变|不等分|unequal|[左右]支路|(?:只|单独)(?:改|调整)?(?:一条|一个)支路|铜厚|磁性|银镀|镀银|铝|陶瓷|聚四氟|金属厚度|[<>≤≥]|(?:不低于|不高于|大于|小于|至少达到)|(?:隔离度|回波损耗|插损|插入损耗|回损|相位误差|幅度误差).{0,8}\d",
    re.I,
)
GEOMETRY_LOCK = re.compile(
    r"(?:固定|锁定|保持|维持)\s*(?:所有|全部|当前|原有|现有|其他|其余)?\s*(?:几何|尺寸|线宽|长度|半径)|"
    r"(?:几何|尺寸|线宽|长度|半径)\s*(?:保持|维持|不变|不动|锁定|固定)"
)
LOCAL_EDIT_SCOPE = re.compile(r"(?:只|仅)(?:改|修改|调整|优化)(?:端口|接头|过渡)|(?:冻结|锁定|保留|不动)(?:电桥|器件|耦合)?核心|核心(?:不动|不变)")


def _number(text):
    return DIGIT[text] if text in DIGIT else int(text)


def _freq(value, unit):
    return float(Decimal(value) * (Decimal(".001") if unit in ("mhz", "兆赫兹", "兆赫") else 1))


def _length(value, unit):
    scale = {"cm": 10, "厘米": 10, "um": Decimal(".001"), "μm": Decimal(".001"), "微米": Decimal(".001")}
    return float(Decimal(value) * scale.get(unit, 1))


def _normalized(turn):
    return unicodedata.normalize("NFKC", turn).lower().replace("负载为", "负载").replace("µ", "μ").replace("−", "-")


def _solve_requested(message):
    """Recognize an imperative clause, excluding quoted commands and deferred requests."""
    instructions = re.sub(QUOTED, " ", _normalized(message))
    instructions = re.sub(r"(?:不(?:用|要|做|再)?|无需)(?:修正|迭代|修复)", "", instructions)
    return not NO_SOLVE.search(instructions) and any(
        SOLVE.fullmatch(clause.strip()) for clause in re.split(TURN_CLAUSES, instructions)
    )


def divider_output_count(text):
    """Extract a count from divider language. A power ratio does not denote an output count."""
    text = _normalized(text)
    divider = _DIVIDER.search(text)
    ratio = re.search(_SPLIT_RATIO, text)
    if ratio and (divider or "分" in ratio[0]):
        return _number(ratio[1])
    if divider:
        outputs = re.search(_OUTPUT_COUNT, text)
        if outputs:
            return _number(outputs[1])
        ports = re.search(_PORT_COUNT, text)
        if ports:
            return _number(ports[1]) - 1
    return None


def _family(text):
    names = [k for k, v in NAMES.items() if re.search(v, text)]
    if len(names) > 1:
        raise ValueError("同一规格提到了不同拓扑。请分开设计，或输入“重新开始”。")
    outputs = divider_output_count(text)
    if outputs == 4 and (not names or names == ["wilkinson"]):
        return "wilkinson_1to4"
    if names:
        return names[0]
    if re.search(r"正交|90\s*(?:°|度|deg)", text) and re.search(r"电桥|耦合器|混合器|四端口|4端口", text):
        return "branchline"
    if re.search(r"和差|和端.{0,12}差端|差端.{0,12}和端|180\s*(?:°|度|deg)", text) and re.search(
        r"电桥|环|混合器|四端口|4端口", text
    ):
        return "rat_race"
    if re.search(r"等分|一分二|3\s*db|(?:三|3)端口|(?:两|二|2)路", text) and "同相" in text and "隔离电阻" in text:
        return "wilkinson"
    return None


def _consume(text, pattern, handler):
    def replace(match):
        handler(match)
        return " "

    return re.sub(pattern, replace, text)


def _fields(turn, device):
    """Extract typed values from one turn. Reject a physical quantity with no destination."""
    values, dimensions = {}, {}

    def put(dest, key, value):
        if not all(
            math.isfinite(v)
            for v in (value if isinstance(value, list) else [value])
            if isinstance(v, (float, int))
        ):
            raise ValueError("参数超出数值范围，请检查单位。")
        if key in dest and dest[key] != value:
            raise ValueError("同一轮的数值有冲突，请输入“撤销上一条”，再给出一个数值。")
        dest[key] = value

    band = rf"({NUMBER})\s*({FREQ})?\s*(?:[~—–-]|至|到)\s*({NUMBER})\s*({FREQ})"

    def record_band(m):
        put(values, "band", [_freq(m[1], m[2] or m[4]), _freq(m[3], m[4])])

    rest = _consume(turn, band, record_band)
    rest = _consume(rest, rf"({NUMBER})\s*({FREQ})", lambda m: put(values, "f0_ghz", _freq(m[1], m[2])))
    if "f0_ghz" in values and values["f0_ghz"] <= 0:
        raise ValueError("中心频率必须大于零。")
    if _POWER_RATIO.search(rest):
        raise ValueError("当前 Wilkinson 尺寸综合要求等分，指定功率比例需要单独设计。")
    if re.search(rf"{NUMBER}\s*(?:k|兆|千)\s*(?:{OHM})", rest):
        raise ValueError("请把阻抗换算成 Ω，并注明参考阻抗、负载或隔离电阻。")
    for key, alias in (
        ("reference_ohm", r"参考阻抗|系统阻抗|端口阻抗|源阻抗|z0"),
        ("load_ohm", r"负载阻抗|负载|load"),
        ("isolation_ohm", r"隔离电阻"),
    ):
        rest = _consume(
            rest, rf"(?:{alias}){SET}({NUMBER})\s*(?:{OHM})?", lambda m: put(values, key, float(m[1]))
        )
        rest = _consume(
            rest, rf"({NUMBER})\s*(?:{OHM})\s*(?:的)?(?:{alias})", lambda m: put(values, key, float(m[1]))
        )
    if device in {"wilkinson", "wilkinson_1to4"}:
        rest = _consume(rest, rf"(?:^|(?<=[，,。；;]))\s*({NUMBER})\s*(?:{OHM})(?=\s*(?:$|[，,。；;]))",
                        lambda m: put(values, "reference_ohm", float(m[1])))
    rest = _consume(
        rest,
        rf"(?:板厚|基板厚度|介质厚度){SET}({NUMBER})\s*({LENGTH})",
        lambda m: put(values, "height_mm", _length(m[1], m[2])),
    )
    rest = _consume(
        rest,
        rf"(?:相对介电常数|介电常数|εr|\ber\b|\bdk\b){SET}({NUMBER})",
        lambda m: put(values, "er", float(m[1])),
    )
    if device == "rat_race":
        phase_mode = (
            r"(和端|差端|p[13])\s*(?:端口)?\s*(?:作(?:为)?|用作|为)?\s*(?:激励|输入|馈电)\s*(?:时|下)?"
            r"\s*[,，]?\s*(?:两(?:路|个)?)?\s*输出\s*(?:相位差|相差)?"
            rf"{SET}(同相|反相|正交|({NUMBER})\s*(?:°|度|deg))"
        )

        def record_phase_mode(m):
            mode = "sum" if m[1] in ("和端", "p3") else "difference"
            phrase_phase = {"同相": 0, "反相": 180, "正交": 90}
            put(values, f"{mode}_phase_deg", phrase_phase[m[2]] if m[2] in phrase_phase else float(m[3]))

        rest = _consume(rest, phase_mode, record_phase_mode)
    rest = _consume(rest, _PORT_COUNT, lambda m: put(values, "ports", _number(m[1])))
    rest = _consume(rest, _OUTPUT_COUNT, lambda m: put(values, "outputs", _number(m[1])))
    rest = _consume(rest, _SPLIT_RATIO, lambda m: put(values, "outputs", _number(m[1])))
    rest = _consume(rest, rf"({NUMBER})\s*(?:°|度|deg)", lambda m: put(values, "phase_deg", float(m[1])))
    rest = _consume(
        rest,
        rf"(?:最多|只|允许|至多|预算)?\s*(?:修正|修复|重算|迭代){SET}({COUNT})\s*(?:轮|次)?",
        lambda m: put(values, "max_repairs", _number(m[1])),
    )
    rest = _consume(
        rest,
        rf"({COUNT})\s*(?:次|轮)(?:的)?(?:修正|修复|迭代)",
        lambda m: put(values, "max_repairs", _number(m[1])),
    )
    if re.search(r"不(?:要|用|做|再)?(?:修正|修复|迭代)|无需(?:修正|修复|迭代)", turn):
        put(values, "max_repairs", 0)
    if GEOMETRY_LOCK.search(turn):
        put(values, "geometry_locked", True)
    if LOCAL_EDIT_SCOPE.search(turn):
        put(values, "local_edit_scope", "port_and_transition")
    for key, alias in DIMS.get(device, {}).items():
        rest = _consume(
            rest,
            rf"(?:{key}|{alias}){SET}({NUMBER})\s*({LENGTH})",
            lambda m: put(dimensions, key, _length(m[1], m[2])),
        )
    # The forward model is fixed to one stack. Keep material and constraints visible across turns.
    material_pattern = r"(?:ro(?:gers)?[- ]?|rt[/ ]?duroid\s*)\d{3,4}[a-z]*|fr[- ]?4|\b(?:ptfe|teflon)\b"
    materials = re.findall(material_pattern, turn)
    rest = _consume(rest, rf"(?:{material_pattern})\s+({NUMBER})\s*({LENGTH})",
                    lambda m: put(values, "height_mm", _length(m[1], m[2])))
    for material in materials:
        put(values, "material", material.replace(" ", "").replace("-", "").replace("rogers", "ro"))
        rest = rest.replace(material, " ")
    material_change = re.search(
        r"(?:板材|基板材料|衬底材料|介质材料|导体材料|substrate\s+material)\s*(?:更换为|换成|采用|选用|设置为|改为|为|=|:)\s*([^\s,。；、]+)",
        turn,
    )
    if material_change and any(material_change[1].startswith(v) for v in materials):
        material_change = None
    if material_change is None:
        material_change = re.search(
            r"(?:使用|采用|选用|用|换成)\s*([a-z][\w/-]*|\S{1,6})\s*(?:基板|衬底|介质板)",
            rest,
        )
    custom_feature = re.search(
        r"(?:添加|加上|插入|新增|连上|增加)(?!\s*(?:(?:一个|一只)?隔离电阻))\s*(?:一[条只个孔块根段片])?[^,，。；、\s]{1,12}",
        rest,
    )
    native_geometry = re.search(
        r"接地孔|金属化孔|挖孔|槽线|槽口|集总电容|集总电感|贴片|长方体|圆柱|圆锥|六边形|倒角|短截线|第二级|多节|dgs|dms|"
        r"波端口|波导端口|wave\s*port|pml|周期边界|理想导体|完美导体|超导|石英|蓝宝石|"
        r"[ps]\d+\s*(?:接地|短路|开路|改为|改成|设为|作为)",
        rest,
    )
    if material_change or custom_feature or native_geometry:
        match = material_change or custom_feature or native_geometry
        raise ValueError(
            f"当前参数化几何无法表达「{match[0]}」。请保留此要求用于扩展，或输入“撤销上一条”回到之前的规格。"
        )
    if re.search(
        r"(?:不(?:是|用|要|采用|使用|选用|选|配置|需要|加)|去掉|移除|拿掉|省去|去除|省略|取消)"
        r"\s*(?:用|采用|使用|选用|加上|加|默认的|原来的|现有的|(?:一|这|那)[个只块]|的|\s)*"
        r"(?:wilkinson|威尔金森|分支线|环形|同相|反相|等分|隔离电阻|ro4350b)|"
        r"隔离电阻\s*(?:取消|去掉|不要|不用|不装)",
        turn,
    ):
        raise ValueError("检测到否定的结构或工艺要求。请重新描述要采用的拓扑、相位与叠层。")
    if dimensions and re.search(
        r"(?:左|右|上|下)(?:边|侧|面)?(?:的)?(?:[一二两]?[条个])?(?:支路|支臂|分支)|"
        r"另一(?:边|侧|[条路])[^，,。；;]{0,12}(?:不变|不动|保持)",
        turn,
    ):
        raise ValueError("当前模板对称修改两条支路，请确认同时修改，或保留单侧修改要求用于扩展。")
    extra = LIMITED.search(turn)
    if extra:
        raise ValueError(
            f"当前原生建模或验收入口无法实现此附加要求「{extra[0]}」。可输入“撤销上一条”重新描述，或保留需求扩展器件模型。"
        )
    rest = re.sub(
        r"(?:[23]\s*路|(?:3(?:\.0+)?|3\.01)\s*db|[ps]\d+(?:/[ps]?\d+)?|(?:[24]|三)分之一)", " ", rest
    )
    if re.search(r"\d", rest):
        raise ValueError(
            "有数值尚未绑定到受支持的尺寸或约束。请注明字段、数值与单位。例如“支路宽度改为 1.0 mm”。可先撤销上一条。"
        )
    if re.search(r"(?:增大|减小|增加|减少|加宽|减窄|缩短|延长)", turn) and dimensions:
        raise ValueError("请给出修改后的绝对尺寸；当前入口按绝对尺寸赋值。")
    if not dimensions and re.search(r"改宽|加宽|改长|支路.{0,2}宽|馈线.{0,2}长|半径改|直径改", rest):
        raise ValueError("请给出受支持的几何字段和毫米数，或撤销这条几何要求。")
    return values, dimensions


def _check(spec, device, text):
    family = devices.FAMILIES[device]
    if spec.get("ports", family["ports"]) != family["ports"]:
        raise ValueError("端口数与该拓扑不一致，请修改规格。")
    if "outputs" in spec and (device in ("quarter_wave_transformer", "single_stub") or spec["outputs"] != family.get("outputs", 2)):
        raise ValueError("该模板不支持请求的输出路数。")
    if device == "single_stub" and re.search(r"短路|双支节|double[-_ ]stub|\bshort(?:ed|[- ]circuited)?\b", text):
        raise ValueError("此器件只支持开路单支节。")
    phase = spec.get("phase_deg")
    wilkinson_family = device in ("wilkinson", "wilkinson_1to4")
    if (
        phase is not None
        and phase
        not in {"wilkinson": (0,), "wilkinson_1to4": (0,), "rat_race": (0, 180), "branchline": (90,),
                "quarter_wave_transformer": (), "single_stub": ()}[
            device
        ]
    ):
        raise ValueError("请求的输出相位不属于此模板的端口协议。")
    if (wilkinson_family and re.search(r"反相|正交", text)) or (
        device == "branchline" and re.search(r"同相|反相", text)
    ):
        raise ValueError("相位描述与指定拓扑不一致，请核对输出端口。")
    if device == "rat_race" and (
        spec.get("sum_phase_deg", 0) != 0
        or spec.get("difference_phase_deg", 180) not in (-180, 180)
        or re.search(r"(?:输出)?(?:固定|始终|总是)(?:输出)?(?:同相|反相)", text)
    ):
        raise ValueError("环形电桥的固定协议为和端激励同相、差端激励反相。请按激励端描述输出相位。")
    _check_port_assignments(device, text)
    if "isolation_ohm" in spec and (
        not wilkinson_family or spec["isolation_ohm"] != 2 * spec.get("reference_ohm", 50)
    ):
        raise ValueError("当前 Wilkinson 模型的隔离电阻须等于两倍参考阻抗。")
    if "band" in spec and spec["band"] != devices.native_band(device, spec.get("f0_ghz")):
        raise ValueError("所请求的验收带超出该原生模板协议。请保留此任务用于扩展，或明确改用对应的模板频带。")
    if "load_ohm" in spec and device not in ("quarter_wave_transformer", "single_stub"):
        raise ValueError("独立负载阻抗只适用于二端口阻抗变换器。")
    if "max_repairs" in spec and not 0 <= spec["max_repairs"] <= 999999999:
        raise ValueError("修正预算超出作业工具的有效整数范围。")
    if spec.get("geometry_locked") and spec.get("max_repairs", 0) > 0:
        raise ValueError("当前自动修正会尝试变更几何。请将修正预算设为 0 次以验证锁定尺寸。")
    if spec.get("local_edit_scope"):
        raise ValueError("已保留核心冻结和端口/过渡的编辑范围。当前模板需要新增局部端口补偿模型才能应用此修改。")


def _check_port_assignments(device, text):
    if re.search(
        r"(?:交换|调换|对调|互换)[^，,。；;]{0,10}(?:端口|输入|输出|和端|差端|p\d+)|"
        r"(?:端口|两个输出|两路输出|和端|差端|p\d+)[^，,。；;]{0,12}(?:交换|调换|对调|互换)",
        text,
    ):
        raise ValueError("当前模板的端口含义和编号固定，请按模板端口表指定激励和输出。")
    roles = {
        "差端": "difference", "差口": "difference", "和端": "sum", "和口": "sum", "直通": "through",
        "耦合": "coupled", "隔离": "isolated", "输出": "output", "输入": "input", "激励": "input", "馈电": "input",
        "源端": "source", "负载端": "load",
    }
    role = "|".join(roles)
    port_roles = devices.FAMILIES[device]["port_roles"]
    for port in re.findall(r"(?<![a-z0-9_])p\d+(?![a-z0-9_])", text):
        if port.upper() not in port_roles:
            raise ValueError(f"{port.upper()} 不在此拓扑的端口表中。")
    bindings = re.findall(
        rf"(?<![a-z0-9_])(p\d+)\s*(?:端口)?\s*(?:(?:指定为|作为|用作|设为|接到|连接到|作|为|是|=|:)\s*)?"
        rf"({role})(?:端口|端|口)?(?!\s*\d)",
        text,
    )
    bindings += [(port, alias) for alias, port in re.findall(
        rf"({role})(?:端口|端|口)?\s*(?:接到|连接到|对应|为|是|在|=|:)\s*(p\d+)", text
    )]
    port_lists = re.findall(
        rf"(?<![a-z0-9_])(p\d+(?:\s*(?:、|和|与|及|/)\s*p\d+)+)"
        rf"\s*(?:端口)?\s*(?:均|同时)?\s*(?:作为|用作|为|是|=|:)?\s*({role})",
        text,
    )
    bindings.extend((port, alias) for ports, alias in port_lists for port in re.findall(r"p\d+", ports))
    for port, alias in bindings:
        expected = port_roles.get(port.upper())
        actual = roles[alias]
        if (
            actual == expected
            or (actual == "input" and expected in ("sum", "difference", "source"))
            or (actual == "output" and expected in ("through", "coupled"))
        ):
            continue
        raise ValueError(f"{port.upper()} 的端口描述“{alias}”与此拓扑的固定协议不一致。")


def process_turn(message, history=None, *, allow_archive=True, is_discussion=None):
    """Return stage/reply/state/device/candidate/geometry_ir/action; action is inert job data."""
    if not isinstance(message, str) or not message.strip() or len(message) > MAX_MESSAGE_CHARS:
        raise ValueError(f"单条设计消息需为 1 至 {MAX_MESSAGE_CHARS} 个字符。")
    if history is None:
        history = {"turns": []}
    if not isinstance(history, dict) or history.keys() != {"turns"} or not isinstance(history["turns"], list):
        raise ValueError("对话状态需要原始 turns 列表。")
    turns = history["turns"]
    if any(not isinstance(t, str) or not t.strip() or len(t) > MAX_MESSAGE_CHARS for t in turns):
        raise ValueError("对话包含无效消息。")
    message = message.strip()
    command = _normalized(message).rstrip("。.!！").strip()
    reset = command in ("重新开始", "新建对话", "清空", "新建设计")
    undo = command in ("撤销上一条", "撤销上一步")
    turns = [] if reset else (turns[:-1] if undo else turns + [message])
    state = {"turns": turns}
    if (len(turns) > MAX_TURNS or sum(map(len, turns)) > MAX_HISTORY_CHARS
            or len(json.dumps(state, ensure_ascii=False).encode("utf-8")) > MAX_STATE_BYTES):
        raise ValueError("已达到当前设计的对话长度，请新建设计。")
    result = dict(
        stage="clarify",
        reply="",
        state=state,
        reset=reset,
        device=None,
        candidate=None,
        geometry_ir=None,
        action=None,
    )

    def respond(stage, reply):
        result.update(stage=stage, reply=reply)
        return result

    if not turns:
        return respond("clarify", "请描述需要的端口、功分与相位关系，并给出中心频率。")
    if any(short_archive.matches(turn) for turn in turns):
        report = short_archive.diagnose(allow_archive)
        result['archive_diagnosis'] = report
        return respond('diagnosis', short_archive.reply(report))
    texts = [_normalized(t) for t in turns if is_discussion is None or not is_discussion(t)]
    text = "\n".join(texts)
    try:
        device = _family(text)
        result["device"] = device
        spec, edits = {}, {}
        edit_revisions = 0
        for turn in texts:
            fields, dimensions = _fields(turn, device)
            spec.update(fields)
            if dimensions:
                edits.update(dimensions)
                edit_revisions += 1
        if device == "wilkinson_1to4" and "band" in spec and "f0_ghz" not in spec:
            spec["f0_ghz"] = round(sum(spec["band"]) / 2, 6)
        result["spec"] = dict(spec)
        if not device:
            return respond(
                "clarify",
                "请说明希望的工作方式：两路等分同相并用隔离电阻，还是四端口正交或具有和端与差端？也可以描述变换器的源、负载阻抗。",
            )
        _check(spec, device, text)
        if "f0_ghz" not in spec and not re.search(r"默认(?:频率|规格|中心)|按默认", text):
            return respond("clarify", "请给出中心频率，例如 3.5 GHz；也可以明确采用默认中心频率。")
        if device in ("quarter_wave_transformer", "single_stub") and "load_ohm" not in spec:
            return respond("clarify", "请给出实数负载阻抗，例如“负载 75 Ω”。")
        if spec.get("material", "ro4350b") != "ro4350b" and not {"height_mm", "er"} <= spec.keys():
            return respond(
                "clarify", "此基板需要板厚和介电常数才能预览尺寸。当前原生 HFSS 模板使用 RO4350B。"
            )
        args = {k: spec[k] for k in devices.SIZING_FIELDS if k in spec}
        sized = devices.size_device(device, **args, allow_archive=allow_archive, material=spec.get("material"))
        ir = sized.get("geometry_ir")
        if edits and not ir:
            raise ValueError("当前规格只支持解析尺寸预览，尚无可编辑的原生 Geometry IR。")
        if ir:
            ir["parameters"].update(edits)
            ir["revision"] += edit_revisions
            module = builder if device == "branchline" else devices.native_module(device)
            module.validate_ir(ir)
            if edits:
                sized["user_geometry_edits_mm"] = dict(edits)
                if device == "branchline":
                    from .synthesis import dimensions_for_bridge

                    sized["dimensioning"] = dimensions_for_bridge(
                        ir, builder.hf.SUBSTRATE, sized["f0_ghz"], sized["reference_ohm"]
                    )
            sized["candidate_dimensions_mm"] = {
                name: value for name, value in ir["parameters"].items() if name.endswith("_mm")
            }
        result.update(candidate=sized, geometry_ir=ir)
    except (ValueError, ArithmeticError) as exc:
        return respond("unsupported", str(exc))
    title = devices.FAMILIES[device]["name"]
    summary = f"{title}，{sized['f0_ghz']:g} GHz，参考阻抗 {sized['reference_ohm']:g} Ω。"
    if device == "wilkinson_1to4":
        material = sized["stack"]["material"].upper()
        material = "材料待定" if material == "UNSPECIFIED" else material
        summary += f"采用两级等分同相结构，基板 {material}，板厚 {sized['stack']['height_mm']:g} mm。"
    if edits:
        summary += "已按要求修改 " + "、".join(f"{k} = {v:g} mm" for k, v in edits.items()) + "。"
    if not ir or not devices.FAMILIES[device].get("native_build"):
        return respond(
            "candidate", summary + "已计算候选尺寸。该规格目前仅支持预览。" + sized["notice"] + "。"
        )
    if not undo and _solve_requested(message):
        repairs = spec.get("max_repairs", 0)
        result["action"] = {
            "kind": "standalone" if device == "branchline" else device,
            "payload": {"ir": ir, "max_repairs": repairs},
        }
        return respond(
            "submit",
            summary
            + f"几何预检已通过，本次为一次初始全波求解，最多修正 {repairs} 次。电性能以作业的同次工程与 Touchstone 为准。",
        )
    return respond(
        "candidate",
        summary + "几何已通过尺寸预检。" + sized["notice"] + "。可以继续修改尺寸，或要求“开始 HFSS 求解”。",
    )
