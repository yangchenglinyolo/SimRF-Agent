"""Prepare a private local HFSS batch profile and verify the effective registry values."""
from pathlib import Path
import re
from xml.etree import ElementTree


ACTIVE = "Desktop/ActiveDSOConfigurations/HFSS"
SELECTED = "HFSS/SelectedDSOConfiguration"
LIMIT = "HFSS/RAMLimitPercent"
PROFILES = "Desktop/DSOConfigurationsEx/HFSS/"


def _one(text, key):
    values = re.findall(r"(?m)^\s*" + key + r"=([^\r\n]+)$", text)
    if len(values) != 1:
        raise ValueError(f"Expected one {key} in the local HFSS profile")
    return values[0].strip()


def _local_machine(text):
    if (_one(text, "DesignType") != "'HFSS'" or text.count("$begin 'DSOMachineInfo'") != 1
            or _one(text, "MachineName").casefold() != "'localhost'" or _one(text,"IsEnabled").lower() != "true"):
        raise ValueError("Expected one enabled localhost HFSS machine")


def batch_profile(xml_path, base, name, percent):
    """Clone the requested machine profile to in-memory batch-options text."""
    if type(percent) is not int or not 1 <= percent <= 100 or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name == base:
        raise ValueError("Invalid private profile name or RAM percentage")
    tree = ElementTree.parse(xml_path)
    profiles = tree.findall(".//*[@ObjectName='DSOConfigurationsEx']//*[@ObjectName='HFSS']//VALUE")
    if any(entry.get("ObjectName") == name for entry in profiles):
        raise ValueError("The private name already exists in the persisted HFSS settings")
    entries = [entry for entry in profiles if entry.get("ObjectName") == base]
    if len(entries) != 1:
        raise ValueError("HFSS source profile missing or ambiguous")
    src = entries[0].attrib["Value"].replace("\r\n", "\n")
    _local_machine(src)
    if _one(src, "ConfigName") != repr(base) or not _one(src, "RAMPercent").isdecimal():
        raise ValueError("Malformed source profile")
    new = re.sub(r"(?m)^(\s*ConfigName=)[^\r\n]+", lambda m: m[1]+repr(name), src)
    new = re.sub(r"(?m)^(\s*RAMPercent=)\d+\s*$", lambda m: m[1]+str(percent), new)
    values = {PROFILES+name:new, ACTIVE:name, SELECTED:name, LIMIT:str(percent)}
    verify(values, name, percent)
    def quote(value):
        return "'" + value.replace("\\","\\\\").replace("'","\\'").replace("\t","\\t").replace("\n","\\n") + "'"
    return "\n".join(["$begin 'Config'", *(f"\t{quote(k)}={quote(v)}" for k,v in values.items()), "$end 'Config'", ""])


def verify(values, name, percent):
    """Check both profile selectors, the solver limit and the machine's RAMPercent."""
    if values[ACTIVE] != name or values[SELECTED] != name or values[LIMIT] != str(percent):
        raise ValueError("Session profile selectors or solver RAM limit differ")
    machine = values[PROFILES+name].replace("\r\n","\n")
    _local_machine(machine)
    if _one(machine,"ConfigName") != repr(name) or _one(machine,"RAMPercent") != str(percent):
        raise ValueError("The active local machine RAM percentage differs")


def persisted_active(xml_path):
    node = ElementTree.parse(Path(xml_path)).find(".//*[@ObjectName='ActiveDSOConfigurations']/VALUES/VALUE[@ObjectName='HFSS']")
    if node is None:
        raise ValueError("Missing persisted HFSS profile selector")
    return node.attrib["Value"]


def solved_resources(profile):
    """Read the solver's effective limit and elapsed time from its exported HFSS profile."""
    raw = Path(profile).read_text(encoding="utf-8-sig", errors="replace")
    machines = re.findall(
        r"(?m)^\s*Machine\s+Name:[^\n]+?RAM Limit:\s*([\d.]+)%,\s*Tasks:\s*(\d+),\s*Cores:\s*(\d+)", raw
    )
    if not machines or len(set(machines)) != 1:
        raise ValueError("Missing or conflicting native machine records")
    percent, tasks, cores = machines[0]
    result = dict(ram_percent=float(percent), tasks=int(tasks), cores=int(cores))
    for label, key in (("Adaptive Meshing", "adaptive_seconds"), ("Frequency Sweep", "sweep_seconds"),
                       ("Solution Process", "solve_seconds")):
        times = re.findall(r"(?m)^\s*" + label + r"\s+Elapsed Time:\s*(\d+):([0-5]\d):([0-5]\d)\b", raw)
        if not times:
            raise ValueError("Missing native elapsed time for " + label)
        hours, minutes, seconds = map(int, times[-1])
        result[key] = 3600 * hours + 60 * minutes + seconds
    return result
