"""Mount the RF preset in Dataelem's stock DSH Desktop profile."""

import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import yaml

from .pack_desktop import PACKAGE_NAME


_HERE = Path(__file__).resolve().parent
_BEGIN = "# RFDesignBench desktop preset begin"
_END = "# RFDesignBench desktop preset end"


def find_desktop():
    """Find the signed installer product in its standard Windows locations."""
    explicit = os.environ.get("RF_DSH_DESKTOP_EXE")
    if explicit:
        candidate = Path(explicit).resolve()
        if not candidate.is_file():
            raise FileNotFoundError("RF_DSH_DESKTOP_EXE does not point to an installed application")
        return candidate
    local = Path(os.environ["LOCALAPPDATA"]) / "Programs"
    program_files = Path(os.environ["ProgramFiles"])
    for directory in (local / "DSH Desktop", local / "dsh-desktop", program_files / "DSH Desktop"):
        candidate = directory / "DSH Desktop.exe"
        if candidate.is_file():
            return candidate
    return None


def _updated_patch(original):
    document = yaml.compose(original)
    if _legacy_entry(document):
        # DSH's settings editor can place provider rows inside the old RF comment markers.
        return original
    row = {"insert": [{"id": "preset-rfdesignbench", "name": "@deepseek-ai/dsh-agent-preset", "config": {
        "id": "rfdesignbench", "name": "RF 设计", "description": "射频需求、参数化几何与 HFSS 证据",
        "order": 25, "plugins": [{"id": "rf-agent-tools", "name": (_HERE / "rf-agent.mjs").as_uri()}],
    }}]}
    block = f"{_BEGIN}\n- {json.dumps(row, ensure_ascii=False)}\n{_END}\n"
    if isinstance(document, yaml.SequenceNode) and not document.value:
        original = original[:document.start_mark.index] + original[document.end_mark.index:]
    elif document is not None and (not isinstance(document, yaml.SequenceNode) or document.flow_style):
        raise ValueError("The existing Desktop profile is not a YAML block list; add the RF preset separately")
    return original + ("\n" if original and not original.endswith("\n") else "") + block


def _legacy_entry(document):
    if not isinstance(document, yaml.SequenceNode):
        return None
    for row in document.value:
        fields = _fields(row)
        if not isinstance(fields.get("insert"), yaml.SequenceNode):
            continue
        for entry in fields["insert"].value:
            spec = _fields(entry)
            if getattr(spec.get("id"), "value", None) == "preset-rfdesignbench":
                return row, fields["insert"], entry
    return None


def _fields(node):
    return {key.value: value for key, value in node.value} if isinstance(node, yaml.MappingNode) else {}


def _remove_legacy_preset(original):
    location = _legacy_entry(yaml.compose(original))
    if location is None:
        return original
    row, insertion, preset = location
    config = _fields(_fields(preset).get("config"))
    plugins = config.get("plugins")
    first = _fields(plugins.value[0]) if isinstance(plugins, yaml.SequenceNode) and len(plugins.value) == 1 else {}
    if (getattr(first.get("id"), "value", None) != "rf-agent-tools"
            or getattr(first.get("name"), "value", None) != (_HERE / "rf-agent.mjs").as_uri()):
        raise ValueError("The matching Desktop preset has custom plugin bindings and cannot be migrated automatically")
    if len(insertion.value) == 1 and len(row.value) == 1:
        node = row
    elif not insertion.flow_style and len(insertion.value) > 1:
        node = preset
    else:
        raise ValueError("The RF preset is grouped with other inline settings and cannot be migrated automatically")
    start = node.start_mark.index - node.start_mark.column
    end = node.end_mark.index
    if node.end_mark.column:
        newline = original.find("\n", end)
        end = len(original) if newline < 0 else newline + 1
    while end > start:
        trailing = original.rfind("\n", start, end - 1) + 1
        if trailing <= start or original[trailing:end].strip() and not original[trailing:end].lstrip().startswith("#"):
            break
        end = trailing
    result = original[:start] + original[end:]
    return result if yaml.compose(result) is not None else result + "[]\n"


def _update_file(file, update):
    previous = file.read_bytes() if file.exists() else b""
    with_bom = previous.startswith(b"\xef\xbb\xbf")
    content = update(previous.decode("utf-8-sig")).encode("utf-8-sig" if with_bom else "utf-8")
    if previous != content:
        with NamedTemporaryFile(mode="wb", dir=file.parent, prefix=".rf-preset-", delete=False) as stream:
            staged = Path(stream.name)
            stream.write(content)
        try:
            if (file.read_bytes() if file.exists() else b"") != previous:
                raise RuntimeError("DSH Desktop changed its profile while preparing the RF preset; retry")
            staged.replace(file)
        finally:
            staged.unlink(missing_ok=True)
    return file


def prepare_desktop():
    """Prepare the RF preset without modifying Desktop's own settings."""
    profile = Path(os.environ["APPDATA"]) / "dsh-desktop" / "harness" / "profiles" / "desktop"
    manifest = profile / "package.json"
    if not manifest.is_file():
        return None
    data = json.loads(manifest.read_bytes())
    installed = PACKAGE_NAME in data.get("dsh", {}).get("profile", {}).get("bundles", [])
    file = profile / "cordis.patch.yml"
    return _update_file(file, _remove_legacy_preset if installed else _updated_patch)


def start_desktop(program, env):
    profile = prepare_desktop()
    subprocess.Popen([str(program)], env=env)
    if profile is None:
        print("DSH Desktop 正在初始化。首次启动完成后，从项目入口再打开一次以装入 RF 设计预设。")
    else:
        print("已启动 DSH Desktop。新会话可选择「RF 设计」，并使用自己的 DSH 模型。")
    return 0
