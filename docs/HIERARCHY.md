# 层级契约与依赖验证：首批实现

实现版本：`rfdesignbench.hierarchy.v0.3.1`。这是独立、显式调用的标准库模块，未改变 Studio、ADS/HFSS 闭环或旧任务协议。合成示例不是求解结果，也不是已冻结 Benchmark。

## 使用

先按项目 README 选择真实 Python（本机 WindowsApps 的 python 可能是别名），在项目根目录安装已有项目：

```powershell
python -m pip install -e .
python -m tools.validate_system benchmarks/hierarchy/examples/divider_via.json
python -m tools.validate_system benchmarks/hierarchy/examples/divider_via.json --compare benchmarks/hierarchy/examples/divider_via_modified.json
python -m pytest tests/test_system_graph.py -q
```

退出码 0 只表示静态契约有效；2 表示输入或图无效。报告固定标记 `scope=static_contract_only`、`physics_verified=false`。可用 `--output <新文件>` 保存 JSON，已有文件不会覆盖。JSON 中重复键、未知字段和缺字段均拒绝。

```python
from emdesignarena.contracts import SystemSpec
from emdesignarena.system_graph import DependencyIndex, validate_system
from tools.validate_system import load
from pathlib import Path

old = load(Path("benchmarks/hierarchy/examples/divider_via.json"))
new = load(Path("benchmarks/hierarchy/examples/divider_via_modified.json"))
assert validate_system(old).status == "VALID"
dirty = DependencyIndex(old).invalidated_by(DependencyIndex(new))
```

## 支持的契约

SystemSpec 包含完整版本与频带、ModuleSpec、InterfaceDesignSpec、ConnectionSpec、CouplingRegion、external_ports 和 terminated_ports；所有字段显式给出。后者表示匹配到该端口参考阻抗的终端，不是任意负载。

ModuleSpec 包括 instance_id、parent_id、template_id/template_revision、design_revision、context_revision、kind、ports、geometry_regions 和 parameters。kind 为 component/interface/assembly；assembly 仅作无端口/几何/参数的容器。叶端口用 `instance.port` 引用，不支持装配端口别名。

端口显式给出模式、极性、power wave、常数正实参考阻抗、参考面、有效频带和使用角色。直接边要求前五项匹配，频带完整覆盖系统；需要转换时必须另建物理接口，首批不做重归一化、相位转换或自动去嵌入。模式/极性标签的真实物理方向仍须后端验证。input/output 不决定无源端口是否可相连。

参数数值有限，单位支持 m/mm/um/Hz/GHz/ohm/deg/1。模块不推断实际参数维度或 DFM 范围；上层器件插件仍需白名单与约束。数据类冻结且嵌套为元组，原 JSON 后续变动不会修改快照。

示例为装配 feed 下的 divider → via → line，以及一个独立的匹配终端模块 unrelated；via 与 line 处于同一显式耦合区域。modified 只改变 via 的 width 参数。预期失效包含 via、line、耦合区域、两个连接、feed 和 system；不包含 divider 的独立模块身份与 unrelated。

## 身份与失效

依赖 key 使用 `module:`、`connection:`、`coupling:`、`system:` 命名空间。`affected(keys)` 求有限闭包，未知 key 拒绝；`invalidated_by(new_index)` 比较旧/新快照并取两图闭包，包含新增、删除和重连。

任务/叠层/构建器/系统 ID 或频带变更使所有节点失效。耦合区域传播是保守的：区域中成员及重叠区域连通闭包均失效，但不存在自动几何邻域探测。上游必须在位置、材料、邻居或软件语义变化时升级相应输入/revision。

`cache_key(node, solver_config_hash=..., evidence_scope=...)` 绑定系统命名空间、传递输入及配置。相同 key 不证明缓存文件未损坏或求解已收敛；使用缓存前仍需独立证据检查。哈希保留数组顺序和原单位，语义等价的重排/单位换算可能额外失效，这是有意的保守行为。返回失效集不删除或覆盖历史文件。

## 已知边界

本轮没有网络 S 参数组合、原生几何相交检测、真实参考面/去嵌入审计、场合成、调度器、持久化缓存或独立验收。物理区域唯一性仅检查声明 ID；reference_plane 相同仅检查声明一致。RequirementBudget、独立 AssemblySpec 与完整 Observation/IntegrationManifest 尚未实现。请勿由静态 VALID 宣称 CAD、DFM、全波或系统性能通过。
