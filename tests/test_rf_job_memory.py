from xml.etree import ElementTree as ET

import pytest

from tools.hfss.job_memory import ACTIVE, LIMIT, PROFILES, SELECTED, batch_profile, solved_resources, verify


PROFILE = """$begin 'DSOConfig'
    ConfigName='local'
    DesignType='HFSS'
    $begin 'DSOMachineInfo'
        MachineName='localhost'
        IsEnabled=true
        NumCores=4
        RAMPercent=15
    $end 'DSOMachineInfo'
$end 'DSOConfig'
"""


def test_clone_is_job_local_and_preserves_machine(tmp_path):
    path = tmp_path / "settings.xml"
    root = ET.Element("registry")
    groups = ET.SubElement(root, "key", ObjectName="DSOConfigurationsEx")
    hfss = ET.SubElement(groups, "key", ObjectName="HFSS")
    values = ET.SubElement(hfss, "VALUES")
    ET.SubElement(values, "VALUE", ObjectName="local", Value=PROFILE)
    ET.ElementTree(root).write(path)
    original = path.read_bytes()
    cfg = batch_profile(path, "local", "private55", 55)
    assert "RAMPercent=55" in cfg and "'HFSS/RAMLimitPercent'='55'" in cfg
    assert "RAMPercent=15" not in cfg and "NumCores=4" in cfg
    assert path.read_bytes() == original


def test_native_machine_limit_must_match_both_selectors():
    name = "private55"
    machine = PROFILE.replace("'local'",repr(name)).replace("RAMPercent=15","RAMPercent=55")
    values = {ACTIVE:name,SELECTED:name,LIMIT:"55",PROFILES+name:machine}
    verify(values,name,55)
    for key, value in [(ACTIVE,"local"),(SELECTED,"local"),(LIMIT,"40"),
                       (PROFILES+name,machine.replace("RAMPercent=55","RAMPercent=550")),
                       (PROFILES+name,machine.replace("localhost","other"))]:
        with pytest.raises(ValueError):
            verify({**values,key:value},name,55)


def test_solver_profile_reads_actual_resources_and_final_times(tmp_path):
    profile = tmp_path / "solve.prof"
    machine = "  Machine   Name: PC, Memory: 31.8 GB, RAM Limit: 40.000000%, Tasks: 1, Cores: 1"
    raw = "\n".join([machine, "Adaptive Meshing   Elapsed Time: 00:54:17", machine,
                     "Frequency Sweep   Elapsed Time: 00:19:32", "Solution Process   Elapsed Time: 01:13:52"])
    profile.write_text(raw)
    assert solved_resources(profile) == dict(ram_percent=40, tasks=1, cores=1, adaptive_seconds=3257,
                                             sweep_seconds=1172, solve_seconds=4432)
    profile.write_text(raw.replace("40.000000%", "55.000000%", 1))
    with pytest.raises(ValueError, match="conflicting"):
        solved_resources(profile)
    profile.write_text(raw.replace("01:13:52", "in progress"))
    with pytest.raises(ValueError, match="Solution Process"):
        solved_resources(profile)
