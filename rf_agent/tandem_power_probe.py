"""Choose and test an intact high-power command at the weakest predicted frequency."""
import numpy as np


def port_power(matrix):
    """Partition unit incident power for a terminated P2 and a driven P1."""
    s = np.asarray(matrix)
    if s.shape[-2:] != (2, 2) or not np.isfinite(s).all():
        raise ValueError("Invalid two-port")
    reflected = abs(s[..., 0, 0]) ** 2
    transmitted = abs(s[..., 1, 0]) ** 2
    residual = 1 - reflected - transmitted
    if np.any(residual < -1e-6) or np.any(1 - transmitted <= 1e-9):
        raise ValueError("Power partition is active or its reflected share is undefined")
    return dict(reflected=reflected, transmitted=transmitted, residual=residual,
                reflected_share=reflected / (1 - transmitted))


def propose(case):
    from .tandem_power_ledger import power_record
    record = power_record(case)
    site, = (row for row in record["prediction"]["lowest_output"] if row["level"] == 1)
    plan = case["details"]["tandem_power_ledger"]
    score = site["reflection"] / (1 - site["output"])
    return dict(case_id=case["id"], observed=record["observed"], evidence=[plan["parent_project"], *record["evidence"]],
                prediction=dict(notice=record["prediction"]["notice"], site=site, reflected_share=score),
                proposal=dict(action="probe_loaded_high_power", code=site["code"], a_v=site["a_v"], b_v=site["b_v"],
                              mhz=site["mhz"], adaptive_ghz=site["mhz"] / 1000, threshold=0.5,
                              observable="P1 reflected power divided by all power not delivered to matched P2.",
                              fixed="Original printed copper and explicit SMV1232 package boundaries; fixed high-level codebook.",
                              decisions=["Inspect the internal loss and radiation budget.", "Investigate input matching at this command."],
                              uncertainty="Compare the final three mesh passes at the selected frequency; report a threshold crossing as unresolved."))
