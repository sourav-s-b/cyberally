"""Simulation metrics computed on a separate, privileged evaluation channel."""
from statistics import mean


def average(samples):
    return mean(samples) if samples else None


def fraction(count, total):
    return count / total if total else None


class Evaluation:
    def __init__(self):
        self.active = {}
        self.intervals = []
        self.clean_ticks = self.false_positive_ticks = 0
        self.last_tick = None

    def observe(self, tick, observable_hosts, compromised, events):
        """Sample truth once per tick. Reset is needed to establish onset bounds."""
        if tick != (0 if self.last_tick is None else self.last_tick + 1):
            raise ValueError("evaluation requires consecutive samples starting at reset")
        self.last_tick = tick
        compromised = set(compromised) & set(observable_hosts)
        detected = {e["host"] for e in events if e["event_type"] == "detection"}
        clean = set(observable_hosts) - compromised
        self.clean_ticks += len(clean)
        self.false_positive_ticks += len(detected & clean)
        for host in self.active.keys() - compromised:
            self.active.pop(host)["clearance"] = tick
        for host in compromised - self.active.keys():
            self.active[host] = dict(onset=tick if tick else None, detection=None, clearance=None)
            self.intervals.append(self.active[host])
        for host in detected & compromised:
            if self.active[host]["detection"] is None:
                self.active[host]["detection"] = tick

    def summary(self, incidents):
        detected = [i for i in self.intervals if i["detection"] is not None]
        delays = [i["detection"] - i["onset"] for i in detected if i["onset"] is not None]
        recovered = [i["clearance"] - i["detection"] for i in detected
                     if i["clearance"] is not None]
        containment = []
        remediation = []
        for incident in incidents:
            assessed = [row for row in incident["history"] if row["event_type"] == "containment"
                        and row["outcome"] in {"verified", "failed"}]
            if assessed:
                containment.append(assessed[-1]["outcome"] == "verified")
            attempts = {}
            results = {}
            for row in incident["history"]:
                if row["event_type"] == "remediation":
                    attempts[row["event_id"]] = row
                if row["event_type"] == "clearance" and row["outcome"] in {"verified", "failed"}:
                    reference = row["evidence"].get("remediation_event_id")
                    if reference in attempts and attempts[reference]["host"] == row["host"]:
                        results[reference] = row["outcome"] == "verified"
            remediation.extend(results.values())
        missing = []
        if not containment:
            missing.append("A verified containment channel")
        if not remediation:
            missing.append("Verified clearance attributed to a remediation attempt")
        return {
            "time_unit": "sim_tick",
            "mttd_ticks": average(delays),
            "mttd_samples": len(delays),
            "mttr_ticks": average(recovered),
            "mttr_samples": len(recovered),
            "mttr_basis": "Detection to absence of Red sessions in evaluation truth",
            "detection_rate": fraction(len(detected), len(self.intervals)),
            "compromise_intervals": len(self.intervals),
            "undetected_intervals": len(self.intervals) - len(detected),
            "detected_unrecovered_intervals": len(detected) - len(recovered),
            "onset_left_censored": sum(i["onset"] is None for i in self.intervals),
            "false_positive_rate": fraction(self.false_positive_ticks, self.clean_ticks),
            "false_positive_host_ticks": self.false_positive_ticks,
            "clean_host_ticks": self.clean_ticks,
            "containment_rate": fraction(sum(containment), len(containment)),
            "containment_assessments": len(containment),
            "remediation_success_rate": fraction(sum(remediation), len(remediation)),
            "remediation_assessments": len(remediation),
            "missing_evidence": missing,
            "observable_unresolved_incidents": sum(i["status"] != "cleared" for i in incidents),
            "failed_responses": sum(i["failed_responses"] for i in incidents),
        }
