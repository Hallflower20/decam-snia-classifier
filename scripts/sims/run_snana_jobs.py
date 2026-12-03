#!/usr/bin/env python3
"""Run N independent ``snlc_sim.exe`` jobs with bounded concurrency and write a JSON manifest.

Replaces SNANA's BATCH_INFO / submit_batch_jobs machinery for this project. Each job is one
``snlc_sim.exe`` process with its own GENVERSION and RANSEED, so jobs are embarrassingly parallel and
can be spread over the login node (small concurrency), one sbatch allocation, or a Slurm job array
(``--shard`` / ``SLURM_ARRAY_TASK_ID``).

Plan file (JSON)::

    {
      "description": "free text",
      "groups": [
        {"name": "ia_datalike",                      # informational
         "input": "sims/snana/decam_v1/sim_ia.input",  # relative to the plan file's directory or absolute
         "genversion": "DECAMV1_PILOT_IA",           # base; jobs get suffix -0001, -0002, ...
         "njobs": 4,                                 # number of independent snlc_sim.exe processes
         "ranseed_base": 1000,                       # job i uses ranseed_base + i (must be disjoint across groups)
         "ngen": {"NGENTOT_LC": 500},                # or {"NGEN_SEASON": 1.0} / {"NGEN_LC": 200}; per job
         "overrides": {"GENRANGE_REDSHIFT": "0.05 1.2"}},   # optional extra command-line key/value pairs
        ...
      ]
    }

Usage::

    source scripts/sims/snana_env.sh
    python3 scripts/sims/run_snana_jobs.py PLAN.json --max-parallel 4            # login node (<= 8)
    python3 scripts/sims/run_snana_jobs.py PLAN.json                             # inside sbatch: uses SLURM cpus
    python3 scripts/sims/run_snana_jobs.py PLAN.json --shard 3/10                # subset i::n of all jobs
    python3 scripts/sims/run_snana_jobs.py PLAN.json --dry-run                   # print commands only
    python3 scripts/sims/run_snana_jobs.py --merge-manifests OUT.json M1.json M2.json ...

Manifest entries record: job name, GENVERSION, input path + SHA-256 of the input and every
INPUT_FILE_INCLUDE (recursively), command line, RANSEED, NGEN keys, return code, wall and CPU time
(user+sys of the child via wait4), max RSS, NLC_WRITE / NGEN parsed from the GENVERSION README, output
directory size, and SNANA git SHA + SNDATA_ROOT name. Only the Python standard library is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

LOGIN_MAX_PARALLEL = 8  # machine rule: <= 8 cores on the shared login node
RSS_LIMIT_GB = 1.5      # machine rule: each snana job <= 1.5 GB RSS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expand_env(s: str) -> str:
    return os.path.expandvars(s)


def input_closure(path: Path, seen: dict | None = None) -> dict:
    """Return {path: sha256} for an input file and all INPUT_FILE_INCLUDE files (recursive)."""
    seen = {} if seen is None else seen
    path = path.resolve()
    if str(path) in seen:
        return seen
    seen[str(path)] = sha256_file(path)
    for line in path.read_text(errors="replace").splitlines():
        line = line.split("#", 1)[0].strip()
        m = re.match(r"INPUT_FILE_INCLUDE\s*:\s*(\S+)", line)
        if m:
            inc = Path(expand_env(m.group(1)))
            if not inc.is_absolute():
                inc = path.parent / inc
            if inc.exists():
                input_closure(inc, seen)
            else:
                seen[str(inc)] = "MISSING"
    return seen


def snana_provenance() -> dict:
    prov = {"host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID")}
    sd = os.environ.get("SNANA_DIR")
    if sd:
        try:
            prov["snana_git_sha"] = subprocess.run(["git", "-C", sd, "rev-parse", "HEAD"], capture_output=True,
                                                   text=True, check=True).stdout.strip()
            prov["snana_git_describe"] = subprocess.run(["git", "-C", sd, "describe", "--tags", "--always"],
                                                        capture_output=True, text=True).stdout.strip()
        except Exception as exc:  # noqa: BLE001
            prov["snana_git_sha"] = f"unknown ({exc})"
    sr = os.environ.get("SNDATA_ROOT")
    if sr:
        vfile = Path(sr) / "AAA_README_VERSION.txt"
        prov["sndata_root"] = str(Path(sr).resolve())
        prov["sndata_root_version_file"] = vfile.read_text().strip()[:200] if vfile.exists() else None
    for k in ("PLASTICC_MODELS", "PLASTICC_ROOT", "PATH_SNDATA_SIM"):
        prov[k] = os.environ.get(k)
    return prov


def build_jobs(plan: dict, plan_dir: Path) -> list[dict]:
    jobs = []
    seeds = set()
    for g in plan["groups"]:
        inp = Path(expand_env(g["input"]))
        if not inp.is_absolute():
            inp = (plan_dir / inp).resolve()
        njobs = int(g.get("njobs", 1))
        for i in range(njobs):
            seed = int(g["ranseed_base"]) + i
            if seed in seeds:
                raise SystemExit(f"duplicate RANSEED {seed} in plan (group {g['name']})")
            seeds.add(seed)
            gv = f"{g['genversion']}-{i + 1:04d}"
            jobs.append({"group": g["name"], "name": gv, "input": str(inp), "genversion": gv, "ranseed": seed,
                         "ngen": dict(g.get("ngen", {})), "overrides": dict(g.get("overrides", {})),
                         "labels": dict(g.get("labels", {}))})
    names = [j["genversion"] for j in jobs]
    if len(names) != len(set(names)):
        raise SystemExit("duplicate GENVERSION names in plan")
    return jobs


def job_command(job: dict, exe: str) -> list[str]:
    # snlc_sim.exe ignores the PATH_SNDATA_SIM *environment* variable (writes to $SNDATA_ROOT/SIM), so it is
    # always passed as an input key.
    cmd = [exe, job["input"], "GENVERSION", job["genversion"], "RANSEED", str(job["ranseed"]),
           "PATH_SNDATA_SIM", os.environ["PATH_SNDATA_SIM"]]
    for k, v in job["ngen"].items():
        cmd += [k, str(v)]
    for k, v in job["overrides"].items():
        cmd += [k] + shlex.split(str(v))
    return cmd


def parse_readme(gvdir: Path, genversion: str) -> dict:
    """Parse NGEN/NLC_WRITE etc. from the SNANA GENVERSION README (YAML-ish key: value lines)."""
    out: dict = {}
    readme = gvdir / f"{genversion}.README"
    if not readme.exists():
        return out
    txt = readme.read_text(errors="replace")
    for key in ("NGENLC_TOT", "NGENLC_WRITE", "NGENSPEC_WRITE", "NGEN_ALL", "NGENLC_WRITE_TOT",
                "NGEN_PER_SEASON", "CPU_MINUTES", "ABORT_IF_ZERO", "NGEN_REJECT_SEARCHEFF",
                "NREJECT_SEARCHEFF", "NREJECT_CUTWIN", "EFF(SEARCH+CUTS)", "NOBS_UNDEFINED"):
        m = re.search(r"^\s*" + re.escape(key) + r"\s*:\s*([-+0-9.eE]+)", txt, re.M)
        if m:
            try:
                out[key] = float(m.group(1)) if any(c in m.group(1) for c in ".eE") else int(m.group(1))
            except ValueError:
                out[key] = m.group(1)
    return out


def gzip_outputs(gvdir: Path) -> None:
    """gzip HEAD/PHOT FITS and the DUMP (snlc_sim.exe alone writes them uncompressed; readers accept .gz)."""
    files = [f for f in gvdir.iterdir() if f.is_file() and (f.name.endswith(".FITS") or f.name.endswith(".DUMP"))]
    if files:
        subprocess.run(["gzip", "-n", "-f"] + [str(f) for f in files], check=True)


def dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def _no_core():  # never leave multi-GB core dumps in the repo / sim dirs
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run_one(job: dict, exe: str, log_dir: Path, simout: Path) -> subprocess.Popen:
    log = open(log_dir / f"{job['genversion']}.LOG", "w")
    cmd = job_command(job, exe)
    log.write("# " + " ".join(shlex.quote(c) for c in cmd) + "\n")
    log.flush()
    # run from the input file's directory so relative INPUT_FILE_INCLUDE resolves as upstream intends
    proc = subprocess.Popen(cmd, cwd=str(Path(job["input"]).parent), stdout=log, stderr=subprocess.STDOUT,
                            preexec_fn=_no_core)
    proc._log = log  # type: ignore[attr-defined]
    proc._t0 = time.time()  # type: ignore[attr-defined]
    return proc


def default_parallel() -> int:
    for var in ("SLURM_CPUS_ON_NODE", "SLURM_CPUS_PER_TASK", "SLURM_NTASKS"):
        v = os.environ.get(var)
        if v and os.environ.get("SLURM_JOB_ID"):
            try:
                return max(1, int(v.split("(")[0]))
            except ValueError:
                pass
    return 4


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", nargs="?", help="plan JSON")
    ap.add_argument("--max-parallel", type=int, default=None)
    ap.add_argument("--allow-many-on-login", action="store_true",
                    help=f"permit > {LOGIN_MAX_PARALLEL} concurrent jobs outside Slurm (don't)")
    ap.add_argument("--shard", default=None, help="i/n: run jobs with index %% n == i (default from SLURM_ARRAY_*)")
    ap.add_argument("--manifest", default=None, help="manifest path (default <PATH_SNDATA_SIM>/manifests/<plan>.json)")
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--exe", default="snlc_sim.exe")
    ap.add_argument("--skip-done", action="store_true", help="skip jobs whose GENVERSION README reports success")
    ap.add_argument("--no-gzip", action="store_true", help="keep FITS/DUMP uncompressed (default: gzip -n after success)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default=None, help="regex on GENVERSION to restrict jobs")
    ap.add_argument("--merge-manifests", nargs="+", default=None, metavar="OUT IN...",
                    help="merge shard manifests: first arg is output, rest are inputs")
    args = ap.parse_args(argv)

    if args.merge_manifests:
        out, *ins = args.merge_manifests
        merged = {"merged_from": ins, "jobs": []}
        for p in ins:
            m = json.loads(Path(p).read_text())
            merged.setdefault("plan", m.get("plan"))
            merged.setdefault("plan_sha256", m.get("plan_sha256"))
            merged.setdefault("provenance", m.get("provenance"))
            merged["jobs"].extend(m["jobs"])
        merged["n_ok"] = sum(j.get("status") == "ok" for j in merged["jobs"])
        merged["n_jobs"] = len(merged["jobs"])
        Path(out).write_text(json.dumps(merged, indent=1))
        print(f"merged {len(ins)} manifests -> {out} ({merged['n_ok']}/{merged['n_jobs']} ok)")
        return 0

    if not args.plan:
        ap.error("plan required")
    plan_path = Path(args.plan).resolve()
    plan = json.loads(plan_path.read_text())
    simout = Path(os.environ.get("PATH_SNDATA_SIM", ""))
    if not os.environ.get("SNANA_DIR") or not simout.is_dir():
        raise SystemExit("source scripts/sims/snana_env.sh first (SNANA_DIR / PATH_SNDATA_SIM)")
    jobs = build_jobs(plan, plan_path.parent)
    for idx, j in enumerate(jobs):
        j["index"] = idx

    shard = args.shard
    if shard is None and os.environ.get("SLURM_ARRAY_TASK_ID") and os.environ.get("SLURM_ARRAY_TASK_COUNT"):
        shard = f"{os.environ['SLURM_ARRAY_TASK_ID']}/{os.environ['SLURM_ARRAY_TASK_COUNT']}"
    shard_tag = ""
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        jobs = [j for j in jobs if j["index"] % n == i]
        shard_tag = f".shard{i:03d}of{n:03d}"
    if args.only:
        jobs = [j for j in jobs if re.search(args.only, j["genversion"])]

    in_slurm = bool(os.environ.get("SLURM_JOB_ID"))
    maxp = args.max_parallel or default_parallel()
    if not in_slurm and maxp > LOGIN_MAX_PARALLEL and not args.allow_many_on_login:
        print(f"[run_snana_jobs] outside Slurm: capping concurrency {maxp} -> {LOGIN_MAX_PARALLEL}")
        maxp = LOGIN_MAX_PARALLEL

    exe = args.exe
    if "/" not in exe:
        exe = str(Path(os.environ["SNANA_DIR"]) / "bin" / exe)
    log_dir = Path(args.log_dir) if args.log_dir else simout / "logs" / plan_path.stem
    log_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest) if args.manifest else simout / "manifests" / f"{plan_path.stem}{shard_tag}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    closures = {}
    for j in jobs:
        if j["input"] not in closures:
            closures[j["input"]] = input_closure(Path(j["input"]))
        j["input_sha256"] = closures[j["input"]]
        j["command"] = " ".join(shlex.quote(c) for c in job_command(j, exe))

    manifest = {"plan": str(plan_path), "plan_sha256": sha256_file(plan_path),
                "description": plan.get("description"), "shard": shard, "max_parallel": maxp,
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "provenance": snana_provenance(), "jobs": []}

    if args.dry_run:
        for j in jobs:
            print(j["command"])
        print(f"[dry-run] {len(jobs)} jobs, max_parallel={maxp}")
        return 0

    def write_manifest():
        manifest["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        manifest["n_jobs"] = len(jobs)
        manifest["n_ok"] = sum(r.get("status") == "ok" for r in manifest["jobs"])
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=1))
        tmp.replace(manifest_path)

    pending = list(jobs)
    running: dict[int, tuple[subprocess.Popen, dict]] = {}
    n_fail = 0
    while pending or running:
        while pending and len(running) < maxp:
            j = pending.pop(0)
            gvdir = simout / j["genversion"]
            if args.skip_done:
                info = parse_readme(gvdir, j["genversion"])
                if info.get("NGENLC_WRITE", 0) and (gvdir / f"{j['genversion']}.LIST").exists():
                    rec = dict(j, status="ok", skipped=True, readme=info, out_bytes=dir_bytes(gvdir))
                    manifest["jobs"].append(rec)
                    continue
            p = run_one(j, exe, log_dir, simout)
            running[p.pid] = (p, j)
            print(f"[run_snana_jobs] start {j['genversion']} seed={j['ranseed']} pid={p.pid}", flush=True)
        if not running:
            break
        pid, status, ru = os.wait4(-1, 0)
        if pid not in running:
            continue
        p, j = running.pop(pid)
        # negative = killed by signal (e.g. -11 segfault); works on python 3.8 (no os.waitstatus_to_exitcode)
        p.returncode = -os.WTERMSIG(status) if os.WIFSIGNALED(status) else os.WEXITSTATUS(status)
        p._log.close()  # type: ignore[attr-defined]
        gvdir = simout / j["genversion"]
        info = parse_readme(gvdir, j["genversion"])
        logtxt = (log_dir / f"{j['genversion']}.LOG").read_text(errors="replace")
        aborted = "ABORT" in logtxt and "FATAL" in logtxt
        ok = p.returncode == 0 and not aborted and gvdir.exists()
        if ok and not args.no_gzip:
            gzip_outputs(gvdir)
        rec = dict(j)
        rec.update({"status": "ok" if ok else "failed", "returncode": p.returncode,
                    "wall_s": round(time.time() - p._t0, 2),  # type: ignore[attr-defined]
                    "cpu_s": round(ru.ru_utime + ru.ru_stime, 2), "maxrss_mb": round(ru.ru_maxrss / 1024, 1),
                    "readme": info, "nlc_write": info.get("NGENLC_WRITE"), "out_dir": str(gvdir),
                    "out_bytes": dir_bytes(gvdir), "log": str(log_dir / f"{j['genversion']}.LOG")})
        if rec["maxrss_mb"] > RSS_LIMIT_GB * 1024:
            rec["warning"] = f"max RSS {rec['maxrss_mb']} MB exceeds {RSS_LIMIT_GB} GB budget"
        if not ok:
            n_fail += 1
            tail = [ln for ln in logtxt.splitlines() if "ABORT" in ln or "FATAL" in ln or "ERROR" in ln][-5:]
            rec["error_tail"] = tail
        manifest["jobs"].append(rec)
        print(f"[run_snana_jobs] done  {j['genversion']} status={rec['status']} cpu={rec['cpu_s']}s "
              f"rss={rec['maxrss_mb']}MB nlc_write={rec['nlc_write']}", flush=True)
        write_manifest()
    write_manifest()
    print(f"[run_snana_jobs] finished: {manifest['n_ok']}/{len(jobs)} ok, manifest {manifest_path}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
