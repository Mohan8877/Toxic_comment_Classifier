from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

IMAGE = "classify-multilingual:v3.0.0-rc1"
PORT = 18099
SERVICE_KEY = "phase12a-bench-key"
REPORT_PATH = Path("reports/v3/phase12a_memory_benchmarks.json")


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def _http_json(url: str, payload: dict | None = None, timeout: float = 60.0) -> tuple[int, dict, float]:
    headers = {"X-Service-Key": SERVICE_KEY}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return resp.status, body, (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as exc:
        return exc.code, {"error": exc.reason}, (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        return 0, {"error": repr(exc)}, (time.perf_counter() - t0) * 1000.0


def _read_cgroup_metrics(container_name: str) -> dict:
    py = (
        "import os; "
        "read = lambda p: int(open(p).read().strip()) if os.path.exists(p) else None; "
        "stat = dict(line.split()[:2] for line in open('/sys/fs/cgroup/memory.stat')) if os.path.exists('/sys/fs/cgroup/memory.stat') else {}; "
        "import json; "
        "print(json.dumps({"
        "'memory_current_mib': round((read('/sys/fs/cgroup/memory.current') or 0) / 1048576, 2), "
        "'memory_peak_mib': round((read('/sys/fs/cgroup/memory.peak') or 0) / 1048576, 2), "
        "'anon_mib': round(int(stat.get('anon', 0)) / 1048576, 2), "
        "'file_mib': round(int(stat.get('file', 0)) / 1048576, 2)"
        "}))"
    )
    proc = _run(["docker", "exec", container_name, "python", "-c", py], check=False)
    if proc.returncode != 0:
        return {"error": proc.stderr.strip()}
    try:
        return json.loads(proc.stdout.strip())
    except Exception:
        return {"raw": proc.stdout.strip()}


def _inspect_oom(container_name: str) -> dict:
    proc = _run(
        ["docker", "inspect", container_name, "--format", "{{.State.OOMKilled}} {{.State.ExitCode}} {{.State.Status}}"],
        check=False,
    )
    parts = proc.stdout.strip().split()
    if len(parts) >= 3:
        return {"oom_killed": parts[0] == "true", "exit_code": int(parts[1]), "status": parts[2]}
    return {"raw": proc.stdout.strip()}


def benchmark_limit(mem_limit: str) -> dict:
    name = f"classify-mem-bench-{mem_limit.replace('.', '_')}"
    _run(["docker", "rm", "-f", name], check=False)
    result: dict = {"memory_limit": mem_limit, "cpus": "2.0"}
    try:
        _run([
            "docker", "run", "-d", "--name", name,
            "--memory", mem_limit, "--memory-swap", mem_limit, "--cpus", "2.0",
            "-p", f"127.0.0.1:{PORT}:8001",
            "-e", f"MULTILINGUAL_SERVICE_API_KEY={SERVICE_KEY}",
            IMAGE,
        ])

        # Wait for /ready
        t_start = time.perf_counter()
        ready = False
        for _ in range(90):
            inspect_state = _inspect_oom(name)
            if inspect_state.get("oom_killed") or inspect_state.get("status") == "exited":
                result["startup_oom_state"] = inspect_state
                break
            code, body, _ = _http_json(f"http://127.0.0.1:{PORT}/ready", timeout=5.0)
            if code == 200 and body.get("ready"):
                ready = True
                break
            time.sleep(1.0)

        result["ready"] = ready
        result["ready_seconds"] = round(time.perf_counter() - t_start, 2)
        if not ready:
            result["final_state"] = _inspect_oom(name)
            return result

        # Cold single request
        cold_code, _, cold_ms = _http_json(
            f"http://127.0.0.1:{PORT}/predict",
            {"comment": "మీరు చాలా మంచి వారు", "language": "te"},
            timeout=60.0,
        )
        result["cold_predict_status"] = cold_code
        result["cold_predict_ms"] = round(cold_ms, 2)
        result["after_cold_cgroup"] = _read_cgroup_metrics(name)

        # Max token length request (>= 192 tokens)
        long_text = " ".join(["నమస్కారం ఈ వీడియో చాలా బాగుంది"] * 45)
        long_code, long_body, long_ms = _http_json(
            f"http://127.0.0.1:{PORT}/predict",
            {"comment": long_text, "language": "te"},
            timeout=60.0,
        )
        result["max_token_status"] = long_code
        result["max_token_ms"] = round(long_ms, 2)
        result["max_token_truncated"] = long_body.get("was_truncated")

        # 8 repeated warm requests
        warm_latencies = []
        warm_statuses = []
        for i in range(8):
            code, _, ms = _http_json(
                f"http://127.0.0.1:{PORT}/predict",
                {"comment": f"यह बहुत अच्छा है {i}", "language": "hi"},
                timeout=30.0,
            )
            warm_statuses.append(code)
            warm_latencies.append(round(ms, 2))
        sorted_lat = sorted(warm_latencies)
        result["warm_statuses"] = warm_statuses
        result["warm_p50_ms"] = sorted_lat[len(sorted_lat) // 2]
        result["warm_p95_ms"] = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))]
        result["after_warm_cgroup"] = _read_cgroup_metrics(name)

        # 4 concurrent requests
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(
                    _http_json,
                    f"http://127.0.0.1:{PORT}/predict",
                    {"comment": f"nuvvu pichi fellow {idx}", "language": "te"},
                    60.0,
                )
                for idx in range(4)
            ]
            conc_results = [f.result() for f in futs]
        result["concurrent_statuses"] = [r[0] for r in conc_results]
        result["concurrent_latencies_ms"] = [round(r[2], 2) for r in conc_results]
        result["after_concurrent_cgroup"] = _read_cgroup_metrics(name)
        result["final_state"] = _inspect_oom(name)
        return result
    finally:
        _run(["docker", "rm", "-f", name], check=False)


def main() -> None:
    limits = ["1g", "1536m", "2g", "3g"]
    results = [benchmark_limit(limit) for limit in limits]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps({"image": IMAGE, "results": results}, indent=2), encoding="utf-8")
    print(json.dumps({"image": IMAGE, "results": results}, indent=2))


if __name__ == "__main__":
    main()
