"""Bounded Linux loopback parity and timing checks. Run from the workspace root."""

import concurrent.futures
import contextlib
import http.client
import json
import pathlib
import subprocess
import sys
import time

gpu = "--gpu" in sys.argv
target = pathlib.Path("target/debug" if gpu else "target/release")
device = "gpu" if gpu else "cpu"
clock = time.perf_counter
api = "/v1/completions"


def memory(pid: int) -> dict[str, int]:
    return {
        line.split(":")[0]: int(line.split()[1])
        for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines()
        if line.startswith(("VmRSS", "VmHWM"))
    }


@contextlib.contextmanager
def server(bundle: str, *flags: str):
    start = clock()
    p = subprocess.Popen(
        [
            target / "tiny-serve",
            "--device",
            device,
            "--bundle",
            bundle,
            "--bind",
            "127.0.0.1:0",
            *flags,
        ],
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        for line in p.stderr:
            print(line.strip(), flush=True)
            if line.startswith("listening "):
                print("startup", clock() - start, memory(p.pid))
                yield line.split()[1], p.pid
                return
        raise RuntimeError("startup failed")
    finally:
        p.terminate()
        try:
            assert p.wait(timeout=15) == 0
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            raise


def fetch(addr: str, data: dict | None = None, path: str = api):
    start = clock()
    with contextlib.closing(http.client.HTTPConnection(addr, timeout=40)) as c:
        c.request(
            "POST" if data else "GET",
            path,
            json.dumps(data) if data else None,
            {"Content-Type": "application/json"},
        )
        r = c.getresponse()
        stamps = []
        if r.getheader("Content-Type", "").startswith("text/event-stream"):
            events = []
            for line in r:
                if line.startswith(b"data: "):
                    stamps.append(clock() - start)
                    events.append(json.loads(line[6:]))
            result = events.pop()
            stamps.pop()
            assert [e["id"] for e in events] == result["generated_token_ids"]
            assert (
                "".join(e["text"] for e in events) + result.pop("tail")
                == result["generated_text"]
            )
        else:
            result = json.loads(r.read())
        return r.status, result, clock() - start, stamps


def direct(bundle: str, data: dict):
    args = [
        target / "tiny-generate",
        "--device",
        device,
        "--bundle",
        bundle,
        "--format",
        "json",
    ]
    for key, value in data.items():
        args.append("--" + key.replace("_", "-"))
        if value is not True:
            args.append(str(value))
    return json.loads(subprocess.check_output(args, timeout=90))


def compare(addr: str, bundle: str, data: dict):
    cli = direct(bundle, data)
    code, result, elapsed, _ = fetch(addr, data)
    assert code == 200, result
    for key in (
        "prompt_token_ids",
        "generated_token_ids",
        "generated_text",
        "text",
        "stop_reason",
        "generated_token_count",
        "kv_cache",
    ):
        assert cli[key] == result[key], (key, cli[key], result[key])
    _, streamed, total, stamps = fetch(addr, dict(data, stream=True))
    assert streamed == result
    print("match", data, cli["generate_seconds"], elapsed, total, stamps, flush=True)


def bench(addr: str, pid: int, bundle: str):
    data = {"prompt": "Once upon a time", "max_new_tokens": 32}
    for path in ("/health", "/ready", "/v1/model", api, api):
        cmd = ["curl", "-fsSN", f"http://{addr}{path}"]
        if path == api:
            cmd += ["-H", "Content-Type: application/json", "-d", json.dumps(data)]
            data["stream"] = True
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, timeout=10)
    data.pop("stream")
    for mode in ({}, {"no_cache": True}):
        for _ in range(4):
            compare(addr, bundle, data | mode)
    for n in (1, 2, 4, 10):
        with concurrent.futures.ThreadPoolExecutor(n) as pool:
            for _ in range(3):
                start = clock()
                jobs = [pool.submit(fetch, addr, data) for _ in range(n)]
                peak = [0, 0, 0]
                while not all(j.done() for j in jobs):
                    ready = fetch(addr, path="/ready")[1]
                    peak = list(
                        map(
                            max,
                            peak,
                            [ready["active"], ready["queued"], memory(pid)["VmRSS"]],
                        )
                    )
                    time.sleep(0.005)
                print(
                    "burst",
                    n,
                    clock() - start,
                    peak,
                    [
                        (c, r.get("generated_token_count"), t)
                        for c, r, t, _ in (j.result() for j in jobs)
                    ],
                )
    with contextlib.closing(http.client.HTTPConnection(addr, timeout=10)) as c:
        c.request(
            "POST",
            api,
            json.dumps(dict(data, stream=True, no_cache=True, max_new_tokens=64)),
            {"Content-Type": "application/json"},
        )
        r = c.getresponse()
        assert r.readline().startswith(b"event: token")
        with contextlib.closing(
            http.client.HTTPConnection(addr, timeout=10)
        ) as waiting:
            waiting.request(
                "POST", api, json.dumps(data), {"Content-Type": "application/json"}
            )
            start = clock()
            while not (queued := fetch(addr, path="/ready")[1])["queued"]:
                assert clock() - start < 1
            assert queued["active"] == queued["queued"] == 1
        start = clock()
        while fetch(addr, path="/ready")[1]["queued"]:
            assert clock() - start < 1
        assert fetch(addr, path="/ready")[1]["active"] == 1
        print("queue release", clock() - start)
        start = clock()
        r.close()
    while fetch(addr, path="/ready")[1]["active"]:
        assert clock() - start < 3
    print("disconnect recovery", clock() - start, memory(pid))
    assert fetch(addr, data)[0] == 200


if __name__ == "__main__":
    for i, bundle in enumerate(sys.argv[1 + int(gpu) :]):
        with server(bundle) as (addr, pid):
            for options in (
                {},
                {
                    "seed": 42,
                    "temperature": 0.8,
                    "top_k": 40,
                    "top_p": 0.95,
                    "no_cache": True,
                },
            ):
                compare(addr, bundle, dict(prompt="Once", max_new_tokens=4, **options))
            if not gpu and i == 0:
                bench(addr, pid, bundle)
        if not gpu and i == 0:
            with server(bundle, "--request-timeout-ms", "20") as (addr, pid):
                for _ in range(3):
                    status, body, elapsed, _ = fetch(
                        addr, {"prompt": "Once", "max_new_tokens": 64, "no_cache": True}
                    )
                    print("deadline", status, body, elapsed)
                    assert status == 504
