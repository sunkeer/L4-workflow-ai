#!/usr/bin/env python3
"""Qwen3-VL-30B-A3B 多并行方案 serving 压测编排（在容器内运行）。

对每个并行配置：拉起 vLLM OpenAI server -> 健康检查 -> vllm bench serve -> 关停。
结果写入 <outdir>/summary.json，每个配置另存 bench 原始 json 与 server 日志。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

MODEL = os.environ.get("BENCH_MODEL", "")
IMAGE = os.environ.get("BENCH_IMAGE", "")

# 每个配置：name -> 若干实例，每个实例 (tp, ep, devices, port)
CONFIGS = {
    "tp2x1":  [dict(tp=2, ep=False, devices="0,1", port=8101)],
    "tp4x1":  [dict(tp=4, ep=False, devices="0,1,2,3", port=8101)],
    "tp8x1":  [dict(tp=8, ep=False, devices="0,1,2,3,4,5,6,7", port=8101)],
    "tp4ep1x1": [dict(tp=4, ep=True, devices="0,1,2,3", port=8101)],
    "tp4x2":  [dict(tp=4, ep=False, devices="0,1,2,3", port=8101),
               dict(tp=4, ep=False, devices="4,5,6,7", port=8102)],
    "tp2x4":  [dict(tp=2, ep=False, devices="0,1", port=8101),
               dict(tp=2, ep=False, devices="2,3", port=8102),
               dict(tp=2, ep=False, devices="4,5", port=8103),
               dict(tp=2, ep=False, devices="6,7", port=8104)],
}

SERVED_NAME = "qwen3vl"


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def http_json(url: str, timeout: float = 10.0):
    req = urllib.request.Request(url, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def http_post(url: str, payload: dict, timeout: float = 180.0):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def wait_health(port: int, timeout: float, proc: subprocess.Popen, logpath: Path) -> bool:
    deadline = time.time() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            log(f"server on {port} exited early rc={proc.returncode}")
            return False
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(3)
    log(f"health timeout on {port}, tail of {logpath}")
    return False


def start_instance(inst: dict, outdir: Path, no_eager: bool, max_num_seqs: int):
    port = inst["port"]
    logpath = outdir / f"server_{port}.log"
    env = dict(os.environ)
    env["ROCR_VISIBLE_DEVICES"] = inst["devices"]
    env["VLLM_USE_FUSED_RMS_ROPE"] = "0"
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("HIP_VISIBLE_DEVICES", None)

    cmd = [
        shutil.which("vllm") or "vllm", "serve", MODEL,
        "--served-model-name", SERVED_NAME,
        "--port", str(port),
        "--host", "127.0.0.1",
        "--tensor-parallel-size", str(inst["tp"]),
        "--max-model-len", "4096",
        "--max-num-seqs", str(max_num_seqs),
        "--gpu-memory-utilization", "0.90",
        "--trust-remote-code",
        "--disable-log-requests",
    ]
    if inst["ep"]:
        cmd.append("--enable-expert-parallel")
    if no_eager:
        cmd.append("--enforce-eager")

    logfile = open(logpath, "w")
    proc = subprocess.Popen(cmd, stdout=logfile, stderr=subprocess.STDOUT,
                            env=env, start_new_session=True)
    log(f"started port={port} tp={inst['tp']} ep={inst['ep']} dev={inst['devices']} pid={proc.pid}")
    return proc, logfile, logpath


def stop_instance(proc: subprocess.Popen):
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=45)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


def health_check(port: int) -> dict:
    """服务可用性：/health、/v1/models、纯文本、图文。"""
    base = f"http://127.0.0.1:{port}"
    result: dict = {}
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=10) as r:
            result["health"] = r.status
    except Exception as exc:
        result["health"] = f"ERR {exc}"

    try:
        models = http_json(f"{base}/v1/models")
        result["models"] = [m.get("id") for m in models.get("data", [])]
    except Exception as exc:
        result["models"] = f"ERR {exc}"

    try:
        t0 = time.perf_counter()
        out = http_post(f"{base}/v1/chat/completions", {
            "model": SERVED_NAME,
            "messages": [{"role": "user", "content": "用一句话说明什么是张量并行。"}],
            "max_tokens": 64, "temperature": 0,
        })
        txt = out["choices"][0]["message"]["content"]
        result["text"] = {"ok": True, "seconds": round(time.perf_counter() - t0, 3),
                          "answer": txt.strip()[:120],
                          "usage": out.get("usage")}
    except Exception as exc:
        result["text"] = {"ok": False, "error": str(exc)}

    try:
        import base64
        b64 = base64.b64encode(Path(IMAGE).read_bytes()).decode()
        t0 = time.perf_counter()
        out = http_post(f"{base}/v1/chat/completions", {
            "model": SERVED_NAME,
            "messages": [{"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text",
                 "text": "图中有几个红色圆形、几个蓝色方形？分别在哪个区域？简洁回答。"},
            ]}],
            "max_tokens": 128, "temperature": 0,
        })
        txt = out["choices"][0]["message"]["content"]
        result["image"] = {"ok": True, "seconds": round(time.perf_counter() - t0, 3),
                           "answer": txt.strip()[:160],
                           "usage": out.get("usage")}
    except Exception as exc:
        result["image"] = {"ok": False, "error": str(exc)}
    return result


def run_bench(port: int, outdir: Path, concurrency: int, num_prompts: int,
              input_len: int, output_len: int, tag: str) -> dict:
    resfile = outdir / f"bench_{tag}_c{concurrency}.json"
    cmd = [
        shutil.which("vllm") or "vllm", "bench", "serve",
        "--backend", "openai-chat",
        "--base-url", f"http://127.0.0.1:{port}",
        "--endpoint", "/v1/chat/completions",
        "--model", SERVED_NAME,
        "--tokenizer", MODEL,
        "--dataset-name", "random",
        "--random-input-len", str(input_len),
        "--random-output-len", str(output_len),
        "--num-prompts", str(num_prompts),
        "--max-concurrency", str(concurrency),
        "--request-rate", "inf",
        "--ignore-eos",
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "50,95,99",
        "--save-result",
        "--result-dir", str(outdir),
        "--result-filename", resfile.name,
    ]
    log(f"bench c={concurrency} prompts={num_prompts} in={input_len} out={output_len}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    (outdir / f"bench_{tag}_c{concurrency}.log").write_text(
        proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    if resfile.exists():
        data = json.loads(resfile.read_text(encoding="utf-8"))
        return {
            "concurrency": concurrency,
            "num_prompts": num_prompts,
            "request_throughput_req_s": data.get("request_throughput"),
            "output_throughput_tok_s": data.get("output_throughput"),
            "total_token_throughput_tok_s": data.get("total_token_throughput"),
            "mean_ttft_ms": data.get("mean_ttft_ms"),
            "p99_ttft_ms": data.get("p99_ttft_ms"),
            "mean_tpot_ms": data.get("mean_tpot_ms"),
            "mean_itl_ms": data.get("mean_itl_ms"),
            "p99_itl_ms": data.get("p99_itl_ms"),
            "mean_e2el_ms": data.get("mean_e2el_ms"),
            "p99_e2el_ms": data.get("p99_e2el_ms"),
            "completed": data.get("completed"),
            "duration_s": data.get("duration"),
        }
    return {"concurrency": concurrency, "error": "no result json",
            "rc": proc.returncode, "tail": (proc.stdout + proc.stderr)[-1500:]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="", help="模型路径，默认取环境变量 BENCH_MODEL")
    ap.add_argument("--image", default="", help="健康检查用图片，默认取 BENCH_IMAGE")
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--concurrency", default="1,8,32")
    ap.add_argument("--num-prompts", type=int, default=32)
    ap.add_argument("--input-len", type=int, default=1024)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--eager", action="store_true", help="加 --enforce-eager")
    ap.add_argument("--health-only", action="store_true")
    ap.add_argument("--startup-timeout", type=float, default=900)
    args = ap.parse_args()
    global MODEL, IMAGE
    if args.model:
        MODEL = args.model
    if args.image:
        IMAGE = args.image
    if not MODEL:
        ap.error("需要 --model 或环境变量 BENCH_MODEL")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    insts = CONFIGS[args.config]
    summary: dict = {
        "config": args.config,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "instances": insts,
        "enforce_eager": args.eager,
        "max_num_seqs": args.max_num_seqs,
        "bench_shape": {"input_len": args.input_len, "output_len": args.output_len,
                        "num_prompts": args.num_prompts,
                        "concurrency": args.concurrency},
    }

    procs = []
    t_start = time.perf_counter()
    try:
        for inst in insts:
            procs.append(start_instance(inst, outdir, args.eager, args.max_num_seqs))
        for inst, (proc, _lf, logpath) in zip(insts, procs):
            if not wait_health(inst["port"], args.startup_timeout, proc, logpath):
                summary["status"] = f"startup_failed_port_{inst['port']}"
                return_code = 1
                return return_code
        summary["startup_seconds"] = round(time.perf_counter() - t_start, 2)
        log(f"all instances healthy in {summary['startup_seconds']}s")

        summary["health"] = {str(i["port"]): health_check(i["port"]) for i in insts}
        for port, h in summary["health"].items():
            log(f"health {port}: text={h.get('text', {}).get('ok')} image={h.get('image', {}).get('ok')}")

        if not args.health_only:
            levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
            for lvl in levels:
                per_port = {}
                if len(insts) == 1:
                    per_port[str(insts[0]["port"])] = run_bench(
                        insts[0]["port"], outdir, lvl, args.num_prompts,
                        args.input_len, args.output_len, args.config)
                else:
                    # 多实例：并发压测后求和
                    running = []
                    for inst in insts:
                        tag = f"{args.config}_p{inst['port']}"
                        running.append((inst["port"], subprocess.Popen(
                            [shutil.which("vllm") or "vllm", "bench", "serve",
                             "--backend", "openai-chat",
                             "--base-url", f"http://127.0.0.1:{inst['port']}",
                             "--endpoint", "/v1/chat/completions",
                             "--model", SERVED_NAME, "--tokenizer", MODEL,
                             "--dataset-name", "random",
                             "--random-input-len", str(args.input_len),
                             "--random-output-len", str(args.output_len),
                             "--num-prompts", str(args.num_prompts),
                             "--max-concurrency", str(lvl),
                             "--request-rate", "inf", "--ignore-eos",
                             "--percentile-metrics", "ttft,tpot,itl,e2el",
                             "--metric-percentiles", "50,95,99",
                             "--save-result", "--result-dir", str(outdir),
                             "--result-filename", f"bench_{tag}_c{lvl}.json"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
                    for port, p in running:
                        out, _ = p.communicate()
                        (outdir / f"bench_{args.config}_p{port}_c{lvl}.log").write_text(
                            out or "", encoding="utf-8")
                    for inst in insts:
                        f = outdir / f"bench_{args.config}_p{inst['port']}_c{lvl}.json"
                        if f.exists():
                            d = json.loads(f.read_text(encoding="utf-8"))
                            per_port[str(inst["port"])] = {
                                "request_throughput_req_s": d.get("request_throughput"),
                                "output_throughput_tok_s": d.get("output_throughput"),
                                "mean_ttft_ms": d.get("mean_ttft_ms"),
                                "mean_tpot_ms": d.get("mean_tpot_ms"),
                                "mean_itl_ms": d.get("mean_itl_ms"),
                                "mean_e2el_ms": d.get("mean_e2el_ms"),
                                "p99_ttft_ms": d.get("p99_ttft_ms"),
                            }
                agg = {
                    "instances": len(insts),
                    "output_throughput_tok_s": round(sum(
                        v.get("output_throughput_tok_s") or 0 for v in per_port.values()), 2),
                    "request_throughput_req_s": round(sum(
                        v.get("request_throughput_req_s") or 0 for v in per_port.values()), 3),
                }
                if len(insts) > 1:
                    vals = [v.get("mean_ttft_ms") for v in per_port.values()]
                    if all(x is not None for x in vals):
                        agg["mean_ttft_ms"] = round(sum(vals) / len(vals), 2)
                else:
                    for k in ("mean_ttft_ms", "p99_ttft_ms", "mean_tpot_ms",
                              "mean_itl_ms", "mean_e2el_ms"):
                        if per_port.get(str(insts[0]["port"]), {}).get(k) is not None:
                            agg[k] = per_port[str(insts[0]["port"])][k]
                summary.setdefault("bench", {})[f"c{lvl}"] = {"aggregate": agg,
                                                              "per_port": per_port}
                log(f"  -> c={lvl} agg_out={agg['output_throughput_tok_s']} tok/s "
                    f"ttft={agg.get('mean_ttft_ms')}ms")
        summary["status"] = "ok"
    except Exception as exc:
        summary["status"] = f"error: {exc!r}"
    finally:
        summary["total_seconds"] = round(time.perf_counter() - t_start, 2)
        (outdir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for proc, lf, _ in procs:
            stop_instance(proc)
            try:
                lf.close()
            except Exception:
                pass
        log("servers stopped")
    return 0 if summary.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
