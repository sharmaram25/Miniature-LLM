"""Headless smoke test of the Gradio demo, run exactly as it will be deployed.

    python scripts/smoke_space.py                          # builds the Space bundle, tests it on CPU
    python scripts/smoke_space.py --ckpt checkpoints/best.pt

Steps: build the deploy bundle (scripts/deploy_hf.py --dry-run), launch build/hf/space/app.py as a
subprocess on CPU with 2 threads (the free Spaces tier), then drive it over HTTP with gradio_client:
generate a story, inspect token probabilities, and check every response.
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "best.pt"))
    ap.add_argument("--timeout", type=float, default=180.0)
    args = ap.parse_args()

    subprocess.run([sys.executable, str(ROOT / "scripts" / "deploy_hf.py"), "--dry-run", "--gradio", "--ckpt", args.ckpt],
                   check=True, cwd=ROOT)
    app_dir = ROOT / "build" / "hf" / "space_gradio"
    port = free_port()
    env = dict(os.environ, MODEL_PATH=str(Path(args.ckpt).resolve()), PORT=str(port), HOST="127.0.0.1",
               OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="", GRADIO_ANALYTICS_ENABLED="False")
    log = open(ROOT / "build" / "hf" / "smoke_server.log", "w", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-I", "app.py"], cwd=app_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}/"
    failures: list[str] = []
    try:
        from gradio_client import Client

        t0 = time.time()
        client = None
        while time.time() - t0 < args.timeout:
            if proc.poll() is not None:
                raise RuntimeError(f"app exited with code {proc.returncode}; see build/hf/smoke_server.log")
            try:
                client = Client(url, verbose=False)
                break
            except Exception:
                time.sleep(1.0)
        if client is None:
            raise TimeoutError("app did not come up")
        print(f"[ok] server up at {url} in {time.time() - t0:.1f}s")

        t1 = time.time()
        story, stats = client.predict("Once upon a time, there was a little dragon who", 120, 0.8, 50, 0.95, 1.1, 7,
                                      api_name="/generate")
        dt = time.time() - t1
        if not story.startswith("Once upon a time, there was a little dragon who") or len(story) < 120:
            failures.append(f"generate returned unexpected text: {story[:80]!r}")
        if "tok/s" not in stats:
            failures.append(f"generate stats missing: {stats!r}")
        print(f"[ok] /generate: {len(story)} chars in {dt:.1f}s | {stats}")
        print("     " + story.replace("\n", " ")[:300] + " ...")

        greedy_a, _ = client.predict("Tom had a red ball.", 40, 0.0, 0, 1.0, 1.0, 1, api_name="/generate")
        greedy_b, _ = client.predict("Tom had a red ball.", 40, 0.0, 0, 1.0, 1.0, 2, api_name="/generate")
        if greedy_a != greedy_b:
            failures.append("greedy decoding is not deterministic")
        print(f"[ok] greedy decoding deterministic: {greedy_a == greedy_b}")

        tokens, nxt, summary = client.predict("Lily and Ben went to the park. They played on the", api_name="/inspect")
        n_tok = len(tokens) if isinstance(tokens, list) else len((tokens or {}).get("value", []) or [])
        labels = (nxt or {}).get("confidences", []) if isinstance(nxt, dict) else []
        if n_tok < 5 or len(labels) < 5 or "perplexity" not in summary:
            failures.append(f"inspect output incomplete: tokens={n_tok}, labels={len(labels)}, summary={summary!r}")
        top = ", ".join(f"{c['label']} {c['confidence']:.2f}" for c in labels[:5])
        print(f"[ok] /inspect: {n_tok} tokens | {summary} | next: {top}")

        empty, _ = client.predict("", 16, 0.8, 50, 0.95, 1.1, 3, api_name="/generate")
        print(f"[ok] empty prompt handled: {len(empty)} chars")

        try:
            client.predict("Hi", 5000, 0.8, 50, 0.95, 1.1, 3, api_name="/generate")
            failures.append("out-of-range max_new_tokens was accepted")
        except Exception:
            print("[ok] out-of-range input rejected by the server")
    except Exception as e:  # noqa: BLE001
        failures.append(f"{type(e).__name__}: {e}")
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()

    if failures:
        print("\nSMOKE TEST FAILED:\n  " + "\n  ".join(failures))
        print((ROOT / "build" / "hf" / "smoke_server.log").read_text(encoding="utf-8")[-3000:])
        return 1
    print("\nSMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
