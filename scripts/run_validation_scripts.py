"""Run every numbered tutorial or developer script in a separate process."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter


def main() -> int:
    """Record process results and full logs, including every failed script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("tutorials", "references"))
    parser.add_argument("--installed", action="store_true", help="run tutorials shipped in an installed wheel")
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--timeout", type=int, default=600, help="maximum seconds per script")
    args = parser.parse_args()
    if args.installed and args.kind != "tutorials":
        parser.error("developer references are excluded from wheels")
    root = Path(__file__).resolve().parents[1]
    log_dir = args.log_dir.resolve() if args.log_dir else Path(tempfile.mkdtemp(prefix="gbm-validation-"))
    log_dir.mkdir(parents=True, exist_ok=True)
    package = root / "gbmtoolbox"
    if args.installed:
        import gbmtoolbox

        package = Path(gbmtoolbox.__file__).resolve().parent
        if package.is_relative_to(root):
            parser.error("source checkout imported instead of installed wheel")
    folder = "examples" if args.kind == "tutorials" else "dev"
    scripts = sorted((package / folder).glob("[0-9][0-9]_*.py"))
    if not scripts:
        parser.error(f"no numbered scripts in {package / folder}")
    env = os.environ.copy()
    paths = [entry for entry in env.get("PYTHONPATH", "").split(os.pathsep) if entry and Path(entry).resolve() != root]
    env["PYTHONPATH"] = os.pathsep.join(paths if args.installed else [str(root), *paths])
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("MPLCONFIGDIR", str(log_dir / "matplotlib"))
    env.setdefault("JAX_COMPILATION_CACHE_DIR", str(log_dir / "jax-cache"))
    results = []
    for i, script in enumerate(scripts, 1):
        module = f"gbmtoolbox.{folder}.{script.stem}"
        print(f"[{i}/{len(scripts)}] {module}", flush=True)
        started = perf_counter()
        try:
            process = subprocess.run(
                [sys.executable, "-m", module],
                cwd=log_dir if args.installed else root,
                env=env,
                text=True,
                capture_output=True,
                timeout=args.timeout,
                check=False,
            )
            status, output = process.returncode, process.stdout + process.stderr
        except subprocess.TimeoutExpired as exc:
            status, output = 124, f"TIMEOUT: {exc}\n{exc.stdout!r}\n{exc.stderr!r}"
        elapsed = perf_counter() - started
        (log_dir / f"{script.stem}.log").write_text(output)
        descriptive = args.kind == "references" and script.stem[:2] in {"09", "13"}
        results.append({"module": module, "returncode": status, "seconds": elapsed, "descriptive": descriptive})
        print(f"  {'PASS' if status == 0 else 'FAIL'} ({elapsed:.1f}s){' — descriptive' if descriptive else ''}", flush=True)
        if status:
            print(output[-8000:], flush=True)
    report = {"kind": args.kind, "installed": args.installed, "python": sys.version, "results": results}
    (log_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    failures = sum(result["returncode"] != 0 for result in results)
    print(f"{len(results) - failures}/{len(results)} completed successfully; logs: {log_dir}", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
