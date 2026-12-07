"""Run the pinned upstream Python and Java QuixBugs suites per task."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from deltacode.pbs import ROOT, atomic_json, file_digest

REPOSITORY = ROOT / "content/datasets/QuixBugs"
REVISION = "4257f44b0ff1181dedaedee6a447e133219fcebf"
OUT = ROOT / "results/quixbugs_execution"
TOOLS = ROOT / "cache/quixbugs_jars"
JARS = {
    "junit/junit/4.12/junit-4.12.jar": "2973d150c0dc1fefe998f834810d68f278ea58ec",
    "org/hamcrest/hamcrest-core/1.3/hamcrest-core-1.3.jar": "42a25dc3219429f0e5d060061f71acb49bf010a0",
}


def dependencies():
    TOOLS.mkdir(exist_ok=True, parents=True)
    for name, expected in JARS.items():
        target = TOOLS / Path(name).name
        if target.is_file():
            contents = target.read_bytes()
        else:
            url = f"https://repo.maven.apache.org/maven2/{name}"
            with urlopen(url, timeout=20) as response:
                contents = response.read(1_000_000)
        if hashlib.sha1(contents).hexdigest() != expected:
            raise ValueError(f"Unexpected Java dependency digest for {name}")
        if not target.is_file():
            temp = target.with_suffix(".partial")
            temp.write_bytes(contents)
            temp.replace(target)
        print(f"verified {target.name} sha256={file_digest(target)}", flush=True)
    return {path.name: file_digest(path) for path in TOOLS.glob("*.jar")}


def sandbox(root, snapshot, args, timeout):
    venv = Path(sys.executable).parent.parent
    runtime = Path(sys.executable).resolve().parent.parent
    command = [
        "unshare", "--user", "--map-root-user", "--mount", "--net", "--pid", "--fork", "--kill-child",
        str(shutil.which("bash")), str(ROOT / "scripts/quixbugs_namespace.sh"),
        str(root), str(snapshot), str(runtime), str(venv), str(TOOLS),
        *args,
    ]
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=timeout,
                                env={"PATH": "/usr/bin:/usr/sbin", "LANG": "C"})
        code, stdout, stderr = result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired as error:
        code, stdout, stderr = None, error.stdout or b"", error.stderr or b""
        stdout, stderr = stdout.decode(errors="replace"), stderr.decode(errors="replace")
    if not stdout.startswith("DELTACODE_NAMESPACE_READY\n"):
        raise RuntimeError(f"Sandbox startup failed: {stderr[-1500:]}")
    bounded_stdout = stdout if len(stdout) <= 20000 else stdout[:2000] + "\n[output clipped]\n" + stdout[-18000:]
    return {"exit": code, "stdout": bounded_stdout, "stderr": stderr[-20000:]}


def python_command(task, corrected):
    return ["/venv/bin/python", "-m", "pytest", "-q", "--runslow", "-p", "no:cacheprovider",
            *(["--correct"] if corrected else []), f"python_testcases/test_{task}.py"]


def java_command(task, corrected):
    package = "java_testcases.junit" + (".crt_program" if corrected else "")
    test = package.replace(".", "/") + f"/{task.upper()}_TEST.java"
    javac = str(Path(shutil.which("javac")).resolve())
    java = str(Path(shutil.which("java")).resolve())
    script = ('set -e; mkdir -p /tmp/classes; "$1" -J-Xmx512m -cp "/jars/*" -sourcepath . -d /tmp/classes "$2"; '
              'printf "DELTACODE_JAVA_COMPILED\\n"; exec "$3" -Xmx512m '
              '-cp "/tmp/classes:/jars/*" org.junit.runner.JUnitCore "$4"')
    return ["/usr/bin/bash", "-c", script, "java-run", javac, test, java,
            f"{package}.{task.upper()}_TEST"]


def classify(result, language):
    code, output = result["exit"], result["stdout"]
    if code is None:
        return "timeout"
    if language == "java" and "DELTACODE_JAVA_COMPILED" not in output:
        return "compile_error"
    if code == 0:
        passed = re.search(r"\b[1-9]\d* passed\b", output) if language == "python" else re.search(r"OK \([1-9]\d* tests?\)", output)
        return "pass" if passed else "runner_error"
    if language == "python" and re.search(r"\b[1-9]\d* failed\b", output):
        return "test_failure"
    if language == "java" and re.search(r"Failures: [1-9]\d*", output):
        return "test_failure"
    return "runner_error"


def run(languages, pilot):
    jars = dependencies() if "java" in languages else {}
    TOOLS.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix="deltacode-quixbugs-") as work:
        root, snapshot = (Path(work) / name for name in ("root", "snapshot"))
        root.mkdir()
        snapshot.mkdir()
        archive = Path(work) / "snapshot.tar"
        with archive.open("wb") as stream:
            subprocess.run(["git", "-C", str(REPOSITORY), "archive", REVISION],
                           stdout=stream, check=True)
        with tarfile.open(archive) as stream:
            members = stream.getmembers()
            if any(not (item.isfile() or item.isdir()) or Path(item.name).is_absolute()
                   or ".." in Path(item.name).parts for item in members):
                raise ValueError("Unexpected QuixBugs archive member")
            stream.extractall(snapshot, members=members)
        identity = {
            "revision": REVISION, "jars": jars, "runner": file_digest(Path(__file__)),
            "namespace": file_digest(ROOT / "scripts/quixbugs_namespace.sh"), "python": sys.version,
            "languages": languages, "pilot": pilot,
            "timeout_seconds": {"buggy": 90, "corrected": 420, "pilot": 12},
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        directory = OUT / key
        directory.mkdir(parents=True, exist_ok=True)
        rows = []
        for language in languages:
            tests = sorted((snapshot / ("python_testcases" if language == "python"
                                        else "java_testcases/junit")).glob(
                "test_*.py" if language == "python" else "*_TEST.java"))
            if not pilot and len(tests) != 40:
                print(f"language={language} released_task_suites={len(tests)}", flush=True)
            if pilot:
                tests = [entry for entry in tests if entry.stem.lower() in {"test_gcd", "gcd_test"}]
            for test in tests:
                task = test.stem.removeprefix("test_") if language == "python" else test.stem[:-5].lower()
                for corrected in (False, True):
                    path = directory / f"{language}-{task}-{int(corrected)}.json"
                    if path.is_file():
                        row = json.loads(path.read_text())
                    else:
                        args = (python_command if language == "python" else java_command)(task, corrected)
                        timeout = 12 if pilot else (420 if corrected else 90)
                        result = sandbox(root, snapshot, args, timeout=timeout)
                        row = {"task": task, "language": language, "corrected": corrected,
                               "status": classify(result, language), **result}
                        atomic_json(path, row)
                    rows.append(row)
                    print(f"{language} {task} corrected={corrected} status={row['status']}", flush=True)
        atomic_json(directory / "evaluation.json", {"provenance": identity, "rows": rows})
        if not pilot:
            atomic_json(OUT / ("evaluation-" + "-".join(languages) + ".json"),
                        {"path": str(directory / "evaluation.json"), "runs": len(rows)})
        print(f"RUN_STATUS=SUCCESS path={directory / 'evaluation.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--languages", nargs="+", choices=("python", "java"), default=["python", "java"])
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.languages, args.pilot)
