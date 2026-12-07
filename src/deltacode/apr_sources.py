"""Recover full files for curated APR candidates without executing subject code."""
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import zipfile

from .multifile import FileChange, represent_patch
from .pbs import ROOT, atomic_json
from .quixbugs import write_csv

DATA = ROOT / "content/datasets"
OUT = ROOT / "results/apr_confirmatory"
REPOS = ROOT / "cache/defects4j_apr_repos"
PROJECT = dict(Chart="jfreechart", Cli="commons-cli", Closure="closure-compiler",
               Codec="commons-codec", Collections="commons-collections", Compress="commons-compress",
               Csv="commons-csv", Gson="gson", JacksonCore="jackson-core",
               JacksonDatabind="jackson-databind", JacksonXml="jackson-dataformat-xml",
               Jsoup="jsoup", JxPath="commons-jxpath", Lang="commons-lang", Math="commons-math",
               Mockito="mockito", Time="joda-time")
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def safe_path(raw):
    field = raw.split("\t", 1)[0].strip()
    if field == "/dev/null":
        raise ValueError("file_creation_or_deletion")
    path = PurePosixPath(field.lstrip("/"))
    if path.parts[:1] in (("a",), ("b",)):
        path = PurePosixPath(*path.parts[1:])
    if ".." in path.parts or path.suffix != ".java":
        raise ValueError("unsupported_path")
    return str(path)


def changes(patch):
    files = {}
    active = None
    lines = patch.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("--- ") and i+1 < len(lines) and lines[i+1].startswith("+++ "):
            before, after = safe_path(line[4:]), safe_path(lines[i+1][4:])
            if before != after or before in files:
                raise ValueError("rename_or_repeated_path")
            active = files.setdefault(before, [])
            i += 2
            continue
        match = HUNK.match(line)
        if match:
            if active is None:
                raise ValueError("hunk_without_file")
            start, count, _, new_count = match.groups()
            remaining_old = int(count) if count is not None else 1
            remaining_new = int(new_count) if new_count is not None else 1
            body = []
            i += 1
            while remaining_old or remaining_new:
                if i == len(lines) or lines[i][:1] not in {" ", "-", "+"}:
                    raise ValueError("truncated_hunk")
                part = lines[i]
                remaining_old -= part[0] != "+"
                remaining_new -= part[0] != "-"
                if min(remaining_old, remaining_new) < 0:
                    raise ValueError("invalid_hunk_counts")
                body.append(part)
                i += 1
                if i < len(lines) and lines[i].startswith("\\ No newline"):
                    body[-1] = body[-1].rstrip("\n\r")
                    i += 1
            active.append((int(start), int(count) if count is not None else 1, body))
            continue
        i += 1
    if not files or any(not hunks for hunks in files.values()):
        raise ValueError("missing_hunks")
    return files


def apply(source, hunks):
    original = source.splitlines(keepends=True)
    final = []
    cursor = 0
    for start, count, body in hunks:
        begin = start-1 if count else start
        if begin < cursor or begin > len(original):
            raise ValueError("hunk_offset")
        final.extend(original[cursor:begin])
        cursor = begin
        for line in body:
            if line.startswith("+"):
                final.append(line[1:])
                continue
            if cursor >= len(original) or original[cursor].strip() != line[1:].strip():
                raise ValueError("hunk_context_mismatch")
            if line.startswith(" "):
                final.append(original[cursor])
            cursor += 1
    return "".join(final + original[cursor:])


def unpack():
    if (REPOS / "complete.json").exists():
        return
    REPOS.mkdir(parents=True, exist_ok=True)
    source = DATA / "releases/defects4j-repos-v3.zip"
    with zipfile.ZipFile(source) as archive:
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if len(parts) < 3 or parts[:2] != ("defects4j", "project_repos"):
                continue
            if ".." in parts or not parts[2].endswith(".git") or member.is_dir():
                continue
            if parts[-1] in {"config", "config.worktree", "alternates"} or "hooks" in parts:
                continue
            output = REPOS.joinpath(*parts[2:])
            output.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as reader, output.open("wb") as writer:
                from shutil import copyfileobj
                copyfileobj(reader, writer)
    atomic_json(REPOS / "complete.json", {"archive": source.name})


@lru_cache(maxsize=128)
def snapshot(project, revision, path):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("invalid_buggy_revision")
    location = REPOS / (PROJECT[project] + ".git")
    if not (location / "objects").is_dir():
        raise ValueError("repository_unavailable")
    result = subprocess.run(["git", "--git-dir", str(location), "show", f"{revision}:{path}"],
                            capture_output=True, timeout=30)
    if result.returncode:
        raise ValueError("buggy_file_unavailable")
    return result.stdout.decode("utf-8")


def dl4_candidates(revision):
    base = DATA / "DL4PatchCorrectness/data/experiment3/APR-Efficiency-NFL"
    candidates, exclusions = [], []
    for patch in sorted(base.glob("*/*_C/*")):
        if not patch.is_file():
            continue
        tool, key, name = patch.relative_to(base).parts
        match = re.fullmatch(r"([A-Za-z]+)-(\d+)_C", key)
        if not match:
            continue
        project, bug = match.groups()
        descriptor = dict(record=f"dl4:{tool}/{key}/{name}", project=project, bug=bug,
                          label="CORRECT", tool={"Cardumem": "Cardumen"}.get(tool, tool),
                          provenance="DL4PatchCorrectness experiment3 APR-Efficiency-NFL _C")
        try:
            rev = revision.get((project, bug))
            if not rev:
                raise ValueError("bug_revision_unavailable")
            lines = patch.read_text().splitlines(keepends=True)
            canonical = []
            for line in lines:
                if line.startswith(("--- ", "+++ ")):
                    field = line[4:].strip().split("\t", 1)[0]
                    if field.endswith("java") and not field.endswith(".java"):
                        field = field[:-4] + ".java"
                    roots = [token for token in ("/src/", "/source/") if token in field]
                    if roots:
                        field = field[field.index(roots[0])+1:]
                    canonical.append(line[:4] + field + "\n")
                else:
                    canonical.append(line)
            files = []
            for path, edits in sorted(changes("".join(canonical)).items()):
                old = snapshot(project, rev, path)
                files.append(FileChange(path, "java", old, apply(old, edits)))
            evidence = represent_patch(files)
            if not evidence["available"]:
                raise ValueError("unavailable_parse")
            candidates.append(pack(descriptor, rev, files, evidence))
        except (ValueError, OSError, subprocess.TimeoutExpired) as error:
            exclusions.append(dict(**descriptor, reason=str(error)))
    return candidates, exclusions


def pack(descriptor, rev, files, evidence):
    def sha(text):
        return hashlib.sha256(text.encode()).hexdigest()
    return dict(**descriptor, revision=rev, files=len(files),
                before_hashes=[sha(file.before) for file in files],
                after_hashes=[sha(file.after) for file in files],
                vector=list(evidence["signed"].values()) + list(evidence["local"].values()),
                size=sum(len(file.before) + len(file.after) for file in files))


def run():
    unpack()
    for repository in REPOS.glob("*.git"):
        if (repository / "objects").is_dir():
            (repository / "refs").mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = DATA / "shibboleth/Data Set"
    metadata = DATA / "defects4j/framework/projects"
    revision = {}
    for project in PROJECT:
        index = metadata / project / "active-bugs.csv"
        if index.exists():
            with index.open() as stream:
                for row in csv.DictReader(stream):
                    revision[project, row["bug.id"]] = row["revision.id.buggy"]
    exclusions, candidates = [], []
    for table in ("info.csv", "info-ext.csv"):
        with (catalog / table).open(newline="") as stream:
            for fields in csv.reader(stream):
                if len(fields) < 7:
                    continue
                identifier, project, bug, label, location, tool = fields[:6]
                descriptor = dict(record=f"{table}:{identifier}", project=project, bug=bug, label=label,
                                  tool=tool, provenance=fields[-1])
                try:
                    if tool in {"", "N/A"} or label not in {"CORRECT", "INCORRECT"}:
                        raise ValueError("human_or_unknown")
                    if (project, bug) not in revision:
                        raise ValueError("bug_revision_unavailable")
                    item = (catalog / location).resolve()
                    if not item.is_relative_to(catalog):
                        raise ValueError("invalid_release_path")
                    hunks = changes(item.read_text())
                    files = []
                    for path, edits in sorted(hunks.items()):
                        old = snapshot(project, revision[project, bug], path)
                        files.append(FileChange(path, "java", old, apply(old, edits)))
                    evidence = represent_patch(files)
                    if not evidence["available"]:
                        raise ValueError("unavailable_parse")
                except (ValueError, OSError, subprocess.TimeoutExpired) as error:
                    exclusions.append(dict(**descriptor, reason=str(error)))
                    continue
                candidates.append(pack(descriptor, revision[project, bug], files, evidence))
    additional, excluded = dl4_candidates(revision)
    candidates.extend(additional)
    exclusions.extend(excluded)
    atomic_json(OUT / "candidates.json", candidates)
    write_csv(OUT / "exclusions.csv", exclusions)
    atomic_json(OUT / "coverage.json", {"eligible": len(candidates), "excluded": len(exclusions),
                                      "label_counts": dict(Counter(row["label"] for row in candidates))})


if __name__ == "__main__":
    run()
