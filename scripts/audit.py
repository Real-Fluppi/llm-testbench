"""Vulnerability audit with primary sources only, stdlib only. Run inside the environment to check.

  Python packages: PyPI JSON API ("vulnerabilities" per release; PSF-run, OSV-format data)
  Debian packages: Debian Security Tracker (security-tracker.debian.org), compared with dpkg

Exit 1 if any installed package has a known vulnerability with an available fix
(or any unfixable Python advisory). Debian issues without a fix ("open"/no fixed version)
and those Debian rates "unimportant" are reported but do not fail the audit.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import ssl
import subprocess
import sys
import urllib.request
from importlib import metadata

UA = {"User-Agent": "testbench-audit/1"}


def _get(url: str, timeout: int = 60):
    ctx = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE") or None)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout, context=ctx) as r:
        return json.load(r)


def python_findings(ignore: set[str]) -> list[str]:
    dists = {(d.metadata["Name"], d.version) for d in metadata.distributions() if d.metadata["Name"]}

    def check(nv):
        name, ver = nv
        try:
            vulns = _get(f"https://pypi.org/pypi/{name}/{ver.split('+')[0]}/json").get("vulnerabilities", [])
        except Exception as e:  # unknown on PyPI (e.g. local package) -> skip, but say so
            return [f"WARN  {name} {ver}: not checked ({e.__class__.__name__})"]
        out, seen = [], set()
        for v in vulns:
            ids = {v["id"], *v.get("aliases", [])}
            if v.get("withdrawn") or ids & ignore:
                continue
            canon = (sorted(i for i in ids if i.startswith("CVE-")) or sorted(ids))[0]
            if canon in seen:  # the same issue is often published as GHSA + PYSEC + CVE
                continue
            seen.add(canon)
            fix = ",".join(v.get("fixed_in") or []) or "none"
            out.append(f"VULN  {name} {ver}: {v['id']} {'/'.join(sorted(ids - {v['id']}))} fixed in {fix}")
        return out

    with cf.ThreadPoolExecutor(16) as ex:
        return [line for res in ex.map(check, sorted(dists)) for line in res]


def debian_findings(ignore: set[str]) -> tuple[list[str], list[str]]:
    if not shutil.which("dpkg-query"):
        return [], ["INFO  not a Debian system: OS packages skipped"]
    release = dict(line.split("=", 1) for line in open("/etc/os-release").read().splitlines() if "=" in line)
    codename = release.get("VERSION_CODENAME", "").strip('"')
    q = subprocess.run(["dpkg-query", "-W", "-f", "${source:Package} ${Version} ${Package}\n"],
                       capture_output=True, text=True, check=True).stdout
    installed: dict[str, tuple[str, str]] = {}
    for line in q.splitlines():
        src, ver, pkg = line.split()
        installed.setdefault(src, (ver, pkg))
    tracker = _get("https://security-tracker.debian.org/tracker/data/json", timeout=300)
    fail, info = [], []
    for src, (ver, pkg) in sorted(installed.items()):
        for cve, d in tracker.get(src, {}).items():
            r = d.get("releases", {}).get(codename)
            if not r or cve in ignore or r.get("urgency") in ("unimportant", "end-of-life"):
                continue
            fixed = r.get("fixed_version")
            if r.get("status") == "resolved" and fixed and fixed != "0":
                lt = subprocess.run(["dpkg", "--compare-versions", ver, "lt", fixed]).returncode == 0
                if lt:
                    fail.append(f"VULN  deb {src} ({pkg}) {ver}: {cve} fixed in {fixed}")
            elif r.get("status") == "open":
                info.append(f"INFO  deb {src} {ver}: {cve} open, no fix in {codename} yet ({r.get('urgency')})")
    return fail, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-os", action="store_true")
    ap.add_argument("--ignore", default=os.environ.get("AUDIT_IGNORE", ""), help="comma-separated advisory ids")
    ap.add_argument("-v", "--verbose", action="store_true", help="also list unfixed OS issues")
    a = ap.parse_args()
    ignore = {x for x in a.ignore.split(",") if x}
    py = python_findings(ignore)
    fail = [x for x in py if x.startswith("VULN")]
    warn = [x for x in py if x.startswith("WARN")]
    info: list[str] = []
    if not a.skip_os:
        f, info = debian_findings(ignore)
        fail += f
    for line in fail + warn + (info if a.verbose else []):
        print(line)
    print(f"audit: {len(fail)} fixable vulnerabilities, {len(info)} unfixed OS advisories (informational)")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
