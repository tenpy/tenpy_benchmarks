# env/b2_common.sh -- sourced by the Phase B1/B2 scripts of plan B2.v2 (run id `b2plan-build`, written 2026-12-01 UTC).
# Wraps env/config.sh (no-home rules) and adds: UTC logging, the "common guard" of plan section 11 (local source checkouts of tenpy and
# lasyten and the tenpyv2bench prefix must not change while building), the home audit wiring.
# The caller sets BENCH_ENV_NAME / BENCH_WORK (v1: tenpyv1bench / .../tenpyv1bench_work) BEFORE sourcing this file.
# shellcheck shell=bash
_B2_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=config.sh
source "$_B2_HERE/config.sh" || return 1
export B2_REPO="$(cd "$_B2_HERE/.." && pwd)"
export B2_V2BENCH_PREFIX="${B2_V2BENCH_PREFIX:-$BENCH_CONDA_ROOT/envs/tenpyv2bench}"      # read only, never modified
# Clone sources for tenpy (tags / v2_main) and lasyten: a GitHub URL (default) or a local clone (BENCH_TENPY_V2_SRC / BENCH_LASYTEN_SRC,
# read only). B2_TENPY_URL / B2_LASYTEN_URL are what `git clone` gets (file:// is added for local directories).
export B2_TENPY_SRC="${B2_TENPY_SRC:-${BENCH_TENPY_V2_SRC:-https://github.com/tenpy/tenpy}}"
export B2_LASYTEN_SRC="${B2_LASYTEN_SRC:-${BENCH_LASYTEN_SRC:-https://github.com/tenpy/lasyten}}"
_b2_url() { if [ -d "$1" ]; then echo "file://$1"; else echo "$1"; fi; }
export B2_TENPY_URL="$(_b2_url "$B2_TENPY_SRC")" B2_LASYTEN_URL="$(_b2_url "$B2_LASYTEN_SRC")"
# the pins of plan B2.v2 section 0
export B2_V1_TAG=v1.1.1 B2_V1_SHA=f08212bc972e0a08d123209288a0941379119963
export B2_V2_SHA=ff9e6c998fab48ffccca5faacd3429d9eb833eaa B2_LASYTEN_SHA=022e8da3c213bf541683447450a4e944fb69dde4

b2_utc()  { date -u +%Y-%m-%dT%H:%M:%SZ; }
b2_stamp() { date -u +%Y%m%dT%H%M%SZ; }
b2_say()  { echo "[$(b2_utc)] $*"; }
b2_die()  { echo "[$(b2_utc)] ERROR: $*" >&2; bench_home_audit_check >&2 2>/dev/null; bench_cleanup_tmp; exit 1; }

# ---- common guard (plan section 11): hash of HEAD + `git status --porcelain` of the local tenpy and lasyten source checkouts (if local),
# (the tenpyv2bench prefix is checked separately by b2_v2bench_newer: a full `find -newer <stamp>`; hashing every mtime took 1.5-6 min per call).
b2_guard_state() {
    { for d in "$B2_TENPY_SRC" "$B2_LASYTEN_SRC"; do
          [ -d "$d/.git" ] || continue      # remote URL: nothing local to guard
          echo "== $d"; git -C "$d" rev-parse HEAD; git -C "$d" status --porcelain; done
    } | sha256sum | cut -c1-16
}
# b2_guard <label> <guardfile>: the first call stores the hash, later calls compare (exit status 1 on change).
b2_guard() {
    local label="$1" file="$2" now
    now="$(b2_guard_state)"
    if [ ! -e "$file" ]; then echo "$now" > "$file"; b2_say "guard[$label]: stored $now"; return 0; fi
    if [ "$(cat "$file")" != "$now" ]; then b2_say "guard[$label]: CHANGED (stored $(cat "$file"), now $now)" >&2; return 1; fi
    b2_say "guard[$label]: unchanged ($now)"
}
# newer-than check for the tenpyv2bench prefix against a stamp file: prints offenders, status 1 if any.
b2_v2bench_newer() {
    local stamp="$1" hits
    hits="$(find "$B2_V2BENCH_PREFIX" -xdev -newer "$stamp" 2>/dev/null | head -10)"
    if [ -n "$hits" ]; then echo "tenpyv2bench prefix: files newer than $stamp:" >&2; echo "$hits" >&2; return 1; fi
    b2_say "tenpyv2bench prefix: nothing newer than $(basename "$stamp") (find -newer is empty)"
}
# environment normalisation for compiling / building (conda compilers via activate.sh; the TLS flag from env/README.md).
b2_build_flags() {
    export LDFLAGS="${LDFLAGS:-} -Wl,--no-gnu2-tls-tag"
}

# ---- home audit wrapper: config.sh's audit also flags files that other tooling running in the same session (e.g. coding agents) writes under
# ~/.local. Set BENCH_AUDIT_IGNORE to an extended regex of paths to list as "ignored" (default: nothing ignored); everything else still fails
# the audit. Our scripts never write to home (all caches/tmp variables point under $BENCH_ROOT, HOME is sandboxed for micromamba).
B2_AUDIT_IGNORE="${BENCH_AUDIT_IGNORE:-^\$}"
eval "$(declare -f bench_home_audit_check | sed '1s/bench_home_audit_check/_bench_home_audit_check_orig/')"
bench_home_audit_check() {
    local out rc
    out="$(_bench_home_audit_check_orig 2>&1)"; rc=$?
    if [ "$rc" -ne 0 ]; then
        local hits; hits="$(echo "$out" | sed -n '/^HOME AUDIT: FAIL/,/^home-sandbox content/p' | sed '1d;$d')"
        local real; real="$(echo "$hits" | grep -Ev "$B2_AUDIT_IGNORE" | grep -v '^$')"
        local ign; ign="$(echo "$hits" | grep -E "$B2_AUDIT_IGNORE")"
        if [ -z "$real" ]; then
            echo "HOME AUDIT: clean for our scripts; ignored agent-tooling files (not written by us): $(echo "$ign" | wc -l)"; echo "$ign" | sed 's/^/  ignored: /'
            echo "$out" | sed -n '/^home-sandbox content/,$p'; return 0
        fi
        echo "$out"; return 1
    fi
    echo "$out"; return 0
}
