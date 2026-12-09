#!/usr/bin/env bash
# env/install_micromamba.sh -- install the pinned standalone micromamba (2.10.0, linux-64) into ${BENCH_TOOLS}.
# Why: base conda in ${BENCH_CONDA_ROOT} has a broken libmamba solver plugin and 112 scripts with a shebang into
# <other install>, so it is never used for solving (see README). Idempotent; refuses on a sha256 mismatch.
set -u
# shellcheck source=config.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"
bench_check_paths || exit 1
trap 'bench_cleanup_tmp' EXIT

sha_of() { sha256sum "$1" | awk '{print $1}'; }

if [ -x "$BENCH_MAMBA" ] && [ "$(sha_of "$BENCH_MAMBA")" = "$BENCH_MAMBA_SHA256" ]; then
    echo "[$(bench_utc)] micromamba already installed: $BENCH_MAMBA (sha256 verified)"
    HOME="$BENCH_WORK/home-sandbox" "$BENCH_MAMBA" --version
    exit 0
fi

work="$TMPDIR/mm-install"
rm -rf -- "$work"; mkdir -p "$work" || exit 1

got=""
for url in "https://micro.mamba.pm/api/micromamba/linux-64/$BENCH_MAMBA_VERSION" \
           "https://micro.mamba.pm/api/micromamba/linux-64/latest"; do
    echo "[$(bench_utc)] downloading $url"
    rm -rf -- "$work/x"; mkdir -p "$work/x"
    if curl -fsSL --retry 3 -o "$work/mm.tar.bz2" "$url" && tar -xjf "$work/mm.tar.bz2" -C "$work/x" bin/micromamba 2>/dev/null; then
        s="$(sha_of "$work/x/bin/micromamba")"
        if [ "$s" = "$BENCH_MAMBA_SHA256" ]; then got="$work/x/bin/micromamba"; break; fi
        echo "sha256 mismatch for $url: $s (expected $BENCH_MAMBA_SHA256); trying next / refusing" >&2
    else
        echo "download or extraction failed for $url" >&2
    fi
done
[ -n "$got" ] || { echo "ERROR: no download matched the pinned sha256; nothing installed" >&2; exit 1; }

mkdir -p "$(dirname "$BENCH_MAMBA")" || exit 1
install -m 0755 "$got" "$BENCH_MAMBA" || exit 1
[ "$(sha_of "$BENCH_MAMBA")" = "$BENCH_MAMBA_SHA256" ] || { echo "ERROR: installed file sha256 differs" >&2; exit 1; }
v="$(HOME="$BENCH_WORK/home-sandbox" "$BENCH_MAMBA" --version)"
[ "$v" = "$BENCH_MAMBA_VERSION" ] || { echo "ERROR: --version printed '$v', expected $BENCH_MAMBA_VERSION" >&2; exit 1; }
echo "[$(bench_utc)] installed $BENCH_MAMBA version $v sha256 $BENCH_MAMBA_SHA256"
