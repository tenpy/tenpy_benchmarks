#!/usr/bin/env bash
# env/v2/clone_tenpy_v2.sh -- Phase B2 step 1 (plan B2.v2 section 11.2): fresh clone of tenpy v2 at the pin, detached, clean.
#   bash env/v2/clone_tenpy_v2.sh
# Source = $B2_TENPY_SRC (GitHub tenpy/tenpy by default, or a local clone; READ ONLY). Target = $BENCH_WORK/campaign/tenpy-v2-ff9e6c998fab
# (BENCH_WORK = tenpyv2bench_work, a plain work dir, NOT the env prefix). Submodules are NOT initialised (lasyten is built separately from its own pin).
# Checks: HEAD == pin, tree clean, gitlink of lasyten_repo == lasyten pin.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../b2_common.sh" || exit 1
trap bench_cleanup_tmp EXIT
bench_check_paths || exit 1
DST="$BENCH_WORK/campaign/tenpy-v2-${B2_V2_SHA:0:12}"
LOG="$BENCH_WORK/logs/clone-tenpy-v2-$(b2_stamp).log"; mkdir -p "$BENCH_WORK/campaign"
exec > >(tee -a "$LOG") 2>&1
b2_say "clone_tenpy_v2.sh start; host=$(hostname) dst=$DST log=$LOG"
bench_home_audit_start
GUARD="$BENCH_WORK/guard-b2.txt"; b2_guard "clone start" "$GUARD" || b2_die "guard"
if [ ! -d "$DST/.git" ]; then
    CMD="git clone --no-checkout --no-hardlinks $B2_TENPY_URL $DST"; b2_say "command: $CMD"; $CMD 2>&1 | tail -2 || b2_die "clone failed"
fi
if ! git -C "$DST" cat-file -e "${B2_V2_SHA}^{commit}" 2>/dev/null; then
    CMD="git -C $DST fetch $B2_TENPY_URL +refs/remotes/origin/*:refs/src-origin/*"; b2_say "pin not in cloned heads; command: $CMD"; $CMD 2>&1 | tail -2
fi
git -C "$DST" cat-file -e "${B2_V2_SHA}^{commit}" || b2_die "pin $B2_V2_SHA not found"
CMD="git -C $DST checkout --detach $B2_V2_SHA"; b2_say "command: $CMD"; $CMD 2>&1 | tail -2
HEAD="$(git -C "$DST" rev-parse HEAD)"; [ "$HEAD" = "$B2_V2_SHA" ] || b2_die "HEAD $HEAD != $B2_V2_SHA"
[ -z "$(git -C "$DST" status --porcelain)" ] || b2_die "tree not clean: $(git -C "$DST" status --porcelain | head -3)"
GL="$(git -C "$DST" ls-tree HEAD lasyten_repo | awk '{print $3}')"
[ "$GL" = "$B2_LASYTEN_SHA" ] || b2_die "lasyten_repo gitlink $GL != $B2_LASYTEN_SHA"
b2_say "tenpy v2: HEAD=$HEAD ($(git -C "$DST" log -1 --format='%cI %s' | cut -c1-100)); tree clean; lasyten_repo gitlink=$GL (matches pin); version.py: $(grep -E "^version =" "$DST/tenpy/version.py")"
git -C "$DST" remote -v | head -1
b2_guard "clone end" "$GUARD" || b2_die "guard changed"
bench_home_audit_check || b2_die "home audit"
b2_say "clone_tenpy_v2.sh done OK"
