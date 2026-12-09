#!/usr/bin/env python3
"""env/v1/compare_envs.py -- plan B2.v2 section 11.1 step 5 (run id b2plan-build, 2026-12-01 UTC).

Reads conda-meta/*.json of two prefixes (stdlib only) and
  * asserts identical (name, version, build) for the numeric-stack packages, exit 1 on any mismatch;
  * writes the full package diff (only-in-A, only-in-B, version/build differences of shared packages).
Usage: compare_envs.py <prefixA> <prefixB> [--out report.json]
Does not import anything from either env and writes nothing inside the prefixes.
"""
import glob, json, os, sys

MUST_MATCH = ["python", "numpy", "scipy", "mkl", "mkl-devel", "libblas", "libcblas", "liblapack", "llvm-openmp", "_openmp_mutex",
              "libgcc", "libstdcxx", "tbb", "h5py", "hdf5", "pyyaml", "psutil", "threadpoolctl", "cython",
              # compiler toolchain (same compiler and conda flags for the v1 Cython helper and lasyten)
              "gcc_linux-64", "gxx_linux-64", "gcc_impl_linux-64", "gxx_impl_linux-64", "binutils_linux-64", "binutils_impl_linux-64", "sysroot_linux-64"]


def load(prefix):
    pk = {}
    for f in glob.glob(os.path.join(prefix, "conda-meta", "*.json")):
        j = json.load(open(f))
        pk[j["name"]] = (j["version"], j["build"], j.get("sha256") or j.get("md5"))
    return pk


def main():
    a_prefix, b_prefix = sys.argv[1], sys.argv[2]
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    A, B = load(a_prefix), load(b_prefix)
    res = {"A": a_prefix, "B": b_prefix, "n_A": len(A), "n_B": len(B), "must_match": {}, "ok": True}
    for n in MUST_MATCH:
        a, b = A.get(n), B.get(n)
        same = a is not None and a == b
        res["must_match"][n] = {"A": a, "B": b, "identical": same}
        if not same:
            res["ok"] = False
    res["only_in_A"] = {n: A[n][:2] for n in sorted(set(A) - set(B))}
    res["only_in_B"] = {n: B[n][:2] for n in sorted(set(B) - set(A))}
    res["differ_shared"] = {n: {"A": A[n][:2], "B": B[n][:2]} for n in sorted(set(A) & set(B)) if A[n][:2] != B[n][:2]}
    res["sha_differ_same_build"] = [n for n in sorted(set(A) & set(B)) if A[n][:2] == B[n][:2] and A[n][2] != B[n][2]]
    for n, r in res["must_match"].items():
        print(f'{"OK  " if r["identical"] else "FAIL"} {n:16s} A={r["A"][:2] if r["A"] else None}  B={r["B"][:2] if r["B"] else None}')
    print(f'shared packages: {len(set(A) & set(B))}, only in A: {len(res["only_in_A"])}, only in B: {len(res["only_in_B"])}, '
          f'version/build differ: {len(res["differ_shared"])}, same build but different checksum: {len(res["sha_differ_same_build"])}')
    if out:
        json.dump(res, open(out, "w"), indent=1, sort_keys=True)
        print("report:", out)
    print("RESULT:", "IDENTICAL numeric stack" if res["ok"] else "MISMATCH")
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
