"""AB-A-0288: score the Swift port's word timings (zonos3-gates --timings manifest) against a forced-aligner json.
usage: python harness/score_swift_timings.py <swift out dir> <align json>"""
import json, sys, numpy as np
D = sys.argv[1]; man = json.load(open(f"{D}/manifest.json")); A = json.load(open(sys.argv[2]))["words"]
def stats(x):
    a = np.abs(x) * 1000
    return dict(n=len(a), median=round(float(np.median(a)), 1), p90=round(float(np.percentile(a, 90)), 1), mean_signed=round(float(np.mean(x) * 1000), 1), worst=round(float(a.max()), 1))
S, E, Ss, Es, bad = [], [], [], [], 0
for t in man:
    ref = A[t["name"]]; w = t["words"]
    if [x["text"].lower().strip("'") for x in w] != [r["text"].lower().strip("'") for r in ref]: bad += 1; print("word mismatch", t["name"]); continue
    s = [x["start"] - r["start"] for x, r in zip(w, ref)]; e = [x["start"] + x["duration"] - r["end"] for x, r in zip(w, ref)]
    S += s; E += e
    if t["seed"] != 0: Ss += s; Es += e
print(json.dumps({"takes": len(man), "mismatched": bad, "onset_all": stats(np.array(S)), "end_all": stats(np.array(E)),
                  "onset_seeds12": stats(np.array(Ss)), "end_seeds12": stats(np.array(Es)),
                  "zero_duration": sum(x["duration"] < 1e-6 for t in man for x in t["words"]),
                  "streamed_equal": all(t["streamed_equal"] for t in man)}, indent=1))
