import sys,json,pathlib,numpy as np,collections
sys.path.insert(0,"/Volumes/Satechi/Development/mlxengine-audio/WIP/speech-edit-eval/harness")
import score as S; from common import load_mono
root=pathlib.Path(sys.argv[1]); L=json.load(open(root/"lines.json")); strip=lambda t:"".join(c for c in t if not 0xE000<=ord(c)<=0xE00A)
for side in ("up_out","our_out"):
    g=collections.defaultdict(list)
    for p in sorted((root/side).glob("*.wav")):
        k,mode=p.stem.split("_")[:2]; d,sr=load_mono(str(p),16000); d=np.asarray(d)
        n=sr//100; e=20*np.log10(np.sqrt(np.mean(d[:len(d)//n*n].reshape(-1,n)**2,1))+1e-9); v=e>e.max()-35
        idx=np.flatnonzero(v); run=best=0
        for q in ~v[idx[0]:idx[-1]+1]: run=run+1 if q else 0; best=max(best,run)
        h=S.transcribe(str(p),"en"); h=h if isinstance(h,str) else str(h)
        g[k,mode].append((len(d)/sr,best/100,float(20*np.log10(np.sqrt(np.mean(d**2))+1e-9)),S.error_rate(strip(L[k]),h,"en"),h.strip()))
    for key,r in sorted(g.items()):
        print(side,*key,"dur",[round(x[0],2) for x in r],"gap",[round(x[1],2) for x in r],"dB",[round(x[2]) for x in r],"wer",round(float(np.mean([x[3] for x in r])),2),[x[4] for x in r] if key[0][0]=="w" else "")
