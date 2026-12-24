import sys,pathlib,numpy as np
sys.path.insert(0,"/Volumes/Satechi/Development/mlxengine-audio/WIP/speech-edit-eval/harness")
import score as S; from common import load_mono
def gap(p,thr):
    d,sr=load_mono(str(p),16000); d=np.asarray(d); n=sr//20
    e=20*np.log10(np.sqrt(np.mean(d[:len(d)//n*n].reshape(-1,n)**2,1))+1e-9); v=e>e.max()-thr; i=np.flatnonzero(v); r=b=0
    for q in ~v[i[0]:i[-1]+1]: r=r+1 if q else 0; b=max(b,r)
    return b*.05
B=pathlib.Path(sys.argv[1])
for side in ("up_out","our_out"):
    for k in ("a","b","c"):
        print(side,k,*[f"{m}: "+" ".join(f"{gap(p,25):.2f}" for p in sorted((B/"b"/side).glob(f"{k}{i}_*.wav"))) for i,m in enumerate(("none","0.5s","2s"))],sep=" | ")
for p in [B/"val/short.wav",B/"val/pause.wav",B/"val/pronounce.wav",B/"val/normalized.wav",B/"val/start-immediately.wav"]:
    d,sr=load_mono(str(p),16000); print(p.name,"peak",round(float(np.abs(d).max()),3),repr(S.transcribe(str(p),"en")))
