# control: upstream against itself, the whole prompt in one forward vs split in two, on the same marker prompts
import sys, numpy as np, pathlib
from zonos3_mlx.engine import Engine
from zonos3_mlx.models.lm import LMState
W=pathlib.Path(sys.argv[1]); G=pathlib.Path(sys.argv[2])
e=Engine.load(W/"main-8843977b/backbone-ptq-edit.gguf",zac=[str(W/"gguf/zac-keep2.gguf")]); pad=e.config.audio_pad_id
for i in range(7):
    ids=np.load(G/f"ids_{i}.npy").copy(); ids[:,10]=np.where(ids[:,10]>=8197,ids[:,10]+3,ids[:,10]); ids[:,:10]=pad
    want=np.load(G/f"logits_{i}.npy"); out=[]
    for cut in (1,len(ids)//2,None):
        st=LMState(); parts=[ids] if cut is None else [ids[:cut],ids[cut:]]
        o=np.concatenate([np.array(e.lm.forward(p,st).logits).reshape(len(p),10,-1) for p in parts])[:,:,:4097]
        rows=np.linalg.norm((o-want).reshape(len(ids),-1),axis=1)/np.linalg.norm(want.reshape(len(ids),-1),axis=1)
        out.append(f"{np.linalg.norm(o-want)/np.linalg.norm(want):.2e} (worst row {rows.argmax()} {rows.max():.1e})")
    print(i,len(ids),out)
