import sys, json, pathlib, numpy as np, torch, soundfile as sf
from zonos3_mlx.engine import Engine
from zonos3_mlx.scheduler import Scheduler
from zonos3_mlx.audio_io import decode_pcm
from zonos3.tts.plan import Speaker
W=pathlib.Path(sys.argv[1]); M=pathlib.Path(sys.argv[2]); OUT=pathlib.Path(sys.argv[3]); OUT.mkdir(exist_ok=True)
lines=json.load(open(sys.argv[4])); REF=pathlib.Path(sys.argv[5])
e=Engine.load(W/"main-8843977b/backbone-ptq-edit.gguf",zac=[str(W/"gguf/zac-keep2.gguf")],laci_heads={"en_us":str(M/"assets/laci_heads/zonos3_mini_heads.json")})
from zonos3_mlx.models.speaker_encoder import SpeakerEncoder
emb=SpeakerEncoder.load(W/"gguf/spk-encoder.gguf").embed(decode_pcm(REF.read_bytes()))
sp=Speaker("embedding",embedding=torch.from_numpy(np.asarray(emb,dtype=np.float32)))
s=Scheduler(e,batch=1); s.start(warmup=False)
try:
    for k,t in lines.items():
        for seed in range(4):
            for mode in (["auto","off"] if k.startswith("w") else ["off"]):
                r=s.synthesize({"text":t,"language":"en_us","stream":False,"seed":seed,"speaker_mode":"embedding","short_text":mode},sp)
                rec=r.record if hasattr(r,"record") else None
                sf.write(OUT/f"{k}_{mode}_s{seed}.wav",np.asarray(r.pcm).reshape(-1),44100)
                if mode=="auto": print(k,seed,rec and (rec["end"],rec["final_rows"],rec["attempts"],[f["kind"] for f in rec["failures"]]))
finally: s.stop()
