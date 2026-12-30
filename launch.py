"""Launch one isolated worker per T4. Pass 1 for the second pair."""
import importlib.util
import os
import subprocess
import sys

def main(wave):
    if wave not in (0,1):
        raise ValueError(wave)
    if importlib.util.find_spec("bitsandbytes") is None:
        subprocess.run([sys.executable,"-m","pip","install","-q","--no-deps","bitsandbytes"],check=True)
    jobs = [subprocess.Popen([sys.executable,'-u','worker.py',str(2*wave+gpu)],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),TOKENIZERS_PARALLELISM='false'))
            for gpu in range(2)]
    codes = [p.wait() for p in jobs]
    print('EXIT',codes)
    if any(codes):
        raise RuntimeError(codes)

if __name__=='__main__':
    main(int(sys.argv[1]) if len(sys.argv)>1 else 0)
