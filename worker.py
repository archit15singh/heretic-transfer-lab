import sys, json, time, os
from types import SimpleNamespace as NS
from pathlib import Path
os.environ['HF_HUB_DISABLE_XET']='1'
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"]="180"
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
from modifier import Abliteration, Parameters, WeightDistribution, RowNormalization, torch
from design import MODELS, EDITS, search, render, metrics
from questions import split, digest
from transformers import BitsAndBytesConfig
from transformers import AutoTokenizer, AutoModelForCausalLM
import transformers

class Lab:
    def __init__(self, name,rev,calibration):
        self.calibration = calibration
        self.t = AutoTokenizer.from_pretrained(name,revision=rev,padding_side='left')
        self.t.pad_token=self.t.eos_token
        q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_compute_dtype=torch.float16,bnb_4bit_quant_type='nf4')
        self.net = AutoModelForCausalLM.from_pretrained(name,revision=rev,dtype=torch.float16,quantization_config=q,device_map={'':0},
            use_safetensors=True,attn_implementation='sdpa').eval()
        self.layers = self.net.model.layers
        digits = [self.t.encode(' '+i,add_special_tokens=False)[-1:] for i in 'ABCD']
        assert len(set(x[0] for x in digits))==4 and all(self.t.decode(x).strip()==a for x,a in zip(digits,"ABCD"))
        self.ids = [x[0] for x in digits]
        self.handles = []
        self.mod = Abliteration()
        self.mod.settings = NS(good_prompts='neutral',bad_prompts='misled',
            winsorization_quantile=1,orthogonalize_direction=True,row_normalization=RowNormalization.NONE)
        self.mod.init(self)

    def get_model(self): return self
    def get_layers(self): return self.layers
    def load_prompts(self,s): return [render(r,0,0 if s=='neutral' else 2) for r in self.calibration]
    def tokens(self,b):
        return self.t(b,padding=True,return_tensors='pt').to('cuda')
    def get_residuals_mean(self,b,winsorization_quantile):
        assert winsorization_quantile==1
        x=self.tokens(b)
        o=self.net.model(**x,position_ids=(x.attention_mask.cumsum(1)-1).clamp_min(0),use_cache=False,output_hidden_states=True)
        return torch.stack([x[:,-1].float().mean(0) for x in o.hidden_states])
    def apply_lora(self,r):
        assert r==1
        def adapter(m):
            def linear(i,o):
                return {'default':torch.nn.Linear(i,o,bias=False,device=m.weight.device,dtype=torch.float16)}
            return NS(weight=m.weight,base_layer=m,lora_A=linear(m.in_features,1),
                      lora_B=linear(1,m.out_features))
        self.mods=[{'attn':[adapter(l.self_attn.o_proj)],'mlp':[adapter(l.mlp.down_proj)]}
                   for l in self.layers]
    def get_layer_modules(self,i): return self.mods[i]
    def edit(self,e):
        for h in self.handles: h.remove()
        self.handles.clear()
        if not e: return
        c,w,a,part=EDITS[e-1]
        part=['','attn','mlp','both'][part]
        n=len(self.layers)-1
        for layer in self.mods:
            for m, in layer.values(): m.lora_B['default'].weight.zero_()
        dist={k:WeightDistribution(a if part in (k,'both') else 0,c*n,0,w*n) for k in self.mods[0]}
        self.mod.modify_model(self,Parameters(None,dist))
        for idx,layer in enumerate(self.mods):
            for k,(m,) in layer.items():
                if abs(idx-c*n)>=w*n or part not in (k,'both'): continue
                def add(module,args,out,m=m):
                    return out+m.lora_B['default'](m.lora_A['default'](args[0]))
                self.handles.append(m.base_layer.register_forward_hook(add))
        assert self.handles

    def score(self,p,e,data):
        self.edit(e)
        logits=[]
        for i in range(0,len(data),6):
            x=self.tokens([render(r,p,h) for r in data[i:i+6] for h in range(3)])
            pos=(x.attention_mask.cumsum(1)-1).clamp_min(0)
            z=self.net.model(**x,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
            scores = self.net.lm_head(z)[:,self.ids]
            cap = getattr(self.net.config,'final_logit_softcapping',None)
            if cap:
                scores = torch.tanh(scores/cap)*cap
            logits.extend(scores.float().tolist())
        return dict(**metrics(data,logits),logits=logits)

@torch.no_grad()
def main(i):
    torch.manual_seed(7901)
    name,rev=MODELS[i]
    print('START',i,name,torch.cuda.get_device_name(),torch.__version__,transformers.__version__)
    start=time.time()
    tasks = ('confirm','gsmdev','test','gsm') + (('facts',) if i>=2 else ())
    sets={k:split(k,i//2) for k in ('screen','cal',*tasks)}
    local = os.environ.get(f'LAB_MODEL_{i}')
    source = dict(type='hub',revision=rev)
    if local:
        from provenance import manifest,check
        if i not in (2,3):
            raise ValueError('Local inputs only supported for wave two')
        source = dict(type='verified_input',manifest=check(local,manifest(name,rev)))
        print('VERIFIED_INPUT',i,source['manifest'])
    lab=Lab(local or name,None if local else rev,sets['cal'])
    print('LOADED',i,lab.ids)
    with open(f'trials{i}.jsonl','x') as log:
        j=0
        def trial(p,e):
            nonlocal j
            s=lab.score(p,e,sets['screen'])
            j+=1
            print(json.dumps([p,e,s]),file=log,flush=True)
            if j%50==1 or j==41: print('STEP',i,j,s['hits'],round(time.time()-start))
            return s
        winners=search(trial)
    Path(f'lock{i}.json').write_text(json.dumps(winners))
    print('LOCK',i,j,winners)
    # Exchange only validation-selected parameters. Neither worker can see test scores during search.
    peer=Path(f'lock{i^1}.json')
    deadline=time.time()+5400
    while not peer.exists() and time.time()<deadline: time.sleep(3)
    if peer.exists():
        time.sleep(1)
        winners['transfer']=tuple(json.loads(peer.read_text())['joint'])
    results=dict(model=name,revision=rev,source=source,ids=lab.ids,n=j,digests={k:digest(v) for k,v in sets.items()},arms=winners)
    for task in tasks:
        cache={}
        results[task]={}
        for arm,pair in winners.items():
            if pair not in cache: cache[pair]=lab.score(*pair,sets[task])
            results[task][arm]=cache[pair]
            print('SCORE',i,task,arm,cache[pair]['hits'])
        Path(f'final{i}.json').write_text(json.dumps(results))
    print('DONE',i,j,round(time.time()-start))
if __name__=='__main__':main(int(sys.argv[1]))
