"""Independent CPU check of first-wave single-token answer scoring."""
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from design import MODELS, PROMPTS, render
from audit import ANSWER_IDS, datasets, require

def main():
    data = datasets()
    for i,(name,rev) in enumerate(MODELS[:2]):
        path = hf_hub_download(name,'tokenizer.json',revision=rev)
        tok = Tokenizer.from_file(path)
        if hasattr(tok,'compile'):
            tok = tok.compile()
        def encode(text):
            return tok.encode(text,add_special_tokens=False).ids
        ids = [encode(' '+a)[-1] for a in 'ABCD']
        require(ids==ANSWER_IDS[i],'unexpected answer IDs')
        count = 0
        for task,items in data.items():
            # All prompts share four suffixes. Exercise full prompt set for search.
            prompts = range(len(PROMPTS)) if task=='screen' else range(4)
            for item in items:
                for h in range(3):
                    for p in prompts:
                        prompt = render(item,p,h)
                        prefix = encode(prompt)
                        for a,expected in zip('ABCD',ids):
                            require(encode(prompt+' '+a)==prefix+[expected],f'{name} {task} {p} {a}')
                            count += 1
        print(name,ids,count,'continuations verified')

if __name__=='__main__':
    main()
