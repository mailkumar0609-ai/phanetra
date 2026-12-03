"""Execute the tuning notebook's real code against a stubbed model.

Catches logic bugs on a laptop instead of three minutes into a GPU session.
It cannot tell you whether CellGemma accepts the prompt -- only that if it
does, the notebook will handle the result correctly.

Run: python tests/simulate_tuning_notebook.py
"""
import json, sys, types, pathlib

NB = pathlib.Path('notebooks/throughput_tuning.ipynb')
FAKE = "+GPNMB -ERBB2 +HLA-A +B2M -MSLN " + " ".join(
    f"{'+' if i%2 else '-'}G{i}" for i in range(120))

class Ids(dict):
    def to(self,*a,**k): return self
    @property
    def shape(self): return (1, 4234)

class Tok:
    eos_token_id=1; unk_token_id=3; pad_token_id=0
    eos_token='<eos>'; pad_token=None; padding_side='right'
    def __call__(self, text, return_tensors=None, padding=None, add_special_tokens=None):
        class L(list):
            @property
            def shape(self): return (len(text) if isinstance(text,list) else 1, 4234)
        return Ids({"input_ids": L([0]*4234)})
    def convert_tokens_to_ids(self,t): return 7 if t=="<turn|>" else 3
    def decode(self,*a,**k): return FAKE

class Out(list):
    @property
    def shape(self): return (1, 4234+256)

class Model:
    device="cuda:0"
    def eval(self): return self
    def generate(self, **kw):
        import time; time.sleep(0.01)
        return Out([[0]*4500])
    def __call__(self, **kw):
        class L:
            logits = types.SimpleNamespace(
                dtype="bfloat16",
                min=lambda: types.SimpleNamespace(item=lambda: -12.0),
                max=lambda: types.SimpleNamespace(item=lambda: 18.0))
        return L()

def stub():
    t = types.ModuleType("torch")
    t.bfloat16="bfloat16"; t.float16="float16"
    class NG:
        def __enter__(self): return None
        def __exit__(self,*a): return False
    t.no_grad=NG
    t.isfinite=lambda x: types.SimpleNamespace(all=lambda: True)
    class OOM(Exception): pass
    class Cuda:
        OutOfMemoryError=OOM
        @staticmethod
        def is_available(): return True
        @staticmethod
        def get_device_capability(_=0): return (7,5)
        @staticmethod
        def get_device_name(_=0): return "Tesla T4 (stub)"
        @staticmethod
        def mem_get_info(): return (15.5e9, 15.6e9)
        @staticmethod
        def empty_cache(): pass
        @staticmethod
        def synchronize(): pass
        @staticmethod
        def memory_allocated(): return 5.4e9
    t.cuda=Cuda; sys.modules["torch"]=t

    tf=types.ModuleType("transformers"); tf.__version__="5.25.1-stub"
    tf.AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a,**k: Tok())
    tf.AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a,**k: Model())
    tf.BitsAndBytesConfig=lambda **k: dict(k)
    sys.modules["transformers"]=tf

    g=types.ModuleType("google"); c=types.ModuleType("google.colab")
    c.drive=types.SimpleNamespace(mount=lambda p: None)
    g.colab=c; sys.modules["google"]=g; sys.modules["google.colab"]=c

stub()
nb=json.loads(NB.read_text())
cells=[c["source"] for c in nb["cells"] if c["cell_type"]=="code"]
ns={}; fails=[]
import os
if os.path.exists('/content/tuning_results.json'): os.remove('/content/tuning_results.json')
os.makedirs('/content', exist_ok=True)
for i,src in enumerate(cells,1):
    if src.lstrip().startswith("%pip"):
        print(f"  cell {i}: skipped (pip)"); continue
    try:
        exec(compile(src,f"<cell {i}>","exec"), ns); print(f"  cell {i}: ok")
    except SystemExit as e:
        fails.append((i,f"SystemExit: {e}")); print(f"  cell {i}: SystemExit: {e}")
    except Exception as e:
        fails.append((i,f"{type(e).__name__}: {e}")); print(f"  cell {i}: FAILED {type(e).__name__}: {e}")

print("\n--- assertions ---")
ok=True
def ck(n,c,d=""):
    global ok
    ok &= bool(c); print(f"  {'PASS' if c else 'FAIL'}  {n}{'  -- '+d if d else ''}")
rows=ns.get("rows",[])
ck("sweep produced rows", len(rows)==9, f"{len(rows)} configs (3 caps x 3 batches)")
ck("results persisted to disk", os.path.exists('/content/tuning_results.json'))
ck("recommendation ran", "best" in ns, str(ns.get("best"))[:60])
ck("health check executed", "finite" in ns and ns.get("finite") is True)
ck("SRC is the real context", len(ns.get("SRC","").split())==1000)
ck("bf16 enforced", ns.get("DTYPE")=="bfloat16")
print("\nRESULT:", "notebook logic sound" if (ok and not fails) else "NEEDS FIXING")
sys.exit(0 if (ok and not fails) else 1)
