"""E14V: gather 400 responses E14 never used into a reference file for the worker. Note: docs/pilots/E14V-heldout-check.md
usage: build_heldout.py TREE OUT LIST_OUT [SEED EXCLUDE_LIST]  (second sample: 15 and the first sample's list)"""
import json, random, sys, torch
from pathlib import Path
from safetensors.torch import load_file
from amd_nvidia_lora_kd.full_response_capture import prefixes
tree, out, list_out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
main = tree / 'Python_project/amd_nvidia_mismatch_root/amd_nvidia_mismatch_main'
card = json.load(open(main / 'artifacts/paper-precision-baselines-20260920-v1/layercast-main/experiment-card.json'))
bundle = main / 'artifacts/fresh-reference-full-response-v3/capture/bundle'
names = sorted(p.name for p in bundle.glob('train-*.safetensors'))
assert len(names) == 1200 and not set(names) & set(card['names'])
seed, exclude = (int(sys.argv[4]), set(open(sys.argv[5]).read().split())) if len(sys.argv) > 4 else (14, set())
names = [n for n in names if n not in exclude]
chosen = random.Random(seed).sample(names, 400) if len(names) > 400 else list(names)
list_out.write_text('\n'.join(chosen) + '\n')
cases = []
for name in chosen:
    raw = load_file(bundle / name); all_p = list(prefixes(raw))
    assert len(all_p) == len(raw['logits']) == len(raw['response_tokens'])
    cases.append({'name': name, 'prefixes': [list(p) for p in all_p], 'logits': raw['logits'].clone(),
                  'prompt_ids': raw['prompt_ids'].tolist(), 'response_tokens': raw['response_tokens'].tolist()})
scales = json.load(open(main / 'artifacts/capped-head-20260916-v2/prepare-main/normalizers.json'))['scales']['nvidia']
torch.save({'cases': cases, 'scales': scales, 'eos': card['eos_token_id'], 'model': card['model'], 'revision': card['revision']}, out)
L = [len(c['prefixes']) for c in cases]
print('wrote', out, len(cases), 'positions', sum(L), 'responses >= 512:', sum(x >= 512 for x in L), 'max', max(L))
