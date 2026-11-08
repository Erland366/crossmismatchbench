"""Gather the paper's 200 development responses and 2,498 scored positions into one file, so workers do not reread the bundle.
Note: docs/pilots/E14-selective-fp32-ablation.md"""
import json, sys, torch
from pathlib import Path
from safetensors.torch import load_file
from amd_nvidia_lora_kd.full_response_capture import prefixes

tree = Path(sys.argv[1]); out = Path(sys.argv[2])
main = tree / 'Python_project/amd_nvidia_mismatch_root/amd_nvidia_mismatch_main'
card = json.load(open(main / 'artifacts/paper-precision-baselines-20260920-v1/layercast-main/experiment-card.json'))
bundle = main / 'artifacts/fresh-reference-full-response-v3/capture/bundle'
cases = []
for name in card['names']:
    raw = load_file(bundle / name); all_p = list(prefixes(raw)); pos = card['positions'][name]
    cases.append({'name': name, 'prefixes': [list(all_p[i]) for i in pos], 'logits': raw['logits'][pos].clone(),
                  'prompt_ids': raw['prompt_ids'].tolist(), 'response_tokens': raw['response_tokens'].tolist()})
scales = json.load(open(main / 'artifacts/capped-head-20260916-v2/prepare-main/normalizers.json'))['scales']['nvidia']
torch.save({'cases': cases, 'scales': scales, 'eos': card['eos_token_id'], 'model': card['model'], 'revision': card['revision']}, out)
print('wrote', out, len(cases), sum(len(c['prefixes']) for c in cases))
