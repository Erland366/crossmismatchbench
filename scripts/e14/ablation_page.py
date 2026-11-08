"""Build the E14 ablation map page from runs/e14/table.tsv. usage: ablation_page.py OUT_HTML"""
import csv, json, sys, html
from pathlib import Path
sys.path.insert(0, 'scripts/e14')
import grid
T = {r['setting']: r for r in csv.DictReader(open('runs/e14/table.tsv'), delimiter='\t')}
num = lambda s, k: float(T[s][k])
def has(s): return s in T
NOOP = {'softmax', 'rope_table', 'add1', 'add2', 'act'}
DESC = [('norm1', 'LayerNorm before attention'), ('q', 'Query projection'), ('k', 'Key projection'), ('v', 'Value projection'),
        ('rope_table', 'RoPE cos and sin table'), ('rope', 'RoPE rotation arithmetic'), ('qk', 'QK matmul, attention scores'),
        ('softmax', 'Attention softmax output'), ('av', 'Attention times value matmul'), ('o', 'Output projection (o_proj)'),
        ('add1', 'Residual add after attention'), ('norm2', 'LayerNorm before MLP'), ('up', 'MLP up projection'),
        ('act', 'MLP activation'), ('down', 'MLP down projection'), ('add2', 'Residual add after MLP'),
        ('final_norm', 'Final LayerNorm (once)'), ('head', 'Output head (once)')]
GROUPS = [('residual', 'Both residual adds'), ('norm', 'Both LayerNorms'), ('proj_qkv', 'Q, K, V projections'), ('attn_matmul', 'Both attention matmuls'),
          ('attn_core', 'RoPE arithmetic, QK, softmax, AV'), ('attn', 'Whole attention module'), ('mlp_linear', 'MLP up and down'), ('mlp', 'Whole MLP'), ('block', 'All layer operations')]
def cell(s, k):
    if not has(s): return '<td class="n">not run</td>'
    g = num(s, f'G_{k}'); lo, hi = num(s, f'lo_{k}'), num(s, f'hi_{k}')
    cls = 'hi' if g >= .25 else 'neg' if g < -.05 else 'lo'
    return f'<td class="n {cls}" title="95% interval {lo:.2f} to {hi:.2f}">{g:.2f}<small> [{lo:.2f}, {hi:.2f}]</small></td>'
def tag_of(op):
    on, off = 'on:'+op, 'off:'+op; tags = []
    if op in NOOP: tags.append('<span class="t q">No-op alone</span>')
    if has(off) and 1-num(off,'G_mse') >= .25 and 1-num(off,'G_kl') >= .25:
        sig = float(T[off]['q_mse']) < .05 and float(T[off]['q_kl']) < .05
        tags.append(f'<span class="t {"e" if sig else "s"}">{"Essential" if sig else "Large, not significant"}</span>')
    if has(on) and num(on,'G_mse') >= .25 and num(on,'G_kl') >= .25:
        sig = float(T[on]['q_mse']) < .05 and float(T[on]['q_kl']) < .05
        tags.append(f'<span class="t {"e" if sig else "s"}">{"Sufficient" if sig else "Helps alone, not significant"}</span>')
    return ' '.join(tags)
def rows(items):
    out = []
    for op, d in items:
        out.append(f'<tr><th scope="row"><code>{op}</code><br><small>{html.escape(d)}</small></th>{cell("on:"+op,"mse")}{cell("on:"+op,"kl")}{cell("off:"+op,"mse")}{cell("off:"+op,"kl")}<td class="tags">{tag_of(op)}</td></tr>')
    return ''.join(out)
F = [s for s in (l.strip() for l in open('runs/e14/lists/F.full.txt')) if has(s)]
R = [s for s in (l.strip() for l in open('runs/e14/lists/R.txt')) if has(s)]
K_sites = 5*32
greedy = json.load(open('runs/e14/greedy.json'))
tested_combo = sum(len(r['all']) for r in greedy)
n_types = 14
cover = [
 ('Paper settings', 'The 12 settings in the paper\'s table', 12, 12, 'Reproduced exactly'),
 ('Operator type, FP32 alone', 'One operation across all 32 layers, the rest BF16', 18, 18, 'Complete'),
 ('Operator type, BF16 alone', 'One operation across all 32 layers, the rest FP32', 18, 18, 'Complete'),
 ('Operator group', 'Named groups in both directions', 18, 18, 'Complete'),
 ('Whole layer', 'One layer switched, in each direction', 64, 64, 'Complete'),
 ('Depth slice', 'First or last 2, 4, 16 and 24 layers', 8, 8, 'Complete'),
 ('Single site, FP32 alone', 'One operation in one layer: 16 x 32', 512, len(F)+K_sites, f'{len(F)} measured, {K_sites} no-ops by hash'),
 ('Single site, BF16 alone', 'One operation in one layer, the rest FP32', 512, len(R), 'Complete' if len(R) == 512 else 'Partial'),
 ('Combinations, 7 main types', 'Every subset of residual, QK, o, norm1, norm2, k, q', 128, 128, 'Complete'),
 ('Combinations, all types', f'Every subset of {n_types} independent types', 2**n_types, 128+tested_combo, 'Sampled: the factorial above plus greedy'),
]
cov = ''.join(f'<tr><th scope="row">{a}</th><td>{b}</td><td class="n">{c:,}</td><td class="n">{d:,}</td><td class="bar"><span style="width:{max(1,min(100,100*d/c)):.1f}%"></span></td><td>{e}</td></tr>' for a,b,c,d,e in cover)
lay = []
for i in range(32):
    a, b = f'on:block@{i}', f'off:block@{i}'
    if has(a) and has(b): lay.append(f'<tr><th scope="row">{i}</th>{cell(a,"mse")}{cell(a,"kl")}{cell(b,"mse")}{cell(b,"kl")}</tr>')
slices = ''.join(f'<tr><th scope="row"><code>{s}</code></th>{cell(s,"mse")}{cell(s,"kl")}<td class="n">{T[s]["top5"]}</td></tr>' for s in grid.stage('D')[64:])
gr = ''.join(f'<tr><th scope="row">{r["round"]+1}</th><td>{len(r["all"])}</td><td><code>{html.escape(r["added"])}</code></td><td class="n">{r["gain_mse"]:.3f}</td><td class="n">{r["gain_kl"]:.3f}</td></tr>' for r in greedy)
byop = {}
for s in F: byop.setdefault(s.split(':')[1].split('@')[0], []).append(s)
sites = ''.join(f'<tr><th scope="row"><code>{o}</code></th><td class="n">{len(v)}</td><td class="n">{max(num(s,"G_mse") for s in v):.2f}</td><td class="n">{max(num(s,"G_kl") for s in v):.2f}</td><td class="n">{min(num(s,"G_kl") for s in v):.2f}</td><td class="n">{sum(num(s,"G_kl")>0 for s in v)/len(v):.0%}</td><td class="n">{sum(float(T[s]["q_kl"])<.05 or float(T[s]["q_mse"])<.05 for s in v)}</td></tr>' for o, v in sorted(byop.items()))
fac = json.load(open('runs/e14/factorial.json'))
fr = fac['rows']
SHORT = lambda r: ' + '.join(r['types']) if r['types'] else 'none'
facrows = ''.join(f'<tr><th scope="row">{html.escape(SHORT(r))}</th><td class="n">{r["n"]}</td><td class="n {"hi" if r["G_mse"]>=.9 else "lo"}">{r["G_mse"]:.2f}</td><td class="n {"hi" if r["G_kl"]>=.9 else "lo"}">{r["G_kl"]:.2f}</td></tr>' for r in fr[:12])
sizes = {n: sum(r['pass'] and r['n'] == n for r in fr) for n in range(8)}
cnt = {n: sum(r['n'] == n for r in fr) for n in range(8)}
sizerows = ''.join(f'<tr><th scope="row">{n}</th><td class="n">{cnt[n]}</td><td class="n">{sizes[n]}</td></tr>' for n in range(8))
eff = fac['effects']
effrows = ''.join(f'<tr><th scope="row">{k}</th><td class="n">{eff["mse"][k]["effect"]:+.4f}<small> q={eff["mse"][k]["q"]:.4f}</small></td><td class="n">{eff["mse_no8"][k]["effect"]:+.4f}<small> q={eff["mse_no8"][k]["q"]:.4f}</small></td><td class="n">{eff["kl"][k]["effect"]*1e3:+.3f}<small> q={eff["kl"][k]["q"]:.4f}</small></td><td class="n">{eff["kl_no8"][k]["effect"]*1e3:+.3f}<small> q={eff["kl_no8"][k]["q"]:.4f}</small></td></tr>' for k in ('residual','qk','norm2','norm1','o','k','q'))
HELD = [('Native', '0', '0', '0', '0', '0, 0', '1,112 of 1,200', '1.00x', '16.7 GB'),
        ('Paper: all except MLP', '0.95', '0.93', '0.92, 0.96', '0.94 [0.92, 0.97]', '0.92 [0.88, 0.95]', '1,129 of 1,200', '1.33x', '24.5 GB'),
        ('Residual + QK + norm2', '1.14', '1.08', '1.01, 0.86', '1.09 [0.98, 1.18]', '1.06 [0.96, 1.18]', 'not pooled', '1.05x', '16.8 GB'),
        ('Residual + QK + o', '1.06', '1.01', '0.97, 0.70', '1.02 [0.93, 1.10]', '0.95 [0.81, 1.08]', '1,127 of 1,200', '1.11x', '18.2 GB'),
        ('Full FP32', '1', '1', '1, 1', '1', '1', 'not run', '2.45x', '47.3 GB')]
heldrows = ''.join('<tr><th scope="row">'+r[0]+'</th>'+''.join(f'<td class="n">{c}</td>' for c in r[1:])+'</tr>' for r in HELD)
O = json.load(open('runs/e14/olmoe_table.json'))
ODESC = dict(norm1='RMSNorm before attention', q='Query projection', qn='Query RMSNorm', k='Key projection', kn='Key RMSNorm', v='Value projection', rope_table='RoPE table', rope='RoPE arithmetic', qk='QK matmul', softmax='Attention softmax output', av='Attention times value', o='Output projection', add1='Residual add after attention', norm2='RMSNorm before experts', router='Expert router', experts='Selected experts', add2='Residual add after experts', final_norm='Final RMSNorm', head='Output head')
def ocell(s, k):
    if s not in O: return '<td class="n">not run</td>'
    v, lo, hi = O[s][k][:3]; cls = 'hi' if hi < 0 else 'neg' if lo > 0 else 'lo'
    return f'<td class="n {cls}">{v:+.1f}%<small> [{lo:+.1f}, {hi:+.1f}]</small></td>'
orows = ''.join(f'<tr><th scope="row"><code>{op}</code><br><small>{html.escape(d)}</small></th>{ocell("on:"+op,"sq")}{ocell("on:"+op,"kl")}{ocell("off:"+op,"sq")}{ocell("off:"+op,"kl")}</tr>' for op, d in ODESC.items())
osum = ''.join(f'<tr><th scope="row">{a}</th>{ocell(b,"sq")}{ocell(b,"kl")}</tr>' for a, b in (('Full FP32','fp32'),('Jais set: residual + QK + o','on:add1+add2+o+qk'),('Paper: all except experts','off:experts')))
page = f'''<title>FP32 Ablation Map</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: a lab notebook of tables, coverage first, then results from coarse to fine. */
:root {{ --bg:#f6f7f8; --fg:#1b2228; --mute:#5c6b76; --line:#d5dbe0; --panel:#ffffff; --hi:#0b6b57; --neg:#a8421f; --bar:#2f6f8f; --es:#d7efe8; --sm:#e9eef1; --no:#f3ead6; --sans:'IBM Plex Sans',system-ui,sans-serif; --mono:'IBM Plex Mono',ui-monospace,monospace }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#14191d; --fg:#e4e9ec; --mute:#9aa8b2; --line:#2e3840; --panel:#1b2228; --hi:#5fd0b4; --neg:#ec9068; --bar:#6fb2d2; --es:#17413a; --sm:#27323a; --no:#40361f; color-scheme:dark }} }}
:root[data-theme="dark"] {{ --bg:#14191d; --fg:#e4e9ec; --mute:#9aa8b2; --line:#2e3840; --panel:#1b2228; --hi:#5fd0b4; --neg:#ec9068; --bar:#6fb2d2; --es:#17413a; --sm:#27323a; --no:#40361f; color-scheme:dark }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 var(--sans); padding-left:max(16px,env(safe-area-inset-left,0px)); padding-right:max(16px,env(safe-area-inset-right,0px)); padding-block:32px 64px }}
main {{ max-width:1080px; margin:0 auto; display:grid; gap:36px }}
h1 {{ font-size:28px; margin:0 0 8px; text-wrap:balance }} h2 {{ font-size:19px; margin:0 0 6px; text-wrap:balance }}
p {{ margin:0 0 10px; max-width:68ch }} .mute,small {{ color:var(--mute) }} small {{ font-size:12px }}
.wrap {{ overflow-x:auto; background:var(--panel); border:1px solid var(--line); border-radius:4px; margin-top:10px }}
table {{ border-collapse:collapse; width:100%; font-size:13.5px }} th,td {{ padding:7px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top }}
thead th {{ font-size:12px; color:var(--mute); font-weight:600; white-space:nowrap }} tbody th {{ font-weight:400 }} tr:last-child>* {{ border-bottom:0 }}
code {{ font:500 12.5px var(--mono) }} .n {{ font-family:var(--mono); font-size:12.5px; font-variant-numeric:tabular-nums; white-space:nowrap }}
.hi {{ color:var(--hi); font-weight:500 }} .neg {{ color:var(--neg) }} .lo {{ color:var(--fg) }} .n small {{ font-weight:400 }}
.bar {{ width:90px; min-width:90px }} .bar span {{ display:block; height:7px; background:var(--bar); border-radius:1px }}
.t {{ display:inline-block; font-size:11.5px; padding:1px 7px; border-radius:3px; margin:1px 2px 1px 0; white-space:nowrap }} .e {{ background:var(--es) }} .s {{ background:var(--sm) }} .q {{ background:var(--no) }}
.tags {{ min-width:150px }} .note {{ border-left:3px solid var(--bar); padding-left:12px }}
</style>
<main>
<header><h1>FP32 Ablation Map</h1>
<p><strong>Main finding on Jais.</strong> FP32 in only the residual adds, the QK matmul and the LayerNorm before the MLP matches or beats the paper's all-except-MLP selective FP32 on 1,200 held-out responses, at 1.05x native time against 1.33x and 16.8 GB against 24.5 GB. On MSE it is better in every sample. On KL it is better only when the samples are pooled, and the registered confirmation did not replicate that on its own. On OLMoE no such set exists.</p>
<p>Each row is one component tested on purpose against the NVIDIA BF16 reference. Jais comes first, on the paper's 200 development responses and 2,498 positions, then OLMoE. The components come from the model's own arithmetic, so the search is an empirical sweep and no result here depends on a hand-picked setting.</p>
<p class="mute">Gain is the share of full FP32's improvement over native: 0 is native, 1 is full FP32, negative is worse than native. Pilot results. Brackets are 95% paired bootstrap intervals over responses.</p></header>
<section><h2>What was tested on Jais, out of what exists</h2><p>The last row is the limit of this sweep: 128 sets is a small share of all possible combinations, though it covers every subset of the 7 types with the largest effects.</p>
<div class="wrap"><table><thead><tr><th>Grain</th><th>What changes</th><th>Possible</th><th>Run</th><th>Coverage</th><th>Status</th></tr></thead><tbody>{cov}</tbody></table></div></section>
<section><h2>One operator type at a time</h2><p>Two directions per operation. FP32 alone asks whether it helps by itself. BF16 alone asks what is lost without it, with 1 meaning nothing is lost.</p>
<div class="wrap"><table><thead><tr><th>Operation</th><th>FP32 alone: MSE gain</th><th>FP32 alone: KL gain</th><th>BF16 alone: MSE gain</th><th>BF16 alone: KL gain</th><th>Reading</th></tr></thead><tbody>{rows(DESC)}</tbody></table></div>
<p class="mute" style="margin-top:8px">No-op alone means logits hash identical to native: rounding happens at the next read. It does not mean the operation is unimportant. The two residual adds together have a real effect.</p></section>
<section><h2>Operator groups</h2><div class="wrap"><table><thead><tr><th>Group</th><th>FP32 alone: MSE gain</th><th>FP32 alone: KL gain</th><th>BF16 alone: MSE gain</th><th>BF16 alone: KL gain</th><th>Reading</th></tr></thead><tbody>{rows(GROUPS)}</tbody></table></div></section>
<section><h2>Combinations: the greedy path</h2><p>Each round tried adding every remaining type and kept the best mean gain. The selected set was scored on the responses that chose it, so these gains carry selection bias. The next sections test whether this path was lucky.</p>
<div class="wrap"><table><thead><tr><th>Round</th><th>Candidates tried</th><th>Added</th><th>MSE gain</th><th>KL gain</th></tr></thead><tbody>{gr}</tbody></table></div></section>
<section><h2>Every combination of the 7 main types</h2><p>All 128 subsets were run. No set of 2 types or fewer reaches 90% on both metrics. The smallest that do are the residual adds, the QK matmul and one more operation.</p>
<div class="wrap"><table><thead><tr><th>FP32 types</th><th>All subsets</th><th>Reach 90% on both</th></tr></thead><tbody>{sizerows}</tbody></table></div>
<div class="wrap"><table><thead><tr><th>Smallest sets that pass, best first</th><th>Types</th><th>MSE gain</th><th>KL gain</th></tr></thead><tbody>{facrows}</tbody></table></div>
<div class="wrap"><table><thead><tr><th>Effect of adding each type, over all 128 sets</th><th>Change in MSE</th><th>MSE without response 8</th><th>Change in KL x 1000</th><th>KL x 1000 without response 8</th></tr></thead><tbody>{effrows}</tbody></table></div>
<p class="mute" style="margin-top:8px">Negative means closer to the reference. q is after correction across all 28 effects. These rows use the 200 development responses that also chose the sets.</p></section>
<section><h2>Held out: 1,200 responses that chose nothing</h2><p>Three separate samples of 400, every unused response. Residual + QK + o passed the registered test on the first sample only. The registered confirmation on the third sample did not confirm residual + QK + norm2 on KL, though it was better on MSE there. Pooled over all three, which was not registered, residual + QK + norm2 is above the paper's setting on both metrics: MSE difference [0.05, 0.22], KL [0.02, 0.29]. Time and memory are from a clean run with nothing else on the node.</p>
<div class="wrap"><table><thead><tr><th>Setting</th><th>First sample: MSE gain</th><th>First sample: KL gain</th><th>Confirmation sample: MSE, KL gain</th><th>All 1,200 pooled: MSE gain</th><th>All 1,200 pooled: KL gain</th><th>Identical rollouts, pooled</th><th>Time</th><th>Peak memory</th></tr></thead><tbody>{heldrows}</tbody></table></div></section>
<section><h2>OLMoE: a second architecture</h2><p>The change from native in percent, on 128 responses and 131,072 positions, because FP32 moves this model away from the reference on MSE, so a share of FP32's gain has no clear meaning. Green is closer to NVIDIA, red is further, both with an interval excluding zero. No operator type lowers MSE and KL by 10% together. The strong single effect is the output head on KL.</p>
<div class="wrap"><table><thead><tr><th>Setting</th><th>MSE change</th><th>KL change</th></tr></thead><tbody>{osum}</tbody></table></div>
<div class="wrap"><table><thead><tr><th>Operation</th><th>FP32 alone: MSE</th><th>FP32 alone: KL</th><th>BF16 alone, rest FP32: MSE</th><th>BF16 alone, rest FP32: KL</th></tr></thead><tbody>{orows}</tbody></table></div>
<p style="margin-top:8px">All 128 combinations of the head, o, k, v, q, the experts and the residual adds were also run. None lowers both by 10%. Only two effects survive correction: the FP32 head lowers KL by 10.2%, and the residual adds raise MSE by 1.0%, the reverse of Jais.</p>
<p class="mute" style="margin-top:8px">Llama and Qwen are not here: their NVIDIA logits are not on this cluster.</p></section>
<section><h2>Depth slices</h2><div class="wrap"><table><thead><tr><th>Setting</th><th>MSE gain</th><th>KL gain</th><th>Top-5 equal of 2,498</th></tr></thead><tbody>{slices}</tbody></table></div></section>
<section><h2>One layer at a time</h2><div class="wrap"><table><thead><tr><th>Layer</th><th>Layer in FP32: MSE gain</th><th>Layer in FP32: KL gain</th><th>Layer in BF16: MSE gain</th><th>Layer in BF16: KL gain</th></tr></thead><tbody>{''.join(lay)}</tbody></table></div></section>
<section><h2>Single sites</h2><p>All 352 sites that are not no-ops ran. Only one survives correction, rope in layer 16 on KL. The 10 sites with the highest KL gain alone, between 0.44 and 0.53 each, give 0.08 together, so single-site gains are noise from choosing the largest of many.</p><p class="note">Gains in MSE from layers 0 to 13 mostly reflect one long response, number 8, which carries 73% of the native-to-FP32 MSE gap. They fall from a median of 0.26 to 0.01 without it.</p>
<div class="wrap"><table><thead><tr><th>Operation</th><th>Sites run</th><th>Best MSE gain</th><th>Best KL gain</th><th>Worst KL gain</th><th>KL gain above 0</th><th>Survive correction</th></tr></thead><tbody>{sites}</tbody></table></div></section>
</main>'''
Path(sys.argv[1]).write_text(page); print('wrote', sys.argv[1], len(page))
