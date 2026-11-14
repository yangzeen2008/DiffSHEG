"""Frozen formula reuse with explicit one-seed support metadata correction."""
from pathlib import Path
import importlib.util,json,sys
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e256_runner',ROOT/'assets/probe_e256_own_history_branch_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
def main():
    p=r.load('protocol_v1.json');r.check_sources(p);path='assets/score_e256_own_history_branch_v1.py'
    original=next(x for x in p['sources'] if x['binding']['path']==path);r.verify(original)
    source=r.snapshot('assets/score_e256_own_history_branch_v2.py')
    extension=r.save('scoring_extension_v2.json',dict(source_snapshot=source,original_formula_source_snapshot=original,reason='one seed: GT is reused across variants, not across seeds',formula_changes=False,seed_count=1,GT_reused_across_variants=True))
    text=(ROOT/path).read_text('utf8');needle='GT_reused_across_seeds=True';assert text.count(needle)==1
    text=text.replace(needle,'GT_reused_across_seeds=False,GT_reused_across_variants=True')
    text=text.replace("generation_sources_verified=True,", "generation_sources_verified=True,scoring_extension_binding=bind(NS+'/scoring_extension_v2.json'),")
    ns={'__file__':str(ROOT/path),'__name__':'e256_frozen_formula_with_support_extension'}
    exec(compile(text,str(ROOT/path),'exec'),ns);ns['score']();r.verify(source);r.verify(original)
if __name__=='__main__':
    if sys.argv[1:]==['--score']:main()
    else:print(json.dumps(dict(status='DESCRIBE_ONLY',model_calls=0,training_authorized=False)))
