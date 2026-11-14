# coding: utf-8
"""Adapt the admitted actual22 consolidation without modifying archived sources."""
from pathlib import Path
import ast,re,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/prepare_e430_affine23_sources_v1.py'

def main():
    c.framework_free();texts={}
    for stem in ('consolidate','finalize'):
        old='assets/'+stem+'_e421_affine22_v1.py';new='assets/'+stem+'_e430_affine23_v1.py'
        text=(ROOT/old).read_text('utf8')
        text=text.replace('e421','e430').replace('E421','E430').replace('E-421','E-430')
        # The original selector/lookup implementation is reused unchanged.
        text=text.replace('consolidate_e409_affine21','UNCHANGED_SELECTOR_E409')
        text=re.sub(r'21|22',lambda m:{'21':'22','22':'23'}[m[0]],text)
        text=text.replace('UNCHANGED_SELECTOR_E409','consolidate_e409_affine21')
        text=text.replace('actual23nd','actual23rd')
        text=text.replace('logs/e419_frozen_reference_resume_20261018','logs/e428_reference_first_direction23_preparation_20261018')
        if stem=='consolidate':
            text=text.replace('PASS_E420_REAL_JVP30_AND23_DIRECTION_RESPONSES_ADMITTED','PASS_E429_REAL_JVP31_AND23_DIRECTION_RESPONSES_ADMITTED')
            text=text.replace('logs/e409_complete_affine22_20261018/CPU_review_v1.json','logs/e421_complete_affine22_20261018/CPU_review_v1.json')
            text=text.replace('support at most23 for23 columns','support at most24 for23 columns')
            text=text.replace("'assets/finalize_e400_composite_output_v1.py']+list(c.HELPERS)","'assets/finalize_e400_composite_output_v1.py', '"+SOURCE+"']+list(c.HELPERS)")
            # Record attempts instead of asserting an unobserved count of zero.
            text=text.replace("    forbidden = {str((ROOT/path).resolve()).casefold()", "    parameter_open_attempts = []\n    forbidden = {str((ROOT/path).resolve()).casefold()")
            text=text.replace("            c.require(os.path.abspath(os.fsdecode(args[0])).casefold() not in forbidden,\n                      'No parameter-map opens during CPU consolidation')", "            if os.path.abspath(os.fsdecode(args[0])).casefold() in forbidden:\n                parameter_open_attempts.append(os.fsdecode(args[0]))\n                raise RuntimeError('No parameter-map opens during CPU consolidation')")
            text=text.replace('parameter_map_opens=0,','parameter_map_opens=len(parameter_open_attempts), parameter_map_open_attempts=parameter_open_attempts,')
            text=text.replace("    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):\n        c.verify(row, budget)\n    budget()\n    receipt", "    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):\n        c.verify(row, budget)\n    budget(); c.require(not parameter_open_attempts, 'No forbidden parameter-map open attempted')\n    receipt")
        else:
            text=text.replace("original.index('| E-420 |')","original.index('| E-429 |')")
            text=text.replace('支持上限23','支持上限24')
            text=text.replace("    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):\n        c.verify(row)\n    for key", "    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):\n        c.verify(row)\n    c.require(review['parameter_map_opens'] == 0 and review['parameter_map_open_attempts'] == [], 'No parameter-map open attempted')\n    for key",1)
        ast.parse(text);c.require(not (ROOT/new).exists(),'Fresh E430 source: '+new);texts[new]=text
    worker=texts['assets/consolidate_e430_affine23_v1.py']
    c.require("old_review = read('logs/e421_complete_affine22_20261018/CPU_review_v1.json')" in worker and "scope['original22_model_binding']" in worker,'Original22 serialized inputs, never self-referential new outputs')
    c.require("from assets.consolidate_e409_affine21_v1 import selectors, observed" in worker and 'support at most24 for23 columns' in worker,'Original real selector and dimension-correct future certificate support')
    for path,text in texts.items():
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    print('PASS_E430_REAL23_SOURCES_CREATED_NO_EXECUTION',flush=True)

if __name__=='__main__':main()
