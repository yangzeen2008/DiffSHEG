"""Fix the zero-height label layout while retaining the first figure and score."""
from pathlib import Path
import importlib.util
ROOT=Path(__file__).absolute().parents[1]
s=importlib.util.spec_from_file_location('e260_runner',ROOT/'assets/probe_e260_open_val_sampling_v1.py');r=importlib.util.module_from_spec(s);s.loader.exec_module(r)
summary=r.load('comparison_summary_v1.json');actual=r.load('actual_outcome_v1.json')
source=r.snapshot('assets/summarize_e260_open_val_sampling_v1.py');assert source==summary['source_snapshot']
text=(ROOT/source['binding']['path']).read_text('utf8');block=text[text.index('    import matplotlib'):text.index('    inputs=[r.snapshot')]
changes={"ax.set_title('Complete180 physical error; all expression bytes identical');ax.margins(y=.3)":"ax.set_title('Complete180 physical error\\nAll expression output preserved bitwise');ax.set_ylim(min(values)*1.3,.065)","f'{x[key]:+.2f}'":"f'{x[key]:+.3f}'","OUT/'cost_quality_v1.png'":"OUT/'cost_quality_v2.png'"}
for old,new in changes.items():assert block.count(old)==1;block=block.replace(old,new)
block='\n'.join(line[4:] if line.startswith('    ') else line for line in block.splitlines())
rows={x['variant']:x for x in actual['results']};q=r.load('quality_metrics_v1.json');stats={x['variant']:x['statistics'] for x in q['aggregate_rows'] if x['scope']=='complete180'}
context=dict(OUT=r.OUT,ref=rows['reference'],can=rows['candidate'],baseline=stats['reference'],candidate=stats['candidate'],saving=summary['sampling_cost_reduction_percent'],parent_saving=summary['parent_case_cost_reduction_percent'],metrics=summary['metrics'],cliprows=summary['all12_clip_scope_rows'])
exec(compile(block,str(ROOT/'assets/render_e260_cost_quality_v2.py'),'exec'),context)
report=dict(status='RENDERED_SAME_DATA_LAYOUT_V2',summary_snapshot=r.snapshot(r.NS+'/comparison_summary_v1.json'),source_snapshot=r.snapshot('assets/render_e260_cost_quality_v2.py'),original_figure_binding=summary['figure_binding'],figure_binding=r.snapshot(r.NS+'/cost_quality_v2.png')['binding'],original_plot_preserved=True,quality_metrics_changed=False,zero_label_headroom_corrected=True,all_clip_labels_three_decimals=True,model_calls=0,cuda_calls=0,optimizer_updates=0)
r.save('figure_layout_v2.json',report)
print(report['figure_binding'])
