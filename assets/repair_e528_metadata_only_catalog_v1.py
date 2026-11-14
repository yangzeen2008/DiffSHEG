"""Preserve the stopped CPU attempt and derive a metadata-only revision."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
old=ROOT/'assets/prepare_e528_two_case_contract_v1.py'
new=ROOT/'assets/prepare_e528_two_case_contract_r2_v1.py'
text=old.read_text(encoding='utf8')
changes=[("NS='logs/e528_two_case_finite_contract_20261020'", "NS='logs/e528_two_case_finite_contract_20261020_r2'"),
    ("SOURCE='assets/prepare_e528_two_case_contract_v1.py'", "SOURCE='assets/prepare_e528_two_case_contract_r2_v1.py'"),
    ("p.c.verify(direction['raw_gradient'])  # Metadata only: do not read1.25GB parameter maps.",
     "p.c.require(p.c.identity(p.c.plain(ROOT/direction['raw_gradient']['binding']['path']))==direction['raw_gradient']['identity'], 'Raw map metadata identity unchanged; content not read')")]
for before,after in changes:
    assert text.count(before)==1
    text=text.replace(before,after,1)
compile(text,str(new),'exec')
with new.open('x',encoding='utf8',newline='\n') as f:f.write(text)
record=dict(status='STOP_E528_CPU_CATALOG_INTERFACE_ERROR_NO_MODEL_OR_GPU',
    stage='catalog_direction0_raw_map_check',error_type='RuntimeError',
    error='Raw SHA and all five identity fields unchanged',
    cause='verify expects only binding/identity and recomputes SHA, but catalog row also contains role. Metadata-only check was intended.',
    actual_exit_code=1,contract_and_joint_saved_value_review_completed_before_stop=True,
    first_raw_map_content_was_unnecessarily_read=True,original_map_was_not_modified=True,
    new_GPU_calls=0,new_outputs=0,new_coefficients=0,new_parameter_points=0,optimizer_updates=0,
    repair_changes=[dict(before=x,after=y) for x,y in changes],
    repaired_source=new.relative_to(ROOT).as_posix(),
    repaired_namespace='logs/e528_two_case_finite_contract_20261020_r2',
    original_source_and_partial_artifacts_preserved=True)
with (ROOT/'logs/e528_two_case_finite_contract_20261020/CPU_stop_v1.json').open('x',encoding='utf8',newline='\n') as f:
    json.dump(record,f,ensure_ascii=False,sort_keys=True);f.write('\n')
print(json.dumps(dict(status='E528_METADATA_ONLY_REVISION_CREATED',source=record['repaired_source'])))
