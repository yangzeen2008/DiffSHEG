"""Create an isolated v2 package by byte-copying existing media, never rendering."""
from pathlib import Path
import hashlib
import json
import shutil
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'logs/c010_coordination_developer_20261022'
OUT = ROOT/'logs/c010_coordination_developer_v2_20261024'


def bind(path):
    raw = path.read_bytes()
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def save(path, value):
    with path.open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    began = time.monotonic()
    assert not OUT.exists(), 'v2 output exists; do not overwrite used artifacts'
    old_manifest = json.loads((OLD/'public/trials.json').read_text('utf8'))
    old_plan = json.loads((OLD/'execution_plan_v1.json').read_text('utf8'))
    assert bind(OLD/'execution_plan_v1.json')['sha256'] == old_manifest['protocol_sha256']
    protected = []
    for folder in (OLD, ROOT/'logs/c010_coordination_supplied_session01_20261022',
                   ROOT/'logs/c010_coordination_pretest_protocol_retry1_20261021',
                   ROOT/'logs/c010_E9_readability_supplied_session01_20261021'):
        protected += [bind(p) for p in sorted(folder.rglob('*')) if p.is_file()]
    for rel in ('assets/score_c010_coordination_developer_v1.py', 'assets/c010_coordination_developer_index_v1.html',
                'assets/build_c010_coordination_developer_v1.py', 'article/thesis_draft.md', 'article/experiment_results.md'):
        protected.append(bind(ROOT/rel))
    sources = [bind(ROOT/'assets'/name) for name in ('score_c010_coordination_developer_v2.py',
               'c010_coordination_developer_logic_v2.js', 'c010_coordination_developer_index_v2.html',
               'build_c010_coordination_developer_v2.py')]
    OUT.mkdir(); public = OUT/'public'; public.mkdir(); (public/'media').mkdir()
    save(OUT/'preservation_before_v1.json', dict(status='CAPTURED_BEFORE_V2_BUILD', bindings=protected))
    protocol = dict(package_id='c010-coordination-developer-v2', version=2, mode='developer_feedback',
        status='PROSPECTIVE_RULES_FROZEN_BEFORE_NEW_RESPONSES', source_package_binding=bind(OLD/'execution_plan_v1.json'),
        private_trials=old_plan['private_trials'], source_bindings=sources,
        scope='Same twelve existing E9 pairs/order/opaque IDs/media bytes. Separate prospective developer-feedback version; not the48-trial independent feasibility study.',
        rules=dict(choice=['A','B','tie','cannot_judge'], technical_kinds=['load','decode','freeze','audio','display','other'],
            motion_kinds=['jitter','jump','too_little_motion','unnatural_pose','occlusion','other'],
            side=['A','B','both','unspecified'], time='Optional finite seconds within this4s video.',
            technical_validity='Classify explicit technical kinds and cumulative client media_errors before private answer mapping. Motion observations never invalidate choices. Retain every raw submitted choice and every technical flag.',
            inability='No complete playback may be saved only as cannot_judge/technical with an explicit technical kind or client media error. No forced alternate choice.',
            aggregation='Two complete valid judgeable anchors per source; tie0/cannot_judge missing. Mean sources within each speaker; equal four-speaker mean only with complete coverage. No missing-to-zero imputation.',
            motion_axis='Optional categorized observations after coordination choice, not a new naturalness scale. Keep motion notes even for technically flagged trials.',
            independence='Client reports are not independent playback acceptance; developer feedback is not independent participant data.',
            playback='Original speed, contiguous coverage0..duration, no seeking/rate changes within accepted attempt; max3 complete playbacks. Failed media attempts logged independently of answers.'),
        exclusions='No automatic v1 import/reclassification/rescoring/pooling; no new stimuli/render/model call/training/recruitment or significance, efficacy, causal-module claim.',
        new_model_calls=0, new_updates=0, new_render_calls=0)
    save(OUT/'protocol_v2.json', protocol)
    manifest = dict(package_id=protocol['package_id'], version=2, mode='developer_feedback',
                    protocol_sha256=bind(OUT/'protocol_v2.json')['sha256'], trials=old_manifest['trials'])
    save(public/'trials.json', manifest)
    for t in manifest['trials']:
        src=OLD/'public'/t['video']; assert bind(src)['sha256']==t['sha256']
        shutil.copyfile(src, public/t['video']); assert bind(public/t['video'])['sha256']==t['sha256']
    shutil.copyfile(ROOT/'assets/c010_coordination_developer_logic_v2.js', public/'evaluation-logic-v2.js')
    template=(ROOT/'assets/c010_coordination_developer_index_v2.html').read_text('utf8')
    html=template.replace('__PUBLIC_MANIFEST__', json.dumps(manifest,ensure_ascii=False).replace('<','\\u003c'))
    with (public/'index.html').open('x',encoding='utf8') as f: f.write(html)
    empty=dict(package_id=manifest['package_id'],version=2,mode='developer_feedback',
        protocol_sha256=manifest['protocol_sha256'],session_id='EMPTY_TEMPLATE_V2',data_origin='developer_feedback',responses=[],client_observations=[])
    save(public/'empty-responses-v2.json',empty)
    with (public/'打开说明.txt').open('x',encoding='utf8') as f:
        f.write('完整解压后打开index.html，保留media及evaluation-logic-v2.js。沿用12题旧视频，未改人物动作或声音。先选协调偏好，再填可选动作观察；技术问题单独勾选。答卷只存在页面内存，请下载coordination-developer-responses-v2.json。旧版答卷不能导入或合并。该包只用于开发反馈，未完成独立浏览器声画/交互验收，不是正式盲评就绪声明。')
    with zipfile.ZipFile(OUT/'coordination_developer_v2.zip','x',compression=zipfile.ZIP_STORED) as z:
        for p in sorted(public.rglob('*')):
            if p.is_file(): z.write(p,p.relative_to(public).as_posix())
    for b in protected: assert bind(ROOT/b['path'])==b,b['path']
    save(OUT/'build_receipt_v1.json',dict(status='V2_PACKAGE_BUILT_EXISTING_MEDIA_BYTES_UNCHANGED',
        protected_files=len(protected),media_count=12,media_byte_identity=True,same_trial_order_and_AB_assignments=True,
        public_files=[bind(p) for p in sorted(public.rglob('*')) if p.is_file()],archive_binding=bind(OUT/'coordination_developer_v2.zip'),
        seconds=time.monotonic()-began,new_model_calls=0,new_updates=0,new_render_calls=0,human_responses_added=0,
        browser_runtime_tested=False,independent_study_ready=False))
    print(json.dumps(dict(status='BUILT',protected_files=len(protected),seconds=time.monotonic()-began)))


if __name__=='__main__': main()
