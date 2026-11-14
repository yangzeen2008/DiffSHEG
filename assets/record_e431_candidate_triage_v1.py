# coding: utf-8
"""Record limitations of the one saved coefficient vector; no new solve."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import assess_e431_screen23_v1 as p

def main():
    n=p.OUT;t=p.load('returned_candidate_limitations_triage_v1.json')
    lines=['# E431 候选系数的未通过项','',
        '本轮仅一次零目标LP。求解器返回候选，但精确验收未通过，不能宣布筛查可行。','',
        f'- 保留9086侧中9个精确超界，最大{t["maximum_retained_violation"]:.12g}；未放宽零科学容差。',
        '- 7组OR及13680候选全部检查通过，未选择或修改见证。',
        f'- 9个过渡能量的一阶预测为负，最小{t["most_negative_affine_energy_prediction"]:.12g}。',
        '- 这些负预测均对应原方案统一排除的非负平方量下侧切平面。',
        '- 负的一阶预测不是实际负物理能量，但当前线性候选不能直接作为物理可行修正。','',
        f'在已有系数上，原23项证书的加权仿射余量为{t["previous_certificate_weighted_slack_float"]:.12g}>0。',
        f'原眼部raw_face/5/9下限仿射余量为{t["original_eye_lower_affine_slack_float"]:.12g}>0。',
        '这两项来自只读精确有理运算，不是新求解、参数点或真实质量结果。','',
        '下一步仅CPU审查精确边界和负过渡能量的来源及已有信息。',
        '不自动追加LP/梯度/GPU，不做数值修复或有限修正点。质量147/173未重测。','']
    with (n/'returned_candidate_limitations_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-18 E431候选未通过项补充**：仅1次LP已返回候选，7组OR全通过；'
        '9个保留侧精确超界最大1.97e-17，另9项过渡能量一阶预测为负（最小-3.37e-05），未放宽门限或做修复。'
        '原23项证书加权余量2.9774e-4、原眼下限仿射余量0.0087944均正；这是仿射诊断，非有限物理可行或质量改善。'
        '下一只CPU审查精确边界和物理预测限制，不立即追加梯度。'
        '见[候选限制与只读核对](logs/e431_retained_screen23_20261018/returned_candidate_limitations_zh.md)。')
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        q=p.ROOT/name;body=q.read_text('utf8');p.c.require('E431候选未通过项补充' not in body,'Unique triage note')
        pos=0 if name=='PROGRESS.md' else body.index('\n')+1
        local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        q.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    commands=[]
    for action in ['update','check']:
        r=subprocess.run([str(p.ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(p.ROOT/'paper-workbench/tools/workbench.py'),action],cwd=p.ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        p.c.require(r.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
    p.c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    plan=p.load('CPU_plan_v1.json')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    b=p.save('post_triage_checks_v1.json',dict(status='PASS_E431_READ_ONLY_CANDIDATE_LIMITATIONS_RECORDED',source_binding=p.c.snapshot('assets/record_e431_candidate_triage_v1.py')['binding'],triage_binding=p.c.snapshot(p.NS+'/returned_candidate_limitations_triage_v1.json')['binding'],readable_triage_binding=p.c.snapshot(p.NS+'/returned_candidate_limitations_zh.md')['binding'],workbench_commands=commands,operational_bindings=[p.c.snapshot(name)['binding'] for name in changed+['paper-workbench/DASHBOARD.md']],new_LP_calls=0,new_GPU_calls=0,new_parameter_points=0,new_updates=0,sources_and_manuscripts_unchanged=True))
    print(json.dumps(dict(status='PASS_E431_READ_ONLY_TRIAGE_DELIVERED',binding=b)),flush=True)

if __name__=='__main__':main()
