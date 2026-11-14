"""Qualify the existing option contrast: x0 also anchors the known expression prefix."""
from pathlib import Path
import ast,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import reset_e578_original_mainline_v1 as a
e=a.e;NS=a.NS;SOURCE='assets/qualify_e578_condition_recipe_contrast_v1.py'


def main():
    done=e.read(NS+'/CPU_completion_v1.json');contrast=e.read(done['contrast_binding']['path'])
    for b in done['input_bindings']+contrast['draft_bindings']:e.check(b)
    tree=ast.parse((ROOT/'models/transformer.py').read_text('utf8'));cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='UniDiffuser')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_forward_impl')
    choice=next(n for n in ast.walk(node) if isinstance(n,ast.If) and ast.unparse(n.test)=="getattr(self.opt, 'fm_expression_condition', 'x0') == 'velocity'")
    velocity='\n'.join(ast.unparse(n) for n in choice.body);clean='\n'.join(ast.unparse(n) for n in choice.orelse)
    e.require('expr_cond = exp_noise_t.detach()' in velocity and 'torch.where' not in velocity
        and 'expr_cond = (expression - t_expand * exp_noise_t).detach()' in clean
        and "expression_y['outpainting_mask']" in clean and "expression_y['gt'].detach()" in clean and 'torch.where' in clean,
        'Actual option toggles both signal recipe and known-prefix anchoring')
    drafts=[e.read(b['path'])['candidate_configuration'] for b in contrast['draft_bindings']]
    differences=sorted(k for k in drafts[0] if drafts[0][k]!=drafts[1][k])
    e.require(differences==['fm_expression_condition','name'] and all(x['fm_prefix_condition'] for x in drafts),'Single option in prefix-enabled templates; multiple coupled behavioral effects')
    qualification=a.save('condition_recipe_scope_qualification_v1.json',dict(status='QUALIFIED_EXISTING_OPTION_RECIPE_CONTRAST_NOT_FORMULA_ONLY_ABLATION',
        original_contrast_binding=done['contrast_binding'],draft_bindings=contrast['draft_bindings'],network_binding=e.binding('models/transformer.py'),
        source_symbol='UniDiffuser._forward_impl',option_branch_line=choice.lineno,option_branch_end_line=choice.end_lineno,
        actual_velocity_branch_source=velocity,actual_x0_branch_source=clean,
        configuration_scientific_difference=['fm_expression_condition'],administrative_difference=['name'],
        coupled_behavioral_differences=['Detached expression velocity versus detached clean-expression reconstruction.',
            'Only existing x0 path replaces expression-condition values at known prefix coordinates with supplied known expression; legacy velocity path does not.'],
        correct_question='Effect of the complete existing x0 conditioning recipe versus legacy velocity recipe under matched training, including their current prefix-condition semantics.',
        not_identified='The isolated causal contribution of clean-expression reconstruction while holding prefix anchoring identical.',
        both_choices_detach_predicted_expression=True,does_not_test_detach_or_direction=True,
        pure_formula_study_would_require_separate_matched_prefix_variants_and_source_review=True,
        no_runtime_change_or_extra_variant_created=True,original_drafts_and_receipts_preserved=True,training_ready=False,**a.ZERO))
    old_scope=e.read(done['next_scope_binding']['path'])
    new_scope=a.save('next_CPU_matched_recipe_protocol_preparation_scope_v2.json',dict(status='CPU_ONLY_ONE_MATCHED_EXISTING_RECIPE_PROTOCOL_NO_TRAINING',
        supersedes_scope_binding=done['next_scope_binding'],input_bindings=[qualification]+old_scope['input_bindings'],
        scope='Prepare exactly one reviewable matched fresh-training pilot protocol comparing the full existing x0 recipe with the legacy velocity recipe. Preserve the delivered two draft configurations. Explicitly include their different known-prefix expression anchoring in the treatment definition; do not label this formula-only or independent clean-estimate causal ablation. Bind allowed data/statistics/speaker coverage and split metadata, initialization/RNG/data-order controls, prospective original-task quality endpoints and resource/cost limits. State unresolved readiness honestly. No model/checkpoint/array load, source/method changes or extra variant, new diagnostics, GPU/AD/solver/optimizer updates, new outputs, training, manuscript or novelty claim. No automatic launch or return to the stopped correction route.',
        maximum_protocols=1,automatic_launch=False,training_admitted=False,**a.ZERO))
    report=['# E578补充：这是两种现有条件配方的对照','',
        '**双配置仍只有一个科学配置字段不同，但该字段在当前源码里同时改变信号形式和已知前缀处理。下一协议因此比较完整条件配方，不把它称为纯干净估计公式的因果消融。**','',
        '| 现有路径 | 自由部分表情条件 | 已知前缀处条件 |','|---|---|---|',
        '| `x0` | `detach(E_t - t*v_E)` | 原源码用`torch.where`替换为已知表情条件 |',
        '| `velocity` | `detach(v_E)` | 原源码不执行上述已知表情替换 |','',
        '两条路径都对预测表情detach；当前草案都启用前缀条件。因此即使未来同初始化、同数据、同预算训练，观测差异也属于这一完整配方，不能单独归给信号重建或前缀锚定，更不回答detach或方向结构的独立贡献。',
        '本轮保留两份草案、初次对照契约及原回执，不覆盖冻结文件；没有新增变体、修改模型或启动训练。若将来要研究纯公式效果，须另设计前缀处理一致的变体，不能假装当前开关已经隔离了该机制。','',
        '已生成[更正后的唯一下一协议范围](next_CPU_matched_recipe_protocol_preparation_scope_v2.json)，替代初版下一范围。当前具体交付是可审阅的两配方配置对和源码差异说明。数据/初始化/评价/训练预算仍须在一份协议里冻结；没有启动命令或训练准入。','',
        '[两份配置与原主线索引](result_summary_zh.md) · [当前源码精确分支](condition_recipe_scope_qualification_v1.json) · [x0配置](draft_x0_configuration_v1.json) · [velocity配置](draft_velocity_configuration_v1.json)','']
    with (ROOT/NS/'condition_recipe_scope_qualification_zh.md').open('x',encoding='utf8',newline='\n') as stream:stream.write('\n'.join(report))
    notice='> **2026-10-20 E578配置对照口径更正**：现有x0/velocity开关还同时改变已知前缀表情锚定；只能作为完整条件配方对照，不能隔离干净估计公式的独立收益。双草案保持，下一仅CPU一份匹配配方pilot协议，无训练或源码改动。见[当前对照定义]({link})。'
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n';e.require('E578配置对照口径更正' not in raw.decode('utf8'),'Fresh qualification notice')
        add=(notice.format(link=('../' if file.startswith('paper-workbench/') else '')+NS+'/condition_recipe_scope_qualification_zh.md')+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=add+raw
        else:i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+add+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();e.require(raw.count(b'| E-578 |')==1,'One E578 ledger row')
    lines=raw.splitlines(keepends=True)
    for i,line in enumerate(lines):
        if line.startswith(b'| E-578 |'):
            text=line.decode('utf8').replace('原主线恢复与单变量配置对','原主线恢复与单开关配方对').replace('x0/velocity配置仅一科学变量差异，既有基线不重复','x0/velocity单开关含信号与前缀锚定两行为差异，既有基线不重复')
            lines[i]=text.replace(NS+'/result_summary_zh.md',NS+'/condition_recipe_scope_qualification_zh.md').encode('utf8')
    path.write_bytes(b''.join(lines))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    checked=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','diff','--check','--']+a.DOCS+[SOURCE,a.SOURCE])
    e.require('broken links     : 0' in update['stdout'],'No broken links')
    for b in done['input_bindings']+contrast['draft_bindings']:e.check(b)
    paths=[p.relative_to(ROOT).as_posix() for p in sorted((ROOT/NS).iterdir()) if p.is_file()]+a.DOCS+[SOURCE,a.SOURCE]
    a.save('post_delivery_check_v2.json',dict(status='PASS_E578_SOURCE_QUALIFIED_EXISTING_RECIPE_CONTRAST_DELIVERED',bindings=[e.binding(path) for path in paths],
        qualification_binding=qualification,next_scope_binding=new_scope,original_drafts_preserved=True,
        one_config_option_not_one_isolated_behavior=True,training_admitted=False,production_source_config_manuscript_or_default_changed=False,
        workbench_update=update,workbench_check=checked,diff_check=diff,**a.ZERO))
    print(json.dumps(dict(status='PASS_E578_QUALIFIED_DELIVERY',drafts_preserved=2,scientific_option_changes=1,coupled_behavior_changes=2,new_GPU_calls=0,training_ready=False)))


if __name__=='__main__':main()
