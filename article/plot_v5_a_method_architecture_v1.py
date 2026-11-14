# -*- coding: utf-8 -*-
"""Source-bound method figure; no model import or inference."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
NS='logs/method_figure_20261016';OUT=ROOT/NS
SOURCE='article/plot_v5_a_method_architecture_v1.py'
STEM='article/figures/v5_a_joint_velocity_architecture_v1'
CONFIG='checkpoints/beat/beat_FM_aa_principal_v5_temporalA_local_pilot_v1/local_config.json'

def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,sort_keys=True,ensure_ascii=False,allow_nan=False)
    return c.snapshot(NS+'/'+name)['binding']

def main():
    c.framework_free();c.require(not OUT.exists(),'Fresh source-bound figure export')
    paths=[SOURCE,CONFIG,'runner.py','models/transformer.py','models/flow_matching.py','trainers/ddpm_beat_trainer.py',
           'utils/window_stitching.py','article/figures/v5_a_joint_velocity_architecture.mmd',
           'logs/e314_first_basis_batch_20261015/execution_decision_v1.json']
    inputs=[c.snapshot(x) for x in paths]
    protected=[c.snapshot(x) for x in ('article/thesis_draft.md','article/thesis_draft_2026-10-16_directional_interval_feasibility.md')]
    opt=json.loads((ROOT/CONFIG).read_bytes())
    expected=dict(n_poses=34,net_dim_pose=192,split_pos=141,dim_pose=141,expression_dim=51,audio_dim=128,audio_latent_dim=256,
                  latent_dim=512,num_layers=8,style_dim=30,addHubert=True,expAddHubert=False,encode_hubert=True,
                  fm_expression_condition='x0',fm_prefix_condition=True,fm_prefix_frames=20,fm_future_lookahead_frames=4,
                  fm_sample_steps=50,model_base='transformer_encoder',cond_projection='mlp_includeX',rot_6d=False,classifier_free=False)
    for key,value in expected.items():c.require(opt.get(key)==value,'Exact archived principal configuration: '+key)
    tree=ast.parse((ROOT/'models/transformer.py').read_bytes())
    uni=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='UniDiffuser')
    init=next(n for n in uni.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    defaults=dict(zip([x.arg for x in init.args.args][-len(init.args.defaults):],init.args.defaults))
    c.require(ast.literal_eval(defaults['num_heads'])==8,'UniDiffuser default eight heads used by runner')
    model=(ROOT/'models/transformer.py').read_text(encoding='utf8')
    required=["self.encoder_exp = MotionTransformer(","self.encoder_ges = MotionTransformer(",
              'audio_emb = torch.cat((audio_emb, audio_feat), dim=-1)',
              'expr_cond = (expression - t_expand * exp_noise_t).detach()',
              "expression_y['gt'].detach()",'x = torch.cat((ges_noise_t, exp_noise_t), dim=-1)',
              'self.hubert_encoder = nn.Sequential(*[']
    for marker in required:c.require(marker in model,'Actual source architecture marker: '+marker)
    c.require(opt['fm_sample_steps']*4==200,'RK4 evaluations per window, no two independent ODEs')
    OUT.mkdir();save('source_plan_v1.json',dict(status='FROZEN_DEFAULT_PRINCIPAL_METHOD_FIGURE_ONLY',inputs=inputs,protected=protected,
        selected_config=expected,heads_source='UniDiffuser.__init__ default and runner.build_models omission',
        source_only_not_runtime_validation=True,new_GPU_calls=0,new_model_calls=0,new_updates=0,
        scope='Default principal detached expression condition, not full-physical-reference diagnostic graph; no empirical contribution claim'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
    plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':16,'axes.unicode_minus':False,
                         'pdf.fonttype':42,'svg.fonttype':'path','mathtext.fontset':'dejavusans'})
    fig=plt.figure(figsize=(22,12),facecolor='white');ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,22),ylim=(0,12));ax.axis('off')
    ink='#25354A';blue='#EAF2FC';purple='#F0EBFA';orange='#FFF1DC';green='#EAF5F0';grey='#F3F5F7'
    checks=[]
    def txt(x,y,s,fontsize=16,**kw):return ax.text(x,y,s,ha=kw.pop('ha','center'),va='center',fontsize=fontsize,color=ink,**kw)
    def box(x,y,w,h,s,fc=blue,fontsize=16):
        p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=0.10',facecolor=fc,edgecolor='#60738A',linewidth=1.2,zorder=2);ax.add_patch(p)
        t=txt(x+w/2,y+h/2,s,fontsize=fontsize,multialignment='center',linespacing=1.5,zorder=3);checks.append((p,t));return p
    def arrow(points,color='#425C79',dashed=False):
        for left,right in zip(points[:-2],points[1:-1]):ax.plot([left[0],right[0]],[left[1],right[1]],color=color,lw=1.5,ls='--' if dashed else '-',zorder=1)
        ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=16,color=color,lw=1.5,linestyle='--' if dashed else '-',zorder=1))
    txt(.7,11.6,'(a) 一次联合速度场求值',fontsize=21,ha='left',weight='bold')
    txt(21.3,11.6,r'$x_\tau=(g_\tau,e_\tau)$   ·   34帧 × 192维',fontsize=17,ha='right')
    box(.7,9.9,20.6,1.1,'音频128维 → 共享时序编码128维 → 与原音频拼为256维；原始HuBERT 1024维分别投影为128维\n时间/说话人身份与历史值/掩码分别进入两分支；只有前置音频编码共享，两套动作主干及HuBERT投影各自独立',grey,16)
    box(.7,7.15,2.3,1.1,r'$e_\tau$'+'\nB × 34 × 51',fontsize=18)
    box(3.8,6.6,3.4,2.2,'表情分支\n51 → 512 → 51\n8层 / 8头\n独立条件嵌入',purple,18)
    box(8.0,7.15,1.8,1.1,r'$v_E$'+'\n51维',purple,18)
    box(10.6,6.6,4.0,2.2,r'$\hat e_0=e_\tau-\tau v_E$'+'\n停止梯度 SG\n已知区替换为\n供应的表情历史',orange,18)
    box(15.4,6.6,3.4,2.2,'手势分支\n141 → 512 → 141\n8层 / 8头\n独立条件嵌入',purple,18)
    box(19.6,7.15,1.8,1.1,r'$g_\tau$'+'\n141维',fontsize=18)
    box(19.1,4.95,2.3,1.1,r'$[v_G,v_E]$'+'\n联合速度192维',green,16)
    arrow([(3.0,7.7),(3.8,7.7)]);arrow([(7.2,7.7),(8.0,7.7)]);arrow([(9.8,7.7),(10.6,7.7)])
    arrow([(14.6,7.7),(15.4,7.7)]);arrow([(19.6,7.7),(18.8,7.7)])
    arrow([(1.85,8.25),(1.85,9.25),(12.6,9.25),(12.6,8.8)],color='#6D86A4')
    txt(9.5,9.43,r'$e_\tau$',fontsize=16)
    arrow([(5.5,9.9),(5.5,8.8)],dashed=True);arrow([(17.1,9.9),(17.1,8.8)],dashed=True)
    arrow([(8.9,7.15),(8.9,5.5),(19.1,5.5)]);txt(12.0,5.72,r'$v_E$ 原样保留',fontsize=15)
    arrow([(17.1,6.6),(17.1,6.3),(20.25,6.3),(20.25,6.05)]);txt(18.6,6.47,r'$v_G$',fontsize=16)
    txt(.7,5.45,'实线：状态/预测流   虚线：条件流\nSG仅切断表情估计→手势条件的反传；\n共享音频编码仍可接收两项损失的梯度。',fontsize=15,ha='left',linespacing=1.55)
    ax.plot([.7,21.3],[4.6,4.6],color='#C9D1DA',lw=1)
    txt(.7,4.28,'(b) 训练：单次场回归与辅助监督',fontsize=20,ha='left',weight='bold')
    train=[(.7,3.5,'真实动作 '+r'$x_0$'+'\n独立噪声 '+r'$z$'),(5.1,3.5,r'$x_\tau=(1-\tau)x_0+\tau z$'+'\n随机 '+r'$\tau\in[0,1]$'),
           (9.5,3.5,'上图联合场\n求值一次'),(13.9,3.5,r'$u_\tau=z-x_0$'+'；'+r'$\hat x_0=x_\tau-\tau v_\theta$'+'\n自由帧掩码与历史锚定'),(18.3,3.0,'速度场回归\n重建 / 运动学辅助项')]
    for x,w,label in train:box(x,2.7,w,1.05,label,grey,15)
    for left,right in zip(train,train[1:]):arrow([(left[0]+left[1],3.225),(right[0],3.225)])
    txt(.7,2.3,'(c) 生成：逆向积分与自身历史滚动',fontsize=20,ha='left',weight='bold')
    sample=[(.7,3.0,'初始噪声\n'+r'$\tau:1\rightarrow0$'),(4.5,4.6,'RK4 × 50步 / 每窗200次联合场\n每次均执行(a)，共用一条联合ODE'),
            (9.9,4.9,'34帧窗：20历史 + 10新增 + 4前视\n末4帧不提交，首窗无已知历史'),(15.6,5.7,'下一窗：取上一窗10:30作20帧历史\n重复积分；纯输出评价另关可选后处理')]
    for x,w,label in sample:box(x,.72,w,1.05,label,green,15)
    for left,right in zip(sample,sample[1:]):arrow([(left[0]+left[1],1.245),(right[0],1.245)])
    txt(.7,.28,'当前v5-A轴角配置的实现图。训练式单次预测与完整滚动生成是不同监督对象；结构本身不构成质量或效率收益。',fontsize=14,ha='left')
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    for patch,text in checks:
        pb=patch.get_window_extent(renderer);tb=text.get_window_extent(renderer)
        c.require(tb.x0>=pb.x0+3 and tb.x1<=pb.x1-3 and tb.y0>=pb.y0+3 and tb.y1<=pb.y1-3,'Every figure label fits its actual rendered box: '+text.get_text())
    for extension in ('png','svg','pdf'):
        file=ROOT/(STEM+'.'+extension);c.require(not file.exists(),'Versioned vector figure must not overwrite')
        fig.savefig(file,dpi=140,facecolor='white',metadata={'Creator':'DiffSHEG source-bound method figure'} if extension!='png' else None)
    plt.close(fig)
    for x in inputs+protected:c.verify(x)
    report=dict(status='PASS_SOURCE_BOUND_METHOD_FIGURE_EXPORT_AWAITING_VISUAL_QA',inputs_unchanged=True,
                bindings=[c.snapshot(STEM+'.'+x)['binding'] for x in ('png','svg','pdf')],rendered_box_labels_checked=len(checks),
                independent_HuBERT_projections=True,default_stop_gradient_drawn=True,
                diagnostic_full_physical_reference_NOT_this_figure=True,new_model_calls=0,new_GPU_calls=0,new_updates=0,
                quality='NOT_EVALUATED',training_admitted=False)
    print(json.dumps(dict(status=report['status'],binding=save('export_review_v1.json',report))))

if __name__=='__main__':main()
