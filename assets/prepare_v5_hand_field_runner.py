"""One-time construction of E140 runner from the archived E138 execution shell."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
source=(ROOT/'assets/run_v5_late_gesture_isolation_v3.py').read_text(encoding='utf-8')
source=source.replace('run_v5_late_gesture_isolation_v3','run_v5_hand_field_preservation')
source=source.replace('analyze_v5_late_gesture_isolation_v3','analyze_v5_hand_field_preservation')
source=source.replace("OUT = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_gesture_isolation_v3'",
                      "OUT = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_v1'")
source=source.replace("TRAIN_SECONDS, EVAL_SECONDS, TOTAL_SECONDS = 1800, 900, 3495",
                      "TRAIN_SECONDS, EVAL_SECONDS, TOTAL_SECONDS = 1800, 900, 3600")
source=source.replace("opt.name = 'beat_FM_aa_principal_v5_late_gesture_isolation_'+label+'_v3'",
                      "opt.name = 'beat_FM_aa_principal_v5_hand_field_preservation_'+label+'_v1'")
source=source.replace('from v5_gesture_isolation_contract import install as install_isolation, verify as verify_isolation',
    'from v5_gesture_isolation_contract import install as install_isolation, verify as verify_isolation\nimport v5_hand_field_preservation as h')
source=source.replace("files += [Path(__file__),", "files += [ROOT/'assets/v5_hand_field_preservation.py', Path(__file__),")
source=source.replace('    install_isolation(trainer)\n    return trainer',
    "    install_isolation(trainer)\n    teacher = h.install(trainer)\n    trainer._hand_teacher_sha = nested_hash(teacher.state_dict())\n    assert trainer._hand_teacher_sha == nested_hash(trainer.encoder.encoder_ges.state_dict())\n    return trainer")
source=source.replace("    opt.lr = lr\n", "    opt.lr = lr\n    opt.experiment_only_hand_field_preservation = {'coefficient':1000.0,'denominator':192,'joints':list(h.JOINTS),'teacher':PARENT_SHA}\n")
source=source.replace("    write('protocol.json', protocol)", '''    for key in ('implementation_repair','implementation_repair_v3'):
        protocol.pop(key,None)
    isolation_control = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_gesture_isolation_v3'
    assert json.loads((isolation_control/'verification.json').read_text())['status']=='PASS'
    protocol.update(
        experiment='E-140 E9 hand/wrist field preservation',
        authorization='User approved E139 localization followed by one revised five-epoch full-data trial, then evaluation. No long training or sealed confirmation authorized.',
        question='Can a frozen E9 hand/wrist field reference reduce the hand regressions of E138 while retaining body gains?',
        timing_boundary='Same E9 parent, complete Adam1510, full data/order/RNG/LR/isolation as E138. New training-only field penalty is the sole strategy change.',
        training='Unchanged formal losses plus 1000*mean_per_sample_free_frame(sum114 hand/wrist velocity-field squared differences /192). Reference E9 gesture branch at exactly the same FM input/conditions/dropout; reference is detached and has restored BN buffers and RNG. 38 hand/wrist joints; coefficient equals primary per-channel FM weight. No GT future rewriting or new rollout target.',
        preservation={'joints':list(h.JOINTS),'columns':list(h.COLUMNS),'coefficient':h.COEFFICIENT,'denominator':h.DENOMINATOR,'teacher':PARENT_SHA,
            'teacher_mode':'train, same dropout as student, buffers restored after each call; upstream shared inputs are common',
            'scope':'Training distribution only: 20% no-prefix, 80% noisy GT-prefix. Does not guarantee equality under self-history or full ODE.',
            'coefficient_choice':'One prespecified unit per-channel primary-loss strength; no sweep or retuning on observed outputs.'},
        smoke='Exact first E9 field agreement => zero auxiliary loss and E095/E138 first clipped-gradient parity. Discarded isolated update; zero-update next-forward checks positive finite auxiliary gradient and immutable teacher. Then reload E9.',
        evaluation='200 new endpoint windows, teacher/rolling known100, RK4/50,20+10+4, no postprocessing. Reuse hash-bound E9, E095 and E138 only; independent sealed candidates stay unread.',
        evaluation_batch_note='200 new endpoint windows +15 E9 replay; reuse600 known E9/E095/E138 outputs. No fresh control training.',
        decision='All original E138 joint gates plus global rolling finger pose not worse than E9 and per-clip first-window finger regression <=5%. Failure stops this one candidate without tuning coefficients or adding epochs.',
        limitations='An experiment testing preservation during optimization, not a proven solution to exposure mismatch, naturalness or diversity. Five known clips/four speakers/one seed. The frozen teacher is used only while training.',
        isolation_control_hashes={name:digest(isolation_control/name) for name in ('protocol.json','report.json','summary.json','verification.json','gesture_only_teacher.npy','gesture_only_rolling.npy')})
    protocol['relative_gates'].update(global_rolling_finger_pose_not_worse_vs_e9=True,per_clip_first_window_finger_pose_max_regression_percent=5.0)
    write('protocol.json', protocol)''')
source=source.replace("print('E138_PREPARED '","print('E140_PREPARED '")
source=source.replace("        smoke_isolation = verify_isolation(trainer, 1511)",
    "        assert all(row['loss_hand_field_preservation']==0.0 for row in smoke_logs)\n        write('preservation_smoke.json', audit_preservation_after_update(trainer,smoke_batches[0]))\n        smoke_isolation = verify_isolation(trainer, 1511)")
source=source.replace("                    write(label+'/isolation_epoch_'+str(epoch)+'.json', verify_isolation(trainer, 1510+updates))",
    "                    assert nested_hash(trainer._hand_teacher.state_dict()) == trainer._hand_teacher_sha\n                    write(label+'/teacher_epoch_'+str(epoch)+'.json', {'status':'PASS_EXACT','sha256':trainer._hand_teacher_sha,'calls':trainer._hand_teacher_calls})\n                    write(label+'/isolation_epoch_'+str(epoch)+'.json', verify_isolation(trainer, 1510+updates))")
source=source.replace("            train_elapsed = time.perf_counter()-training_started",
    "            assert trainer._hand_teacher_calls == 1505\n            train_elapsed = time.perf_counter()-training_started")
source=source.replace('def run():', '''def audit_preservation_after_update(trainer, batch):
    seed(TRAIN_SEED+10000)
    feed(trainer,batch)
    logs=trainer.backward_G()
    aux=trainer.loss_hand_field_preservation
    assert torch.isfinite(aux) and float(aux)>0
    grads=torch.autograd.grad(aux,tuple(trainer.encoder.encoder_ges.parameters()),allow_unused=True)
    norm=float(torch.sqrt(sum(g.square().sum() for g in grads if g is not None)))
    assert np.isfinite(norm) and norm>0
    assert all(p.grad is None for p in trainer._hand_teacher.parameters())
    assert nested_hash(trainer._hand_teacher.state_dict())==trainer._hand_teacher_sha
    return {'status':'PASS_NO_UPDATE','auxiliary_loss':float(aux.detach()),'gesture_gradient_norm':norm,
        'teacher_sha256':trainer._hand_teacher_sha,'teacher_exact':True,'extra_optimizer_updates':0}


def run():''')
source=source.replace("    assert digest(PARENT) == protocol['parent_sha256']",
    "    assert digest(PARENT) == protocol['parent_sha256']\n    for name,expected in protocol['isolation_control_hashes'].items():\n        assert digest(ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_gesture_isolation_v3'/name)==expected")
source=source.replace('"""E138: E9 full-cache late-LR gesture optimizer isolation; no promotion.',
    '"""E140: E9 hand/wrist field preservation on E138 isolated training shell.')
source=source.replace('Actual production BeatDataset, forward, loss, accumulation, update, clipping and',
    'Actual production BeatDataset, forward, base loss, accumulation, update, clipping and')
target=ROOT/'assets/run_v5_hand_field_preservation.py'
with target.open('x',encoding='utf-8') as f:f.write(source)

analysis=(ROOT/'assets/analyze_v5_late_gesture_isolation_v3.py').read_text(encoding='utf-8')
analysis=analysis.replace('E138 independent','E140 independent').replace('run_v5_late_gesture_isolation_v3','run_v5_hand_field_preservation')
analysis=analysis.replace("('gesture_only',r.OUT,'gesture_only')", "('isolated_control',r.ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_gesture_isolation_v3','gesture_only'),('gesture_only',r.OUT,'gesture_only')")
analysis=analysis.replace("            if label != 'all_parameters':", "            if label == 'isolated_control':\n                assert r.digest(path) == protocol['isolation_control_hashes'][path.name]\n            elif label != 'all_parameters':")
analysis=analysis.replace("    assert step == 2265", "    assert step == 2265\n    assert read(r.OUT/'preservation_smoke.json')['status']=='PASS_NO_UPDATE'\n    assert any(row['losses']['loss_hand_field_preservation']>0 for row in logs[2:])\n    assert all(read(r.OUT/f'gesture_only/teacher_epoch_{epoch}.json')['status']=='PASS_EXACT' for epoch in range(10,15))\n    assert read(r.OUT/'gesture_only/teacher_epoch_14.json')['calls']==1505")
analysis=analysis.replace("    assert smoke['losses'] == read(r.PAIRED/'smoke.json')['losses']", "    original_losses=read(r.PAIRED/'smoke.json')['losses']\n    for new,old in zip(smoke['losses'],original_losses):\n        assert new['loss_hand_field_preservation']==0\n        assert {k:v for k,v in new.items() if k!='loss_hand_field_preservation'}==old")
analysis=analysis.replace("    # GT activity strata", "    gates['global_rolling_finger_pose_not_worse_vs_e9']=candidate['global']['finger_pose_rms_deg']<=base['global']['finger_pose_rms_deg']\n    first_cap=1+gate_spec['per_clip_first_window_finger_pose_max_regression_percent']/100\n    first_fingers=[]\n    for ci,start in enumerate(r.STARTS):\n        old=b.score(predictions['e9']['rolling'][ci,:1],target[ci,:1],bank)['finger_pose_rms_deg']\n        new=b.score(predictions['gesture_only']['rolling'][ci,:1],target[ci,:1],bank)['finger_pose_rms_deg']\n        gates[f'clip{ci}_first_window_finger_regression_cap']=new<=old*first_cap\n        first_fingers.append({'start':start,'e9':old,'candidate':new})\n    # GT activity strata")
analysis=analysis.replace("'gates':gates,'models':models", "'gates':gates,'first_window_fingers':first_fingers,'models':models")
analysis=analysis.replace("'new_endpoint_windows':200,", "'new_endpoint_windows':200,'reused_output_windows':600,'teacher_epoch_state_checks':5,")
target=ROOT/'assets/analyze_v5_hand_field_preservation.py'
with target.open('x',encoding='utf-8') as f:f.write(analysis)
print('Created E140 experiment runner and verifier; no execution.')
