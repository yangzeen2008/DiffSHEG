"""Read-only source/evidence review; never import or execute JEGAL code."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_jegal_condition_candidate_CPU_20261102'


def read(p):
    return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p = Path(p)
    return dict(path=str(p), bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def write(name, value):
    with (OUT / name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    assert not (OUT / 'source_review_plan_v1.json').exists(), 'Exclusive source review'
    records = [ROOT / 'paper-workbench/records' / n for n in (
        '2026-10-25-c010-condition-evidence-and-frozen-residual-proxy.md',
        '2026-10-25-c010-residual-proxy-negative-controls.md',
        '2026-11-02-c010-independent-quality-signal-screen.md',
        '2026-11-02-c010-motioncritic-native-control-result.md',
        '2026-11-02-c010-e095-taskspace-distance-screen.md')]
    bundle_path = OUT / 'primary_source_bundle_v1.json'
    write('source_review_plan_v1.json', dict(status='FROZEN_BEFORE_STATIC_SOURCE_REVIEW',
        inputs=[binding(Path(__file__)), binding(bundle_path)] + [binding(p) for p in records],
        scope='New external conditional representation candidate, primary paper/release/source only; no old E9 interface repetition',
        constraints=dict(external_code_execution=0, new_model_calls=0, weights_downloaded=0,
                         local_motion_or_label_payload_reads=0, parameter_updates=0, new_sampling=0),
        all_existing_quality_STOP_preserved=True))
    bundle = read(bundle_path)
    sources = {x['path']: x for x in bundle['files']}
    assert bundle['head_sha'] == '4754102c1b14eced10c67132bb13b5fa35d5b6be'
    infer = ast.parse(sources['inference_embs.py']['content'])
    model = ast.parse(sources['models/jegal.py']['content'])
    retrieval = ast.parse(sources['evaluation/evaluate_retrieval.py']['content'])
    functions = {n.name: n for n in infer.body if isinstance(n, ast.FunctionDef)}
    heads = next(n for n in model.body if isinstance(n, ast.ClassDef) and
                 any(isinstance(f, ast.FunctionDef) and f.name == 'forward_inference' for f in n.body))
    model_forward = next(n for n in heads.body if isinstance(n, ast.FunctionDef) and n.name == 'forward_inference')
    def refs(path, *terms):
        return [dict(line=i+1, text=line.strip()) for i, line in enumerate(sources[path]['content'].splitlines())
                if any(term in line for term in terms)]
    file_bindings = []
    for path, entry in sources.items():
        raw = entry['content'].encode('utf8')
        git_blob = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
        known = next((x for x in bundle['models_listing'] if x['path'] == path), None)
        if known:
            assert known['sha'] == git_blob and known['size'] == len(raw)
        file_bindings.append(dict(path=path, url=entry['url'], utf8_bytes=len(raw),
                                  sha256=hashlib.sha256(raw).hexdigest(), git_blob_sha1=git_blob))
    assert all(name in functions for name in ('load_rgb_masked_frames', 'get_gestsync_feats', 'load_text', 'extract_embs'))
    # A documented text/video-only CLI route sets audio_mask=None and then calls
    # its unsqueeze unconditionally. This static observation is not a runtime run.
    extract = functions['extract_embs']
    none_set = [n for n in ast.walk(extract) if isinstance(n, ast.Assign) and
                isinstance(n.value, ast.Constant) and n.value.value is None and
                any(isinstance(t, ast.Name) and t.id == 'audio_mask' for t in n.targets)]
    forward_call = next(n for n in ast.walk(extract) if isinstance(n, ast.Call) and
                        isinstance(n.func, ast.Attribute) and n.func.attr == 'forward_inference')
    mask_arg = next(k.value for k in forward_call.keywords if k.arg == 'audio_mask')
    assert none_set and isinstance(mask_arg, ast.Call) and isinstance(mask_arg.func, ast.Attribute)
    assert isinstance(mask_arg.func.value, ast.Name) and mask_arg.func.value.id == 'audio_mask' and mask_arg.func.attr == 'unsqueeze'
    result = dict(status='RETAIN_JEGAL_FOR_NATIVE_CONDITIONAL_FALSIFICATION_NOT_QUALITY_OR_LOSS_ADMISSION',
        repository_commit=bundle['head_sha'], source_bundle_binding=binding(bundle_path), files=file_bindings,
        candidate_basis=['Joint gesture-audio-language representation adds an independent conditional signal, unlike motion-only MotionCritic',
                         'Released checkpoints and two preprocessed examples are linked in official README',
                         'Local repository text search found no previous JEGAL experiment; not exhaustive novelty evidence'],
        evidence_locations=dict(face_mask=refs('inference_embs.py', 'face_oval_idx', 'cv2.rectangle', '(12, 12)'),
            visual_context=refs('inference_embs.py', 'num_frames = 25', 'batch_size = 48', 'forward_vid'),
            word_times=refs('inference_embs.py', 'def load_text', 'fps=25', 'get_word_boundaries_whisperx'),
            retrieval_score=refs('evaluation/evaluate_retrieval.py', '.mean(axis=0)', 'normalize(', 'torch.matmul'),
            CLI_limit=refs('inference_embs.py', 'audio_mask = None', 'audio_mask=audio_mask.unsqueeze(1)', '.cuda()')),
        AST_read_only=dict(python_sources_parsed=3, model_forward_signature_line=model_forward.lineno,
                          CLI_audio_mask_None_path_present=True, external_code_imported_or_executed=False),
        paper_limitations=['Weak supervision permits rhythmic shortcuts', 'Limited gesture activity is difficult',
                           'Natural-video evidence does not validate rendered BEAT characters, amplitude preservation or high-frequency jitter'],
        recommendation='One fixed official-example panel must first distinguish source correspondence from collapse/order sensitivity; no BEAT adapter, reward, loss or default change now',
        actual=dict(new_model_calls=0, weights_downloaded=0, external_code_execution=0,
                    local_motion_or_label_payload_reads=0, parameter_updates=0, new_sampling=0),
        old_quality_STOP=True, queued_actions=[])
    write('candidate_source_review_v1.json', result)
    protocol = dict(status='SCIENTIFIC_CONTRASTS_FROZEN_NOT_EXECUTED_OR_RUNTIME_ADMITTED',
        role='Falsify use as an automatic conditional activity/order auxiliary signal; not certify semantics or quality from native examples',
        repository_commit=bundle['head_sha'], official_samples=bundle['official_samples_listing'],
        samples=['sample1', 'sample2'], all_original_samples_required=True,
        preprocessing='Official timebase25fps/16kHz, supplied word timestamps, face-masked visual inputs; retain durations and all failures',
        candidate_variants=[
            dict(id='original', frame_map='0..T-1'),
            dict(id='middle_hold', frame_map='floor((T-1)/2) repeated T times',
                 interpretation='No temporal movement; a project activity-guard stress case, not a universal semantically invalid gesture'),
            dict(id='reverse', frame_map='T-1..0', interpretation='Same frame multiset, order sensitivity diagnostic; not universally invalid'),
            dict(id='even_then_odd', frame_map='0,2,4,...,1,3,5,...',
                 interpretation='Same frame multiset, order-disruption stress case; pixel changes are not physical joint jerk')],
        mask_policy='Compute original deterministic face mask before temporal transforms; no lips/face labels or generated motion GT',
        outputs=dict(visual_sequences=8, own_original_content_sequences=2, pooled_cosine_matrix_shape=[8,2],
                     original_word_frame_heatmaps=True, all_frame_and_word_embeddings_saved=True),
        scoring='Reuse official retrieval mean pooling then L2 normalization then dot product; frame-word cosine heatmaps retained separately, no invented combined score or tuned threshold',
        decisions=dict(
            source_correspondence='Report both original diagonal-minus-offdiagonal margins; if either nonpositive, do not retain even the native correspondence role. Two different speakers do not control identity.',
            activity_guard='Original must exceed its middle_hold score for both examples to retain this specific activity-guard role; failure is not a human semantic error rate.',
            temporal_guard='Require original greater than even_then_odd for both examples for the proposed order-guard role; reverse is descriptive only, no post-hoc threshold.',
            uncertainty='Missing hands, failed masks, nonfinite outputs or failed source contrast are not passes; do not drop examples, refit a cutoff or switch modalities.',
            complete_quality='All native contrasts passing still does not validate amplitude/jitter, BEAT rendering, non-arm quality or a learned controller'),
        no_automatic_second_stage=True, no_model_calls_queued=True,
        exclusions=['No RGB pixel blend presented as half physical amplitude', 'No new training, loss, optimization or human ratings',
                    'No current DiffSHEG candidate selection, new GT, sealed outputs, seed/word/source search',
                    'No generic text-only/video-only CLI repair suite; use supplied full vta originals and named visual model branch for transformed variants'],
        resource_state='Model weights not downloaded, resource cost unmeasured; runtime must be bounded before any later execution. This file is not a launch protocol or training budget.')
    write('native_falsification_science_protocol_v1.json', protocol)
    print(json.dumps(dict(status=result['status'], source_files=len(sources), python_sources_parsed=3,
                         native_panel_executed=False, actual=result['actual']), ensure_ascii=False))


if __name__ == '__main__':
    main()
