"""Owned JSON-only C7 file consumer; standalone execution stays closed.

Reuses original bounded reading/sharding/publication. Old30 packet identities
are retained, new10 packets must be from this C7 root. No array is decoded.
"""
import ast
import copy
from pathlib import Path

from assets.consume_c010_auxiliary_bundle_quality_v1 import Consumer as PreviousConsumer
from assets import consume_c010_auxiliary_bundle_quality_v1 as P
from utils import c010_c7_quality_join_v1 as J
from utils import c010_auxiliary_bundle_prepare_v1 as C
from utils import c010_auxiliary_bundle_quality_v1 as Q


def _index(rows,expected):
    C.require(type(rows) is list and len(rows)==len(expected),'Exact explicit packet count')
    result={}
    for row in rows:
        key=row['case_id'],row['track']
        C.require(key in expected and key not in result,'No missing/duplicate/aliased packet identity')
        result[key]=row
    C.require(set(result)==expected,'Complete explicit packet identities')
    return result


class C7Consumer(PreviousConsumer):
    def _reference(self,binding,expected,*,raw=False):
        C.require(Path(binding['path']).resolve()==Path(expected).resolve(),'Exact immutable reference path')
        return self.raw(expected,owned=False,binding=binding) if raw else self.read(expected,owned=False,binding=binding)

    def collect(self):
        for relative,sha in {**Q.FROZEN_RULES,**Q.FROZEN_MATH,**J.SOURCE_PINS}.items():
            raw=self.raw(P.ROOT/relative,owned=False)
            C.require(P.hashlib.sha256(raw).hexdigest()==sha,'Frozen C7/physical source '+relative)
        manifest=self.read(self.root/'quality_consumer_manifest.json')
        C.require(manifest['schema']=='c010_C7_quality_consumer_manifest_v1'
                  and manifest['origin']=='prospective_capture','Explicit C7 consumer manifest')
        C.require(manifest['parent_checkpoint_sha256']==Q.PARENT_SHA256
                  and manifest['motion_cache_id']==C.VAL_CACHE_ID
                  and manifest['precision']=='float32','Original lineage and precision')
        C.require(manifest['reference_handoff_binding']==self.context.protocol['reference_handoff_binding']
                  and manifest['reference_manifest_binding']==self.context.protocol['reference_manifest_binding'],
                  'Owner-bound immutable reference metadata')
        hand=self.read(manifest['reference_handoff_binding']['path'],owned=False,
                       binding=manifest['reference_handoff_binding'])
        old_root=Path(hand['generation_binding']['path']).resolve().parent
        C.require(old_root.parent==P.ROOT/'logs' and old_root!=self.root,'Separate preserved reference run')
        old_generation=self._reference(hand['generation_binding'],old_root/'generation_complete.json')
        old_manifest=self._reference(manifest['reference_manifest_binding'],old_root/'quality_consumer_manifest.json')
        generation=self.read(self.root/'generation_complete.json',binding=manifest['generation_binding'])
        # No score labels, jobs, metric packets or arrays are read above here.
        J.generation_barrier(old_generation['receipts'],generation['receipts'])
        C.require(hand['generation_receipts']==old_generation['receipts'],'Unchanged reference declarations')
        endpoints=self.read(self.root/'endpoints.json',binding=manifest['endpoints_binding'])
        C.require(set(endpoints)=={J.NEW_TRACK},'Only the new C7 endpoint')
        endpoint=endpoints[J.NEW_TRACK]
        C.require(endpoint['arm']==J.NEW_TRACK and endpoint['epoch']==14 and endpoint['additional_updates']==755
                  and Path(endpoint['path']).resolve()==self.root/J.NEW_TRACK/'model/e014.tar'
                  and C.sha(endpoint['model_sha256']),'C7-owned endpoint lineage, never old track alias')
        C.require(generation['c7_endpoint']==endpoint,'Generated using this exact saved C7 endpoint declaration')
        old_metrics=self._reference(hand['metric_index_binding'],old_root/'metric_only_result.json')
        C.require(old_metrics['cases']==hand['metric_packet_bindings'],'Unchanged reference metric index')
        old_jobs=self._reference(old_manifest['jobs_binding'],old_root/'scoring_jobs.json')
        jobs_file=self.read(self.root/'scoring_jobs.json',binding=manifest['jobs_binding'])
        metric_file=self.read(self.root/'metric_only_result.json',binding=manifest['metrics_binding'])
        C.require(metric_file['status']==old_metrics['status']=='METRICS_COMPLETE_NOT_JOINT_QUALITY_ADMISSION'
                  and metric_file['quality_admission']==old_metrics['quality_admission']=='NOT_EVALUATED',
                  'Both metric-only producers, no false quality admission')
        expected_old={(c['id'],t) for c in C.cases() for t in J.REFERENCE_TRACKS}
        expected_new={(c['id'],J.NEW_TRACK) for c in C.cases()}
        jobs={**_index(old_jobs['jobs'],expected_old),**_index(jobs_file['jobs'],expected_new)}
        metrics={**_index(old_metrics['cases'],expected_old),**_index(metric_file['cases'],expected_new)}
        receipts={**_index(old_generation['receipts'],expected_old),**_index(generation['receipts'],expected_new)}
        C.require(old_manifest['source_registry_binding']==manifest['source_registry_binding']==hand['source_registry_binding'],
                  'Identical source skeleton registry')
        sources=self._sources(manifest['source_registry_binding'])
        records=[]
        for case in C.cases():
            for track in J.TRACKS:
                current=track==J.NEW_TRACK;base=self.root if current else old_root
                name=case['id']+'_'+track;key=case['id'],track
                job,measured,receipt=jobs[key],metrics[key],receipts[key]
                def exact(binding,path,raw=False):
                    C.require(Path(binding['path']).resolve()==path.resolve(),'Exact case/track file identity')
                    return self.raw(path,owned=current,binding=binding) if raw else self.read(path,owned=current,binding=binding)
                packet=exact(measured,base/'metrics'/(name+'.json'))
                metadata=exact(job['metadata'],base/'scoring_inputs'/(name+'.json'))
                exact(job['bundle'],base/'scoring_inputs'/(name+'.npz'),True)
                exact(receipt['file'],base/'captures'/(name+'.npz'),True)
                C.require(packet['input_bundle_sha256']==job['bundle']['sha256']
                          and packet['metadata_sha256']==job['metadata']['sha256'],'Exact scoring input bindings')
                C.require(metadata['origin']=='prospective_capture' and metadata['source']==sources[case['source_key']],
                          'Exact source for this packet')
                for field in ('conditions_sha256','noise_sha256'):
                    C.require(metadata[field]==receipt[field]==packet['metrics'][field],'Matched '+field)
                records.append(dict(case=case,track=track,packet=packet))
        return dict(schema=J.SCHEMA,origin='prospective_capture',structural_protection=Q.STRUCTURE,
            parent_checkpoint_sha256=Q.PARENT_SHA256,motion_cache_id=C.VAL_CACHE_ID,precision='float32',
            rule_bindings=Q.FROZEN_RULES,sources=sources,records=records,
            generation_receipts=old_generation['receipts']+generation['receipts'])

    def run(self):
        raise RuntimeError('C7_CONSUMER_CLOSED_WITHOUT_OWNED_CONTEXT')

    def run_owned(self,context):
        context.authorize()
        C.require(context.role=='decision_consumer' and context.io.installed
                  and self.root==context.root.resolve(),'Assigned owned consumer only')
        self.context=context
        # Same exclusive output, complete sharding/readback, and terminal status.
        raw=Path(P.__file__).read_bytes()
        C.require(P.hashlib.sha256(raw).hexdigest()=='ee22e082dde5a5de746a0dcf6a47ed1215a0e376fbd3903209c8abe438cc6b17',
                  'Frozen consumer publication/sharding body')
        tree=ast.parse(raw.decode('utf-8'))
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Consumer')
        method=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='run'))
        namespace=dict(vars(P),Q=J)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),
                     'C7_consumer_original_publication_body','exec'),namespace)
        return namespace['run'](self)


if __name__=='__main__':
    raise RuntimeError('C7_CONSUMER_REQUIRES_BOUND_OWNER_ROLE')
