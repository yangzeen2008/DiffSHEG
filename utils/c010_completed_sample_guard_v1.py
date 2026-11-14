"""Bound full resource scans from completion time; always check STOP/deadline.

Original identity/RSS/path/output checks stay in LiveResourceGuard. This adapter
shares a fixed .25s minimum gap between completed full scans in owner/worker.
Final output publication still performs an uncached full scan in the runner.
"""
from pathlib import Path
from utils.c010_ce_live_outputs import LiveResourceGuard
from utils.c010_es_owned_process import Identity,require


class CompletedSampleGuard(LiveResourceGuard):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.next_full_sample=-float('inf');self.last_sample=None;self.full_sample_count=0

    def sample(self,deadline_kind='worker_deadline',*,force=False):
        # Fast checks are never cached, including during an expensive scan's
        # cooldown. A failed sample is never saved as a successful observation.
        require(Identity(**self.token['owner']).alive(),'Original production owner no longer alive')
        require(self.clock()<self.token[deadline_kind],'Absolute production deadline')
        require(not (Path(self.token['output_dir'])/'STOP').exists(),'Production stop marker')
        if force or self.last_sample is None or self.clock()>=self.next_full_sample:
            result=super().sample(deadline_kind)
            self.next_full_sample=self.clock()+.25
            self.last_sample=result;self.full_sample_count+=1
        return self.last_sample
