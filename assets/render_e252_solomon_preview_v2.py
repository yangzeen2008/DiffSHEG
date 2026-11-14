"""Layout-only second preview; preserve the frozen first renderer and all data."""
from pathlib import Path
import ast,hashlib,json
ROOT=Path(__file__).absolute().parents[1]
SOURCE='assets/render_e252_solomon_preview_v2.py'
ORIGINAL='assets/render_e252_solomon_preview_v1.py'
EXPECTED=''

def main():
    raw=(ROOT/ORIGINAL).read_bytes();tree=ast.parse(raw)
    output_names=['preview_cold_v1.png','preview_peak_v1.png','preview_last_v1.png','preview_silent_v1.mp4','solomon_gt_50_25_v1.mp4','drift_timeline_v1.png','render_receipt_v1.json']
    mapping={n:n.replace('_v1.','_v2.') for n in output_names}
    # The formatted preview PNG name uses an f-string; change its constant tail.
    mapping['_v1.png']='_v2.png'
    class Layout(ast.NodeTransformer):
        def visit_Constant(self,n):
            if isinstance(n.value,str) and n.value in mapping:n.value=mapping[n.value]
            elif isinstance(n.value,float) and n.value==.16:n.value=.24
            return n
        def visit_Tuple(self,n):
            n=self.generic_visit(n)
            if [getattr(x,'value',None) for x in n.elts]==[12,7]:n.elts[1].value=8
            return n
    tree=ast.fix_missing_locations(Layout().visit(tree))
    ns={'__file__':str(ROOT/ORIGINAL),'__name__':'e252_layout_original'}
    exec(compile(tree,str(ROOT/ORIGINAL),'exec'),ns)
    c=ns['c'];p=json.loads((c.OUT/'protocol_v1.json').read_bytes())
    source=c.snapshot(SOURCE);original=next(r for r in p['sources'] if r['binding']['path']==ORIGINAL)
    c.verify(original);c.verify(source)
    spec=dict(status='FROZEN_LAYOUT_ONLY_SECOND_PREVIEW',source_snapshot=source,original_renderer_snapshot=original,reason='visual inspection found long coefficient labels colliding with footer',edits=dict(figure_inches=[12,8],bottom_margin=.24),data_and_camera_changed=False,model_calls=0,cuda_calls=0,optimizer_updates=0)
    c.save('preview_layout_v2.json',spec)
    ns['main']()
    c.verify(source);c.verify(original)
if __name__=='__main__':main()
