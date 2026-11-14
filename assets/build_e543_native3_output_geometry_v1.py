"""Extend actual E412 physical calculus to native amplitude and face velocity."""
from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parents[1]
TARGET='assets/native3_output_geometry_e543_v1.py'


def build():
    original=(ROOT/'assets/composite_output_geometry_e412_v1.py').read_text('utf8');tree=ast.parse(original)
    def function(name):
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        return '\n'.join(original.splitlines()[node.lineno-1:node.end_lineno])+'\n'
    forward=function('torch_scalar')
    marker="        elif kind=='MSE':"
    assert forward.count(marker)==1
    forward=forward.replace(marker,"            value=(value.sqrt()-row['target_amplitude']).abs()\n"+marker,1)
    marker="            else:\n                if row['component']!='face_reconstruction':"
    velocity="""            elif row['component']=='face_velocity':
                dt=1/15
                right=frames;left=[frame-1 for frame in frames]
                error=(F[right][:,ids]-F[left][:,ids])/dt-(Ft[right][:,ids]-Ft[left][:,ids])/dt
                value=error.square().mean()
"""
    assert forward.count(marker)==1;forward=forward.replace(marker,velocity+marker,1)
    old="weighted.append(value*term['actual_signed_Float64_scalar_coefficient'])"
    assert forward.count(old)==1
    forward=forward.replace(old,"weighted.append((value-term['native_cap'])*term['actual_signed_Float64_scalar_coefficient'])",1)
    analytic=function('analytic_adjoint')
    marker="        elif kind=='MSE':"
    chain="""            amplitude=float(np.sqrt(value));difference=amplitude-row['target_amplitude']
            sign=1 if difference>0 else -1 if difference<0 else 0
            need(amplitude>0 and sign==row['current_abs_sign'] and sign!=0,'Same current positive amplitude and absolute-value branch')
            factor=sign/(2*amplitude);body*=factor;facial*=factor;value=abs(difference)
"""
    assert analytic.count(marker)==1;analytic=analytic.replace(marker,chain+marker,1)
    marker="            else:\n                need(row['component']=='face_reconstruction'"
    velocity="""            elif row['component']=='face_velocity':
                dt=1/15;right=np.asarray(frames);left=right-1;channels=np.asarray(ids)
                error=(F[right][:,ids]-F[left][:,ids])/dt-(Ft[right][:,ids]-Ft[left][:,ids])/dt
                value=float(np.square(error).mean());gradient=2*error/(den*dt)
                facial[right[:,None],channels[None,:]]+=gradient
                facial[left[:,None],channels[None,:]]-=gradient
"""
    assert analytic.count(marker)==1;analytic=analytic.replace(marker,velocity+marker,1)
    old="scalar=float(np.dot(coeff,np.asarray(values)))"
    assert analytic.count(old)==1
    analytic=analytic.replace(old,"scalar=float(np.dot(coeff,np.asarray(values)-np.asarray([t['native_cap'] for t in packet['primitive_terms']])))",1)
    value='"""Current native3 output-only scalar and independent physical adjoint."""\n'+forward+'\n'+analytic
    compile(value,TARGET,'exec');return value


if __name__=='__main__':
    value=build()
    with (ROOT/TARGET).open('x',encoding='utf8',newline='\n') as f:f.write(value)
    print('Prepared true native-amplitude and face-velocity output calculus')
