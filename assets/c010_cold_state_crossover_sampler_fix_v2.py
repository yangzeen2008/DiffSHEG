"""Unactivated exact decorator/global-namespace fix; v1 stays immutable."""
from assets.c010_cold_state_crossover_math_v1 import *
from assets import c010_cold_state_crossover_math_v1 as Original

segmented_sampler=Original.rewritten(Original.segmented_sampler,{
    'node=ast.parse(textwrap.dedent(inspect.getsource(original))).body[0]':
        'original=inspect.unwrap(original)\n    node=ast.parse(textwrap.dedent(inspect.getsource(original))).body[0]\n    node.decorator_list=[]',
})
sample=Original.clone(Original.sample,segmented_sampler=segmented_sampler)
generation_method=Original.clone(Original.generation_method,sample=sample)
