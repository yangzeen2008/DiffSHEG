"""Compare only six already extracted BN buffers, never model state dictionaries."""
import math


def analyze(plan, snapshots):
    names = plan['exact_buffer_names']
    if set(snapshots) != {'E9', 'I', 'AT'} or len(names) != 6:
        raise ValueError('Exact three states and six named buffers')
    rows = []
    for name in names:
        original, a, b = (snapshots[k][name] for k in ('E9', 'I', 'AT'))
        if name.endswith('num_batches_tracked'):
            rows.append(dict(name=name, E9=original['values'][0], Expose88=a['values'][0],
                             Expose99=b['values'][0],
                             candidate_equal=a['raw_sha256'] == b['raw_sha256'],
                             Expose88_minus_E9=a['values'][0]-original['values'][0],
                             Expose99_minus_E9=b['values'][0]-original['values'][0],
                             expected_delta=60,
                             both_match_derived_commit_count=(a['values'][0]-original['values'][0] ==
                                                             b['values'][0]-original['values'][0] == 60)))
        else:
            differences = {}
            for label, left, right in (('Expose99_minus_Expose88', b, a),
                                       ('Expose88_minus_E9', a, original),
                                       ('Expose99_minus_E9', b, original)):
                delta = [x-y for x, y in zip(left['values'], right['values'])]
                differences[label] = dict(max_abs=max(map(abs, delta)),
                                          L2=math.sqrt(math.fsum(x*x for x in delta)),
                                          raw_equal=left['raw_sha256'] == right['raw_sha256'])
            rows.append(dict(name=name, differences=differences))
    floats = [row for row in rows if 'differences' in row]
    return dict(status='EXISTING_BN_BUFFER_IDENTITY_NOT_CAUSAL_SHARE_OR_QUALITY',
                rows=rows,
                all_four_candidate_floating_buffers_bytewise_equal=all(
                    row['differences']['Expose99_minus_Expose88']['raw_equal'] for row in floats),
                unequal_candidate_floating_buffer_count=sum(
                    not row['differences']['Expose99_minus_Expose88']['raw_equal'] for row in floats),
                buffer_summaries={slot:{name:{k:v for k,v in entry.items() if k != 'values'}
                                        for name,entry in buffers.items()}
                                  for slot,buffers in snapshots.items()},
                inference=plan['inference'], original_quality_decision='NO_QUALIFIED_RECIPE_THIS_PANEL',
                naturalness='NOT_MEASURED',coordination='NOT_ESTABLISHED',
                historical_unknowns='PRESERVED',new_quality_measurements=0)
