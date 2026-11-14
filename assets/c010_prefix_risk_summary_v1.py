"""One frozen question over existing complete risk strata, not new measurements."""
import math


def require(value,message):
    if not value:
        raise ValueError(message)


def analyze(plan,summary,definition):
    grid=definition['grid']
    require(grid['prefix_strata']==['no_prefix','GT20_std002'] and grid['prefix_weights']==[.2,.8],
            'Original prefix mixture')
    require(summary['status']=='NEW_ENDPOINT_FIXED_RISK_SCALARS_COMPLETE_NOT_QUALITY_OR_CONVERGENCE',
            'Original completed current summary')
    require(plan['tracks']==['E9','A_nine','B_four'] and plan['splits']==['train','development'] and
            plan['strata']==grid['prefix_strata'], 'Exact current semantic axes')
    fields=plan['original_terms']+['original_nine_total','selected_four_total']
    require(len(fields)==len(set(fields))==11 and plan['primary_field']=='original_nine_total',
            'Full nine plus both legacy totals')
    require(set(summary['risk'])==set(plan['tracks']), 'Exactly three tracks')
    for name in ('risk_direction_absolute_resolution','risk_direction_relative_resolution'):
        require(type(grid[name]) in (int,float) and math.isfinite(grid[name]) and grid[name]>=0,
                'Original finite direction resolution')
    # This exact function AST must match the original nested direction function.
    def direction(a,b):
        epsilon = grid['risk_direction_absolute_resolution']+grid['risk_direction_relative_resolution']*abs(a)
        return 'DOWN' if b-a < -epsilon else 'UP' if b-a > epsilon else 'WITHIN_NUMERICAL_RESOLUTION'
    checks=0
    def same(a,b):
        nonlocal checks
        require(type(a) in (int,float) and type(b) in (int,float) and math.isfinite(a) and math.isfinite(b)
                and a>=0 and b>=0, 'Original nonnegative finite risk')
        require(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-9),'Bookkeeping identity only, not a quality gate')
        checks+=1
    for track in plan['tracks']:
        require(set(summary['risk'][track])==set(plan['splits']), 'Both original splits')
        for split in plan['splits']:
            entry=summary['risk'][track][split]
            count=4 if split=='train' else 5
            require([s['source_axis'] for s in entry['sources']]==list(range(count)), 'All original source axes')
            require(set(entry['mean_weighted_risk'])==set(fields) and
                    set(entry['mean_by_stratum'])==set(plan['strata']), 'Complete stored means')
            for source in entry['sources']:
                require(set(source['strata'])==set(plan['strata']) and set(source['weighted_risk'])==set(fields),
                        'Complete original per-source packet')
                for stratum in plan['strata']:
                    require(set(source['strata'][stratum])==set(fields),'All eleven fields in every source/stratum')
                    require(all(type(v) in (int,float) and math.isfinite(v) and v>=0
                                for v in source['strata'][stratum].values()),'Finite nonnegative source risks')
                for field in fields:
                    same(.2*source['strata']['no_prefix'][field]+.8*source['strata']['GT20_std002'][field],
                         source['weighted_risk'][field])
            for field in fields:
                same(math.fsum(s['weighted_risk'][field] for s in entry['sources'])/count,
                     entry['mean_weighted_risk'][field])
                for stratum in plan['strata']:
                    require(set(entry['mean_by_stratum'][stratum])==set(fields),'All stored stratum fields')
                    same(math.fsum(s['strata'][stratum][field] for s in entry['sources'])/count,
                         entry['mean_by_stratum'][stratum][field])
    comparisons=[]
    primary_cells=[]
    source_vectors=[]
    for track in ('A_nine','B_four'):
        for split in plan['splits']:
            base=summary['risk']['E9'][split]
            candidate=summary['risk'][track][split]
            primary={}
            for stratum in plan['strata']:
                for field in fields:
                    av=base['mean_by_stratum'][stratum][field]
                    bv=candidate['mean_by_stratum'][stratum][field]
                    row=dict(candidate=track,scientific_candidate=plan['semantic_slots'][track],split=split,
                             stratum=stratum,field=field,baseline=av,candidate_value=bv,delta=bv-av,
                             relative_change_percent=100*(bv-av)/av if av else None,
                             direction=direction(av,bv))
                    comparisons.append(row)
                    if field==plan['primary_field']:
                        primary[stratum]=row
                sources=[]
                for a,b in zip(base['sources'],candidate['sources']):
                    av=a['strata'][stratum][plan['primary_field']]
                    bv=b['strata'][stratum][plan['primary_field']]
                    sources.append(dict(source_axis=a['source_axis'],baseline=av,candidate=bv,delta=bv-av,
                                        direction=direction(av,bv)))
                source_vectors.append(dict(candidate=track,split=split,stratum=stratum,sources=sources))
            primary_cells.append(dict(candidate=track,split=split,no_prefix=primary['no_prefix'],
                                      GT20_std002=primary['GT20_std002'],
                                      hypothesis_cell_holds=(primary['no_prefix']['direction']!='DOWN' and
                                                             primary['GT20_std002']['direction']=='DOWN')))
    require(len(comparisons)==88 and len(primary_cells)==4 and len(source_vectors)==8,'Frozen complete outputs')
    return dict(status='EXISTING_PREFIX_RISK_HYPOTHESIS_NOT_NEW_RISK_OR_QUALITY',
                all_four_hypothesis_cells_hold=all(c['hypothesis_cell_holds'] for c in primary_cells),
                hypothesis_cells_matching=sum(c['hypothesis_cell_holds'] for c in primary_cells),
                clear_no_prefix_decrease_cells=sum(c['no_prefix']['direction']=='DOWN' for c in primary_cells),
                primary_cells=primary_cells,all_eighty_eight_field_comparisons=comparisons,
                all_eight_source_direction_vectors=source_vectors,bookkeeping_identity_checks=checks,
                original_direction_resolution={k:grid[k] for k in
                    ('risk_direction_absolute_resolution','risk_direction_relative_resolution')},
                legacy_own_objective_metadata_used=False,
                source_and_prefix_aggregation_unchanged=True,summary_not_resummarized_from_rows=True,
                new_risk_or_quality_measurements=0,quality_decision_unchanged='NO_QUALIFIED_RECIPE_THIS_PANEL',
                independent_confirmation=False,discovery_postspecified=True,
                support_warning=plan['support_warning'],positive_scope=plan['positive_result_scope'],
                negative_scope=plan['negative_result_scope'],naturalness='NOT_MEASURED',
                coordination='NOT_ESTABLISHED',historical_host_unknowns='PRESERVED')
