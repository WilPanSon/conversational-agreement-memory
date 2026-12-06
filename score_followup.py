import gzip, json, random, statistics, sys
from collections import Counter, defaultdict
from pathlib import Path
root=out=Path(__file__).resolve().parent
def load(directory, name):
    path = directory / name
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as source:
        return [json.loads(line) for line in source]
def key(r):return r['id'],r['question_type']
def norm(s):return str(s).strip().strip('`"\' ').rstrip('.').casefold()
gold={key(r):r for r in load(root,'answer_key.jsonl')}
qtypes=('reference_resolution','factual_recall','grounding_status')
conditions=('accepted','rejected','unresolved','revised')

def paired(left,right,keys):
    by=defaultdict(list)
    for k in keys:
        answer=norm(gold[k]['answer'])
        by[gold[k]['family_id']].append(int(norm(left[k])==answer)-int(norm(right[k])==answer))
    values=list(map(statistics.mean,by.values()))
    rng=random.Random(20261127)
    draws=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(10000))
    return f'{100*statistics.mean(values):+.1f} pp (95% family bootstrap {100*draws[249]:+.1f} to {100*draws[9749]:+.1f})'

def scores(name, rs, expected):
    assert len(rs)==len(expected) and {key(r) for r in rs}==expected
    pred={key(r):r['prediction'] for r in rs}
    print('\n'+name)
    for q in qtypes:
        ks=[k for k in expected if k[1]==q]
        n=sum(norm(pred[k])==norm(gold[k]['answer']) for k in ks)
        print(f'  {q}: {n}/{len(ks)} ({n/len(ks):.1%})')
        if q==qtypes[0]:
            for c in conditions:
                use=[k for k in ks if gold[k]['condition']==c]
                print(f'    {c}: {sum(norm(pred[k])==norm(gold[k]["answer"]) for k in use)}/{len(use)}')
    return pred

if len(sys.argv) != 2 or sys.argv[1] not in {'gold', 'development'}:
    raise SystemExit('Usage: python3 score_followup.py {gold|development}')

if sys.argv[1]=='gold':
    old=load(out,'gold_readout_predictions.jsonl')
    guide=load(out,'followup_gold_predictions.jsonl')
    expected={key(r) for r in old}
    assert len(expected)==144
    a=scores('Original explicit gold',old,expected)
    b=scores('Guided explicit gold',guide,expected)
    print('\nGuidance effect on reference resolution:',paired(b,a,[k for k in expected if k[1]==qtypes[0]]))
else:
    events={(r['id'],r['block']):r['gold_events'] for r in load(out,'agreement_tests_memories.jsonl')}
    traces=load(out,'followup_traces.jsonl.gz')
    assert len(traces)==1280 and {(r['id'],r['block']) for r in traces}==events.keys()
    detected=matched=exact=target_total=target_exact=0
    confusion=Counter()
    originals={r['id']:r['gold']['original_proposed_referent'] for r in load(root,'pilot_development.jsonl')}
    targets={r['id']:r['target_label'] for r in load(root,'pilot_development.jsonl')}
    retain=Counter()
    for r in traces:
        gold_events=events[r['id'],r['block']]
        true={tuple(e[:4]+e[5:]):e[4] for e in gold_events}
        for event in r['events']:
            k=tuple(event[:4]+event[5:])
            detected+=1
            if k in true:
                matched+=1
                exact+=true[k]==event[4]
                confusion[true[k],event[4]]+=1
                if event[0]==targets[r['id']]:
                    target_total+=1
                    target_exact+=true[k]==event[4]
        if r['block']==4:retain['original mentioned']+=originals[r['id']].casefold() in r['prose'].casefold()
    print(f'Proposal fields: {matched}/{detected} detected; {matched}/{sum(map(len,events.values()))} gold')
    print(f'Exact decisions: {exact}/{matched}; target-label decisions: {target_exact}/{target_total}')
    print('Decision confusion (gold, predicted):',dict(sorted(confusion.items())))
    print('Final prose original referent mentions:',retain['original mentioned'],'/ 320')
    pred=load(out,'followup_predictions.jsonl')
    assert all(0<=r['memory_tokens']<=256 for r in pred)
    groups=defaultdict(list)
    for r in pred:groups[r['method']].append(r)
    assert set(groups)=={'predicted_state_v2','grounding_prose_v2'}
    for method,rs in sorted(groups.items()):
        print(method,'mean memory tokens',round(statistics.mean(r['memory_tokens'] for r in rs),2),
              'mean prompt tokens',round(statistics.mean(r['prompt_tokens'] for r in rs),2))
    groups['deterministic_predicted_state']=load(out,'followup_deterministic.jsonl')
    allscores={name:scores(name,rs,gold.keys()) for name,rs in sorted(groups.items())}
    for name in ('grounding_prose_v2','deterministic_predicted_state'):
        print('Structured Qwen vs',name,paired(allscores['predicted_state_v2'],allscores[name],
              [k for k in gold if k[1]==qtypes[0]]))
