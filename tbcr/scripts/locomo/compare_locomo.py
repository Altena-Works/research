"""Verify matched LoCoMo answer records and compute the two study endpoints."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path

def tokens(text):
    normalized = ''.join(c if c.isalnum() or c.isspace() else ' ' for c in text.lower())
    return [w for w in normalized.split() if w not in {'a','an','the'}]

def f1(prediction, answer):
    pred, gold = tokens(prediction), tokens(answer)
    if not pred and not gold:
        return Fraction(1)
    overlap = sum((Counter(pred) & Counter(gold)).values())
    return Fraction(2 * overlap, len(pred) + len(gold))

def grade(category, prediction, gold):
    if category == 5:
        return Fraction(int(any(p in prediction.lower() for p in
            ('no information available','not mentioned','no information','cannot be determined','not provided'))))
    if category == 3:
        gold = gold.split(';')[0]
    if category == 1 and ',' in gold:
        parts = [s.strip() for s in gold.split(',') if s.strip()]
        if parts:
            return sum(f1(prediction, s) for s in parts) / len(parts)
    return f1(prediction, gold)

def load_arm(directory, expected, mode, retrieval='compact'):
    if list(directory.glob('*-attempts/active.json')):
        raise ValueError(f'{directory.name} still contains unfinished requests')
    result = {}
    for path in sorted(directory.glob('conv-*.jsonl')):
        for line in path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            key = (row['sample_id'], row['qa_idx'])
            if key in result or key not in expected or key[0] != path.stem:
                raise ValueError(f'wrong/duplicate question {key}')
            qa = expected[key]
            if not (row['mode'] == mode and row['model'] == 'gpt-6.2-sol'
                    and row['gold'] == str(qa.get('answer','')) and row['category'] == qa['category']
                    and row['input_tokens'] > 0 and row['output_tokens'] >= 0
                    and 0 <= row['cached_input_tokens'] <= row['input_tokens']):
                raise ValueError(f'invalid measurement {key}')
            if mode == 'turncite' and row.get('retrieval') != retrieval:
                raise ValueError(f'wrong retrieval setting at {key}')
            score = grade(row['category'],row['prediction'],row['gold'])
            if abs(float(score) - row['score']) > 1e-10:
                raise ValueError(f'score mismatch at {key}')
            row['exact_score'] = score
            result[key] = row
    if set(result) != set(expected):
        raise ValueError(f'{directory.name}: missing {len(expected.keys() - result.keys())} questions')
    return result

def compare(keys, full, tc):
    n = len(keys)
    def total(arm, field):
        return sum(arm[k][field] for k in keys)
    f, c = total(full,'input_tokens'), total(tc,'input_tokens')
    fs, cs = total(full,'exact_score')/n, total(tc,'exact_score')/n
    ties = sum(tc[k]['exact_score'] == full[k]['exact_score'] for k in keys)
    wins = sum(tc[k]['exact_score'] > full[k]['exact_score'] for k in keys)
    return dict(n=n, full_score=float(fs), compact_score=float(cs), score_difference=float(cs-fs),
                full_input=f, compact_input=c, input_reduction=1-c/f,
                full_cached=total(full,'cached_input_tokens'),compact_cached=total(tc,'cached_input_tokens'),
                full_output=total(full,'output_tokens'),compact_output=total(tc,'output_tokens'),
                wins=wins,ties=ties,losses=n-wins-ties,
                input_target_met=10*c<=f,score_target_met=cs>=fs)

def main():
    parser = argparse.ArgumentParser()
    for arg in ('data','full','candidate','out'):
        parser.add_argument('--'+arg,required=True,type=Path)
    args = parser.parse_args()
    raw = args.data.read_bytes()
    data = json.loads(raw)
    questions = {(s['sample_id'],i):q for s in data for i,q in enumerate(s['qa'])}
    digest = hashlib.sha256(raw).hexdigest()
    configs = [json.loads((p/'protocol.json').read_text(encoding='utf-8')) for p in (args.full,args.candidate)]
    candidate_arm=configs[1]['arm']
    if candidate_arm not in ('compact','event','wide'):
        raise ValueError('unsupported candidate retrieval configuration')
    for config, arm in zip(configs,('full',candidate_arm)):
        assert config['arm']==arm and config['data_sha256']==digest and config['model']=='gpt-6.2-sol' and config['effort']=='medium'
    full = load_arm(args.full,questions,'full')
    tc = load_arm(args.candidate,questions,'turncite',candidate_arm)
    per_sample = defaultdict(list)
    per_cat = defaultdict(list)
    for key, qa in questions.items():
        per_sample[key[0]].append(key)
        per_cat[qa['category']].append(key)
    holdout = [k for k in questions if k[0] not in ('conv-26','conv-30','conv-41')]
    report = dict(protocol=configs,overall=compare(questions,full,tc),
                  previously_unused_conversations=compare(holdout,full,tc),
                  by_conversation={s:compare(k,full,tc) for s,k in per_sample.items()},
                  by_category={c:compare(k,full,tc) for c,k in per_cat.items()})
    out = args.out.with_suffix('.tmp')
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    out.replace(args.out)
    print(json.dumps(report['overall']))
if __name__=='__main__':
    main()
