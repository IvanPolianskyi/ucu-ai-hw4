"""Ask Gemma directly only where its reasoning output had no numeric answer."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from urllib.request import urlopen
from run import OUT, extract, infer, read, score, split, submission


def records(path):
    if not path.exists():
        return {}
    results = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        rec = json.loads(line)
        rec['prediction'] = extract(rec['reply'])
        results[rec['id']] = rec
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['test', 'val'])
    stage = parser.parse_args().stage
    fit, val = split()
    rows = val if stage == 'val' else read('test.csv')
    primary = records(OUT/'gemma'/'reason'/stage/'generations.jsonl')
    assert set(primary) == {r['id'] for r in rows}
    folder = OUT/'gemma'/'reason-direct'/stage
    folder.mkdir(parents=True, exist_ok=True)
    log = folder/'direct-retries.jsonl'
    if stage == 'val':
        direct = records(OUT/'gemma'/'direct'/stage/'generations.jsonl')
    else:
        direct = records(log)
        pending = [r for r in rows if primary[r['id']]['prediction'] is None and r['id'] not in direct]
        if pending:
            with urlopen('http://127.0.0.1:8134/v1/models') as response:
                assert 'gemma' in [m['id'] for m in json.load(response)['data']]
            args = SimpleNamespace(strategy='direct', port=8134)
            with log.open('a', encoding='utf-8') as file, ThreadPoolExecutor(8) as pool:
                for rec in pool.map(lambda r: infer(r,args,fit), pending):
                    direct[rec['id']] = rec
                    file.write(json.dumps(rec,ensure_ascii=False)+chr(10))
                    file.flush()
    merged = {k: (direct[k] if v['prediction'] is None else v) for k,v in primary.items()}
    if stage == 'val':
        score(rows, merged, folder)
    else:
        submission(rows, merged, folder)


if __name__ == '__main__':
    main()
