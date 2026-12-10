"""Verify complete Mayo evaluation digests against the stock original."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
original = json.loads((root.parent / 'mayo-native/mayo-stock-original-full.json').read_text())
results = [json.loads((root / f'mayo-{arm}-full.json').read_text()) for arm in ('scalar', 'batched')]
for result in results:
    assert result['status'] == 'ok'
    assert result['query'] is None and result['batch_limit'] is None
    assert result['source_clips'] == 155182 and result['contacts'] == 257
    assert sum(result['counts'].values()) == 113260
    for key in ('counts', 'inputs', 'order', 'predictions'):
        assert result[key] == original[key], key
    for split, count in result['counts'].items():
        assert result['predictions'][split]['n'] == count
assert results[0]['decoded_cache_digest'] == results[1]['decoded_cache_digest']
print('Both complete Mayo evaluations exactly match the stock original')
