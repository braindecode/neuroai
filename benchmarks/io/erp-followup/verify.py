"""Check the archived full-task receipts against independent original digests."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
receipts = list(root.glob('portable-stock*.json'))
receipts += list(root.glob('portable-prepared*.json'))
receipts += list(root.glob('fusion-j*-r*.json'))
receipts += [root / 'full-lock-clean.json', root / 'full-lock-archive.json']
assert len(receipts) == 20
for path in receipts:
    result = json.loads(path.read_text())
    original = json.loads((root / f"original-{result['task']}.json").read_text())
    assert set(result['splits']) == set(original['counts']), path
    for split, value in result['splits'].items():
        assert value['count'] == original['counts'][split], (path, split)
        assert value['count'] == original['predictions'][split]['n'], (path, split)
        assert value['predictions'] == original['predictions'][split]['digest'], (path, split)
        assert value['dense_inputs'] == original['inputs'][split], (path, split)
        assert value['order'] == original['order'][split], (path, split)
print('20/20 complete traversals exactly match original counts, inputs, order and predictions')
