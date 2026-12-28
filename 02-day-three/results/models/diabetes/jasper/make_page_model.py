"""Writes model_data.js, a compact copy of model.txt that the web page (index.html) can read offline."""
import os, json
import lightgbm as lgb
HERE = os.path.dirname(os.path.abspath(__file__))
b = lgb.Booster(model_file=os.path.join(HERE, 'model.txt'))
d = b.dump_model()
cats = json.load(open(os.path.join(HERE, 'categories.json')))
feats = d['feature_names']
cat_feats = [f for f in feats if f in cats]
pc = d['pandas_categorical']
assert len(pc) == len(cat_feats)
for f, lv in zip(cat_feats, pc):
    assert list(lv) == cats[f], f

def compact(n):
    if 'leaf_value' in n:
        return {'v': n['leaf_value']}
    dt = n['decision_type']
    out = {'f': n['split_feature'], 'd': dt, 'dl': bool(n['default_left']), 'mt': n['missing_type']}
    if dt == '==':
        out['t'] = [int(x) for x in str(n['threshold']).split('||')]
    else:
        out['t'] = float(n['threshold'])
    out['l'] = compact(n['left_child'])
    out['r'] = compact(n['right_child'])
    return out

model = {'features': feats, 'cat_features': cat_feats, 'cat_levels': {f: cats[f] for f in cat_feats},
         'trees': [compact(t['tree_structure']) for t in d['tree_info']]}
with open(os.path.join(HERE, 'model_data.js'), 'w') as fh:
    fh.write('window.MODEL = ' + json.dumps(model, separators=(',', ':')) + ';\n')
print('trees', len(model['trees']), 'features', len(feats))
