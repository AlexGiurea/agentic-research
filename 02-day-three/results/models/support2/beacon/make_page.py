"""Writes patient.html (works offline, no install) from model.joblib.  Run: python3 make_page.py"""
import json, joblib
from features import COLUMNS, NUM, CAT

m = joblib.load('model.joblib')
imp, sc, lr = (s[1] for s in m['logit'].steps)

def node(n):
    if 'leaf_value' in n:
        return n['leaf_value']
    assert n['decision_type'] == '<=' and n['missing_type'] in ('None', 'NaN')
    return [n['split_feature'], n['threshold'], int(n['default_left']), int(n['missing_type'] == 'NaN'),
            node(n['left_child']), node(n['right_child'])]

model = {'columns': COLUMNS, 'num': NUM, 'cat': CAT,
         'median': imp.statistics_.tolist(), 'indicator': imp.indicator_.features_.tolist(),
         'mean': sc.mean_.tolist(), 'scale': sc.scale_.tolist(),
         'coef': lr.coef_[0].tolist(), 'intercept': float(lr.intercept_[0]),
         'trees': [node(t['tree_structure']) for t in m['trees'].booster_.dump_model()['tree_info']]}
page = open('page_template.html', encoding='utf-8').read()
open('patient.html', 'w', encoding='utf-8').write(page.replace('__MODEL__', json.dumps(model, separators=(',', ':'))))
print('wrote patient.html')
