import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
params = json.load(open(os.path.join(HERE, 'model_params.json')))
html = open(os.path.join(HERE, 'page_template.html')).read().replace('__PARAMS__', json.dumps(params))
open(os.path.join(HERE, 'predict_patient.html'), 'w').write(html)
print('written predict_patient.html')
