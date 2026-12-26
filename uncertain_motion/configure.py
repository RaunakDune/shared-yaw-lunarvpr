"""Collect the fitted settings. python configure.py"""
import json
a=json.load(open('fit.json'))['params'];b=json.load(open('refit_controls.json'))
c={k:{i:v for i,v in x.items() if i not in('grid','cal_grid')} for k,x in {**a,**b}.items()}
json.dump(c,open('config.json','w'),indent=1);print(json.dumps(c))
