"""Ensure semantic/collect.py takes precedence over dense/collect.py."""
import sys,runpy
sys.path[:0]=['../semantic','.']
import collect
assert hasattr(collect,'mask_grid')
runpy.run_path('../visibility/reverse.py',run_name='__main__')
