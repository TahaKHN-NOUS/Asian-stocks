"""Inspect definitions only: never run original plotting blocks or main programs."""
import ast
import csv
import math
from pathlib import Path
import sys

import numpy as np
from scipy import stats
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asian_options.pricing import geometric_price, tw_price


def definitions(path):
    tree = ast.parse(path.read_text())
    functions = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)], type_ignores=[])
    namespace = dict(np=np, norm=norm, si=stats, S0=1., K=1., r=.01, sigma=.3, T=.5, N=126, dt=1/252,
                     SIGMA=.3, K_DEF=1., EPSILON=1, eps=1)
    exec(compile(functions, str(path), "exec"), namespace)
    return namespace


def main():
    output = []
    expected_tw = tw_price()
    expected_geometric = geometric_price()
    short = definitions(Path("originals/uploaded/Projet.py"))
    final = definitions(Path("originals/repository/code_final.py"))
    jude = definitions(Path("originals/uploaded/jude_test.py"))
    broad = definitions(Path("originals/uploaded/code-rayane.py"))
    tests = definitions(Path("originals/uploaded/test-rayane.py"))
    cases = [
        ("Projet.py", "default continuous TW", lambda: short['turnbull_wakeman_continu_call'](1,1,.5,.01,.3), tw_price(fixings=None)),
        ("jude_test.py", "default geometric price", lambda: jude['geometric_asian_call_closed_form'](1,1,.01,.3,.5,126)[0], expected_geometric),
        ("jude_test.py", "default discrete TW", lambda: jude['turnbull_wakeman_call_discrete'](1,1,.01,.3,.5,126), expected_tw),
        ("code-rayane.py", "default discrete TW", lambda: broad['TW_discrete'](1,1,.01,.3,.5,1/252), expected_tw),
        ("code_final.py", "default discrete TW", lambda: final['tw_discrete'](1,1,.01,.3,.5,1/252), expected_tw),
        ("code_final.py", "default geometric price", lambda: final['geom_avg_price'](1,1,.01,.3,.5,126), expected_geometric),
        ("code-rayane.py", "zero-rate discrete TW", lambda: broad['TW_discrete'](1,1,0,.3,.5,1/252), tw_price(rate=0)),
        ("code_final.py", "zero-rate discrete TW", lambda: final['tw_discrete'](1,1,0,.3,.5,1/252), tw_price(rate=0)),
        ("test-rayane.py", "MC runtime", lambda: tests['monte_carlo_asian_call'](1,1,.01,.3,.5,1/252,n_simul=10), math.nan),
    ]
    for name, case, function, reference in cases:
        try:
            with np.errstate(all='ignore'):
                result = function()
            result = float(result)
            status = "matches" if math.isfinite(result) and abs(result-reference)<1e-8 else "incorrect/nonfinite"
            if name=="code-rayane.py" and case=="default discrete TW" and abs(result-reference)<2e-7:
                status="matches within appendix CDF error bound"
        except Exception as error:
            result, status = math.nan, type(error).__name__ + ': ' + str(error)
        output.append(dict(version=name, case=case, original_result=result, reference=reference, status=status))
    Path('results').mkdir(exist_ok=True)
    with open('results/version_audit.csv','w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=output[0].keys());writer.writeheader();writer.writerows(output)
    for row in output:
        print(row)


if __name__ == '__main__':
    main()
