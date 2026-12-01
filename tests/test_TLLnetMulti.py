"""
Test of TLLnetMulti (a TLL with several outputs: a list of single-output TLLnet objects, each with its own number
of local linear functions N and of selector sets M) and of what changed in TLLnet with it (a TLLnet has one
output).

Checked:
  1. a TLLnet has one output: output_dim > 1 and a multi-output TLL Format are refused, with a pointer to
     TLLnetMulti; its `outputs` is the object itself;
  2. a TLLnetMulti whose outputs have DIFFERENT N and M: pointEval, evalAt and activeLinearFunction agree with a
     direct max-min evaluation of every output; localLinearFns/selectorSets are those of the outputs; N and M
     raise a ValueError, NPerOutput/MPerOutput list them;
  3. with a common N and M: N and M are that value, and evalAt returns the min terms as one array;
  4. the TLL Format: the older form (integers N and M for all outputs; dictionary and file; one and several
     outputs; the save of a TLLnet) is read and gives the same TLL; save writes N and M as lists; round trips
     through a dictionary and a file; a one-output save can be read back by TLLnet.fromTLLFormat;
  5. a TLLnetMulti made of existing TLLnet objects uses those objects; other objects, or different input
     dimensions, are refused;
  6. the setters check the shapes per output; invalid TLL Formats are refused;
  7. generateRandomCPWA leaves evalAt and pointEval in agreement (evalAt used to return zeros after it);
  8. copy() is independent of the original.

Usage: python3 tests/test_TLLnetMulti.py
"""
import sys, os, pickle, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import TLLnet
from TLLnet import TLLnetMulti

failures = []
def check(name, cond, detail=''):
    print(f'{"PASS" if cond else "FAIL"}  {name}' + ('' if cond or detail == '' else f'   [{detail}]'))
    if not cond:
        failures.append(name)

def raises(fn, exc):
    try:
        fn()
    except exc as e:
        return str(e) if str(e) != '' else type(e).__name__
    except Exception as e:
        return None
    return None

rng = np.random.default_rng(0)

def randomParams(n, Ns, Ms):
    lf = [[rng.standard_normal((N, n)), rng.standard_normal(N)] for N in Ns]
    ss = [[set(rng.choice(N, size=int(rng.integers(1, N + 1)), replace=False).tolist()) for _ in range(M)] for N, M in zip(Ns, Ms)]
    return lf, ss

def direct(lf, ss, x):
    # values (outputs x points) of the TLL with these parameters, straight from the definition
    out = []
    for (kern, bias), sets in zip(lf, ss):
        v = kern @ x + bias.reshape(-1, 1)
        out.append(np.max(np.stack([np.min(v[sorted(s), :], axis=0) for s in sets]), axis=0))
    return np.array(out)

def makeMulti(n, Ns, Ms):
    lf, ss = randomParams(n, Ns, Ms)
    tll = TLLnetMulti(input_dim=n, output_dim=len(Ns), linear_fns=list(Ns), uo_regions=list(Ms))
    tll.setLocalLinearFns(lf); tll.setSelectorSets(ss)
    return tll, lf, ss

def sameTLL(a, b, x):
    return a.m == b.m and a.n == b.n and a.NPerOutput == b.NPerOutput and a.MPerOutput == b.MPerOutput \
        and all(np.array_equal(u[0], v[0]) and np.array_equal(u[1], v[1]) for u, v in zip(a.localLinearFns, b.localLinearFns)) \
        and [[set(s) for s in o] for o in a.selectorSets] == [[set(s) for s in o] for o in b.selectorSets] \
        and np.array_equal(a.evalAt(x)[0], b.evalAt(x)[0])

# ---- 1. a TLLnet has one output
msg = raises(lambda: TLLnet.TLLnet(input_dim=2, output_dim=2, linear_fns=3, uo_regions=2), AssertionError)
check('TLLnet(output_dim=2) is refused and names TLLnetMulti', msg is not None and 'TLLnetMulti' in msg, str(msg))
single = TLLnet.TLLnet(input_dim=2, output_dim=1, linear_fns=3, uo_regions=2)
check('a TLLnet has m = 1 and is its own list of outputs', single.m == 1 and single.outputs == [single])
oldTwo = {'n': 2, 'm': 2, 'N': 3, 'M': 2, 'TLLFormatVersion': '0.1.0', \
          'localLinearFns': [[rng.standard_normal((3, 2)), rng.standard_normal(3)] for _ in range(2)], 'selectorSets': [[{0, 1}, {2}], [{1}, {0, 2}]]}
msg = raises(lambda: TLLnet.TLLnet.fromTLLFormat(oldTwo), TypeError)
check('TLLnet.fromTLLFormat refuses a TLL Format with two outputs and names TLLnetMulti.fromTLLFormat', msg is not None and 'TLLnetMulti.fromTLLFormat' in msg, str(msg))

# ---- 2. outputs with different N and M
bad = 0; nCases = 0
for case in range(60):
    n = int(rng.integers(1, 5)); m = int(rng.integers(1, 5))
    Ns = [int(rng.integers(1, 8)) for _ in range(m)]; Ms = [int(rng.integers(1, 5)) for _ in range(m)]
    tll, lf, ss = makeMulti(n, Ns, Ms)
    x = rng.standard_normal((n, 25)); ref = direct(lf, ss, x)
    vals, fns, minTerms = tll.evalAt(x)
    pe = np.array([tll.pointEval(x[:, i]) for i in range(25)]).T
    act = np.array([tll.activeLinearFunction(x[:, i]) for i in range(25)]).T
    # the reported active function attains the value
    actVals = np.array([[lf[k][0][act[k, i]] @ x[:, i] + lf[k][1][act[k, i]] for i in range(25)] for k in range(m)])
    fnVals = np.array([[lf[k][0][fns[k, i]] @ x[:, i] + lf[k][1][fns[k, i]] for i in range(25)] for k in range(m)])
    ok = vals.shape == (m, 25) and fns.shape == (m, 25) and pe.shape == (m, 25) and np.allclose(vals, ref, atol=1e-12) and np.allclose(pe, ref, atol=1e-12) \
        and np.allclose(actVals, ref, atol=1e-12) and np.allclose(fnVals, ref, atol=1e-12) \
        and tll.m == m and tll.n == n and len(tll) == m and tll.NPerOutput == Ns and tll.MPerOutput == Ms \
        and all(tll.localLinearFns[k][0] is tll[k].localLinearFns[0][0] and tll.selectorSets[k] is tll[k].selectorSets[0] for k in range(m)) \
        and all(isinstance(t, TLLnet.TLLnet) and t.m == 1 for t in tll) and tll.outputs == list(tll)
    nCases += 1; bad += (not ok)
check(f'{nCases} random TLLs with 1 to 4 outputs of different sizes: evaluation as from the definition, attributes as those of the outputs', bad == 0, f'{bad} wrong')
tll, lf, ss = makeMulti(2, [3, 5, 2], [2, 4, 1])
check('different N: .N and .M raise a ValueError that lists the values', \
        (raises(lambda: tll.N, ValueError) or '').find('[3, 5, 2]') >= 0 and (raises(lambda: tll.M, ValueError) or '').find('[2, 4, 1]') >= 0)
mt = tll.evalAt(rng.standard_normal((2, 7)))[2]
check('different M: evalAt returns the min terms as a list with one array per output', isinstance(mt, list) and len(mt) == 3 and [a.shape[0] for a in mt] == [1, 1, 1])

# ---- 3. a common N and M
tll, lf, ss = makeMulti(3, [4, 4], [3, 3])
mt = tll.evalAt(rng.standard_normal((3, 7)))[2]
check('common N and M: .N == 4, .M == 3, and evalAt returns the min terms as one array with a row per output', tll.N == 4 and tll.M == 3 and isinstance(mt, np.ndarray) and mt.shape[0] == 2)

# ---- 4. the TLL Format
x = rng.standard_normal((2, 30))
old = TLLnetMulti.fromTLLFormat(oldTwo)
check('older form (integer N and M, two outputs) as a dictionary: read, and evaluates as from the definition', \
        old.m == 2 and old.NPerOutput == [3, 3] and old.MPerOutput == [2, 2] and np.allclose(old.evalAt(x)[0], direct(oldTwo['localLinearFns'], oldTwo['selectorSets'], x), atol=1e-12))
check('the dictionary that was read is left as it was', oldTwo['N'] == 3 and oldTwo['M'] == 2 and 'dtype' not in oldTwo)
with tempfile.TemporaryDirectory() as tmp:
    fn = os.path.join(tmp, 'old.tll')
    with open(fn, 'wb') as fp: pickle.dump(oldTwo, fp)
    check('older form as a file: the same TLL', sameTLL(TLLnetMulti.fromTLLFormat(fn), old, x))
    tll, lf, ss = makeMulti(2, [3, 5, 2], [2, 4, 1])
    d = tll.save()
    check('save: the keys of the TLL Format, N and M lists with one entry per output, version 0.2.0', \
            sorted(d.keys()) == sorted(TLLnetMulti.props) and d['N'] == [3, 5, 2] and d['M'] == [2, 4, 1] and d['m'] == 3 and d['TLLFormatVersion'] == '0.2.0')
    check('round trip through a dictionary', sameTLL(TLLnetMulti.fromTLLFormat(d), tll, x))
    fn = os.path.join(tmp, 'new.tll'); tll.save(fname=fn)
    check('round trip through a file', sameTLL(TLLnetMulti.fromTLLFormat(fn), tll, x))
single.setLocalLinearFns([[rng.standard_normal((3, 2)), rng.standard_normal(3)]]); single.setSelectorSets([[{0, 2}, {1}]])
fromSingle = TLLnetMulti.fromTLLFormat(single.save())
check('the save of a TLLnet is read as a TLLnetMulti with one output', fromSingle.m == 1 and np.array_equal(fromSingle.evalAt(x)[0], single.evalAt(x)[0]))
back = TLLnet.TLLnet.fromTLLFormat(fromSingle.save())
check('the save of a one-output TLLnetMulti is read by TLLnet.fromTLLFormat', back.N == 3 and back.M == 2 and np.array_equal(back.evalAt(x)[0], single.evalAt(x)[0]))

# ---- 5. made of existing TLLnet objects
a = TLLnet.TLLnet(input_dim=2, output_dim=1, linear_fns=2, uo_regions=1); b = TLLnet.TLLnet(input_dim=2, output_dim=1, linear_fns=4, uo_regions=2)
both = TLLnetMulti([a, b])
check('TLLnetMulti([a, b]) holds a and b themselves', both[0] is a and both[1] is b and both.m == 2 and both.NPerOutput == [2, 4])
check('an output with another input dimension, something that is not a TLLnet, or no outputs: refused', \
        raises(lambda: TLLnetMulti([a, TLLnet.TLLnet(input_dim=3, output_dim=1, linear_fns=2, uo_regions=1)]), AssertionError) is not None \
        and raises(lambda: TLLnetMulti([a, 'b']), AssertionError) is not None and raises(lambda: TLLnetMulti([a, both]), AssertionError) is not None \
        and raises(lambda: TLLnetMulti([]), AssertionError) is not None)

# ---- 6. validation
tll, lf, ss = makeMulti(2, [3, 5], [2, 2])
check('setLocalLinearFns: a kernel with the N of another output is refused', raises(lambda: tll.setLocalLinearFns([lf[1], lf[0]]), AssertionError) is not None)
check('setSelectorSets: more selector sets than M, or sets for the wrong number of outputs, are refused', \
        raises(lambda: tll.setSelectorSets([ss[0] + [{0}], ss[1]]), AssertionError) is not None and raises(lambda: tll.setSelectorSets([ss[0]]), AssertionError) is not None)
d = tll.save()
check('TLL Format: an N list of the wrong length, a selector set with an index beyond the N of its output, a missing key: refused', \
        raises(lambda: TLLnetMulti.fromTLLFormat(dict(d, N=[3, 5, 1])), TypeError) is not None \
        and raises(lambda: TLLnetMulti.fromTLLFormat(dict(d, selectorSets=[[{0, 4}], d['selectorSets'][1]])), TypeError) is not None \
        and raises(lambda: TLLnetMulti.fromTLLFormat({k: v for k, v in d.items() if k != 'M'}), TypeError) is not None)

# ---- 7. generateRandomCPWA
np.random.seed(1)
single2 = TLLnet.TLLnet(input_dim=2, output_dim=1, linear_fns=4, uo_regions=3); single2.generateRandomCPWA()
multi2 = TLLnetMulti(input_dim=2, output_dim=3, linear_fns=[4, 2, 5], uo_regions=[3, 1, 4]); multi2.generateRandomCPWA()
ok = True
for t in (single2, multi2):
    vals = t.evalAt(x)[0]; pe = np.array([t.pointEval(x[:, i]) for i in range(x.shape[1])]).T
    ok = ok and np.allclose(vals, pe, atol=1e-12) and bool(np.any(np.abs(vals) > 1e-9))
check('generateRandomCPWA: evalAt and pointEval agree afterwards (TLLnet and TLLnetMulti), and are not identically zero', ok)

# ---- 8. copy
tll, lf, ss = makeMulti(2, [3, 5], [2, 2])
cp = tll.copy(); before = tll.evalAt(x)[0].copy()
cp[0].localLinearFns[0][1][:] += 10.0
check('copy(): the same TLL, and changing the copy leaves the original alone', np.array_equal(tll.evalAt(x)[0], before) and not np.array_equal(cp.evalAt(x)[0], before) and cp[0] is not tll[0])

print(f'\n{"ALL TESTS PASSED" if len(failures) == 0 else str(len(failures)) + " TEST(S) FAILED"}')
sys.exit(0 if len(failures) == 0 else 1)
