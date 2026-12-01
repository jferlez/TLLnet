"""
Test of TLLnetMultiIO (TLLnetMulti with a Keras model and ONNX export/import). Needs TensorFlow/Keras; the ONNX
checks also need tf2onnx, onnx and onnxruntime, and are skipped without them.

The Keras/ONNX network of a TLL is one network for all outputs, with the same N and M for each of them.

Checked:
  1. the Keras model evaluates as pointEval, for one and several outputs, with the "flat" layout and without,
     with float64 and float32 Keras weights, and for an output with fewer selector sets than M;
  2. the model follows setLocalLinearFns/setSelectorSets of the TLL, and updateKeras() after a change made
     through one of the outputs; getKerasAllLocalLinFns/getKerasAllSelectors return what was set;
  3. outputs without a common N (or M): createKeras raises a ValueError; everything that does not need the
     network (evaluation, save, fromTLLFormat) works;
  4. fromTLLFormat reads the older form (integer N and M) and the form of TLLnetMulti; a TLLnetMultiIO can be
     made of existing TLLnet objects;
  5. ONNX: the exported network evaluates as pointEval in onnxruntime (TLLs with two or more outputs).

Usage: python3 tests/test_TLLnetMultiIO.py
"""
import sys, os, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import TLLnet
import TLLnetMultiIO as IO
import tensorflow as tf

failures = []
def check(name, cond, detail=''):
    print(f'{"PASS" if cond else "FAIL"}  {name}' + ('' if cond or detail == '' else f'   [{detail}]'), flush=True)
    if not cond:
        failures.append(name)

rng = np.random.default_rng(3)

def randomParams(n, Ns, Ms, fewer=False):
    lf = [[rng.standard_normal((N, n)), rng.standard_normal(N)] for N in Ns]
    ss = [[set(rng.choice(N, size=int(rng.integers(1, N + 1)), replace=False).tolist()) for _ in range(M if not (fewer and k == len(Ns) - 1 and M > 1) else M - 1)] for k, (N, M) in enumerate(zip(Ns, Ms))]
    return lf, ss

def kerasEval(tll, x, dk):
    return np.asarray(tll.model(x.astype(np.float32 if dk == tf.float32 else np.float64))).reshape(x.shape[0], tll.m)

def pointEvals(tll, x):
    return np.array([tll.pointEval(xi) for xi in x])

# ---- 1. and 2. the Keras model
worst = {}; follow = True; getters = True
for (n, m, N, M, flat, incBias, dk, fewer) in [(2, 1, 3, 2, False, False, tf.float64, False), (2, 2, 3, 2, False, False, tf.float64, True), (3, 1, 4, 3, True, True, tf.float64, False), \
                                               (3, 3, 4, 3, True, True, tf.float64, True), (2, 2, 5, 4, True, False, tf.float32, False), (4, 2, 2, 1, False, True, tf.float64, False)]:
    lf, ss = randomParams(n, [N] * m, [M] * m, fewer=fewer)
    tll = IO.TLLnetMultiIO(input_dim=n, output_dim=m, linear_fns=N, uo_regions=M, dtypeKeras=dk)
    tll.setLocalLinearFns(lf); tll.setSelectorSets(ss)
    tll.createKeras(incBias=incBias, flat=flat)
    x = rng.standard_normal((50, n))
    key = ('flat' if flat else 'not flat') + (', float32' if dk == tf.float32 else ', float64')
    worst[key] = max(worst.get(key, 0.0), float(np.max(np.abs(kerasEval(tll, x, dk) - pointEvals(tll, x)))))
    got = tll.getKerasAllLocalLinFns(transpose=True)
    tolW = 1e-6 if dk == tf.float32 else 0.0
    getters = getters and all(np.allclose(g[0], l[0], atol=tolW) and np.allclose(g[1], l[1], atol=tolW) for g, l in zip(got, lf)) \
        and all(IO.selectorMatrixToSet(tll.getKerasSelector(j, out=k)) == set(ss[k][min(j, len(ss[k]) - 1)]) for k in range(m) for j in range(M))
    # change the parameters through the TLL: the model follows
    lf2 = [[a + 1.0, b - 0.5] for a, b in lf]
    tll.setLocalLinearFns(lf2); tll.setSelectorSets(ss[::-1] if all(len(s) == len(ss[0]) for s in ss) else ss)
    d1 = float(np.max(np.abs(kerasEval(tll, x, dk) - pointEvals(tll, x))))
    # ... and through one output: the model follows after updateKeras()
    tll[0].setLocalLinearFns([[lf[0][0] * 2.0, lf[0][1] + 3.0]])
    stale = float(np.max(np.abs(kerasEval(tll, x, dk) - pointEvals(tll, x))))
    tll.updateKeras()
    d2 = float(np.max(np.abs(kerasEval(tll, x, dk) - pointEvals(tll, x))))
    tolE = 1e-4 if (dk == tf.float32 or not flat) else 1e-10
    follow = follow and d1 < tolE and d2 < tolE and stale > 1e-3
# (without the "flat" layout the model computes part of the network in single precision)
check('Keras model, "flat" layout, float64: evaluates as pointEval to 1e-10', worst['flat, float64'] < 1e-10, str(worst))
check('Keras model, other layouts and float32: evaluates as pointEval to 1e-4', all(v < 1e-4 for v in worst.values()), str(worst))
check('the model follows the setters of the TLL, and updateKeras() after a change through an output', follow)
check('getKerasAllLocalLinFns and getKerasSelector return what was set (the last selector set repeated up to M)', getters)

# ---- 3. no common N
lf, ss = randomParams(2, [3, 5], [2, 2])
tll = IO.TLLnetMultiIO(input_dim=2, output_dim=2, linear_fns=[3, 5], uo_regions=[2, 2])
tll.setLocalLinearFns(lf); tll.setSelectorSets(ss)
msg = None
try:
    tll.createKeras()
except ValueError as e:
    msg = str(e)
x = rng.standard_normal((20, 2))
ref = np.array([[max(min((kb[0] @ xi + kb[1])[sorted(s)]) for s in sets) for kb, sets in zip(lf, ss)] for xi in x])
again = IO.TLLnetMultiIO.fromTLLFormat(tll.save())
check('outputs with N = 3 and 5: createKeras raises a ValueError that names N; no model is left behind', msg is not None and 'N' in msg and '[3, 5]' in msg and tll.model is None, str(msg))
check('... while evaluation, save and fromTLLFormat work', np.allclose(pointEvals(tll, x), ref, atol=1e-12) and np.array_equal(pointEvals(again, x), pointEvals(tll, x)) and again.NPerOutput == [3, 5])

# ---- 4. TLL Formats and existing objects
old = {'n': 2, 'm': 2, 'N': 3, 'M': 2, 'TLLFormatVersion': '0.1.0', 'localLinearFns': [[rng.standard_normal((3, 2)), rng.standard_normal(3)] for _ in range(2)], 'selectorSets': [[{0, 1}, {2}], [{1}, {0, 2}]]}
fromOld = IO.TLLnetMultiIO.fromTLLFormat(old, dtypeKeras=tf.float64)
fromOld.createKeras(incBias=True, flat=True)
refOld = np.array([[max(min((kb[0] @ xi + kb[1])[sorted(s)]) for s in sets) for kb, sets in zip(old['localLinearFns'], old['selectorSets'])] for xi in x])
check('fromTLLFormat of the older form (integer N and M): a TLLnetMultiIO whose Keras model evaluates the TLL', \
        isinstance(fromOld, IO.TLLnetMultiIO) and fromOld.N == 3 and fromOld.M == 2 and np.allclose(kerasEval(fromOld, x, tf.float64), refOld, atol=1e-10))
a = TLLnet.TLLnet(input_dim=2, output_dim=1, linear_fns=3, uo_regions=2); a.setLocalLinearFns([old['localLinearFns'][0]]); a.setSelectorSets([old['selectorSets'][0]])
b = TLLnet.TLLnet(input_dim=2, output_dim=1, linear_fns=3, uo_regions=2); b.setLocalLinearFns([old['localLinearFns'][1]]); b.setSelectorSets([old['selectorSets'][1]])
made = IO.TLLnetMultiIO([a, b]); made.createKeras(incBias=True, flat=True)
check('TLLnetMultiIO([a, b]) of existing TLLnet objects: holds them, and its Keras model evaluates them', made[0] is a and made[1] is b and np.allclose(kerasEval(made, x, tf.float64), refOld, atol=1e-10))

# ---- 5. ONNX
if IO.onnxAvailable:
    import onnxruntime as rt
    worstOnnx = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for (n, m, N, M) in [(3, 3, 4, 3), (2, 2, 1, 3), (2, 2, 5, 2)]:
            lf, ss = randomParams(n, [N] * m, [M] * m)
            tll = IO.TLLnetMultiIO(input_dim=n, output_dim=m, linear_fns=N, uo_regions=M, dtypeKeras=tf.float64)
            tll.setLocalLinearFns(lf); tll.setSelectorSets(ss)
            tll.createKeras(incBias=True, flat=True)
            fn = os.path.join(tmp, f'tll_{n}_{m}_{N}_{M}.onnx'); tll.exportONNX(fn)
            xx = rng.standard_normal((30, n)); sess = rt.InferenceSession(fn)
            worstOnnx = max(worstOnnx, float(np.max(np.abs(sess.run(None, {sess.get_inputs()[0].name: xx})[0].reshape(30, m) - pointEvals(tll, xx)))))
    check('ONNX export (2 and 3 outputs): the exported network evaluates as pointEval in onnxruntime to 1e-10', worstOnnx < 1e-10, f'{worstOnnx:.2e}')
else:
    print('SKIP  ONNX checks: tf2onnx, onnx or onnxruntime is not available')

print(f'\n{"ALL TESTS PASSED" if len(failures) == 0 else str(len(failures)) + " TEST(S) FAILED"}')
sys.exit(0 if len(failures) == 0 else 1)
