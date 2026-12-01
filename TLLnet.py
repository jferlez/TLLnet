
import numpy as np

import scipy.special
import scipy

import math
import re
from functools import reduce
from copy import copy, deepcopy
import re
import pickle

npDataType = np.float64

numbaAvailable = False
try:
    # Numba imports
    import numba as nb
    from numba import njit
    from numba.core import types
    from numba.typed import Dict
    from numba.np.unsafe.ndarray import to_fixed_tuple
    # (Written out instead of taken with nb.typeof from example lists: building a typed List in the interpreter
    # makes Numba compile the list's methods, in every process and without a disk cache.)
    minTermListType = types.ListType(types.int64[::1])
    selectorSetType = types.ListType(minTermListType)
    numbaAvailable = True
except ImportError:
    print('Warning (TLLnet): Numba is unavailable. \'evalAt\' method will be unaccelerated.')
    numbaAvailable = False

# A TLL with ONE output. Its local linear functions and selector sets are still kept as lists indexed by output
# (of length 1: localLinearFns[0], selectorSets[0]) and it has m = 1, so that code written for several outputs can
# use a TLLnet where a TLLnetMulti is expected. A TLL with several outputs is a TLLnetMulti (below): a list of
# TLLnet objects, each with its own number of local linear functions N and of selector sets M.
class TLLnet:

    props = ['n','N','M','m','localLinearFns','selectorSets','TLLFormatVersion']
    constructorArgs = {'input_dim':'n', 'output_dim':'m', 'linear_fns':'N', 'uo_regions':'M'}

    def __init__(self, input_dim=1, output_dim=1, linear_fns=1, uo_regions=None ):

        self.dtype = npDataType

        assert type(input_dim) == int and input_dim >= 1 , 'input_dim must be an integer >=1.'
        assert type(output_dim) == int and output_dim == 1 , 'A TLLnet has one output (output_dim must be 1); use TLLnetMulti for a TLL with several outputs.'
        assert type(linear_fns) == int and linear_fns >= 1 , 'linear_fns must be an integer >=1.'
        assert (uo_regions is None) or (type(uo_regions) == int and uo_regions >= 1) , 'uo_regions must be None or an integer >=1.'

        self.TLLFormatVersion = '0.1.0'
        self.n=input_dim
        self.m=output_dim
        self.N=linear_fns
        if uo_regions is None:
            self.M = int(np.sum([scipy.special.binom((self.N*self.N-self.N)/2,i) for i in range(0,self.n+1)]))
        else:
            self.M=uo_regions

        self.serialized = False

        self.localLinearFns = [[np.zeros((self.N,self.n),dtype=self.dtype),np.zeros((self.N,),dtype=self.dtype)] for k in range(self.m)]
        if numbaAvailable:
            self.localLinearFnsNumbaKern = np.vstack([self.localLinearFns[out][0] for out in range(self.m)])
            self.localLinearFnsNumbaBias = np.vstack([self.localLinearFns[out][1].reshape(-1,1) for out in range(self.m)]).reshape(-1,1)
            self.localLinearFns = [[ \
                        self.localLinearFnsNumbaKern[(out*self.N):((out+1)*self.N),:], \
                        self.localLinearFnsNumbaBias[(out*self.N):((out+1)*self.N),0]  \
                    ] for out in range(self.m)]
        self.selectorSets = [[frozenset([0])] for k in range(self.m)]
        self.selectorSetsNumbaPython=None
        if numbaAvailable:
            self.selectorSetsNumba = selectorSetsToNumba(self.selectorSets, self.N)
    # The single-output TLLs that make up this TLL, as for a TLLnetMulti: this object itself
    @property
    def outputs(self):
        return [self]

    def serialize(self):
        if not self.serialized:
            self.selectorSetsNumba = None
            self.serialized = True
    def deserialize(self):
        if self.serialized and numbaAvailable:
            self.selectorSetsNumba = selectorSetsToNumba(self.selectorSets, self.N)
            self.serialized = False

    def getLocalLinearFns(self):
        return self.localLinearFns

    def getLocalLinearFnsCDD(self, out=None):
        if out is not None: assert out >= 0 and out < self.m, f'ERROR: TLL has only {self.m} outputs'
        retVal = [\
                    np.hstack([ \
                        -self.localLinearFns[out][1].reshape(self.N,1), \
                        -self.localLinearFns[out][0].reshape(self.N,self.n) \
                    ]) \
                    for outT in ( [out] if out is None else range(self.m) ) \
                ]
        return retVal[0] if out is not None else retVal

    def setLocalLinearFns(self,localLinearFns):

        assert len(localLinearFns) == self.m, 'Local linear functions must be specified for each output!'
        for k in range(self.m):
            assert localLinearFns[k][0].shape == (self.N,self.n) and localLinearFns[k][1].shape == (self.N,), 'Incorrect shape of local linear functions for output ' + str(k) + '!'


        # self.localLinearFns = [[np.array(x[0],dtype=self.dtype), np.array(x[1],dtype=self.dtype)] for x in localLinearFns]
        for out in range(self.m):
            for i in range(2):
                np.copyto(self.localLinearFns[out][i], localLinearFns[out][i])

        if numbaAvailable:
            if self.serialized: self.deserialize()
            self.localLinearFnsNumbaKern = np.vstack([self.localLinearFns[out][0] for out in range(self.m)])
            self.localLinearFnsNumbaBias = np.vstack([self.localLinearFns[out][1].reshape(-1,1) for out in range(self.m)]).reshape(-1,1)
            self.localLinearFns = [[ \
                        self.localLinearFnsNumbaKern[(out*self.N):((out+1)*self.N),:], \
                        self.localLinearFnsNumbaBias[(out*self.N):((out+1)*self.N),0]  \
                    ] for out in range(self.m)]

    def getSelectorSets(self):
        return self.selectorSets

    def setSelectorSets(self,selectorSets):

        assert len(selectorSets) == self.m, 'Selector sets must be specified for each output!'
        for k in range(self.m):
            assert len(selectorSets[k]) <= self.M, 'Too many selector sets specified for output ' + str(k) + '!'


        self.selectorSets = deepcopy(selectorSets)
        if numbaAvailable:
            self.selectorSetsNumba = selectorSetsToNumba(self.selectorSets, self.N)
            self.selectorSetsNumbaPython = None
            self.serialized = False

    def pointEval(self,pt):
        localEval = [ lf[0] @ pt.reshape(self.n,1) + lf[1].reshape(self.N,1) for lf in self.localLinearFns ]
        for out in range(len(self.selectorSets)):
            localEval[out] = np.max(np.array([ np.min(localEval[out][tuple(sSet),]) for sSet in self.selectorSets[out] ],dtype=npDataType))
        return np.array(localEval,dtype=npDataType)

    def activeLinearFunction(self,pt):
        localEval = [ lf[0] @ pt.reshape(self.n,1) + lf[1].reshape(self.N,1) for lf in self.localLinearFns ]
        fnsOut = []
        for out in range(len(self.selectorSets)):
            temp = np.argmax(np.array([ np.min(localEval[out][tuple(sSet),]) for sSet in self.selectorSets[out] ],dtype=npDataType))
            sSet = tuple(self.selectorSets[out][temp])
            fnsOut.append(sSet[ \
                               np.argmin(localEval[out][sSet,]) \
                               ])
        return fnsOut

    def evalAt(self, inPts, validateInput=True):
        if validateInput:
            assert type(inPts) is np.ndarray and len(inPts.shape) <= 2 and len(inPts.shape) > 0, f'Input must be a Numpy array with no more than two dimensions'
            assert inPts.shape[0] == self.n, f'Input dimension 0 must match number of TLL inputs n={self.n}'
            if len(inPts.shape) == 1:
                pts = inPts.reshape(-1,1)
            else:
                pts = inPts
        else:
            pts = inPts

        if numbaAvailable:
            if self.serialized: self.deserialize()
            return getActiveAtHelperNumba(self.n, self.N, self.M, self.m, self.localLinearFnsNumbaKern, self.localLinearFnsNumbaBias, self.selectorSetsNumba, pts, 1e-8)
        else:
            localEval = [ lf[0] @ pts.reshape(self.n, pts.shape[1]) + lf[1].reshape(self.N,1) for lf in self.localLinearFns ]
            fnsOut = np.zeros((self.m, pts.shape[1]), dtype=np.int64)
            minTerms = np.zeros((self.m, pts.shape[1]), dtype=np.int64)
            retEval = np.zeros((self.m, pts.shape[1]), dtype=np.float64)
            for out in range(len(self.selectorSets)):
                minTerms[out, :] = np.argmax(np.array([ np.min(localEval[out][tuple(sSet),],axis=0) for sSet in self.selectorSets[out] ],dtype=npDataType), axis=0)
                sSets = [ tuple(self.selectorSets[out][k]) for k in minTerms[out] ]
                fnsOut[out, :] = np.array( \
                        [ sSets[idx][ np.argmin(localEval[out][sSets[idx],idx], axis=0) ] for idx in range(len(sSets)) ], \
                        dtype=np.int64 \
                    )
                retEval[out, :] = np.array( \
                                [localEval[out][fnsOut[out,i], i] for i in range(fnsOut.shape[1])], dtype=np.float64 \
                            )
            return retEval, fnsOut, minTerms

    def selectorMatKerasFromSet(self,actSet):
        if len(actSet) == 0:
            raise ValueError('Please specify a non-empty set!')
        e = np.eye(self.N,dtype=self.dtype)
        ret = np.zeros((self.N,self.N),dtype=self.dtype)
        insertCounter = 0
        for i in actSet:
            ret[:,insertCounter] = e[:,i]
            insertCounter += 1
        for i in range(insertCounter,len(e)):
            ret[:,i] = ret[:,insertCounter-1]

        return ret

    def generateRandomCPWA(self,scale=1.0, ext=np.array([-10,10]), iterations=100000):
        if len(ext.shape)==1:
            ext = np.vstack([ext for i in range(self.n)])

        newLocalLinearFns = []
        newSelectorSets = []

        for out in range(self.m):
            kern = np.random.normal(loc=0, scale=scale/10, size=(self.n, self.N)).astype(self.dtype)
            bias = np.random.normal(loc=0, scale=scale, size=(self.N,)).astype(self.dtype)

            idxs = np.array([ i for i in range(self.N) ], dtype=self.dtype)

            selMats = [[] for i in range(self.M)]
            selSets = [set([]) for i in range(self.M)]
            selSets[0] = intToSet( myRandSet(self.N) )
            selMats[0] = self.selectorMatKerasFromSet(selSets[0])

            matCounter = 1
            itCnt = iterations
            while matCounter < self.M and itCnt > 0:
                candidateSet = intToSet( myRandSet(self.N) )
                valid=True
                for k in range(matCounter):
                    if candidateSet.issubset(selSets[k]) or selSets[k].issubset(candidateSet) or selSets[k]==candidateSet:
                        valid=False
                        break
                if valid:
                    selSets[matCounter] = candidateSet
                    selMats[matCounter] = self.selectorMatKerasFromSet(candidateSet)
                    matCounter += 1
                itCnt -= 1

            intersections = [[] for k in range(matCounter)]
            for k in range(matCounter):
                intersections[k], resid, rank, singVals = np.linalg.lstsq( \
                        (kern @ selMats[k])[0:len(selSets[k]),:].T, \
                        (-(bias.reshape((1,len(bias))) @ selMats[k])[0:len(selSets[k])]).flatten() \
                    )
                intersections[k] = np.pad(intersections[k],(0,self.n),'maximum')[0:self.n]
            intersections = np.array(intersections)
            for k in range(matCounter,self.M):
                selMats[k] = selMats[matCounter-1]
            # kern = np.diag(0.5*(ext[out][1]-ext[out][0])/np.max(np.abs(intersections),axis=0)) @ kern
            kern = scale * (np.max(np.abs(intersections))) * kern
            newLocalLinearFns.append([kern.T,bias])
            newSelectorSets.append(selSets[0:matCounter])
            # print(intersections)
        # (through the setters, so that the arrays evalAt works with are updated as well)
        self.setLocalLinearFns(newLocalLinearFns)
        self.setSelectorSets(newSelectorSets)



    def toPythonIntSelectorSets(self):
        for k in range(self.m):
            for j in range(len(self.selectorSets[k])):
                oldSelectorSet = self.selectorSets[k][j]
                self.selectorSets[k][j] = set(list(map(lambda x: int(x),list(oldSelectorSet))))
                assert self.selectorSets[k][j] == oldSelectorSet

    def save(self, fname=None):
        saveDict = {}
        for p in self.props:
            saveDict[p] = getattr(self,p)
        if fname is not None:
            with open(fname,'wb') as fp:
                pickle.dump(saveDict,fp)
        return saveDict

    @classmethod
    def fromTLLFormatDict(cls, tllfile, validateFile=True):
        if type(tllfile) != dict:
            with open(tllfile, 'rb') as fp:
                tllDict = pickle.load(fp)
        else:
            tllDict = tllfile
            tllfile = 'Input dictionary'
        props = copy(cls.props)
        if not all([p in tllDict for p in props]):
            raise(TypeError(f'{tllfile} does not contain a valid TLL Format. One or more properties are missing.'))
        if tllDict['m'] != 1:
            raise(TypeError(f'{tllfile} describes a TLL with {tllDict["m"]} outputs; a {cls.__name__} has one output. Use TLLnetMulti.fromTLLFormat to load it.'))
        if type(tllDict['N']) is list or type(tllDict['M']) is list:
            # A one-output TLL saved by TLLnetMulti: N and M are lists with one entry per output
            tllDict = dict(tllDict)
            for p in ['N','M']:
                if type(tllDict[p]) is list and len(tllDict[p]) == 1:
                    tllDict[p] = tllDict[p][0]
        dtype = npDataType
        props = ['n','N','M','m']
        if validateFile:
            for p in props:
                if type(tllDict[p]) != int or tllDict[p] < 0:
                    raise(TypeError(f'{tllfile} does not contain a valid TLL format. {p} should be an integer > 0.'))
            for p in ['localLinearFns', 'selectorSets']:
                if len(tllDict[p]) != tllDict['m']:
                    raise(TypeError(f'{tllfile} does not contain a valid TLL format. {p} should be a list of length {tllDict["m"]}'))

            dtype = None
            shp = {0:(tllDict['N'], tllDict['n']), 1:(tllDict['N'],) }
            for j in range(tllDict['m']):
                if type(tllDict['localLinearFns'][j]) != list or len(tllDict['localLinearFns'][j]) != 2:
                    raise(TypeError(f'{tllfile} does not contain a valid TLL format. Element {j} of \'localLinearFns\' should be a list of length 2.'))
                for k in [0,1]:
                    if type(tllDict['localLinearFns'][j][k]) != np.ndarray or tllDict['localLinearFns'][j][k].shape != shp[k]:
                        raise(TypeError(f'{tllfile} does not contain a valid TLL format. \'localLinearFns\' property should be a NumPy of shape {shp[k]}'))
                    if j == 0 and k == 0:
                        dtype = tllDict['localLinearFns'][j][k].dtype
                    if tllDict['localLinearFns'][j][k].dtype != dtype:
                        raise(TypeError(f'{tllfile} does not contain a valid TLL format. \'localLinearFns\' NumPy arrays should not be of different data types.'))
                if type(tllDict['selectorSets'][j]) != list or len(tllDict['selectorSets'][j]) == 0:
                    raise(TypeError(f'{tllfile} does not contain a valid TLL format. Element {j} of property \'selectorSets\' should be a list of length at least 1.'))
                for k in range(len(tllDict['selectorSets'][j])):
                    if type(tllDict['selectorSets'][j][k]) != set \
                                or any([(type(el) != int and type(el) != np.int64 and type(el) != np.uint64) for el in tllDict['selectorSets'][j][k]]) \
                                or min(tllDict['selectorSets'][j][k]) < 0 \
                                or max(tllDict['selectorSets'][j][k]) >= tllDict['N']:
                            raise(TypeError(f'{tllfile} does not contain a valid TLL format. Selector set {k} for output {j} should be a set of integers between 0 and {tllDict["N"]-1}'))
        tllDict['dtype'] = dtype
        return tllDict


    @classmethod
    def fromTLLFormat(cls, tllfile, validateFile=True):
        tllDict = cls.fromTLLFormatDict(tllfile, validateFile=validateFile)
        tll = cls(**{ky:tllDict[val] for ky, val in cls.constructorArgs.items() if val in tllDict})
        tll.dtype = tllDict['dtype']
        tll.setLocalLinearFns(tllDict['localLinearFns'])
        tll.setSelectorSets(tllDict['selectorSets'])

        return tll


# A TLL with several outputs: a list of single-output TLLnet objects (or objects of a subclass of TLLnet), one per
# output. The outputs share the input dimension n and nothing else: each has its own number of local linear
# functions N and of selector sets M, and whatever else its class keeps.
#
#   multi.m, multi.n        number of outputs, input dimension
#   multi[k], multi.outputs the TLLnet of output k, the list of all of them
#   multi.localLinearFns    [[kern_0, bias_0], [kern_1, bias_1], ...]   (the arrays of the outputs, not copies)
#   multi.selectorSets      [selector sets of output 0, of output 1, ...]
#   multi.NPerOutput, multi.MPerOutput   the N and the M of each output
#   multi.N, multi.M        the N and the M that ALL outputs have; a ValueError if they differ. (For code that
#                           needs a common value, such as a Keras model of the whole TLL.)
#
# A TLLnet has the same attributes for its one output (m = 1, outputs = [itself], lists of length 1), so code that
# reads them works with either.
#
# TLL Format: the dictionary/file of a TLLnetMulti has the keys of the TLL Format of a TLLnet, with 'N' and 'M'
# lists with one entry per output ('TLLFormatVersion' 0.2.0). fromTLLFormat also reads the older form, in which
# 'N' and 'M' are integers common to all outputs, including the files of single-output TLLnet objects.
class TLLnetMulti:

    props = ['n','N','M','m','localLinearFns','selectorSets','TLLFormatVersion']
    constructorArgs = {'input_dim':'n', 'output_dim':'m', 'linear_fns':'N', 'uo_regions':'M'}

    # Either tlls, a list of single-output TLLnet objects (they are used as they are, not copied), or the
    # dimensions of a TLL to create: linear_fns and uo_regions are an integer for all outputs, or a list with one
    # entry per output.
    def __init__(self, tlls=None, input_dim=1, output_dim=1, linear_fns=1, uo_regions=None):
        self.TLLFormatVersion = '0.2.0'
        if tlls is None:
            assert type(output_dim) == int and output_dim >= 1 , 'output_dim must be an integer >=1.'
            linear_fns = linear_fns if type(linear_fns) is list else [linear_fns for k in range(output_dim)]
            uo_regions = uo_regions if type(uo_regions) is list else [uo_regions for k in range(output_dim)]
            assert len(linear_fns) == output_dim and len(uo_regions) == output_dim, 'linear_fns and uo_regions must be an integer or a list with one entry per output.'
            tlls = [self.newOutput(input_dim, linear_fns[k], uo_regions[k]) for k in range(output_dim)]
        else:
            tlls = list(tlls)
            assert len(tlls) >= 1, 'A TLLnetMulti needs at least one output.'
            for k, tll in enumerate(tlls):
                assert isinstance(tll, TLLnet) and tll.m == 1, f'Output {k} must be a TLLnet object (with one output).'
                assert tll.n == tlls[0].n, f'Output {k} has input dimension {tll.n}; output 0 has {tlls[0].n}.'
        self._outputs = tlls

    # The TLLnet of one output of a TLL that is created from its dimensions
    def newOutput(self, input_dim, linear_fns, uo_regions):
        return TLLnet(input_dim=input_dim, output_dim=1, linear_fns=linear_fns, uo_regions=uo_regions)

    @property
    def outputs(self):
        return self._outputs
    def __len__(self):
        return len(self._outputs)
    def __getitem__(self, out):
        return self._outputs[out]
    def __iter__(self):
        return iter(self._outputs)

    @property
    def n(self):
        return self._outputs[0].n
    @property
    def m(self):
        return len(self._outputs)
    @property
    def dtype(self):
        return self._outputs[0].dtype
    @property
    def NPerOutput(self):
        return [tll.N for tll in self._outputs]
    @property
    def MPerOutput(self):
        return [tll.M for tll in self._outputs]
    @property
    def N(self):
        return self.commonValue('N')
    @property
    def M(self):
        return self.commonValue('M')
    def commonValue(self, prop):
        vals = [getattr(tll, prop) for tll in self._outputs]
        if any(v != vals[0] for v in vals):
            raise ValueError(f'The outputs of this TLL do not have a common {prop}: {vals}. (Use {prop}PerOutput, or the {prop} of one output.)')
        return vals[0]

    @property
    def localLinearFns(self):
        return [tll.localLinearFns[0] for tll in self._outputs]
    @property
    def selectorSets(self):
        return [tll.selectorSets[0] for tll in self._outputs]

    def getLocalLinearFns(self):
        return self.localLinearFns
    def getSelectorSets(self):
        return self.selectorSets
    def getLocalLinearFnsCDD(self, out=None):
        if out is not None:
            assert out >= 0 and out < self.m, f'ERROR: TLL has only {self.m} outputs'
            return self._outputs[out].getLocalLinearFnsCDD(out=0)
        return [tll.getLocalLinearFnsCDD(out=0) for tll in self._outputs]

    def setLocalLinearFns(self, localLinearFns):
        assert len(localLinearFns) == self.m, 'Local linear functions must be specified for each output!'
        for k in range(self.m):
            assert localLinearFns[k][0].shape == (self._outputs[k].N,self.n) and localLinearFns[k][1].shape == (self._outputs[k].N,), 'Incorrect shape of local linear functions for output ' + str(k) + '!'
        for k in range(self.m):
            self._outputs[k].setLocalLinearFns([localLinearFns[k]])

    def setSelectorSets(self, selectorSets):
        assert len(selectorSets) == self.m, 'Selector sets must be specified for each output!'
        for k in range(self.m):
            assert len(selectorSets[k]) <= self._outputs[k].M, 'Too many selector sets specified for output ' + str(k) + '!'
        for k in range(self.m):
            self._outputs[k].setSelectorSets([selectorSets[k]])

    def serialize(self):
        for tll in self._outputs:
            tll.serialize()
    def deserialize(self):
        for tll in self._outputs:
            tll.deserialize()

    def pointEval(self, pt):
        return np.array([tll.pointEval(pt)[0] for tll in self._outputs],dtype=npDataType)

    def activeLinearFunction(self, pt):
        return [tll.activeLinearFunction(pt)[0] for tll in self._outputs]

    # As TLLnet.evalAt, with one row per output: the values, the index of the active local linear function, and
    # the min terms. (The last is an array with one row per output if the outputs have the same M, and otherwise
    # a list of the arrays of the outputs.)
    def evalAt(self, inPts, validateInput=True):
        res = [tll.evalAt(inPts, validateInput=validateInput) for tll in self._outputs]
        minTerms = [r[2] for r in res]
        if all(mt.shape == minTerms[0].shape for mt in minTerms):
            minTerms = np.concatenate(minTerms, axis=0)
        return np.vstack([r[0] for r in res]), np.vstack([r[1] for r in res]), minTerms

    def generateRandomCPWA(self, scale=1.0, ext=np.array([-10,10]), iterations=100000):
        for tll in self._outputs:
            tll.generateRandomCPWA(scale=scale, ext=ext, iterations=iterations)

    def toPythonIntSelectorSets(self):
        for tll in self._outputs:
            tll.toPythonIntSelectorSets()

    def copy(self):
        return self.fromTLLFormat(self.save(), validateFile=False)

    def save(self, fname=None):
        saveDict = { \
                'n': self.n, 'm': self.m, 'N': self.NPerOutput, 'M': self.MPerOutput, \
                'localLinearFns': self.localLinearFns, 'selectorSets': self.selectorSets, \
                'TLLFormatVersion': self.TLLFormatVersion \
            }
        if fname is not None:
            with open(fname,'wb') as fp:
                pickle.dump(saveDict,fp)
        return saveDict

    # Reads a TLL Format file or dictionary, of this class or of the older form (integers N and M common to all
    # outputs, any number of outputs), and returns a dictionary in the form of this class (N and M lists).
    @classmethod
    def fromTLLFormatDict(cls, tllfile, validateFile=True):
        if type(tllfile) != dict:
            with open(tllfile, 'rb') as fp:
                tllDict = pickle.load(fp)
        else:
            tllDict = tllfile
            tllfile = 'Input dictionary'
        if not all([p in tllDict for p in cls.props]):
            raise(TypeError(f'{tllfile} does not contain a valid TLL Format. One or more properties are missing.'))
        tllDict = dict(tllDict)
        m = tllDict['m']
        if validateFile:
            for p in ['n','m']:
                if type(tllDict[p]) != int or tllDict[p] < 0:
                    raise(TypeError(f'{tllfile} does not contain a valid TLL format. {p} should be an integer > 0.'))
        for p in ['N','M']:
            if type(tllDict[p]) is not list:
                # the older form: one value for all outputs
                tllDict[p] = [tllDict[p] for k in range(m)]
            else:
                tllDict[p] = list(tllDict[p])
        dtype = npDataType
        if validateFile:
            for p in ['N','M']:
                if len(tllDict[p]) != m or any([(type(v) != int or v < 0) for v in tllDict[p]]):
                    raise(TypeError(f'{tllfile} does not contain a valid TLL format. {p} should be an integer > 0, or a list of {m} of them (one per output).'))
            for p in ['localLinearFns', 'selectorSets']:
                if len(tllDict[p]) != m:
                    raise(TypeError(f'{tllfile} does not contain a valid TLL format. {p} should be a list of length {m}'))

            dtype = None
            for j in range(m):
                shp = {0:(tllDict['N'][j], tllDict['n']), 1:(tllDict['N'][j],) }
                if type(tllDict['localLinearFns'][j]) != list or len(tllDict['localLinearFns'][j]) != 2:
                    raise(TypeError(f'{tllfile} does not contain a valid TLL format. Element {j} of \'localLinearFns\' should be a list of length 2.'))
                for k in [0,1]:
                    if type(tllDict['localLinearFns'][j][k]) != np.ndarray or tllDict['localLinearFns'][j][k].shape != shp[k]:
                        raise(TypeError(f'{tllfile} does not contain a valid TLL format. \'localLinearFns\' property should be a NumPy of shape {shp[k]}'))
                    if j == 0 and k == 0:
                        dtype = tllDict['localLinearFns'][j][k].dtype
                    if tllDict['localLinearFns'][j][k].dtype != dtype:
                        raise(TypeError(f'{tllfile} does not contain a valid TLL format. \'localLinearFns\' NumPy arrays should not be of different data types.'))
                if type(tllDict['selectorSets'][j]) != list or len(tllDict['selectorSets'][j]) == 0:
                    raise(TypeError(f'{tllfile} does not contain a valid TLL format. Element {j} of property \'selectorSets\' should be a list of length at least 1.'))
                for k in range(len(tllDict['selectorSets'][j])):
                    if (type(tllDict['selectorSets'][j][k]) != set and type(tllDict['selectorSets'][j][k]) != frozenset) \
                                or any([(type(el) != int and type(el) != np.int64 and type(el) != np.uint64) for el in tllDict['selectorSets'][j][k]]) \
                                or min(tllDict['selectorSets'][j][k]) < 0 \
                                or max(tllDict['selectorSets'][j][k]) >= tllDict['N'][j]:
                            raise(TypeError(f'{tllfile} does not contain a valid TLL format. Selector set {k} for output {j} should be a set of integers between 0 and {tllDict["N"][j]-1}'))
        tllDict['dtype'] = dtype
        return tllDict

    @classmethod
    def fromTLLFormat(cls, tllfile, validateFile=True):
        tllDict = cls.fromTLLFormatDict(tllfile, validateFile=validateFile)
        tll = cls(**{ky:tllDict[val] for ky, val in cls.constructorArgs.items() if val in tllDict})
        for out in tll.outputs:
            out.dtype = tllDict['dtype']
        tll.setLocalLinearFns(tllDict['localLinearFns'])
        tll.setSelectorSets(tllDict['selectorSets'])

        return tll


def selectorMatrixToSet(sMat):
    return set(list(map(lambda x: int(x), np.nonzero(sMat)[0].tolist())))

def myRandSet(N):
    if N <= 63:
        intOut = int(np.random.randint(low = 1, high=((2**N)-1)))
    else:
        intOut = 0
        Ntemp = N
        while Ntemp > 0:
            if Ntemp > 63:
                size = 63
            else:
                size = Ntemp
            intOut = intOut << size
            intOut += int(np.random.randint(low = 1 if size > 1 else 0, high=((2**size)-1)))
            Ntemp -= size
    return intOut

def intToSet(input_int):
    output_list = []
    intCopy = input_int
    index = 0
    while intCopy > 0:
        if intCopy & 1 > 0:
            output_list.append(index)
        index += 1
        intCopy = intCopy >> 1
    return frozenset(output_list)

if numbaAvailable:
    # The typed List of typed Lists of index arrays that getActiveAtHelperNumba takes, built inside a compiled (and
    # disk-cached) function from a flat encoding, so that the interpreter never operates on a typed List:
    #   flat[setEnds[s-1]:setEnds[s]] are the indices of set s (sets numbered across all outputs, setEnds[-1] := 0)
    #   sets outEnds[o-1]:outEnds[o] belong to output o
    @njit(selectorSetType(nb.types.int64[::1], nb.types.int64[::1], nb.types.int64[::1]), cache=True)
    def selectorSetsFromFlat(flat, setEnds, outEnds):
        retVal = nb.typed.List.empty_list(minTermListType)
        s = 0
        start = 0
        for o in range(outEnds.shape[0]):
            inner = nb.typed.List.empty_list(nb.types.int64[::1])
            while s < outEnds[o]:
                inner.append(flat[start:setEnds[s]].copy())
                start = setEnds[s]
                s += 1
            retVal.append(inner)
        return retVal

    # selectorSets[out] is a list of sets of local linear function indices; the entries are out * N + index
    def selectorSetsToNumba(selectorSets, N):
        flat = []
        setEnds = []
        outEnds = []
        for out in range(len(selectorSets)):
            for i in selectorSets[out]:
                flat.extend([(out * N) + idx for idx in list(i)])
                setEnds.append(len(flat))
            outEnds.append(len(setEnds))
        return selectorSetsFromFlat(np.array(flat,dtype=np.int64), np.array(setEnds,dtype=np.int64), np.array(outEnds,dtype=np.int64))

if numbaAvailable:
    @njit( \
          nb.types.Tuple((nb.types.float64[:,:], nb.types.int64[:,:], nb.types.Array(nb.types.boolean, 3, 'A', readonly=True) ))( \
            nb.types.int64, \
            nb.types.int64, \
            nb.types.int64, \
            nb.types.int64, \
            nb.types.float64[:,::1], \
            nb.types.float64[:,:], \
            selectorSetType, \
            nb.types.float64[:,::1], \
            nb.types.float64 \
        ), \
        cache=True \
    )
    def getActiveAtHelperNumba(n, N, M, m, localLinearFnsKern, localLinearFnsBias, selectorSets, pts, tol):
        fnsOut = np.zeros((m, pts.shape[1]), dtype=np.int64)
        minTerms = np.zeros((m, pts.shape[1]), dtype=np.int64)
        retEval = np.full((m, pts.shape[1]), -np.inf, dtype=np.float64)
        nPts = pts.shape[1]

        tempMinVal = np.full((nPts,),np.inf, dtype=np.float64)
        tempMinValAll = np.full((m,nPts,M),np.inf, dtype=np.float64)
        tempMinIdx = np.zeros((nPts,),dtype=np.int64)


        localEval = localLinearFnsKern @ pts + localLinearFnsBias


        for out in range(m):
            for sIdx in range(len(selectorSets[out])):
                # Compute one min term:
                tempMinVal[:] = np.full((nPts,),np.inf,dtype=np.float64)
                tempMinIdx[:] = np.zeros((nPts,),dtype=np.int64)
                for idx in selectorSets[out][sIdx]:
                    for pIdx in range(nPts):
                        if localEval[idx,pIdx] < tempMinVal[pIdx]:
                            tempMinVal[pIdx] = localEval[idx,pIdx]
                            tempMinIdx[pIdx] = idx % N
                        if  localEval[idx,pIdx] < tempMinValAll[out,pIdx,sIdx]:
                            tempMinValAll[out,pIdx,sIdx] = localEval[idx,pIdx]
                # Update max as needed
                for pIdx in range(nPts):
                    if tempMinVal[pIdx] > retEval[out,pIdx]:
                        retEval[out,pIdx] = tempMinVal[pIdx]
                        fnsOut[out,pIdx] = tempMinIdx[pIdx]
                        minTerms[out,pIdx] = sIdx

        minTermMat = (np.abs(tempMinValAll - retEval.reshape(m,nPts,1)) <= tol)

        return retEval, fnsOut, minTermMat


# if __name__ == '__main__':

#     # mxnet = MinMaxBankByN(numGroups=2,groupSize=3,outputDim=2)

#     # x = TLLnet(input_dim=1, output_dim=2, linear_fns=10)

#     # t2 = TLLnet(input_dim=1, output_dim=1, linear_fns=5, uo_regions=25)

#     tFlat = TLLnet(input_dim=3,output_dim=2,linear_fns=5,uo_regions=29,incBias=True,flat=True)

#     print('done')
