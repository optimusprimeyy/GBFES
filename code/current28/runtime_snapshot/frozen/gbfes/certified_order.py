"""Label-free GBFES ordering with exact tie certificates and Arb enclosures.

No score-spread tolerance, jitter, or rounded-display score is used for ranking.
Raw PyOD binary64 LOF values and stored parameters are exact binary rationals.
The two entropy backends use different formulas: centered equivalent (model)
and literal H / leave-one-H (reference).
"""
from functools import cmp_to_key
import math
import time

import numpy as np
from flint import arb, fmpq, ctx

VERSION='GBFES_certified_normalized_fusion_A_v2'
DEFAULT_BITS=(160,320,640,1280,2560,5120,10240)


class NeedPrecision(ArithmeticError): pass
class UnresolvedOrdering(ArithmeticError): pass


def exact(x):
    if isinstance(x,fmpq):return x
    if isinstance(x,(int,np.integer)):return fmpq(int(x))
    if not math.isfinite(float(x)):raise ValueError('finite scalar required')
    n,d=float(x).as_integer_ratio();return fmpq(n,d)


def qstr(x):return str(x)


def signq(x):return 1 if x>0 else -1 if x<0 else 0


def normalize_exact(values):
    values=list(values)
    if not values:raise ValueError('empty vector')
    low,high=min(values),max(values)
    return [(v-low)/(high-low) for v in values] if high>low else values.copy()


def local_A(raw_lof,group_ids):
    raw=np.asarray(raw_lof,dtype=float);ids=np.asarray(group_ids)
    if raw.ndim!=1 or ids.shape!=raw.shape or not np.isfinite(raw).all():raise ValueError('invalid raw local scores')
    values=[fmpq(0)]*len(raw)
    for group in np.unique(ids):
        indices=np.flatnonzero(ids==group)
        if len(indices)==1:
            if raw[indices[0]]!=0:raise ValueError('singleton raw score must use existing zero rule')
            continue
        maximum=max(exact(raw[i]) for i in indices)
        if maximum<=0:raise ValueError('nonpositive group maximum')
        for i in indices:values[i]=exact(raw[i])/maximum
    return normalize_exact(values)


def integer_root(n,k):
    n=int(n);k=int(k)
    if n in (0,1) or k==1:return n
    if k>n.bit_length():return None
    x=1<<((n.bit_length()+k-1)//k)
    while True:
        y=((k-1)*x+n//pow(x,k-1))//k
        if y>=x:break
        x=y
    return x if pow(x,k)==n else None


def rational_power_identity(A,B,k):
    """Prove log(A)+k*log(B)=0 for positive exact rationals, or rule it out."""
    if A<=0 or B<=0:raise ValueError('positive logarithm arguments required')
    if not k:return A==1
    if B==1:return A==1
    p,q=int(k.p),int(k.q)
    rn=integer_root(B.p,q);rd=integer_root(B.q,q)
    if rn is None or rd is None:return False
    root=fmpq(rn,rd)
    if abs(p)>max(int(A.p).bit_length(),int(A.q).bit_length())+1:return False
    return A==root**(-p)


class ExactGeometry:
    def __init__(self,distance,sigma):
        d=np.asarray(distance,dtype=float)
        if d.ndim!=2 or not len(d) or d.shape[0]!=d.shape[1]:raise ValueError('nonempty square matrix required')
        if not np.isfinite(d).all() or np.any(d<0) or not np.array_equal(d,d.T) or np.any(np.diag(d)!=0):
            raise ValueError('finite symmetric nonnegative distance and zero diagonal required')
        if sigma is not None and (not math.isfinite(float(sigma)) or sigma<=0):raise ValueError('positive sigma required')
        self.d=d;self.m=len(d);self.sigma=None if sigma is None else exact(sigma)
        self.linear=sigma is None
        self.span=float(d.max()-d.min());self.original_linear_branch=self.span>1e-8
        self.minimum=exact(float(d.min()));self.span_q=exact(self.span)
        ordered=np.sort(d,axis=1)
        self.all_symmetric=bool(np.array_equal(ordered,np.broadcast_to(ordered[0],ordered.shape)))
        self._removed={};self._equivalent={};self._linear_R=None;self._P={};self._C=None;self._Q={}
        self.kernel_exact=[[None]*self.m for _ in range(self.m)]
        for i in range(self.m):
            self.kernel_exact[i][i]=fmpq(1) if self.linear else fmpq(0)
            for j in range(i+1,self.m):
                value=exact(d[i,j])
                term=(1-((value-self.minimum)/self.span_q if self.original_linear_branch else value)) if self.linear else value*value/self.sigma
                self.kernel_exact[i][j]=self.kernel_exact[j][i]=term

    def build_relation(self):
        m=self.m;r=[[arb(0)]*m for _ in range(m)]
        for i in range(m):
            r[i][i]=arb(1)
            for j in range(i+1,m):
                v=arb(self.kernel_exact[i][j]);v=v if self.linear else (-v).exp()
                r[i][j]=r[j][i]=v
        return r

    def reference_relation(self):
        # Deliberately separate literal kernel evaluation from exact exponent /
        # rational-relation construction in the model backend.
        m=self.m;r=[[arb(0)]*m for _ in range(m)];dmin=arb(float(self.d.min()));span=arb(self.span)
        for i in range(m):
            for j in range(m):
                if i==j:r[i][j]=arb(1);continue
                value=arb(float(self.d[i,j]))
                if self.linear:
                    r[i][j]=1-((value-dmin)/span if self.original_linear_branch else value)
                else:r[i][j]=(-(value**2)/arb(self.sigma)).exp()
        return r

    def _removed_signature(self,j):
        if j not in self._removed:
            self._removed[j]=tuple(sorted(tuple(np.sort(np.delete(self.d[i],j)).tolist()) for i in range(self.m) if i!=j))
        return self._removed[j]

    def product(self,j):
        if not self.linear:raise ValueError('linear rational product only')
        if self._linear_R is None:
            self._linear_R=self.kernel_exact
            self._cards=[sum(row,fmpq(0)) for row in self._linear_R]
        if j not in self._P:
            value=fmpq(1)
            for i in range(self.m):
                if i!=j:value*=self._cards[i]-self._linear_R[i][j]
            self._P[j]=value
        return self._P[j]

    def boundary_sign(self,j):
        if not self.linear:return None
        self.product(j)
        if self._C is None:
            self._C=fmpq(1)
            for c in self._cards:self._C*=c
        if j not in self._Q:
            m=self.m
            self._Q[j]=fmpq(m,m-1)**(m*(m-1))*self._P[j]**m/self._C**(m-1)
        return signq(self._Q[j]-1)

    def global_equal(self,i,j):
        if i==j or self.all_symmetric:return True
        key=(min(i,j),max(i,j))
        if key not in self._equivalent:
            mask=np.ones(self.m,dtype=bool);mask[[i,j]]=False
            twins=bool(np.array_equal(self.d[i,mask],self.d[j,mask]))
            if twins:self._equivalent[key]=True
            elif self.linear:self._equivalent[key]=self.product(i)==self.product(j)
            else:self._equivalent[key]=self._removed_signature(i)==self._removed_signature(j)
        return self._equivalent[key]


class GlobalState:
    def __init__(self,geometry,mode):
        self.geometry=geometry;self.mode=mode;self.m=geometry.m
        self.constant=False;self.H=arb(0);self.g=[arb(0)]*self.m
        self.raw=[arb(0)]*self.m;self.active=[False]*self.m
        self.symmetry_ties=0;self.rational_ties=0
        if self.m==1:
            self.constant=True;self.classes=[0];self.guard='single_ball';return
        r=geometry.build_relation() if mode=='model' else geometry.reference_relation();m=self.m
        cards=[sum(row,arb(0)) for row in r]
        self.H=-sum(((c/m).log() for c in cards),arb(0))/m
        cutoff=arb(exact(float(np.finfo(float).eps)))*arb(2).log()
        if self.H<=cutoff:
            self.constant=True;self.classes=[0]*m;self.guard='existing_H_bits_cutoff';return
        if not self.H>cutoff:raise NeedPrecision('entropy guard boundary unresolved')
        self.guard=None
        if mode=='model':
            sums=[sum((r[i][j] for j in range(m) if j!=i),arb(0)) for i in range(m)]
            a=[s.log1p() for s in sums]
            self.u=[sum(((-r[i][j]/(1+sums[i])).log1p() for i in range(m) if i!=j),arb(0))-a[j] for j in range(m)]
            self.B=(m-1)*arb(fmpq(1,m-1)).log1p()+sum(a,arb(0))/m
            self.w=[self.B+v for v in self.u]
            denominator=(m-1)*self.H
            for j,v in enumerate(self.w):
                if v>0:self.active[j]=True;self.raw[j]=v/denominator
                elif v<=0:self.raw[j]=arb(0)
                else:
                    exact_sign=geometry.boundary_sign(j)
                    if exact_sign==0:self.raw[j]=arb(0)
                    else:raise NeedPrecision(f'global clipping unresolved at {j}')
        elif mode=='reference':
            self.removed=[]
            for j in range(m):
                # Literal leave-one entropy; does not use u, B or log1p identity.
                h=-sum((((cards[i]-r[i][j])/(m-1)).log() for i in range(m) if i!=j),arb(0))/(m-1)
                self.removed.append(h);v=1-h/self.H
                if v>0:self.active[j]=True;self.raw[j]=v
                elif v<=0:self.raw[j]=arb(0)
                else:
                    exact_sign=geometry.boundary_sign(j)
                    if exact_sign==0:self.raw[j]=arb(0)
                    else:raise NeedPrecision(f'reference clipping unresolved at {j}')
        else:raise ValueError('unknown arithmetic mode')
        order=sorted(range(m),key=cmp_to_key(self.compare_global))
        classes=[0]*m;rank=0
        for left,right in zip(order,order[1:]):
            direction=self.compare_global(left,right)
            if direction>0:raise AssertionError('inconsistent global order')
            if direction<0:rank+=1
            classes[right]=rank
        self.classes=classes;self.order=order;self.minimum=order[0];self.maximum=order[-1];self.top_class=rank
        self.constant=rank==0
        if self.constant:
            self.g=[self.raw[self.minimum]]*m
            return
        if mode=='model':
            self.all_positive=all(self.active)
            self.S=(self.u[self.maximum]-self.u[self.minimum]) if self.all_positive else self.w[self.maximum]
        else:self.S=self.raw[self.maximum]-self.raw[self.minimum]
        if not self.S>0:raise NeedPrecision('normalization span not certified positive')
        for j in range(m):
            if classes[j]==0:self.g[j]=arb(0)
            elif classes[j]==rank:self.g[j]=arb(1)
            elif mode=='model':
                self.g[j]=(self.u[j]-self.u[self.minimum])/self.S if self.all_positive else (self.w[j]/self.S if self.active[j] else arb(0))
            else:self.g[j]=(self.raw[j]-self.raw[self.minimum])/self.S

    def compare_global(self,i,j):
        if i==j:return 0
        if not self.active[i] and not self.active[j]:return 0
        if self.active[i]!=self.active[j]:return 1 if self.active[i] else -1
        difference=(self.u[i]-self.u[j]) if self.mode=='model' else (self.raw[i]-self.raw[j])
        if difference>0:return 1
        if difference<0:return -1
        if difference.is_zero() or self.geometry.global_equal(i,j):
            self.symmetry_ties+=1;return 0
        raise NeedPrecision(f'global ordering unresolved: {i},{j}')

    def pre_difference(self,i,j):
        if self.mode=='reference':return self.raw[i]-self.raw[j]
        if self.active[i] and self.active[j]:return self.u[i]-self.u[j]
        if not self.active[i] and not self.active[j]:return arb(0)
        return self.w[i] if self.active[i] else -self.w[j]

    def exact_extreme(self,j):
        if self.constant:return None
        if self.classes[j]==0:return fmpq(0)
        if self.classes[j]==self.top_class:return fmpq(1)
        return None

    def linear_fusion_tie(self,i,j,local_difference,alpha):
        if not self.geometry.linear:return False
        geom=self.geometry
        if all(self.active):
            K=lambda t:geom.product(t)
        else:
            def K(t):
                if not self.active[t]:return fmpq(1)
                geom.boundary_sign(t);return geom._Q[t]
        A=K(i)/K(j);B=K(self.maximum)/K(self.minimum)
        return rational_power_identity(A,B,(1-alpha)*local_difference/alpha)


def encode_order(values):
    order=sorted(range(len(values)),key=lambda i:values[i]);keys=np.zeros(len(values),dtype=np.int64);rank=0
    for a,b in zip(order,order[1:]):
        if values[a]!=values[b]:rank+=1
        keys[b]=rank
    return keys


class OrderEngine:
    def __init__(self,distance,sigma,mode='model',precision_bits=DEFAULT_BITS):
        self.geometry=ExactGeometry(distance,sigma);self.mode=mode;self.precisions=tuple(precision_bits)
        self.level=0;self.state=None;self.history=[];self.elapsed=0.;self.kernel_builds=0
        self.stats=dict(comparisons=0,exact_signature_ties=0,dominance=0,interval_signs=0,rational_ties=0)

    @property
    def bits(self):return self.precisions[self.level]

    def _higher(self,reason):
        self.history.append(dict(bits=self.bits,reason=str(reason)))
        self.level+=1;self.state=None
        if self.level>=len(self.precisions):
            self.level=len(self.precisions)-1
            raise UnresolvedOrdering(f'{self.mode}: precision ceiling {self.bits} bits; {reason}')

    def _ensure(self):
        while self.state is None:
            try:
                with ctx.workprec(self.bits):self.state=GlobalState(self.geometry,self.mode)
                self.kernel_builds+=1
            except NeedPrecision as error:self._higher(error)

    def rank(self,membership,local,alpha,include_values=False):
        started=time.perf_counter();membership=np.asarray(membership,dtype=int)
        local=[exact(v) for v in local];alpha=exact(alpha)
        if len(membership)!=len(local) or not len(local) or np.any(membership<0) or np.any(membership>=self.geometry.m):raise ValueError('invalid membership/local length')
        if not 0<=alpha<=1:raise ValueError('alpha out of range')
        if alpha==0:
            keys=encode_order(local)
            answer=dict(rank_keys=keys,bits_used=0,mode=self.mode,precision_history=[],alpha_zero_global_inactive=True)
            if include_values:answer['formula_value_intervals']=[str(v) for v in local]
            return answer
        while True:
            self._ensure()
            try:
                with ctx.workprec(self.bits):
                    state=self.state
                    if alpha==1:
                        keys=np.asarray(state.classes,dtype=np.int64)[membership]
                        result=dict(rank_keys=keys,bits_used=self.bits,mode=self.mode,precision_history=self.history.copy(),
                                    alpha_one_pre_normalized_order=True,constant_global=state.constant)
                    elif state.constant:
                        result=dict(rank_keys=encode_order(local),bits_used=self.bits,mode=self.mode,
                                    precision_history=self.history.copy(),constant_global=True)
                    else:result=self._fusion_rank(membership,local,alpha)
                    if include_values:
                        aq,bq=arb(alpha),arb(1-alpha)
                        result['formula_value_intervals']=[(aq*state.g[j]+bq*arb(l)).str(max(40,int(self.bits*.30103)-5)) for j,l in zip(membership,local)]
                    result['seconds']=time.perf_counter()-started
                    self.elapsed+=result['seconds'];return result
            except NeedPrecision as error:self._higher(error)

    def _fusion_rank(self,membership,local,alpha):
        state=self.state;signatures={};reps=[];assign=[]
        for j,l in zip(membership,local):
            key=(state.classes[j],l)
            if key not in signatures:signatures[key]=len(reps);reps.append((int(j),l))
            assign.append(signatures[key])
        a,b=arb(alpha),arb(1-alpha);physical=[a*state.g[j]+b*arb(l) for j,l in reps]
        def compare(x,y):
            self.stats['comparisons']+=1
            if x==y:return 0
            i,li=reps[x];j,lj=reps[y];dg=signq(state.classes[i]-state.classes[j]);dl=li-lj;sl=signq(dl)
            if not dg:return sl
            if not sl:return dg
            if dg==sl:self.stats['dominance']+=1;return dg
            ei,ej=state.exact_extreme(i),state.exact_extreme(j)
            if ei is not None and ej is not None:
                value=alpha*(ei-ej)+(1-alpha)*dl
                if not value:self.stats['rational_ties']+=1
                return signq(value)
            difference=(physical[x]-physical[y]) if self.mode=='reference' else a*state.pre_difference(i,j)+b*arb(dl)*state.S
            if difference>0:self.stats['interval_signs']+=1;return 1
            if difference<0:self.stats['interval_signs']+=1;return -1
            if difference.is_zero() or state.linear_fusion_tie(i,j,dl,alpha):
                self.stats['rational_ties']+=1;return 0
            raise NeedPrecision(f'fusion ordering unresolved at balls {i},{j}; alpha={alpha}')
        hint=sorted(range(len(reps)),key=lambda i:float(physical[i].mid()))
        order=sorted(hint,key=cmp_to_key(compare));signature_keys=np.zeros(len(reps),dtype=np.int64);rank=0
        for left,right in zip(order,order[1:]):
            result=compare(left,right)
            if result>0:raise AssertionError('certified adjacent order failed')
            if result<0:rank+=1
            signature_keys[right]=rank
        return dict(rank_keys=signature_keys[np.asarray(assign)],bits_used=self.bits,mode=self.mode,
            precision_history=self.history.copy(),constant_global=False,unique_signatures=len(reps),true_tie_classes=rank+1)


def auc_fraction(labels,rank_keys):
    labels=np.asarray(labels,dtype=int);keys=np.asarray(rank_keys)
    if labels.shape!=keys.shape or not np.array_equal(np.unique(labels),[0,1]):raise ValueError('binary labels required')
    order=np.argsort(keys,kind='stable');ordered=keys[order];y=labels[order]
    positive=int(y.sum());negative=len(y)-positive;numerator=0;start=0
    while start<len(y):
        end=start+1
        while end<len(y) and ordered[end]==ordered[start]:end+=1
        numerator+=int(y[start:end].sum())*(start+end+1);start=end
    numerator-=positive*(positive+1)
    return fmpq(numerator,2*positive*negative)
