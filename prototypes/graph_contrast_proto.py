import numpy as np, itertools
def feasible_intervals(forbidden, lo, hi):
    """[lo,hi] minus union of open intervals -> list of (a,b)"""
    iv=[(lo,hi)]
    for (a,b) in sorted(forbidden):
        new=[]
        for (x,y) in iv:
            if b<=x or a>=y: new.append((x,y)); continue
            if a>x: new.append((x,a))
            if b<y: new.append((b,y))
        iv=new
    return [(x,y) for x,y in iv if y>=x]
def sample(labels, edges, delta, rng, lo=0., hi=1., max_restart=50):
    nb={l:{} for l in labels}
    for (i,j,*w) in edges:
        d = delta*(w[0] if w else 1.0); nb[i][j]=d; nb[j][i]=d
    for _ in range(max_restart):
        mu={}; ok=True
        todo=set(labels)
        while todo:
            # DSATUR-like: most constrained label first (random tie-break)
            def key(l): return (sum(1 for j in nb[l] if j in mu), len(nb[l]), rng.random())
            l=max(todo,key=key); todo.remove(l)
            forb=[(mu[j]-d, mu[j]+d) for j,d in nb[l].items() if j in mu]
            iv=feasible_intervals(forb,lo,hi)
            lens=np.array([b-a for a,b in iv])
            if not len(iv): ok=False; break
            if lens.sum()==0: k=rng.integers(len(iv)); mu[l]=iv[k][0]; continue
            k=rng.choice(len(iv),p=lens/lens.sum()); a,b=iv[k]; mu[l]=rng.uniform(a,b)
        if ok: return mu
    return None
rng=np.random.default_rng(0)
labels=[1,2,3,4,10,11,12,13,14,15]
adj = [(1,13),(2,14),(3,15),(13,14),(13,15),(14,15),(12,13),(12,14),(12,15),(10,12),(11,12),(10,11),(2,4),(1,2),(3,4),(4,14),(4,15),(10,13)]
for delta in [0.1,0.15,0.2,0.25,0.3]:
    N=1000; fail=0; viol=0
    for _ in range(N):
        mu=sample(labels,adj,delta,rng)
        if mu is None: fail+=1; continue
        viol+=any(abs(mu[i]-mu[j])<delta-1e-9 for i,j in adj)
    print(f"delta={delta}: échec {100*fail/N:.1f}% | violations {viol}")
