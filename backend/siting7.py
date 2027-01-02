"""Coverage competition with common constraints, exact MILP and stochastic searches."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint

def study(rows,k):
    rng=np.random.default_rng(700+k)
    demand=np.array(rows)[:,3]
    points=np.array([(x,y) for y in range(24) for x in range(24)])
    candidates=points[[24*y+x for y in range(2,24,4) for x in range(2,24,4)]]
    a=(np.linalg.norm(points[:,None]-candidates,axis=2)<=4.5).astype(float)
    m,n=a.shape
    constraints=np.vstack([np.c_[-a,np.eye(m)],np.r_[np.ones(n),np.zeros(m)]])
    result=milp(np.r_[np.zeros(n),-demand],integrality=np.r_[np.ones(n),np.zeros(m)],
                bounds=Bounds(0,1),constraints=LinearConstraint(constraints,np.r_[np.full(m,-np.inf),k],np.r_[np.zeros(m),k]),
                options={"mip_rel_gap":0.,"time_limit":40})
    if not result.success:
        raise RuntimeError(result.message)
    exact=np.where(result.x[:n]>.5)[0]
    def score(ix):
        return int(demand[(a[:,list(ix)].sum(1)>0)].sum())
    def describe(ix):
        hit=a[:,ix].sum(1)
        return dict(sites=sorted(map(int,ix)),covered=score(ix),redundant=int(demand[hit>=2].sum()),
                    remaining=min(score([j for j in ix if j!=i]) for i in ix))
    greedy=[]
    for _ in range(k):
        greedy.append(max((i for i in range(n) if i not in greedy),key=lambda i:score(greedy+[i])))
    best=current=greedy.copy()
    for step in range(350):
        proposal=current.copy()
        proposal[rng.integers(k)]=int(rng.choice(sorted(set(range(n))-set(current))))
        gain=score(proposal)-score(current)
        if gain>=0 or rng.random()<np.exp(gain/(demand.sum()*.04*.981**step)):
            current=proposal
        if score(current)>score(best):
            best=current
    pop=[rng.choice(n,k,replace=False).tolist() for _ in range(30)]
    for _ in range(28):
        elite=sorted(pop,key=score,reverse=True)[:7]
        pop=elite.copy()
        while len(pop)<30:
            p,q=rng.choice(7,2,replace=False)
            child=rng.choice(sorted(set(elite[p]+elite[q])),k,replace=False).tolist()
            if rng.random()<.6:
                child[rng.integers(k)]=int(rng.choice(sorted(set(range(n))-set(child))))
            pop.append(child)
    def decode(row):
        return row.argsort()[-k:]
    pos=rng.normal(size=(28,n))
    velocity=np.zeros_like(pos)
    personal=pos.copy()
    for _ in range(30):
        global_best=max(personal,key=lambda x:score(decode(x))).copy()
        velocity=.65*velocity+1.6*rng.random(pos.shape)*(personal-pos)+1.6*rng.random(pos.shape)*(global_best-pos)
        pos+=velocity
        for i in range(len(pos)):
            if score(decode(pos[i]))>score(decode(personal[i])):
                personal[i]=pos[i]
    swarm=max(map(decode,personal),key=score)
    return {name:describe(ix) for name,ix in [("MILP",exact),("Greedy",greedy),("Annealing",best),("Genetic",max(pop,key=score)),("Swarm",swarm)]}

if __name__=="__main__":
    geo=json.loads(Path("lib/geo6.json").read_bytes())
    out={c:[study(rows,k) for k in (3,5,7,9,12)] for c,rows in geo.items()}
    Path("lib/siting7.json").write_text(json.dumps(out,separators=(",",":"))+"\n")
