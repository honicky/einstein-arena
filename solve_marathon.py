#!/usr/bin/env python3
"""Marathon subgradient descent - run for a very long time with multiple phases"""
import numpy as np
from numpy.fft import rfft, irfft
import json, time

N = 600

def full_corr(h):
    n=len(h); m=2*n-1; fs=1
    while fs<m: fs*=2
    return irfft(rfft(h[::-1].copy(),fs)*rfft(1-h,fs),fs)[:m]

def score_fn(h):
    return np.max(full_corr(h))/len(h)*2

def verify(h):
    h=np.array(h,dtype=np.float64)
    n=len(h); t=n/2.0; s=np.sum(h)
    if s!=t:
        if s==0: raise ValueError
        h=h*(t/s)
    if np.any(h<-1e-15) or np.any(h>1+1e-15): raise ValueError("bounds")
    return np.max(np.correlate(h,1-h,mode='full'))/n*2

def project(h, target):
    lo, hi = float(np.min(h)-2), float(np.max(h)+2)
    for _ in range(200):
        mid=(lo+hi)/2
        if np.sum(np.clip(h-mid,0,1))>target: lo=mid
        else: hi=mid
    return np.clip(h-(lo+hi)/2, 0, 1)

def compute_subgradient_fast(h):
    """Vectorized subgradient computation"""
    n = len(h); c = full_corr(h); mc = np.max(c)
    active = np.where(c >= mc - 1e-12)[0]; lags = active - (n-1)
    grad = np.zeros(n)
    for s in lags:
        g = np.zeros(n)
        if s >= 0:
            # Term 1: (1-h[i+s]) for i in [0, n-s)
            g[:n-s] += (1 - h[s:n])
            # Term 2: -h[i-s] for i in [s, n)
            g[s:n] -= h[:n-s]
        else:
            # s < 0, |s| = -s
            abs_s = -s
            # Term 1: (1-h[i+s]) = (1-h[i-|s|]) for i in [|s|, n)
            g[abs_s:n] += (1 - h[:n-abs_s])
            # Term 2: -h[i-s] = -h[i+|s|] for i in [0, n-|s|)
            g[:n-abs_s] -= h[abs_s:n]
        grad += g
    grad /= len(lags)
    grad *= 2.0 / n
    return grad

def subgrad_phase(h, iters, alpha_0, decay):
    """Run a phase of subgradient descent"""
    n = len(h)
    best_h = h.copy(); best_s = score_fn(h)

    for it in range(iters):
        grad = compute_subgradient_fast(h)
        grad -= np.mean(grad)
        gnorm = np.linalg.norm(grad)
        if gnorm < 1e-15: break

        alpha = alpha_0 / (1 + it/decay)
        h = h - alpha * grad
        h = project(h, n/2)

        s = score_fn(h)
        if s < best_s:
            best_s = s; best_h = h.copy()

        if it % 10000 == 0:
            c = full_corr(h)
            na = np.sum(c >= np.max(c) - 1e-10)
            print(f"    {it}: {s:.12f} best={best_s:.12f} α={alpha:.6f} lags={na}")

    print(f"  Phase done: {best_s:.16f}")
    return best_h

def quantize_dyadic(h, power=40):
    n=len(h); step=2.0**(-power); target=n/2.0
    h_o=np.clip(h,0,1); h_q=np.round(h_o/step)*step; h_q=np.clip(h_q,0,1)
    for _ in range(n*100):
        d=target-np.sum(h_q)
        if abs(d)<step/2: break
        if d>0:
            c=np.where(h_q<1-step/2)[0]
            if len(c)==0: break
            h_q[c[np.argmax(h_o[c]-h_q[c])]]+=step
        else:
            c=np.where(h_q>step/2)[0]
            if len(c)==0: break
            h_q[c[np.argmax(h_q[c]-h_o[c])]]-=step
    return h_q

def mass_transport(h, power=40, max_iters=100000, seed=42):
    rng=np.random.RandomState(seed); n=len(h); step=2.0**(-power)
    h=quantize_dyadic(h,power); best_h=h.copy(); best_s=score_fn(h)
    print(f"  Transport: {best_s:.16f}")
    imp=0; stuck=0
    for it in range(max_iters):
        c=full_corr(h); mc=np.max(c)
        al=np.where(c>=mc-1e-10)[0]-(n-1)
        g=np.zeros(n)
        for s in al:
            if s >= 0:
                g[:n-s]+=(1-h[s:n]); g[s:n]-=h[:n-s]
            else:
                a=-s; g[a:n]+=(1-h[:n-a]); g[:n-a]-=h[a:n]
        g/=len(al)
        dm=h>step/2; rm=h<1-step/2
        gd=g.copy(); gd[~dm]=-np.inf; gr=g.copy(); gr[~rm]=np.inf
        k=min(20,max(int(np.sum(dm)),1))
        don=np.argsort(gd)[-k:]; rec=np.argsort(gr)[:k]
        found=False
        for _ in range(80):
            i=rng.choice(don); j=rng.choice(rec)
            if i==j: continue
            md=min(h[i]/step,(1-h[j])/step,128)
            if md<1: continue
            for du in [1,2,4,8,16,32,64]:
                if du>md: break
                d=du*step; hn=h.copy(); hn[i]-=d; hn[j]+=d
                ns=score_fn(hn)
                if ns<best_s-1e-18:
                    h=hn; best_s=ns; best_h=h.copy(); found=True; imp+=1; stuck=0; break
            if found: break
        if not found:
            stuck+=1
            if stuck%5==0:
                for _ in range(100):
                    i,j=rng.randint(0,n,2)
                    if i==j or h[i]<step or h[j]>1-step: continue
                    hn=h.copy(); hn[i]-=step; hn[j]+=step
                    ns=score_fn(hn)
                    if ns<best_s-1e-18:
                        h=hn; best_s=ns; best_h=h.copy(); imp+=1; stuck=0; break
        if it%20000==0: print(f"    {it}: {best_s:.16f} ({imp}, {len(al)} lags)")
        if stuck>5000: break
    print(f"  Transport done: {best_s:.16f} ({imp})")
    return best_h, best_s


if __name__ == "__main__":
    t0 = time.time()
    print(f"=== Marathon Subgradient (N={N}) ===")

    x = np.linspace(0, 2, N, endpoint=False)
    h = 0.5 + 0.40*np.cos(np.pi*x) + 0.40/3*np.cos(3*np.pi*x) + 0.40/5*np.cos(5*np.pi*x)
    h = project(h, N/2)
    print(f"Init: {score_fn(h):.12f}")

    # Phase 1: Aggressive descent
    print("\nPhase 1 (α=0.1, 50K iters)")
    h = subgrad_phase(h, 50000, 0.1, 5000)

    # Phase 2: Medium descent
    print("\nPhase 2 (α=0.03, 50K iters)")
    h = subgrad_phase(h, 50000, 0.03, 5000)

    # Phase 3: Fine descent
    print("\nPhase 3 (α=0.01, 50K iters)")
    h = subgrad_phase(h, 50000, 0.01, 5000)

    # Phase 4: Very fine
    print("\nPhase 4 (α=0.003, 30K iters)")
    h = subgrad_phase(h, 30000, 0.003, 3000)

    s = score_fn(h)
    print(f"\nAfter subgradient: {s:.16f}")

    # Phase 5: Dyadic transport
    print("\nPhase 5: Dyadic transport")
    h, s = mass_transport(h, power=40, max_iters=80000)

    try:
        final = verify(h)
        print(f"\n=== FINAL: {final:.16f} ===")
    except Exception as e:
        print(f"Verify: {e}")
        final = score_fn(h)

    print(f"Time: {time.time()-t0:.0f}s")
    with open('/home/user/einstein-arena/solution_marathon.json','w') as f:
        json.dump({"values": h.tolist()}, f)
