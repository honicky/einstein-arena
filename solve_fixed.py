#!/usr/bin/env python3
"""
Erdős solver with FIXED gradient computation.
Bug was: indices i+s and i-s were swapped in the subgradient formula.
"""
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

def compute_subgradient(h):
    """
    FIXED subgradient computation.
    For corr_s = sum_j h[j]*(1-h[j+s]):
    d/dh[i] = (1-h[i+s]) if i+s in [0,n) - h[i-s] if i-s in [0,n)
    """
    n = len(h)
    c = full_corr(h)
    mc = np.max(c)
    active = np.where(c >= mc - 1e-12)[0]
    lags = active - (n-1)

    grad = np.zeros(n)
    for s in lags:
        g = np.zeros(n)
        for i in range(n):
            d = 0.0
            # Term 1: from h[j] with j=i: gives (1-h[i+s])
            if 0 <= i+s < n:
                d += (1 - h[i+s])
            # Term 2: from (1-h[j+s]) with j+s=i, j=i-s: gives -h[i-s]
            if 0 <= i-s < n:
                d -= h[i-s]
            g[i] = d
        grad += g
    grad /= len(lags)
    grad *= 2.0 / n
    return grad

def verify_gradient(h, eps=1e-7):
    """Numerical gradient check"""
    n = len(h)
    grad = compute_subgradient(h)
    s0 = score_fn(h)
    print("  Gradient check:")
    errors = []
    for idx in [0, n//4, n//2, 3*n//4, n-1, 10, 100, 200, 300, 400, 500]:
        h_p = h.copy()
        h_p[idx] += eps
        # Don't renormalize - we want the raw gradient
        s_p = np.max(full_corr(h_p)) / n * 2
        num = (s_p - s0) / eps
        err = abs(grad[idx] - num) / (abs(num) + 1e-15)
        errors.append(err)
        if idx < 5 or idx == n//2:
            print(f"    h[{idx}]: anal={grad[idx]:.8f}, num={num:.8f}, err={err:.4f}")
    avg_err = np.mean(errors)
    print(f"    Avg relative error: {avg_err:.6f}")
    return avg_err < 0.1

def subgradient_descent(h_init, max_iters=30000):
    """Projected subgradient with diminishing step and best-so-far tracking"""
    n = len(h_init)
    h = project(h_init, n/2)
    best_h = h.copy()
    best_s = score_fn(h)

    print(f"Start: {best_s:.12f}")

    # Verify gradient
    ok = verify_gradient(h)
    if not ok:
        print("  WARNING: gradient check failed!")

    alpha_0 = 0.05
    decay = 3000

    for it in range(max_iters):
        grad = compute_subgradient(h)

        # Project gradient: remove component along 1-vector (sum constraint)
        grad -= np.mean(grad)
        gnorm = np.linalg.norm(grad)
        if gnorm < 1e-15: break

        alpha = alpha_0 / (1 + it/decay)

        h = h - alpha * grad
        h = project(h, n/2)

        s = score_fn(h)
        if s < best_s:
            best_s = s
            best_h = h.copy()

        if it % 2000 == 0:
            c = full_corr(h)
            na = np.sum(c >= np.max(c) - 1e-10)
            print(f"  {it}: curr={s:.12f}, best={best_s:.12f}, |g|={gnorm:.4f}, lags={na}")

    print(f"Done: {best_s:.16f}")
    return best_h

# Dyadic transport
def quantize_dyadic(h, power=40):
    n=len(h); step=2.0**(-power); target=n/2.0
    h_o=np.clip(h,0,1)
    h_q=np.round(h_o/step)*step; h_q=np.clip(h_q,0,1)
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

def mass_transport(h, power=40, max_iters=80000, seed=42):
    rng=np.random.RandomState(seed); n=len(h); step=2.0**(-power)
    h=quantize_dyadic(h,power)
    best_h=h.copy(); best_s=score_fn(h)
    print(f"  Transport: {best_s:.16f}")
    imp=0; stuck=0
    for it in range(max_iters):
        c=full_corr(h); mc=np.max(c)
        al=np.where(c>=mc-1e-10)[0]-(n-1)
        g=np.zeros(n)
        for s in al:
            for i in range(n):
                v=0.0
                # FIXED gradient
                if 0<=i+s<n: v+=(1-h[i+s])
                if 0<=i-s<n: v-=h[i-s]
                g[i]+=v
        g/=len(al)
        dm=h>step/2; rm=h<1-step/2
        gd=g.copy(); gd[~dm]=-np.inf
        gr=g.copy(); gr[~rm]=np.inf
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
        if it%10000==0: print(f"    {it}: {best_s:.16f} ({imp} imp, {len(al)} lags)")
        if stuck>5000: break
    print(f"  Done: {best_s:.16f} ({imp})")
    return best_h, best_s

if __name__ == "__main__":
    t0 = time.time()
    print(f"=== Fixed Erdős Solver (N={N}) ===")

    x = np.linspace(0, 2, N, endpoint=False)
    best_h = None; best_s = float('inf')

    # Try several starts with subgradient descent
    starts = [
        ("cos135_35", 0.5 + 0.35*np.cos(np.pi*x) + 0.35/3*np.cos(3*np.pi*x) + 0.35/5*np.cos(5*np.pi*x)),
        ("cos135_40", 0.5 + 0.40*np.cos(np.pi*x) + 0.40/3*np.cos(3*np.pi*x) + 0.40/5*np.cos(5*np.pi*x)),
        ("triangle", np.maximum(0, 1-np.abs(x-1))),
        ("cos1_45", 0.5 + 0.45*np.cos(np.pi*x)),
        ("flat", 0.5*np.ones(N)),
    ]

    for name, h_raw in starts:
        h0 = project(h_raw, N/2)
        s0 = score_fn(h0)
        print(f"\n--- '{name}' (start={s0:.10f}) ---")

        h = subgradient_descent(h0, max_iters=15000)
        s = score_fn(h)
        if s < best_s:
            best_s = s; best_h = h.copy()
            print(f"  ** BEST: {best_s:.12f}")

        if time.time() - t0 > 300:
            print("Time budget reached"); break

    # Dyadic transport on best
    print(f"\n--- Dyadic transport (from {best_s:.12f}) ---")
    h, s = mass_transport(best_h, power=40, max_iters=50000)

    try:
        final = verify(h)
        print(f"\n=== FINAL: {final:.16f} ===")
    except Exception as e:
        print(f"Verify: {e}")
        final = score_fn(h)
        print(f"Score: {final:.16f}")

    print(f"Time: {time.time()-t0:.0f}s")
    with open('/home/user/einstein-arena/solution_fixed.json','w') as f:
        json.dump({"values": h.tolist()}, f)
