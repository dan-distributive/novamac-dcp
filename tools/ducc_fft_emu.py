"""
@file    ducc_fft_emu.py
         Float32 emulation of DUCC0 (aa46a4c2), the FFT behind jax on CPU, used to find what js/ducc-fft.js
         must reproduce: passes, operation order, twiddles, and which lines run on the FMA-contracted scalar
         path (VLEN, NTHREADS). Matches jax 0.12.1 on Apple silicon bit for bit (notes/PARITY.md, "FFT").
         Usage: import ducc_fft_emu as d; d.rfft2_lines(x); d.irfft2_lines(zr, zi, w, fct)
@author  Dan Desjardins, with Claude
@date    2026-12-07
"""
import math
import os

import numpy as np
f = np.float32
def F(x): return f(x)
class Ctx:
    def __init__(s, contract): s.c = contract
    def add(s, a, b): return f(f(a) + f(b))
    def sub(s, a, b): return f(f(a) - f(b))
    def mul(s, a, b): return f(f(a) * f(b))
    def fma(s, a, b, c):  # a*b + c, fused when contracting
        if s.c: return f(np.float64(a) * np.float64(b) + np.float64(c))
        return f(f(f(a) * f(b)) + f(c))
    # MULPM: a=c*e+d*f; b=c*f-d*e  (clang: lhs product fused)
    def mulpm(s, c, d, e, g):
        a = s.fma(c, e, s.mul(d, g))
        b = s.fma(c, g, -s.mul(d, e))
        return a, b

class Roots:
    def __init__(s, n):
        s.N = n
        ang = 0.25 * math.pi / n   # Thigh(0.25L*pi/n): long double pi, rounded to double
        nval = (n + 2) // 2
        shift = 1
        while (1 << shift) * (1 << shift) < nval: shift += 1
        s.shift = shift; s.mask = (1 << shift) - 1
        s.v1 = [(1.0, 0.0)] + [s.calc(i, n, ang) for i in range(1, s.mask + 1)]
        nv2 = (nval + s.mask) // (s.mask + 1)
        s.v2 = [(1.0, 0.0)] + [s.calc(i * (s.mask + 1), n, ang) for i in range(1, nv2)]
    @staticmethod
    def calc(x, n, ang):
        x <<= 3; c, sn = math.cos, math.sin
        if x < 4 * n:
            if x < 2 * n:
                if x < n: return (c(x * ang), sn(x * ang))
                return (sn((2 * n - x) * ang), c((2 * n - x) * ang))
            x -= 2 * n
            if x < n: return (-sn(x * ang), c(x * ang))
            return (-c((2 * n - x) * ang), sn((2 * n - x) * ang))
        x = 8 * n - x
        if x < 2 * n:
            if x < n: return (c(x * ang), -sn(x * ang))
            return (sn((2 * n - x) * ang), -c((2 * n - x) * ang))
        x -= 2 * n
        if x < n: return (-sn(x * ang), -c(x * ang))
        return (-c((2 * n - x) * ang), -sn((2 * n - x) * ang))
    def __getitem__(s, idx):
        neg = False
        if not 2 * idx <= s.N: idx = s.N - idx; neg = True
        x1 = s.v1[idx & s.mask]; x2 = s.v2[idx >> s.shift]
        r = x1[0] * x2[0] - x1[1] * x2[1]; i = x1[0] * x2[1] + x1[1] * x2[0]
        return (f(r), f(-f(i)) if neg else f(i))

# ---- batched values: each scalar slot is a float32 ndarray over the batch ----
class Ops:
    def __init__(s, contract): s.c = contract
    def fma(s, a, b, c):      # a*b + c in one C expression
        if s.c: return (np.asarray(a, np.float64) * np.asarray(b, np.float64) + np.asarray(c, np.float64)).astype(f)
        return f(a) * f(b) + f(c)
    def fms(s, a, b, c):      # a*b - c
        return s.fma(a, b, -c)
    def nfma(s, c, a, b):     # c - a*b
        return s.fma(-a, b, c)
    def mulpm(s, c, d, e, g): # a=c*e+d*g; b=c*g-d*e
        return s.fma(c, e, d * g), s.fma(c, g, -(d * e))
    def smul(s, fwd, v, w):   # special_mul(v1=v, v2=w)
        vr, vi = v; wr, wi = w
        if fwd: return (s.fma(vr, wr, vi * wi), s.fma(vi, wr, -(vr * wi)))
        return (s.fma(vr, wr, -(vi * wi)), s.fma(vr, wi, vi * wr))

def cadd(a, b): return (a[0] + b[0], a[1] + b[1])
def csub(a, b): return (a[0] - b[0], a[1] - b[1])
def rotx90(fwd, a): return (a[1], -a[0]) if fwd else (-a[1], a[0])
HSQT2 = f(0.707106781186547524400844362104849)
def rotx45(fwd, a):
    if fwd: return (HSQT2 * (a[0] + a[1]), HSQT2 * (a[1] - a[0]))
    return (HSQT2 * (a[0] - a[1]), HSQT2 * (a[1] + a[0]))
def rotx135(fwd, a):
    if fwd: return (HSQT2 * (a[1] - a[0]), HSQT2 * (-a[0] - a[1]))
    return (HSQT2 * (-a[0] - a[1]), HSQT2 * (a[0] - a[1]))

# ---------------- complex passes (cc indexed a+ido*(b+ip*c), ch a+ido*(b+l1*c)) ----------------
def cfftp3(o, fwd, l1, ido, R, rfct, cc):
    ip = 3; tw1r = f(-0.5); tw1i = f((-1 if fwd else 1) * f(0.8660254037844386467637231707529362))
    WA = lambda x, i: R[rfct * (x + 1) * l1 * i]
    CC = lambda a, b, c: cc[a + ido * (b + ip * c)]
    ch = [None] * (ip * l1 * ido)
    def setCH(a, b, c, v): ch[a + ido * (b + l1 * c)] = v
    for k in range(l1):
        for i in range(ido):
            t0 = CC(i, 0, k); t1 = cadd(CC(i, 1, k), CC(i, 2, k)); t2 = csub(CC(i, 1, k), CC(i, 2, k))
            setCH(i, k, 0, cadd(t0, t1))
            ca = cadd(t0, (t1[0] * tw1r, t1[1] * tw1r))      # Cmplx operators: not contracted
            cb = (-t2[1] * tw1i, t2[0] * tw1i)
            if i == 0: setCH(0, k, 1, cadd(ca, cb)); setCH(0, k, 2, csub(ca, cb))
            else:
                setCH(i, k, 1, o.smul(fwd, cadd(ca, cb), WA(0, i)))
                setCH(i, k, 2, o.smul(fwd, csub(ca, cb), WA(1, i)))
    return ch

TW5 = (f(0.3090169943749474241022934171828191), f(0.9510565162951535721164393333793821),
       f(-0.8090169943749474241022934171828191), f(0.5877852522924731291687059546390728))
def cfftp5(o, fwd, l1, ido, R, rfct, cc):
    ip = 5; sg = -1 if fwd else 1
    tw1r, tw2r = TW5[0], TW5[2]; tw1i = f(sg * TW5[1]); tw2i = f(sg * TW5[3])
    WA = lambda x, i: R[rfct * (x + 1) * l1 * i]
    CC = lambda a, b, c: cc[a + ido * (b + ip * c)]
    ch = [None] * (ip * l1 * ido)
    def setCH(a, b, c, v): ch[a + ido * (b + l1 * c)] = v
    for k in range(l1):
        for i in range(ido):
            t0 = CC(i, 0, k)
            t1 = cadd(CC(i, 1, k), CC(i, 4, k)); t4 = csub(CC(i, 1, k), CC(i, 4, k))
            t2 = cadd(CC(i, 2, k), CC(i, 3, k)); t3 = csub(CC(i, 2, k), CC(i, 3, k))
            setCH(i, k, 0, (t0[0] + t1[0] + t2[0], t0[1] + t1[1] + t2[1]))
            for (u1, u2, twar, twbr, twai, twbi, sgb) in ((1, 4, tw1r, tw2r, tw1i, tw2i, 1), (2, 3, tw2r, tw1r, tw2i, tw1i, -1)):
                car = o.fma(twbr, t2[0], o.fma(twar, t1[0], t0[0]))
                cai = o.fma(twbr, t2[1], o.fma(twar, t1[1], t0[1]))
                if sgb == 1:
                    cbi = o.fma(twai, t4[0], twbi * t3[0]); cbr = -o.fma(twai, t4[1], twbi * t3[1])
                else:
                    cbi = o.fma(twai, t4[0], -(twbi * t3[0])); cbr = -o.fma(twai, t4[1], -(twbi * t3[1]))
                ca = (car, cai); cb = (cbr, cbi)
                if i == 0: setCH(0, k, u1, cadd(ca, cb)); setCH(0, k, u2, csub(ca, cb))
                else:
                    setCH(i, k, u1, o.smul(fwd, cadd(ca, cb), WA(u1 - 1, i)))
                    setCH(i, k, u2, o.smul(fwd, csub(ca, cb), WA(u2 - 1, i)))
    return ch

def cfftp8(o, fwd, l1, ido, R, rfct, cc):
    ip = 8
    WA = lambda x, i: R[rfct * (x + 1) * l1 * i]
    CC = lambda a, b, c: cc[a + ido * (b + ip * c)]
    ch = [None] * (ip * l1 * ido)
    def setCH(a, b, c, v): ch[a + ido * (b + l1 * c)] = v
    for k in range(l1):
        for i in range(ido):
            a1, a5 = cadd(CC(i, 1, k), CC(i, 5, k)), csub(CC(i, 1, k), CC(i, 5, k))
            a3, a7 = cadd(CC(i, 3, k), CC(i, 7, k)), csub(CC(i, 3, k), CC(i, 7, k))
            # i==0 rotates a3 after PMINPLACE(a1,a3); i>0 rotates a7 first: same values
            a1, a3 = cadd(a1, a3), csub(a1, a3); a3 = rotx90(fwd, a3)
            a7 = rotx90(fwd, a7)
            a5, a7 = cadd(a5, a7), csub(a5, a7)
            a5 = rotx45(fwd, a5); a7 = rotx135(fwd, a7)
            a0, a4 = cadd(CC(i, 0, k), CC(i, 4, k)), csub(CC(i, 0, k), CC(i, 4, k))
            a2, a6 = cadd(CC(i, 2, k), CC(i, 6, k)), csub(CC(i, 2, k), CC(i, 6, k))
            if i == 0:
                s02, d02 = cadd(a0, a2), csub(a0, a2)
                setCH(0, k, 0, cadd(s02, a1)); setCH(0, k, 4, csub(s02, a1))
                setCH(0, k, 2, cadd(d02, a3)); setCH(0, k, 6, csub(d02, a3))
                a6 = rotx90(fwd, a6)
                s46, d46 = cadd(a4, a6), csub(a4, a6)
                setCH(0, k, 1, cadd(s46, a5)); setCH(0, k, 5, csub(s46, a5))
                setCH(0, k, 3, cadd(d46, a7)); setCH(0, k, 7, csub(d46, a7))
            else:
                a0, a2 = cadd(a0, a2), csub(a0, a2)
                setCH(i, k, 0, cadd(a0, a1))
                setCH(i, k, 4, o.smul(fwd, csub(a0, a1), WA(3, i)))
                setCH(i, k, 2, o.smul(fwd, cadd(a2, a3), WA(1, i)))
                setCH(i, k, 6, o.smul(fwd, csub(a2, a3), WA(5, i)))
                a6 = rotx90(fwd, a6)
                a4, a6 = cadd(a4, a6), csub(a4, a6)
                setCH(i, k, 1, o.smul(fwd, cadd(a4, a5), WA(0, i)))
                setCH(i, k, 5, o.smul(fwd, csub(a4, a5), WA(4, i)))
                setCH(i, k, 3, o.smul(fwd, cadd(a6, a7), WA(2, i)))
                setCH(i, k, 7, o.smul(fwd, csub(a6, a7), WA(6, i)))
    return ch

# ---------------- real passes. fwd: cc[a+ido*(b+l1*c)] -> ch[a+ido*(b+ip*c)]; bwd the reverse ----------------
def _rio(ip, l1, ido, fwd, cc):
    n = ip * l1 * ido; ch = [None] * n
    if fwd:
        CC = lambda a, b, c: cc[a + ido * (b + l1 * c)]
        def S(a, b, c, v): ch[a + ido * (b + ip * c)] = v
    else:
        CC = lambda a, b, c: cc[a + ido * (b + ip * c)]
        def S(a, b, c, v): ch[a + ido * (b + l1 * c)] = v
    return CC, S, ch

def rwa(R, rfct, l1):
    def W(x, i):  # (re, im) of twiddle j=x+1 at i' = i//2 (i even, called as WA(x,i-2),WA(x,i-1))
        return R[rfct * (x + 1) * l1 * (i // 2)]
    return W

def rfftp2(o, fwd, l1, ido, R, rfct, cc):
    CC, S, ch = _rio(2, l1, ido, fwd, cc); W = rwa(R, rfct, l1)
    if fwd:
        for k in range(l1):
            S(0, 0, k, CC(0, k, 0) + CC(0, k, 1)); S(ido - 1, 1, k, CC(0, k, 0) - CC(0, k, 1))
        if ido % 2 == 0:
            for k in range(l1):
                S(0, 1, k, -CC(ido - 1, k, 1)); S(ido - 1, 0, k, CC(ido - 1, k, 0))
        if ido <= 2: return ch
        for k in range(l1):
            for i in range(2, ido, 2):
                ic = ido - i; wr, wi = W(0, i)
                tr2, ti2 = o.mulpm(wr, wi, CC(i - 1, k, 1), CC(i, k, 1))
                S(i - 1, 0, k, CC(i - 1, k, 0) + tr2); S(ic - 1, 1, k, CC(i - 1, k, 0) - tr2)
                S(i, 0, k, ti2 + CC(i, k, 0)); S(ic, 1, k, ti2 - CC(i, k, 0))
    else:
        for k in range(l1):
            S(0, k, 0, CC(0, 0, k) + CC(ido - 1, 1, k)); S(0, k, 1, CC(0, 0, k) - CC(ido - 1, 1, k))
        if ido % 2 == 0:
            for k in range(l1):
                S(ido - 1, k, 0, f(2) * CC(ido - 1, 0, k)); S(ido - 1, k, 1, f(-2) * CC(0, 1, k))
        if ido <= 2: return ch
        for k in range(l1):
            for i in range(2, ido, 2):
                ic = ido - i; wr, wi = W(0, i)
                S(i - 1, k, 0, CC(i - 1, 0, k) + CC(ic - 1, 1, k)); tr2 = CC(i - 1, 0, k) - CC(ic - 1, 1, k)
                ti2 = CC(i, 0, k) + CC(ic, 1, k); S(i, k, 0, CC(i, 0, k) - CC(ic, 1, k))
                a, b = o.mulpm(wr, wi, ti2, tr2)
                S(i, k, 1, a); S(i - 1, k, 1, b)
    return ch

TAUI = f(0.8660254037844386467637231707529362)
def rfftp3(o, fwd, l1, ido, R, rfct, cc):
    CC, S, ch = _rio(3, l1, ido, fwd, cc); W = rwa(R, rfct, l1); taur = f(-0.5); taui = TAUI
    if fwd:
        for k in range(l1):
            cr2 = CC(0, k, 1) + CC(0, k, 2)
            S(0, 0, k, CC(0, k, 0) + cr2); S(0, 2, k, taui * (CC(0, k, 2) - CC(0, k, 1)))
            S(ido - 1, 1, k, o.fma(taur, cr2, CC(0, k, 0)))
        if ido == 1: return ch
        for k in range(l1):
            for i in range(2, ido, 2):
                ic = ido - i
                w0 = W(0, i); w1 = W(1, i)
                dr2, di2 = o.mulpm(w0[0], w0[1], CC(i - 1, k, 1), CC(i, k, 1))
                dr3, di3 = o.mulpm(w1[0], w1[1], CC(i - 1, k, 2), CC(i, k, 2))
                dr2, di2, dr3, di3 = dr2 + dr3, di2 + di3, di2 - di3, dr3 - dr2
                S(i - 1, 0, k, CC(i - 1, k, 0) + dr2); S(i, 0, k, CC(i, k, 0) + di2)
                tr2 = o.fma(taur, dr2, CC(i - 1, k, 0)); ti2 = o.fma(taur, di2, CC(i, k, 0))
                tr3 = taui * dr3; ti3 = taui * di3
                S(i - 1, 2, k, tr2 + tr3); S(ic - 1, 1, k, tr2 - tr3)
                S(i, 2, k, ti3 + ti2); S(ic, 1, k, ti3 - ti2)
    else:
        for k in range(l1):
            tr2 = f(2) * CC(ido - 1, 1, k)
            cr2 = o.fma(taur, tr2, CC(0, 0, k))
            S(0, k, 0, CC(0, 0, k) + tr2)
            ci3 = (f(2) * taui) * CC(0, 2, k)
            S(0, k, 2, cr2 + ci3); S(0, k, 1, cr2 - ci3)
        if ido == 1: return ch
        for k in range(l1):
            for i in range(2, ido, 2):
                ic = ido - i
                tr2 = CC(i - 1, 2, k) + CC(ic - 1, 1, k); ti2 = CC(i, 2, k) - CC(ic, 1, k)
                cr2 = o.fma(taur, tr2, CC(i - 1, 0, k)); ci2 = o.fma(taur, ti2, CC(i, 0, k))
                S(i - 1, k, 0, CC(i - 1, 0, k) + tr2); S(i, k, 0, CC(i, 0, k) + ti2)
                cr3 = taui * (CC(i - 1, 2, k) - CC(ic - 1, 1, k)); ci3 = taui * (CC(i, 2, k) + CC(ic, 1, k))
                dr3, dr2 = cr2 + ci3, cr2 - ci3
                di2, di3 = ci2 + cr3, ci2 - cr3
                w0 = W(0, i); w1 = W(1, i)
                a, b = o.mulpm(w0[0], w0[1], di2, dr2); S(i, k, 1, a); S(i - 1, k, 1, b)
                a, b = o.mulpm(w1[0], w1[1], di3, dr3); S(i, k, 2, a); S(i - 1, k, 2, b)
    return ch

SQRT2 = f(1.414213562373095048801688724209698)
def rfftp4(o, fwd, l1, ido, R, rfct, cc):
    CC, S, ch = _rio(4, l1, ido, fwd, cc); W = rwa(R, rfct, l1)
    if fwd:
        for k in range(l1):
            tr1 = CC(0, k, 3) + CC(0, k, 1); S(0, 2, k, CC(0, k, 3) - CC(0, k, 1))
            tr2 = CC(0, k, 0) + CC(0, k, 2); S(ido - 1, 1, k, CC(0, k, 0) - CC(0, k, 2))
            S(0, 0, k, tr2 + tr1); S(ido - 1, 3, k, tr2 - tr1)
        if ido % 2 == 0:
            for k in range(l1):
                ti1 = (-HSQT2) * (CC(ido - 1, k, 1) + CC(ido - 1, k, 3))
                tr1 = HSQT2 * (CC(ido - 1, k, 1) - CC(ido - 1, k, 3))
                S(ido - 1, 0, k, CC(ido - 1, k, 0) + tr1); S(ido - 1, 2, k, CC(ido - 1, k, 0) - tr1)
                S(0, 3, k, ti1 + CC(ido - 1, k, 2)); S(0, 1, k, ti1 - CC(ido - 1, k, 2))
        if ido <= 2: return ch
        for k in range(l1):
            for i in range(2, ido, 2):
                ic = ido - i
                w0, w1, w2 = W(0, i), W(1, i), W(2, i)
                cr2, ci2 = o.mulpm(w0[0], w0[1], CC(i - 1, k, 1), CC(i, k, 1))
                cr3, ci3 = o.mulpm(w1[0], w1[1], CC(i - 1, k, 2), CC(i, k, 2))
                cr4, ci4 = o.mulpm(w2[0], w2[1], CC(i - 1, k, 3), CC(i, k, 3))
                tr1, tr4 = cr4 + cr2, cr4 - cr2
                ti1, ti4 = ci2 + ci4, ci2 - ci4
                tr2, tr3 = CC(i - 1, k, 0) + cr3, CC(i - 1, k, 0) - cr3
                ti2, ti3 = CC(i, k, 0) + ci3, CC(i, k, 0) - ci3
                S(i - 1, 0, k, tr2 + tr1); S(ic - 1, 3, k, tr2 - tr1)
                S(i, 0, k, ti1 + ti2); S(ic, 3, k, ti1 - ti2)
                S(i - 1, 2, k, tr3 + ti4); S(ic - 1, 1, k, tr3 - ti4)
                S(i, 2, k, tr4 + ti3); S(ic, 1, k, tr4 - ti3)
    else:
        for k in range(l1):
            tr2, tr1 = CC(0, 0, k) + CC(ido - 1, 3, k), CC(0, 0, k) - CC(ido - 1, 3, k)
            tr3 = f(2) * CC(ido - 1, 1, k); tr4 = f(2) * CC(0, 2, k)
            S(0, k, 0, tr2 + tr3); S(0, k, 2, tr2 - tr3)
            S(0, k, 3, tr1 + tr4); S(0, k, 1, tr1 - tr4)
        if ido % 2 == 0:
            for k in range(l1):
                ti1, ti2 = CC(0, 3, k) + CC(0, 1, k), CC(0, 3, k) - CC(0, 1, k)
                tr2, tr1 = CC(ido - 1, 0, k) + CC(ido - 1, 2, k), CC(ido - 1, 0, k) - CC(ido - 1, 2, k)
                S(ido - 1, k, 0, tr2 + tr2); S(ido - 1, k, 1, SQRT2 * (tr1 - ti1))
                S(ido - 1, k, 2, ti2 + ti2); S(ido - 1, k, 3, (-SQRT2) * (tr1 + ti1))
        if ido <= 2: return ch
        for k in range(l1):
            for i in range(2, ido, 2):
                ic = ido - i
                tr2, tr1 = CC(i - 1, 0, k) + CC(ic - 1, 3, k), CC(i - 1, 0, k) - CC(ic - 1, 3, k)
                ti1, ti2 = CC(i, 0, k) + CC(ic, 3, k), CC(i, 0, k) - CC(ic, 3, k)
                tr4, ti3 = CC(i, 2, k) + CC(ic, 1, k), CC(i, 2, k) - CC(ic, 1, k)
                tr3, ti4 = CC(i - 1, 2, k) + CC(ic - 1, 1, k), CC(i - 1, 2, k) - CC(ic - 1, 1, k)
                S(i - 1, k, 0, tr2 + tr3); cr3 = tr2 - tr3
                S(i, k, 0, ti2 + ti3); ci3 = ti2 - ti3
                cr4, cr2 = tr1 + tr4, tr1 - tr4
                ci2, ci4 = ti1 + ti4, ti1 - ti4
                for x, (ci, cr) in enumerate(((ci2, cr2), (ci3, cr3), (ci4, cr4))):
                    w = W(x, i); a, b = o.mulpm(w[0], w[1], ci, cr)
                    S(i, k, x + 1, a); S(i - 1, k, x + 1, b)
    return ch

T5 = (f(0.3090169943749474241022934171828191), f(0.9510565162951535721164393333793821),
      f(-0.8090169943749474241022934171828191), f(0.5877852522924731291687059546390728))
def rfftp5(o, fwd, l1, ido, R, rfct, cc):
    CC, S, ch = _rio(5, l1, ido, fwd, cc); W = rwa(R, rfct, l1); tr11, ti11, tr12, ti12 = T5
    F2 = lambda c, a, x, b, y: o.fma(b, y, o.fma(a, x, c))     # c + a*x + b*y
    if fwd:
        for k in range(l1):
            cr2, ci5 = CC(0, k, 4) + CC(0, k, 1), CC(0, k, 4) - CC(0, k, 1)
            cr3, ci4 = CC(0, k, 3) + CC(0, k, 2), CC(0, k, 3) - CC(0, k, 2)
            S(0, 0, k, CC(0, k, 0) + cr2 + cr3)
            S(ido - 1, 1, k, F2(CC(0, k, 0), tr11, cr2, tr12, cr3))
            S(0, 2, k, o.fma(ti11, ci5, ti12 * ci4))
            S(ido - 1, 3, k, F2(CC(0, k, 0), tr12, cr2, tr11, cr3))
            S(0, 4, k, o.fma(ti12, ci5, -(ti11 * ci4)))
        if ido == 1: return ch
        for k in range(l1):
            for i in range(2, ido, 2):
                ic = ido - i
                d = [o.mulpm(W(x, i)[0], W(x, i)[1], CC(i - 1, k, x + 1), CC(i, k, x + 1)) for x in range(4)]
                (dr2, di2), (dr3, di3), (dr4, di4), (dr5, di5) = d
                dr2, di2, dr5, di5 = dr2 + dr5, di2 + di5, di2 - di5, dr5 - dr2
                dr3, di3, dr4, di4 = dr3 + dr4, di3 + di4, di3 - di4, dr4 - dr3
                S(i - 1, 0, k, CC(i - 1, k, 0) + dr2 + dr3); S(i, 0, k, CC(i, k, 0) + di2 + di3)
                tr2 = F2(CC(i - 1, k, 0), tr11, dr2, tr12, dr3); ti2 = F2(CC(i, k, 0), tr11, di2, tr12, di3)
                tr3 = F2(CC(i - 1, k, 0), tr12, dr2, tr11, dr3); ti3 = F2(CC(i, k, 0), tr12, di2, tr11, di3)
                tr5 = o.fma(ti11, dr5, ti12 * dr4); ti5 = o.fma(ti11, di5, ti12 * di4)
                tr4 = o.fma(ti12, dr5, -(ti11 * dr4)); ti4 = o.fma(ti12, di5, -(ti11 * di4))
                S(i - 1, 2, k, tr2 + tr5); S(ic - 1, 1, k, tr2 - tr5)
                S(i, 2, k, ti5 + ti2); S(ic, 1, k, ti5 - ti2)
                S(i - 1, 4, k, tr3 + tr4); S(ic - 1, 3, k, tr3 - tr4)
                S(i, 4, k, ti4 + ti3); S(ic, 3, k, ti4 - ti3)
    else:
        for k in range(l1):
            ti5 = CC(0, 2, k) + CC(0, 2, k); ti4 = CC(0, 4, k) + CC(0, 4, k)
            tr2 = CC(ido - 1, 1, k) + CC(ido - 1, 1, k); tr3 = CC(ido - 1, 3, k) + CC(ido - 1, 3, k)
            S(0, k, 0, CC(0, 0, k) + tr2 + tr3)
            cr2 = F2(CC(0, 0, k), tr11, tr2, tr12, tr3); cr3 = F2(CC(0, 0, k), tr12, tr2, tr11, tr3)
            ci5, ci4 = o.mulpm(ti5, ti4, ti11, ti12)
            S(0, k, 4, cr2 + ci5); S(0, k, 1, cr2 - ci5)
            S(0, k, 3, cr3 + ci4); S(0, k, 2, cr3 - ci4)
        if ido == 1: return ch
        for k in range(l1):
            for i in range(2, ido, 2):
                ic = ido - i
                tr2, tr5 = CC(i - 1, 2, k) + CC(ic - 1, 1, k), CC(i - 1, 2, k) - CC(ic - 1, 1, k)
                ti5, ti2 = CC(i, 2, k) + CC(ic, 1, k), CC(i, 2, k) - CC(ic, 1, k)
                tr3, tr4 = CC(i - 1, 4, k) + CC(ic - 1, 3, k), CC(i - 1, 4, k) - CC(ic - 1, 3, k)
                ti4, ti3 = CC(i, 4, k) + CC(ic, 3, k), CC(i, 4, k) - CC(ic, 3, k)
                S(i - 1, k, 0, CC(i - 1, 0, k) + tr2 + tr3); S(i, k, 0, CC(i, 0, k) + ti2 + ti3)
                cr2 = F2(CC(i - 1, 0, k), tr11, tr2, tr12, tr3); ci2 = F2(CC(i, 0, k), tr11, ti2, tr12, ti3)
                cr3 = F2(CC(i - 1, 0, k), tr12, tr2, tr11, tr3); ci3 = F2(CC(i, 0, k), tr12, ti2, tr11, ti3)
                cr5, cr4 = o.mulpm(tr5, tr4, ti11, ti12); ci5, ci4 = o.mulpm(ti5, ti4, ti11, ti12)
                dr4, dr3 = cr3 + ci4, cr3 - ci4
                di3, di4 = ci3 + cr4, ci3 - cr4
                dr5, dr2 = cr2 + ci5, cr2 - ci5
                di2, di5 = ci2 + cr5, ci2 - cr5
                for x, (di, dr) in enumerate(((di2, dr2), (di3, dr3), (di4, dr4), (di5, dr5))):
                    w = W(x, i); a, b = o.mulpm(w[0], w[1], di, dr)
                    S(i, k, x + 1, a); S(i - 1, k, x + 1, b)
    return ch

# ---------------- plans ----------------
def rfactors(N):
    fs = []
    while N % 4 == 0: fs.append(4); N //= 4
    if N % 2 == 0:
        N //= 2; fs.append(2); fs[0], fs[-1] = fs[-1], fs[0]
    d = 3
    while d * d <= N:
        while N % d == 0: fs.append(d); N //= d
        d += 2
    if N > 1: fs.append(N)
    return fs
def cfactors(N):
    fs = []
    while N % 8 == 0: fs.append(8); N //= 8
    while N % 4 == 0: fs.append(4); N //= 4
    if N % 2 == 0:
        N //= 2; fs.append(2); fs[0], fs[-1] = fs[-1], fs[0]
    d = 3
    while d * d <= N:
        while N % d == 0: fs.append(d); N //= d
        d += 2
    if N > 1: fs.append(N)
    return fs

RP = {2: 'rfftp2', 3: 'rfftp3', 4: 'rfftp4', 5: 'rfftp5'}
CP = {3: 'cfftp3', 5: 'cfftp5', 8: 'cfftp8'}
def rpass(ip):
    if ip in RP: return globals()[RP[ip]]
    return lambda o, fwd, l1, ido, R, rfct, cc: rfftpg(o, fwd, l1, ido, ip, R, rfct, cc)
def cpass(ip):
    if ip in CP: return globals()[CP[ip]]
    return lambda o, fwd, l1, ido, R, rfct, cc: cfftpg(o, fwd, l1, ido, ip, R, rfct, cc)

def rfft_exec(o, x, fwd, fct=None):
    N = len(x); R = Roots(N); fs = rfactors(N)
    passes = []; l1 = 1
    for p in fs: passes.append((p, l1, N // (p * l1))); l1 *= p
    order = reversed(passes) if fwd else passes
    for (p, l1, ido) in order: x = rpass(p)(o, fwd, l1, ido, R, 1, x)
    if fct is not None: x = [v * fct for v in x]
    return x

def cfft_exec(o, x, fwd, fct=None):
    N = len(x); R = Roots(N); fs = cfactors(N)
    l1 = 1
    for p in fs:
        x = cpass(p)(o, fwd, l1, N // (p * l1), R, 1, x); l1 *= p
    if fct is not None: x = [(v[0] * fct, v[1] * fct) for v in x]
    return x

def rfft2(o, X):
    """X: float32 (..., H, W) -> complex64 (..., H, W//2+1): r2c on last axis, then c2c fwd on axis -2."""
    X = np.asarray(X, np.float32); H, W = X.shape[-2:]
    B = X.reshape(-1, W)                 # rows
    res = rfft_exec(o, [B[:, j].copy() for j in range(W)], True)
    nh = W // 2 + 1
    cols = [(res[0], np.zeros_like(res[0]))]
    i = 1
    while i < W - 1: cols.append((res[i], res[i + 1])); i += 2
    if i < W: cols.append((res[i], np.zeros_like(res[i])))
    Y = np.stack([c[0] for c in cols], -1) + 0j
    Yr = np.stack([c[0] for c in cols], -1).reshape(-1, H, nh); Yi = np.stack([c[1] for c in cols], -1).reshape(-1, H, nh)
    # c2c along H: batch over (lead, nh)
    xr = [Yr[:, h, :].reshape(-1) for h in range(H)]; xi = [Yi[:, h, :].reshape(-1) for h in range(H)]
    out = cfft_exec(o, list(zip(xr, xi)), True)
    Or = np.stack([v[0] for v in out], 0).reshape(H, -1, nh).transpose(1, 0, 2)
    Oi = np.stack([v[1] for v in out], 0).reshape(H, -1, nh).transpose(1, 0, 2)
    shp = X.shape[:-1] + (nh,)
    return Or.reshape(shp).astype(np.float32), Oi.reshape(shp).astype(np.float32)

def irfft2(o, Zr, Zi, W, fct):
    """c2c bwd on axis -2 (fct 1), then c2r on last axis with fct."""
    Zr = np.asarray(Zr, np.float32); Zi = np.asarray(Zi, np.float32); H, nh = Zr.shape[-2:]
    Ar = Zr.reshape(-1, H, nh); Ai = Zi.reshape(-1, H, nh)
    xr = [Ar[:, h, :].reshape(-1) for h in range(H)]; xi = [Ai[:, h, :].reshape(-1) for h in range(H)]
    out = cfft_exec(o, list(zip(xr, xi)), False)
    Br = np.stack([v[0] for v in out], 0).reshape(H, -1, nh).transpose(1, 0, 2).reshape(-1, nh)
    Bi = np.stack([v[1] for v in out], 0).reshape(H, -1, nh).transpose(1, 0, 2).reshape(-1, nh)
    d = [Br[:, 0].copy()]; i, ii = 1, 1
    while i < W - 1: d.append(Br[:, ii].copy()); d.append(Bi[:, ii].copy()); i += 2; ii += 1
    if i < W: d.append(Br[:, ii].copy())
    res = rfft_exec(o, d, False, fct)
    return np.stack(res, -1).reshape(Zr.shape[:-2] + (H, W)).astype(np.float32)

# ---------------- nd drivers with DUCC's line scheduling ----------------
# general_nd/r2c/c2r take lines (all axes but the transform axis, row-major) in SIMD bunches of VLEN;
# lines left over when fewer than VLEN remain go through the scalar path, where clang contracts a*b+c.
VLEN = 4   # NEON float32x4 (arm). x86 AVX2 would be 8 with a 4-lane tier: unmeasured.
import os
NTHREADS = int(os.environ.get('DUCC_NTHREADS', os.cpu_count()))   # XLA hands DUCC its intra-op pool size
def scalar_lines(nlines, size):
    """Lines DUCC runs on the scalar path: per thread share, the last (share % VLEN) lines.
    thread_count: 1 below 32768 elements (size of the iterated input array), else min(lines, NTHREADS)."""
    nsh = 1 if (NTHREADS == 1 or size < 32768) else max(1, min(nlines, NTHREADS))
    sel = np.zeros(nlines, bool); base, extra = divmod(nlines, nsh)
    for t in range(nsh):
        lo = t * base + min(t, extra); hi = lo + base + (1 if t < extra else 0)
        r = (hi - lo) % VLEN
        if r: sel[hi - r:hi] = True
    return sel
def _mix(run, nlines, size=0):
    a = run(Ops(0)); sel = scalar_lines(nlines, size)
    if not sel.any(): return a
    b = run(Ops(1))
    pick = lambda u, v: np.where(sel, v, u).astype(np.float32)
    if isinstance(a[0], tuple): return [(pick(u[0], v[0]), pick(u[1], v[1])) for u, v in zip(a, b)]
    return [pick(u, v) for u, v in zip(a, b)]

def rfft2_lines(X):
    X = np.asarray(X, np.float32); H, W = X.shape[-2:]; nh = W // 2 + 1
    B = X.reshape(-1, W)
    res = _mix(lambda o: rfft_exec(o, [B[:, j].copy() for j in range(W)], True), B.shape[0], X.size)
    cr = [res[0]] + [res[i] for i in range(1, W - 1, 2)] + ([res[W - 1]] if W % 2 == 0 else [])
    ci = [np.zeros_like(res[0])] + [res[i + 1] for i in range(1, W - 1, 2)] + ([np.zeros_like(res[0])] if W % 2 == 0 else [])
    Yr = np.stack(cr, -1).reshape(-1, H, nh); Yi = np.stack(ci, -1).reshape(-1, H, nh)
    nl = Yr.shape[0] * nh
    out = _mix(lambda o: cfft_exec(o, [(Yr[:, h, :].reshape(-1), Yi[:, h, :].reshape(-1)) for h in range(H)], True), nl, Yr.size)
    Or = np.stack([v[0] for v in out], 0).reshape(H, -1, nh).transpose(1, 0, 2)
    Oi = np.stack([v[1] for v in out], 0).reshape(H, -1, nh).transpose(1, 0, 2)
    shp = X.shape[:-1] + (nh,)
    return Or.reshape(shp), Oi.reshape(shp)

def irfft2_lines(Zr, Zi, W, fct):
    Zr = np.asarray(Zr, np.float32); Zi = np.asarray(Zi, np.float32); H, nh = Zr.shape[-2:]
    Ar = Zr.reshape(-1, H, nh); Ai = Zi.reshape(-1, H, nh); nl = Ar.shape[0] * nh
    out = _mix(lambda o: cfft_exec(o, [(Ar[:, h, :].reshape(-1), Ai[:, h, :].reshape(-1)) for h in range(H)], False), nl, Ar.size)
    Br = np.stack([v[0] for v in out], 0).reshape(H, -1, nh).transpose(1, 0, 2).reshape(-1, nh)
    Bi = np.stack([v[1] for v in out], 0).reshape(H, -1, nh).transpose(1, 0, 2).reshape(-1, nh)
    d = [Br[:, 0].copy()]; i, ii = 1, 1
    while i < W - 1: d.append(Br[:, ii].copy()); d.append(Bi[:, ii].copy()); i += 2; ii += 1
    if i < W: d.append(Br[:, ii].copy())
    res = _mix(lambda o: rfft_exec(o, d, False, fct), Br.shape[0], Zr.size)
    return np.stack(res, -1).reshape(Zr.shape[:-2] + (H, W)).astype(np.float32)

# ---------------- generic odd passes (ip >= 5, used for 17) ----------------
def cfftpg(o, fwd, l1, ido, ip, R, rfct, cc):
    ipph = (ip + 1) // 2; idl1 = ido * l1
    wa = lambda j, i: R[rfct * j * l1 * i]
    cs = [R[rfct * ido * l1 * i] for i in range(ip)]
    cj = (lambda z: (z[0], -z[1])) if fwd else (lambda z: z)
    CC = lambda a, b, c: cc[a + ido * (b + ip * c)]
    ch = [None] * (ip * idl1)
    def SCH(a, b, c, v): ch[a + ido * (b + l1 * c)] = v
    CH = lambda a, b, c: ch[a + ido * (b + l1 * c)]
    for k in range(l1):
        for i in range(ido): SCH(i, k, 0, CC(i, 0, k))
    for j in range(1, ipph):
        jc = ip - j
        for k in range(l1):
            for i in range(ido):
                SCH(i, k, j, cadd(CC(i, j, k), CC(i, jc, k))); SCH(i, k, jc, csub(CC(i, j, k), CC(i, jc, k)))
    cx = [None] * (ip * idl1)
    CH2 = lambda a, b: ch[a + idl1 * b]
    for k in range(l1):
        for i in range(ido):
            t = CH(i, k, 0)
            for j in range(1, ipph): t = cadd(t, CH(i, k, j))
            cx[i + ido * k] = t
    for l in range(1, ipph):
        lc = ip - l
        wal = cj(cs[l]); wal2 = cj(cs[2 * l])
        for ik in range(idl1):
            c0, c1, c2 = CH2(ik, 0), CH2(ik, 1), CH2(ik, 2); cm1, cm2 = CH2(ik, ip - 1), CH2(ik, ip - 2)
            cx[ik + idl1 * l] = [o.fma(wal2[0], c2[0], o.fma(wal[0], c1[0], c0[0])),
                                 o.fma(wal2[0], c2[1], o.fma(wal[0], c1[1], c0[1]))]
            cx[ik + idl1 * lc] = [o.fma(-wal[1], cm1[1], -(wal2[1] * cm2[1])),
                                  o.fma(wal[1], cm1[0], wal2[1] * cm2[0])]
        iwal = 2 * l; j = 3; jc = ip - 3
        while j < ipph - 1:
            iwal += l
            if iwal > ip: iwal -= ip
            x1 = cj(cs[iwal]); iwal += l
            if iwal > ip: iwal -= ip
            x2 = cj(cs[iwal])
            for ik in range(idl1):
                A = cx[ik + idl1 * l]; Bc = cx[ik + idl1 * lc]
                hj, hj1, hc, hc1 = CH2(ik, j), CH2(ik, j + 1), CH2(ik, jc), CH2(ik, jc - 1)
                A[0] = A[0] + o.fma(hj[0], x1[0], hj1[0] * x2[0]); A[1] = A[1] + o.fma(hj[1], x1[0], hj1[1] * x2[0])
                Bc[0] = Bc[0] - o.fma(hc[1], x1[1], hc1[1] * x2[1]); Bc[1] = Bc[1] + o.fma(hc[0], x1[1], hc1[0] * x2[1])
            j += 2; jc -= 2
        while j < ipph:
            iwal += l
            if iwal > ip: iwal -= ip
            x1 = cj(cs[iwal])
            for ik in range(idl1):
                A = cx[ik + idl1 * l]; Bc = cx[ik + idl1 * lc]
                A[0] = o.fma(CH2(ik, j)[0], x1[0], A[0]); A[1] = o.fma(CH2(ik, j)[1], x1[0], A[1])
                Bc[0] = o.fma(-CH2(ik, jc)[1], x1[1], Bc[0]); Bc[1] = o.fma(CH2(ik, jc)[0], x1[1], Bc[1])
            j += 1; jc -= 1
    cx = [tuple(v) for v in cx]
    for j in range(1, ipph):
        jc = ip - j
        for k in range(l1):
            for i in range(ido):
                a = j * idl1 + i + ido * k; b = jc * idl1 + i + ido * k
                x1, x2 = cadd(cx[a], cx[b]), csub(cx[a], cx[b])
                if i == 0: cx[a], cx[b] = x1, x2
                else: cx[a] = o.smul(fwd, x1, wa(j, i)); cx[b] = o.smul(fwd, x2, wa(jc, i))
    return cx

def rfftpg(o, fwd, l1, ido, ip, R, rfct, cc):
    ipph = (ip + 1) // 2; idl1 = ido * l1; N = ip * l1 * ido
    wa = [None] * ((ip - 1) * (ido - 1))
    for j in range(1, ip):
        for i in range(1, (ido - 1) // 2 + 1):
            v = R[rfct * j * l1 * i]; wa[(j - 1) * (ido - 1) + 2 * i - 2] = v[0]; wa[(j - 1) * (ido - 1) + 2 * i - 1] = v[1]
    cs = [f(1), f(0)] + [None] * (2 * ip - 2)
    i, ic = 2, 2 * ip - 2
    while i <= ic:
        v = R[i // 2 * rfct * (N // ip)]; cs[i] = v[0]; cs[i + 1] = v[1]; cs[ic] = v[0]; cs[ic + 1] = -v[1]; i += 2; ic -= 2
    cc = list(cc); ch = [None] * N
    I3 = lambda a, b, c: a + ido * (b + l1 * c)       # C1 / CH layout
    IP = lambda a, b, c: a + ido * (b + ip * c)       # CC layout
    def accum(dst, src, l, lc, wrap_ge):
        for ik in range(idl1):
            dst[ik + idl1 * l] = o.fma(cs[4 * l], src[ik + idl1 * 2], o.fma(cs[2 * l], src[ik + idl1 * 1], src[ik]))
            dst[ik + idl1 * lc] = o.fma(cs[2 * l + 1], src[ik + idl1 * (ip - 1)], cs[4 * l + 1] * src[ik + idl1 * (ip - 2)])
        iang = 2 * l; j = 3; jc = ip - 3
        def nxt(iang):
            iang += l
            if (iang >= ip) if wrap_ge else (iang > ip): iang -= ip
            return iang
        while j < ipph - 3:
            a = []
            for _ in range(4): iang = nxt(iang); a.append((cs[2 * iang], cs[2 * iang + 1]))
            for ik in range(idl1):
                s = o.fma(a[3][0], src[ik + idl1 * (j + 3)], o.fma(a[2][0], src[ik + idl1 * (j + 2)], o.fma(a[0][0], src[ik + idl1 * j], a[1][0] * src[ik + idl1 * (j + 1)])))
                dst[ik + idl1 * l] = dst[ik + idl1 * l] + s
                s = o.fma(a[3][1], src[ik + idl1 * (jc - 3)], o.fma(a[2][1], src[ik + idl1 * (jc - 2)], o.fma(a[0][1], src[ik + idl1 * jc], a[1][1] * src[ik + idl1 * (jc - 1)])))
                dst[ik + idl1 * lc] = dst[ik + idl1 * lc] + s
            j += 4; jc -= 4
        while j < ipph - 1:
            a = []
            for _ in range(2): iang = nxt(iang); a.append((cs[2 * iang], cs[2 * iang + 1]))
            for ik in range(idl1):
                dst[ik + idl1 * l] = dst[ik + idl1 * l] + o.fma(a[0][0], src[ik + idl1 * j], a[1][0] * src[ik + idl1 * (j + 1)])
                dst[ik + idl1 * lc] = dst[ik + idl1 * lc] + o.fma(a[0][1], src[ik + idl1 * jc], a[1][1] * src[ik + idl1 * (jc - 1)])
            j += 2; jc -= 2
        while j < ipph:
            iang = nxt(iang); ar, ai = cs[2 * iang], cs[2 * iang + 1]
            for ik in range(idl1):
                dst[ik + idl1 * l] = o.fma(ar, src[ik + idl1 * j], dst[ik + idl1 * l])
                dst[ik + idl1 * lc] = o.fma(ai, src[ik + idl1 * jc], dst[ik + idl1 * lc])
            j += 1; jc -= 1
    if fwd:
        if ido > 1:
            for j in range(1, ipph):
                jc = ip - j; is_, is2 = (j - 1) * (ido - 1), (jc - 1) * (ido - 1)
                for k in range(l1):
                    idij, idij2 = is_, is2
                    for i in range(1, ido - 1, 2):
                        t1, t2, t3, t4 = cc[I3(i, k, j)], cc[I3(i + 1, k, j)], cc[I3(i, k, jc)], cc[I3(i + 1, k, jc)]
                        x1 = o.fma(wa[idij], t1, wa[idij + 1] * t2); x2 = o.fma(wa[idij], t2, -(wa[idij + 1] * t1))
                        x3 = o.fma(wa[idij2], t3, wa[idij2 + 1] * t4); x4 = o.fma(wa[idij2], t4, -(wa[idij2 + 1] * t3))
                        cc[I3(i, k, j)], cc[I3(i + 1, k, jc)] = x3 + x1, x3 - x1
                        cc[I3(i + 1, k, j)], cc[I3(i, k, jc)] = x2 + x4, x2 - x4
                        idij += 2; idij2 += 2
        for j in range(1, ipph):
            jc = ip - j
            for k in range(l1):
                a, b = cc[I3(0, k, jc)], cc[I3(0, k, j)]
                cc[I3(0, k, jc)], cc[I3(0, k, j)] = a - b, a + b
        for l in range(1, ipph): accum(ch, cc, l, ip - l, True)
        for ik in range(idl1):
            s = cc[ik]
            for j in range(1, ipph): s = s + cc[ik + idl1 * j]
            ch[ik] = s
        out = list(cc)
        for k in range(l1):
            for i in range(ido): out[IP(i, 0, k)] = ch[I3(i, k, 0)]
        for j in range(1, ipph):
            jc = ip - j; j2 = 2 * j - 1
            for k in range(l1):
                out[IP(ido - 1, j2, k)] = ch[I3(0, k, j)]; out[IP(0, j2 + 1, k)] = ch[I3(0, k, jc)]
        if ido == 1: return out
        for j in range(1, ipph):
            jc = ip - j; j2 = 2 * j - 1
            for k in range(l1):
                i = 1; ic = ido - 3
                while i <= ido - 2:
                    out[IP(i, j2 + 1, k)] = ch[I3(i, k, j)] + ch[I3(i, k, jc)]
                    out[IP(ic, j2, k)] = ch[I3(i, k, j)] - ch[I3(i, k, jc)]
                    out[IP(i + 1, j2 + 1, k)] = ch[I3(i + 1, k, j)] + ch[I3(i + 1, k, jc)]
                    out[IP(ic + 1, j2, k)] = ch[I3(i + 1, k, jc)] - ch[I3(i + 1, k, j)]
                    i += 2; ic -= 2
        return out
    else:
        for k in range(l1):
            for i in range(ido): ch[I3(i, k, 0)] = cc[IP(i, 0, k)]
        for j in range(1, ipph):
            jc = ip - j; j2 = 2 * j - 1
            for k in range(l1):
                ch[I3(0, k, j)] = f(2) * cc[IP(ido - 1, j2, k)]; ch[I3(0, k, jc)] = f(2) * cc[IP(0, j2 + 1, k)]
        if ido != 1:
            for j in range(1, ipph):
                jc = ip - j; j2 = 2 * j - 1
                for k in range(l1):
                    i = 1; ic = ido - 3
                    while i <= ido - 2:
                        ch[I3(i, k, j)] = cc[IP(i, j2 + 1, k)] + cc[IP(ic, j2, k)]
                        ch[I3(i, k, jc)] = cc[IP(i, j2 + 1, k)] - cc[IP(ic, j2, k)]
                        ch[I3(i + 1, k, j)] = cc[IP(i + 1, j2 + 1, k)] - cc[IP(ic + 1, j2, k)]
                        ch[I3(i + 1, k, jc)] = cc[IP(i + 1, j2 + 1, k)] + cc[IP(ic + 1, j2, k)]
                        i += 2; ic -= 2
        c2 = [None] * N
        for l in range(1, ipph): accum(c2, ch, l, ip - l, False)
        for j in range(1, ipph):
            for ik in range(idl1): ch[ik] = ch[ik] + ch[ik + idl1 * j]
        for j in range(1, ipph):
            jc = ip - j
            for k in range(l1):
                a, b = c2[I3(0, k, j)], c2[I3(0, k, jc)]
                ch[I3(0, k, jc)], ch[I3(0, k, j)] = a + b, a - b
        if ido == 1: return ch
        for j in range(1, ipph):
            jc = ip - j
            for k in range(l1):
                for i in range(1, ido - 1, 2):
                    ch[I3(i, k, j)] = c2[I3(i, k, j)] - c2[I3(i + 1, k, jc)]
                    ch[I3(i, k, jc)] = c2[I3(i, k, j)] + c2[I3(i + 1, k, jc)]
                    ch[I3(i + 1, k, j)] = c2[I3(i + 1, k, j)] + c2[I3(i, k, jc)]
                    ch[I3(i + 1, k, jc)] = c2[I3(i + 1, k, j)] - c2[I3(i, k, jc)]
        for j in range(1, ip):
            is_ = (j - 1) * (ido - 1)
            for k in range(l1):
                idij = is_
                for i in range(1, ido - 1, 2):
                    t1, t2 = ch[I3(i, k, j)], ch[I3(i + 1, k, j)]
                    ch[I3(i, k, j)] = o.fma(wa[idij], t1, -(wa[idij + 1] * t2))
                    ch[I3(i + 1, k, j)] = o.fma(wa[idij], t2, wa[idij + 1] * t1)
                    idij += 2
        return ch
