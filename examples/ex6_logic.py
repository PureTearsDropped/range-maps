# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""例 6: 観察 + 証明で、可能性の空間がどこまで閉じるか。
原子: 反証型 A（∀: 反例を見たら偽が確定）・確証型 B（∃: 例を見たら真が確定）。
証明: A に反例がないことの証明書（A の真を確定 = 観察では届かない開いた端）・B に例がないことの証明書（B の偽を確定）。
本当にそうである原子について、割合 q で証明書が手に入る。式が確定 = まだの原子をどう決めても答えが同じ。"""
import os, sys, itertools, random, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import range_maps as rm
from collections import defaultdict
rng = random.Random(0); L = 12; KIND = ['R', 'R', 'V', 'V']; NM = ['A1', 'A2', 'B1', 'B2']
def gen(d):
    if d == 0 or rng.random() < 0.3: return ('atom', rng.randrange(4))
    op = rng.choice(['not', 'and', 'or', 'imp', 'iff'])
    return ('not', gen(d - 1)) if op == 'not' else (op, gen(d - 1), gen(d - 1))
def show(f):
    if f[0] == 'atom': return NM[f[1]]
    if f[0] == 'not': return '¬' + show(f[1])
    return '(' + show(f[1]) + {'and': ' ∧ ', 'or': ' ∨ ', 'imp': ' ⇒ ', 'iff': ' ⇔ '}[f[0]] + show(f[2]) + ')'
def ev(f, a):
    if f[0] == 'atom': return a[f[1]]
    if f[0] == 'not': return not ev(f[1], a)
    x, y = ev(f[1], a), ev(f[2], a); return {'and': x and y, 'or': x or y, 'imp': (not x) or y, 'iff': x == y}[f[0]]
def ty(f, T):
    if f[0] == 'atom': return T[f[1]]
    if f[0] == 'not': return ~ty(f[1], T)
    x, y = ty(f[1], T), ty(f[2], T)
    if f[0] == 'iff': return rm.implies(x, y) & rm.implies(y, x)
    return x & y if f[0] == 'and' else (x | y if f[0] == 'or' else rm.implies(x, y))
def settled(f, known):
    free = [i for i, v in enumerate(known) if v is None]; vals = set()
    for bits in itertools.product([False, True], repeat=len(free)):
        a = list(known)
        for i, b in zip(free, bits): a[i] = b
        vals.add(ev(f, a))
        if len(vals) > 1: return None
    return vals.pop()
def has_iff(f): return f[0] == 'iff' or (f[0] != 'atom' and any(has_iff(g) for g in f[1:]))
forms = {}
for _ in range(4000):
    f = gen(3); forms[show(f)] = f
for a, b in itertools.product(range(4), repeat=2):                                    # 原子どうしの ⇔ も全部
    if a != b: f = ('iff', ('atom', a), ('atom', b)); forms[show(f)] = f
def cls(f):
    try: v = ty(f, [rm.Refutable(np.zeros(1)) if k == 'R' else rm.Verifiable(np.zeros(1)) for k in KIND]); return '反証型' if v.kind == 'Refutable' else '確証型'
    except TypeError: return '⇔ を含む（型の誤り）' if has_iff(f) else '型の誤り（⇔ なし）'
C = {n: cls(f) for n, f in forms.items()}
N = 300; base = []
for _ in range(N):
    pos = [rng.randrange(L) if rng.random() < 0.5 else None for _ in range(4)]
    truth = [(p is None) if KIND[i] == 'R' else (p is not None) for i, p in enumerate(pos)]
    u = [rng.random() for _ in range(4)]
    base.append((pos, truth, u))
print(f'式 {len(forms)}: ' + ', '.join(f'{k} {v}' for k, v in sorted(defaultdict(int, {c: sum(1 for x in C.values() if x == c) for c in set(C.values())}).items())))
print(f'列 {N} 本 × 長さ {L}。数字 = 最後に本当の答えが確定した割合（本当に真 / 本当に偽）')
for q in (0.0, 0.5, 1.0):
    acc = defaultdict(lambda: [0, 0, 0, 0])
    for n, f in forms.items():
        for pos, truth, u in base:
            known = []
            for i, p in enumerate(pos):
                if p is not None: known.append(KIND[i] == 'V')                         # 観察: 反例・例を見た
                elif u[i] < q: known.append(KIND[i] == 'R')                           # 証明: A に反例なし → 真・B に例なし → 偽
                else: known.append(None)
            actual = ev(f, truth); s = settled(f, known); a = acc[C[n]]
            a[0 if actual else 2] += 1; a[1 if actual else 3] += int(s is actual)
            assert s is None or s == actual
    print(f'  証明書の割合 q = {q}:')
    for c in ('反証型', '確証型', '型の誤り（⇔ なし）', '⇔ を含む（型の誤り）'):
        t, ts, fl, fs = acc[c]
        print(f'    {c:16s} 真 {ts / max(t, 1):6.1%}  偽 {fs / max(fl, 1):6.1%}')
print('原子どうしの ⇔（q = 0 / 1）:')
for n in ['(A1 ⇔ A2)', '(B1 ⇔ B2)', '(A1 ⇔ B1)']:
    f = forms[n]; row = []
    for q in (0.0, 1.0):
        st = [0, 0, 0, 0]
        for pos, truth, u in base:
            known = [(KIND[i] == 'V') if p is not None else ((KIND[i] == 'R') if u[i] < q else None) for i, p in enumerate(pos)]
            actual = ev(f, truth); s = settled(f, known); st[0 if actual else 2] += 1; st[1 if actual else 3] += int(s is actual)
        row.append(f'q={q}: 真 {st[1] / max(st[0], 1):.0%} 偽 {st[3] / max(st[2], 1):.0%}')
    print(f'  {n}: ' + ' | '.join(row))
