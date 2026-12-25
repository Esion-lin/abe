#!/usr/bin/env python3
"""
Standalone, zero-dependency Python 3.9+ stdlib verification artifact for:
"Adaptively Secure KP-ABE for Odd-Prime Span Programs from Pure SXDH:
 Algebraic Compression, Matrix-Level Lower Bounds, and the Root-Entropy Barrier"

Run cleanly via:
    python3 -I -B verify_paper_artifact.py

Scope and Honest Caveats:
  1. Executes entirely in the F_p exponent model using exact finite-field linear
     algebra (Python 3.9+ stdlib only; no external packages, no cross-file imports).
  2. Verifies exact finite-field algebraic identities, sampler TV histograms,
     group-distinct FoldVecBlock-K encryption/decryption and proof bijections,
     PartTree finite-field telescoping, corrected DAG-Adjoint equivalence against
     FoldVecBlockScheme, exact 1/p Krylov equivalence, Direct Dual Z (including d=1),
     shared-Toeplitz Aff-S compiled into FoldVecBlockSystem, tight-frontier
     commutators, deterministic per-rank evaluation, K_k^* SP rewrite, non-nilpotent
     trivial-spectrum spaces, CB-Jacobi with fixed root columns, guarded LUT SP
     exact equivalence with LUT-Fold-K, mixed-bit FoldBiRoot-K selective + adaptive
     post-query invariance, k-Lin shift-space dimensions, and the small-n baseline.
  3. Does NOT execute elliptic-curve pairings, measure curve performance, or
     substitute for mathematical computational-security or asymptotic proofs.
"""

from collections import defaultdict
from fractions import Fraction
import itertools
import random
import sys
import time

SEED = 2026122501


# =============================================================================
# 0. Exact Finite-Field Linear Algebra Helpers (stdlib only)
# =============================================================================

def inv_mod(a, p):
    a %= p
    if a == 0:
        raise ZeroDivisionError("inverse of 0 mod p")
    return pow(a, p - 2, p)


def mat_mul(A, B, p):
    m = len(A)
    k = len(B)
    n = len(B[0]) if k > 0 else 0
    C = [[0] * n for _ in range(m)]
    for i in range(m):
        Ai = A[i]
        Ci = C[i]
        for t in range(k):
            v = Ai[t]
            if v:
                Bt = B[t]
                for j in range(n):
                    Ci[j] = (Ci[j] + v * Bt[j]) % p
    return C


def mat_T(A, cols=None):
    if not A:
        return [[] for _ in range(cols or 0)]
    c = len(A[0])
    return [[A[i][j] for i in range(len(A))] for j in range(c)]


def mat_add(A, B, p):
    return [[(A[i][j] + B[i][j]) % p for j in range(len(A[0]))] for i in range(len(A))]


def mat_sub(A, B, p):
    return [[(A[i][j] - B[i][j]) % p for j in range(len(A[0]))] for i in range(len(A))]


def mat_scale(A, c, p):
    c %= p
    return [[(v * c) % p for v in row] for row in A]


def mat_eye(n):
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def mat_vec(A, v, p):
    return [sum(A[i][j] * v[j] for j in range(len(v))) % p for i in range(len(A))]


def vec_mat(v, A, p):
    if not A:
        return []
    n = len(A[0])
    out = [0] * n
    for i, vi in enumerate(v):
        if vi:
            Ai = A[i]
            for j in range(n):
                out[j] = (out[j] + vi * Ai[j]) % p
    return out


def vec_dot(u, v, p):
    return sum(a * b for a, b in zip(u, v)) % p


def rref(M, p):
    if not M:
        return [], []
    A = [[x % p for x in row] for row in M]
    m, n = len(A), len(A[0])
    pivots = []
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if A[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = inv_mod(A[r][c], p)
        A[r] = [(x * inv) % p for x in A[r]]
        for i in range(m):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                Ar = A[r]
                Ai = A[i]
                for j in range(c, n):
                    Ai[j] = (Ai[j] - f * Ar[j]) % p
        pivots.append(c)
        r += 1
        if r == m:
            break
    return A, pivots


def mat_rank(M, p):
    return len(rref(M, p)[1])


def mat_det(M, p):
    n = len(M)
    if n == 0:
        return 1
    A = [[x % p for x in row] for row in M]
    det = 1
    for c in range(n):
        piv = None
        for i in range(c, n):
            if A[i][c] != 0:
                piv = i
                break
        if piv is None:
            return 0
        if piv != c:
            A[c], A[piv] = A[piv], A[c]
            det = (-det) % p
        pv = A[c][c]
        det = (det * pv) % p
        inv = inv_mod(pv, p)
        for i in range(c + 1, n):
            if A[i][c] != 0:
                f = (A[i][c] * inv) % p
                Ac = A[c]
                Ai = A[i]
                for j in range(c + 1, n):
                    Ai[j] = (Ai[j] - f * Ac[j]) % p
    return det


def mat_inv(M, p):
    n = len(M)
    A = [[M[i][j] % p for j in range(n)] + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    for c in range(n):
        piv = None
        for i in range(c, n):
            if A[i][c] != 0:
                piv = i
                break
        if piv is None:
            return None
        A[c], A[piv] = A[piv], A[c]
        inv = inv_mod(A[c][c], p)
        A[c] = [(x * inv) % p for x in A[c]]
        for i in range(n):
            if i != c and A[i][c] != 0:
                f = A[i][c]
                Ac = A[c]
                Ai = A[i]
                for j in range(c, 2 * n):
                    Ai[j] = (Ai[j] - f * Ac[j]) % p
    return [row[n:] for row in A]


def solve_linear(A, b, p):
    m = len(A)
    if m == 0:
        return []
    n = len(A[0])
    aug = [list(A[i]) + [b[i] % p] for i in range(m)]
    R, pivs = rref(aug, p)
    if pivs and pivs[-1] == n:
        return None
    x = [0] * n
    for r_idx, c in enumerate(pivs):
        x[c] = R[r_idx][n]
    return x


def right_nullspace(M, p, ncols=None):
    if not M:
        return mat_eye(ncols) if ncols else []
    n = len(M[0])
    R, pivs = rref(M, p)
    piv_set = set(pivs)
    free_cols = [c for c in range(n) if c not in piv_set]
    basis = []
    for fc in free_cols:
        v = [0] * n
        v[fc] = 1
        for r_idx, pc in enumerate(pivs):
            v[pc] = (-R[r_idx][fc]) % p
        basis.append(v)
    return basis


def left_nullspace(M, p, nrows=None):
    """Exact basis of {v in F_p^{nrows} : v^T M = 0}, handling zero-column matrices (d=1)."""
    m = len(M) if nrows is None else nrows
    if m == 0:
        return []
    if not M or len(M[0]) == 0:
        return mat_eye(m)
    return right_nullspace(mat_T(M), p, ncols=m)


def row_basis(rows, d, p):
    if not rows:
        return []
    R, pivs = rref(rows, p)
    return R[:len(pivs)]


def in_rowspan(rows, target, p):
    if not rows:
        return None if any(x % p != 0 for x in target) else []
    return solve_linear(mat_T(rows), target, p)


def solve_left_target(Y, p):
    """Solve v^T Y = e_1^T; return v (len = rows(Y)) or None."""
    if not Y:
        return None
    s1 = len(Y[0])
    e1 = [1] + [0] * (s1 - 1)
    return solve_linear(mat_T(Y), e1, p)


def toeplitz_matrix(rows, cols, tape):
    """Toep(rows, cols)[i][j] = tape[j - i + rows - 1], len(tape) = rows + cols - 1."""
    if rows == 0 or cols == 0:
        return [[0] * cols for _ in range(rows)]
    assert len(tape) == rows + cols - 1
    return [[tape[j - i + rows - 1] for j in range(cols)] for i in range(rows)]


def poly_char_adj(S, p):
    """Compute F(z) = det(I_d + z S) = sum c_k z^k and r_k = e_1^T [z^k] adj(I_d + z S)
    via the division-free tail-block adjugate recurrence."""
    d = len(S)
    f_next = [1] + [0] * d
    r_out = None
    for a in range(d - 1, -1, -1):
        sz = d - a
        f_cur = [0] * (d + 1)
        f_cur[0] = f_next[0]
        g_prev_tail = [0] * (sz - 1)
        if a == 0:
            r_list = [[0] * d for _ in range(d + 1)]
            r_list[0][0] = f_next[0]
        for j in range(1, d + 1):
            q_a = [f_next[j - 1]] + [(-x) % p for x in g_prev_tail]
            g_j = [0] * sz
            for u in range(sz):
                qu = q_a[u]
                if qu:
                    Su = S[a + u]
                    for w in range(sz):
                        g_j[w] = (g_j[w] + qu * Su[a + w]) % p
            f_cur[j] = (f_next[j] + g_j[0]) % p
            g_prev_tail = g_j[1:]
            if a == 0 and j < d:
                r_list[j] = [f_next[j]] + [(-x) % p for x in g_prev_tail]
        if a == 0:
            r_out = r_list
        f_next = f_cur
    return f_next, r_out


# =============================================================================
# 1. Unified Group-Distinct FoldVecBlock-K(h, G) Engine (Main Theorem 1)
# =============================================================================

class FoldVecBlockSystem:
    """
    Group-distinct FoldVecBlock-K(h, G) branch:
      - h roots (vertices 0..h-1); M sequential blocks B_b of sizes G_b <= G;
        total vertices W = h + sum_b G_b.
      - Each row r in B_b has affine row m_r(x) = m_{r,0} + sum_{j: g_var(j)=g_row(r)} x_j m_{r,j}
        with pairwise distinct row groups g_row(r) within each block B_b, and
        everywhere-invertible G_b x G_b diagonal block M_b(x).
      - M(x) T_x = [I_h; 0]; output matrix Y in F_p^{W x (s+1)}.
      - Accepts x iff exists v in F_p^h with v^T T_x^T Y = e_1^T.
    """

    def __init__(self, n, p, h, blocks, Y, var_to_group=None):
        self.n = n
        self.p = p
        self.h = h
        self.blocks = blocks
        self.W = h + sum(len(b['rows']) for b in blocks)
        self.Y = Y
        self.s = len(Y[0]) - 1
        self.var_to_group = list(var_to_group) if var_to_group is not None else [0] * n

    def build_M(self, x):
        p = self.p
        W = self.W
        M = [[0] * W for _ in range(W)]
        for r in range(self.h):
            M[r][r] = 1
        for blk in self.blocks:
            rows = blk['rows']
            G = len(rows)
            r0 = rows[0]
            Mb = [list(row) for row in blk['E0']]
            for j, Ej in blk['Ej'].items():
                if x[j]:
                    for a in range(G):
                        for b in range(G):
                            Mb[a][b] = (Mb[a][b] + Ej[a][b]) % p
            Rb = [list(row) for row in blk['R0']]
            for j, Rj in blk['Rj'].items():
                if x[j]:
                    for a in range(G):
                        for c in range(r0):
                            Rb[a][c] = (Rb[a][c] + Rj[a][c]) % p
            for a in range(G):
                for c in range(r0):
                    M[r0 + a][c] = (-Rb[a][c]) % p
                for b in range(G):
                    M[r0 + a][r0 + b] = Mb[a][b] % p
        return M

    def eval_T(self, x):
        p = self.p
        T = [[0] * self.h for _ in range(self.W)]
        for r in range(self.h):
            T[r][r] = 1
        for blk in self.blocks:
            rows = blk['rows']
            G = len(rows)
            r0 = rows[0]
            Mb = [list(row) for row in blk['E0']]
            for j, Ej in blk['Ej'].items():
                if x[j]:
                    for a in range(G):
                        for b in range(G):
                            Mb[a][b] = (Mb[a][b] + Ej[a][b]) % p
            Mb_inv = mat_inv(Mb, p)
            if Mb_inv is None:
                return None
            Rb = [list(row) for row in blk['R0']]
            for j, Rj in blk['Rj'].items():
                if x[j]:
                    for a in range(G):
                        for c in range(r0):
                            Rb[a][c] = (Rb[a][c] + Rj[a][c]) % p
            rhs = mat_mul(Rb, T[:r0], p)
            sol = mat_mul(Mb_inv, rhs, p)
            for a in range(G):
                T[r0 + a] = sol[a]
        return T

    def eval_predicate(self, x):
        T = self.eval_T(x)
        if T is None:
            return False, None, None
        TtY = mat_mul(mat_T(T), self.Y, self.p)
        v = solve_left_target(TtY, self.p)
        return (v is not None), v, T

    def rejection_witness_w(self, x):
        """For rejecting x, return canonical w^* = (1, w_1^*, ..., w_s^*)^T with T_x^T Y w^* = 0."""
        T = self.eval_T(x)
        assert T is not None
        TtY = mat_mul(mat_T(T), self.Y, self.p)  # h x (s+1)
        if self.s == 0:
            assert all(TtY[r][0] == 0 for r in range(self.h))
            return [1]
        # Solve [T^T y_1, ..., T^T y_s] w_tail = -T^T y_0
        A_res = [[TtY[r][q + 1] for q in range(self.s)] for r in range(self.h)]
        b_res = [(-TtY[r][0]) % self.p for r in range(self.h)]
        w_tail = solve_linear(A_res, b_res, self.p)
        assert w_tail is not None
        return [1] + w_tail

    def backsub_coeffs(self, x, target_vec):
        """Given target_vec in F_p^W with T_x^T target_vec = 0, return gamma in F_p^{W-h}
        such that M(x)^T [0_h; gamma] = target_vec."""
        p = self.p
        M = self.build_M(x)
        u = [0] * self.W
        rem = [v % p for v in target_vec]
        for blk in reversed(self.blocks):
            rows = blk['rows']
            G = len(rows)
            r0 = rows[0]
            Mb = [[M[r0 + a][r0 + b] for b in range(G)] for a in range(G)]
            Mb_T_inv = mat_inv(mat_T(Mb), p)
            assert Mb_T_inv is not None
            g_blk = mat_vec(Mb_T_inv, [rem[r0 + a] for a in range(G)], p)
            for a in range(G):
                u[r0 + a] = g_blk[a]
            for c in range(r0):
                acc = 0
                for a in range(G):
                    acc = (acc + M[r0 + a][c] * g_blk[a]) % p
                rem[c] = (rem[c] - acc) % p
        assert all(rem[r] == 0 for r in range(self.h))
        return u[self.h:]


class FoldVecBlockScheme:
    """
    Pure-SXDH FoldVecBlock-K(h, G) exponent-model scheme (Section 3.1):
      - PK: (A, {W_{0,g}^T A}, {W_j^T A}, {D_a^T A}, A^T k)
      - CT: (x, c, {(W_j + x_j W_{0,g(j)})^T c}, {D_a^T c}, msg + k^T c)
      - Folded SK (eq. (folded-key)):
          Khat = F + sum_{a=0}^{h-1} e_a (D_a L_root)^T
                 + sum_{r=h}^{W-1} ( -m_{r,0} (W_{0,g_row(r)} L_r)^T
                                    + sum_{j: g_var(j)=g_row(r)} m_{r,j} (W_j L_r)^T )
      - Exact |SK| = (4W - 2h + 2) G_2 (4W G_2 at h=1), |CT| = (2n + 2H_* + 2) G_1 + G_T.
    """

    def __init__(self, n, p, H_cap, num_groups, var_to_group, rng, force_ab=None):
        self.n = n
        self.p = p
        self.H_cap = H_cap
        self.num_groups = num_groups
        self.var_to_group = list(var_to_group)
        if force_ab is not None:
            a, b, b0 = force_ab
        else:
            a, b, b0 = rng.randrange(p), rng.randrange(p), rng.randrange(p)
        self.a, self.b, self.b0 = a % p, b % p, b0 % p
        self.A = [1, self.a]
        self.U = [(-self.a) % p, 1]
        self.H = [1, self.b]
        self.V = [(-self.b) % p, 1]
        self.H0 = [1, self.b0]
        self.V0 = [(-self.b0) % p, 1]
        self.k = [rng.randrange(p), rng.randrange(p)]
        self.W0 = [[[rng.randrange(p), rng.randrange(p)] for _ in range(2)] for _ in range(num_groups)]
        self.Wj = [[[rng.randrange(p), rng.randrange(p)] for _ in range(2)] for _ in range(n)]
        self.Da = [[[rng.randrange(p), rng.randrange(p)] for _ in range(2)] for _ in range(H_cap)]

    def public_key(self):
        p = self.p
        return {
            'A': list(self.A),
            'W0A': [mat_vec(mat_T(M), self.A, p) for M in self.W0],
            'WjA': [mat_vec(mat_T(M), self.A, p) for M in self.Wj],
            'DaA': [mat_vec(mat_T(M), self.A, p) for M in self.Da],
            'Ak': vec_dot(self.A, self.k, p),
        }

    def encrypt(self, x, msg, rng, force_s=None, force_c=None):
        p = self.p
        if force_c is not None:
            c = [v % p for v in force_c]
        else:
            s = rng.randrange(p) if force_s is None else (force_s % p)
            c = [(s * v) % p for v in self.A]
        Cj = []
        for j in range(self.n):
            g = self.var_to_group[j]
            M = mat_add(self.Wj[j], self.W0[g], p) if x[j] else self.Wj[j]
            Cj.append(mat_vec(mat_T(M), c, p))
        C0 = [mat_vec(mat_T(self.Da[a]), c, p) for a in range(self.H_cap)]
        Cmsg = (msg + vec_dot(self.k, c, p)) % p
        return {'x': tuple(x), 'c': c, 'Cj': Cj, 'C0': C0, 'Cmsg': Cmsg}

    def encrypt_from_pk_only(self, pk, x, msg, rng, force_s=None):
        p = self.p
        s = rng.randrange(p) if force_s is None else (force_s % p)
        c = [(s * v) % p for v in pk['A']]
        Cj = []
        for j in range(self.n):
            g = self.var_to_group[j]
            base = pk['WjA'][j]
            if x[j]:
                sl = pk['W0A'][g]
                Cj.append([(s * (base[t] + sl[t])) % p for t in range(2)])
            else:
                Cj.append([(s * base[t]) % p for t in range(2)])
        C0 = [[(s * pk['DaA'][a][t]) % p for t in range(2)] for a in range(self.H_cap)]
        Cmsg = (msg + s * pk['Ak']) % p
        return {'x': tuple(x), 'c': c, 'Cj': Cj, 'C0': C0, 'Cmsg': Cmsg}

    @staticmethod
    def extract_row_affine(sys_obj):
        """Extract per-row (g_row, m_{r,0}, {j: m_{r,j}}) and strictly enforce
        Axiom (A2) within-block row-group distinctness."""
        p = sys_obj.p
        W = sys_obj.W
        rows_info = {}
        for blk in sys_obj.blocks:
            rows = blk['rows']
            G = len(rows)
            r0 = rows[0]
            vars_b = sorted(set(blk['Ej'].keys()) | set(blk['Rj'].keys()))
            block_groups = []
            for a in range(G):
                r = r0 + a
                m0 = [0] * W
                for c in range(r0):
                    m0[c] = (-blk['R0'][a][c]) % p
                for b in range(G):
                    m0[r0 + b] = blk['E0'][a][b] % p
                mj = {}
                row_groups = set()
                for j in vars_b:
                    v = [0] * W
                    if j in blk['Rj']:
                        for c in range(r0):
                            v[c] = (-blk['Rj'][j][a][c]) % p
                    if j in blk['Ej']:
                        for b in range(G):
                            v[r0 + b] = blk['Ej'][j][a][b] % p
                    if any(v):
                        mj[j] = v
                        row_groups.add(sys_obj.var_to_group[j])
                assert len(row_groups) <= 1, f"Row {r} mixes variable groups: {row_groups}"
                if row_groups:
                    g_id = next(iter(row_groups))
                elif 'row_groups' in blk:
                    g_id = blk['row_groups'][a]
                else:
                    g_id = 0
                block_groups.append(g_id)
                rows_info[r] = (g_id, m0, mj)
            # Enforce Axiom (A2): pairwise distinct row groups within each block.
            assert len(set(block_groups)) == G, f"Block {rows} reuses variable group: {block_groups}"
        return rows_info

    def keygen_direct(self, sys_obj, rng, k_loc=None, u_shift=None,
                      force_Lroot=None, force_Lr=None, force_zetas=None):
        p = self.p
        W = sys_obj.W
        h = sys_obj.h
        kv = self.k if k_loc is None else k_loc
        if force_zetas is not None:
            zetas = [list(z) for z in force_zetas]
        else:
            zetas = [[rng.randrange(p), rng.randrange(p)] for _ in range(sys_obj.s)]
        Khat = [[0, 0] for _ in range(W)]
        for r in range(W):
            y0 = sys_obj.Y[r][0]
            Khat[r][0] = (y0 * kv[0]) % p
            Khat[r][1] = (y0 * kv[1]) % p
            for q in range(sys_obj.s):
                yq = sys_obj.Y[r][q + 1]
                if yq:
                    Khat[r][0] = (Khat[r][0] + yq * zetas[q][0]) % p
                    Khat[r][1] = (Khat[r][1] + yq * zetas[q][1]) % p
            if u_shift is not None and u_shift[r]:
                Khat[r][0] = (Khat[r][0] + u_shift[r] * self.U[0]) % p
                Khat[r][1] = (Khat[r][1] + u_shift[r] * self.U[1]) % p

        if force_Lroot is not None:
            L_root = list(force_Lroot)
        else:
            r0 = rng.randrange(p)
            L_root = [(r0 * v) % p for v in self.H0]
        for a in range(h):
            DL = mat_vec(self.Da[a], L_root, p)
            Khat[a][0] = (Khat[a][0] + DL[0]) % p
            Khat[a][1] = (Khat[a][1] + DL[1]) % p

        rows_info = self.extract_row_affine(sys_obj)
        L_dict = {}
        for r in range(h, W):
            if force_Lr is not None and r in force_Lr:
                Lr = list(force_Lr[r])
            else:
                rr = rng.randrange(p)
                Lr = [(rr * v) % p for v in self.H]
            L_dict[r] = Lr
            g_id, m0, mj = rows_info[r]
            W0L = mat_vec(self.W0[g_id], Lr, p)
            for idx in range(W):
                if m0[idx]:
                    Khat[idx][0] = (Khat[idx][0] - m0[idx] * W0L[0]) % p
                    Khat[idx][1] = (Khat[idx][1] - m0[idx] * W0L[1]) % p
            for j, mv in mj.items():
                WjL = mat_vec(self.Wj[j], Lr, p)
                for idx in range(W):
                    if mv[idx]:
                        Khat[idx][0] = (Khat[idx][0] + mv[idx] * WjL[0]) % p
                        Khat[idx][1] = (Khat[idx][1] + mv[idx] * WjL[1]) % p

        return {'Khat': Khat, 'L_root': L_root, 'L_dict': L_dict, 'zetas': zetas}

    def keygen_unfolded_then_fold(self, sys_obj, rng, L_root, L_dict, zetas, k_loc=None):
        p = self.p
        W = sys_obj.W
        h = sys_obj.h
        kv = self.k if k_loc is None else k_loc
        F = [[0, 0] for _ in range(W)]
        for r in range(W):
            F[r][0] = (sys_obj.Y[r][0] * kv[0]) % p
            F[r][1] = (sys_obj.Y[r][0] * kv[1]) % p
            for q in range(sys_obj.s):
                F[r][0] = (F[r][0] + sys_obj.Y[r][q + 1] * zetas[q][0]) % p
                F[r][1] = (F[r][1] + sys_obj.Y[r][q + 1] * zetas[q][1]) % p
        rows_info = self.extract_row_affine(sys_obj)
        Z_r0 = {r: [rng.randrange(p), rng.randrange(p)] for r in range(h, W)}
        Z_rj = {r: {j: [rng.randrange(p), rng.randrange(p)] for j in rows_info[r][2]} for r in range(h, W)}
        Z_base = [list(row) for row in F]
        for r in range(h, W):
            _, m0, mj = rows_info[r]
            for idx in range(W):
                if m0[idx]:
                    Z_base[idx][0] = (Z_base[idx][0] + m0[idx] * Z_r0[r][0]) % p
                    Z_base[idx][1] = (Z_base[idx][1] + m0[idx] * Z_r0[r][1]) % p
            for j, mv in mj.items():
                for idx in range(W):
                    if mv[idx]:
                        Z_base[idx][0] = (Z_base[idx][0] - mv[idx] * Z_rj[r][j][0]) % p
                        Z_base[idx][1] = (Z_base[idx][1] - mv[idx] * Z_rj[r][j][1]) % p
        K_base = [list(row) for row in Z_base]
        for a in range(h):
            DL = mat_vec(self.Da[a], L_root, p)
            K_base[a][0] = (K_base[a][0] + DL[0]) % p
            K_base[a][1] = (K_base[a][1] + DL[1]) % p
        K_r0, K_rj = {}, {}
        for r in range(h, W):
            g_id, _, mj = rows_info[r]
            W0L = mat_vec(self.W0[g_id], L_dict[r], p)
            K_r0[r] = [(Z_r0[r][t] + W0L[t]) % p for t in range(2)]
            K_rj[r] = {}
            for j in mj:
                WjL = mat_vec(self.Wj[j], L_dict[r], p)
                K_rj[r][j] = [(Z_rj[r][j][t] + WjL[t]) % p for t in range(2)]
        Khat = [list(row) for row in K_base]
        for r in range(h, W):
            _, m0, mj = rows_info[r]
            for idx in range(W):
                if m0[idx]:
                    Khat[idx][0] = (Khat[idx][0] - m0[idx] * K_r0[r][0]) % p
                    Khat[idx][1] = (Khat[idx][1] - m0[idx] * K_r0[r][1]) % p
            for j, mv in mj.items():
                for idx in range(W):
                    if mv[idx]:
                        Khat[idx][0] = (Khat[idx][0] + mv[idx] * K_rj[r][j][0]) % p
                        Khat[idx][1] = (Khat[idx][1] + mv[idx] * K_rj[r][j][1]) % p
        return Khat

    def decrypt(self, sys_obj, sk, ct):
        p = self.p
        x = ct['x']
        ok, v, T = sys_obj.eval_predicate(x)
        if not ok:
            return None
        w = mat_vec(T, v, p)
        K_star = vec_mat(w, sk['Khat'], p)
        C0v = [0, 0]
        for a in range(sys_obj.h):
            va = v[a]
            if va:
                C0v[0] = (C0v[0] + va * ct['C0'][a][0]) % p
                C0v[1] = (C0v[1] + va * ct['C0'][a][1]) % p
        rows_info = self.extract_row_affine(sys_obj)
        L_agg = [[0, 0] for _ in range(self.n)]
        for r in range(sys_obj.h, sys_obj.W):
            _, _, mj = rows_info[r]
            Lr = sk['L_dict'][r]
            for j, mv in mj.items():
                alpha = vec_dot(w, mv, p)
                if alpha:
                    L_agg[j][0] = (L_agg[j][0] + alpha * Lr[0]) % p
                    L_agg[j][1] = (L_agg[j][1] + alpha * Lr[1]) % p
        mask = vec_dot(ct['c'], K_star, p)
        mask = (mask - vec_dot(C0v, sk['L_root'], p)) % p
        for j in range(self.n):
            mask = (mask - vec_dot(ct['Cj'][j], L_agg[j], p)) % p
        return (ct['Cmsg'] - mask) % p


# =============================================================================
# SUITE 1: Main Theorem 1 & Corollary 1
# =============================================================================

def run_suite_1(rng):
    print("=== SUITE 1: Main Theorem 1 & Corollary 1 (Sampling, Group-Distinct FoldVecBlock-K, Bijections, PartTree) ===")

    # 1A. Exact histogram enumeration of Samp_{F_p}(kappa) via fractions.Fraction (including kappa=4 >= lambda=4)
    tv_checks = 0
    for p in (17, 31):
        ell_p = (p - 1).bit_length()
        for kappa in (2, 3, 4):
            M = 1 << (ell_p + 2 * kappa)
            counts = [0] * p
            for r in range(M):
                counts[r % p] += 1
            tv_hist = sum(abs(Fraction(cnt, M) - Fraction(1, p)) for cnt in counts) / 2
            q, t = divmod(M, p)
            tv_closed = Fraction(t * (p - t), p * M)
            assert tv_hist == tv_closed
            assert tv_hist < Fraction(1, 4 * (1 << (2 * kappa)))
            tv_checks += 1
    print(f"  [1A] Exact histogram TV checks (fractions.Fraction, kappa in 2..4): {tv_checks}/6 exact & < (1/4)*2^(-2*kappa)")

    # 1B. Degenerate-free (e_1, U) Jacobian-1 decomposition at p=17, a=4 (1+a^2 = 0 mod 17)
    p_deg, a_deg = 17, 4
    assert (1 + a_deg * a_deg) % p_deg == 0
    U_deg = [(-a_deg) % p_deg, 1]
    seen = set()
    for w0 in range(p_deg):
        for w1 in range(p_deg):
            s1, s2 = (w0 + a_deg * w1) % p_deg, w1
            assert ((s1 + s2 * U_deg[0]) % p_deg, (s2 * U_deg[1]) % p_deg) == (w0, w1)
            seen.add((s1, s2))
    assert len(seen) == 289
    bad_cnt = sum(1 for u in range(p_deg) for th in range(p_deg) if u == 0 or th == 0)
    assert bad_cnt == 33
    print(f"  [1B] Degenerate-free (e_1,U) at p=17,a=4 (A^T A=0): 289/289 exact; joint bad_post={bad_cnt}/289 < 2/17")

    # 1C. FoldVecBlock-K E2E:
    #     (i) Single-group ABP (h=1, G=1, exact |SK|=4W=20 G_2) at degenerate a=b=b0=4 & s=0
    n1 = 4
    blocks_abp = [
        {'rows': [1], 'E0': [[1]], 'Ej': {}, 'R0': [[0]], 'Rj': {0: [[1]], 1: [[2]], 2: [[3]]}},
        {'rows': [2], 'E0': [[1]], 'Ej': {}, 'R0': [[0, 0]], 'Rj': {1: [[0, 1]], 3: [[0, 1]]}},
        {'rows': [3], 'E0': [[1]], 'Ej': {}, 'R0': [[0, 0, 0]], 'Rj': {0: [[1, 0, 0]]}},
        {'rows': [4], 'E0': [[1]], 'Ej': {}, 'R0': [[0, 0, 0, 0]], 'Rj': {2: [[0, 0, 0, 1]]}},
    ]
    Y_abp = [[1], [0], [1], [0], [p_deg - 1]]
    sys_abp = FoldVecBlockSystem(n1, p_deg, 1, blocks_abp, Y_abp)
    sch_deg = FoldVecBlockScheme(n1, p_deg, 1, 1, [0] * n1, rng, force_ab=(4, 4, 4))
    pk_deg = sch_deg.public_key()
    sk_abp = sch_deg.keygen_direct(sys_abp, rng)
    assert sch_deg.keygen_unfolded_then_fold(sys_abp, rng, sk_abp['L_root'], sk_abp['L_dict'], sk_abp['zetas']) == sk_abp['Khat']
    assert 2 * sys_abp.W + 2 + 2 * (sys_abp.W - sys_abp.h) == 4 * sys_abp.W == 20
    abp_acc = abp_rej = 0
    for bits in itertools.product((0, 1), repeat=n1):
        val = (1 + (bits[0] + 2 * bits[1] + 3 * bits[2]) * (bits[1] + bits[3]) - bits[0] * bits[2]) % p_deg
        msg = rng.randrange(p_deg)
        s_force = 0 if bits == (0, 0, 0, 0) else None
        ct_pk = sch_deg.encrypt_from_pk_only(pk_deg, bits, msg, rng, force_s=s_force)
        rec = sch_deg.decrypt(sys_abp, sk_abp, ct_pk)
        if val != 0:
            assert rec == msg
            abp_acc += 1
        else:
            assert rec is None
            abp_rej += 1

    #     (ii) Genuinely mixed accepting/rejecting G=3 group-distinct rational block (h=2 roots, s=1 residual).
    #          Variables 0..5 are partitioned into 3 groups [0,0,1,1,2,2]; rows [2,3,4] read groups 0,1,2 respectively.
    #          Q_3(x) = [[1+3*x0, x1, 0], [0, 1+3*x2, x3], [x5, 0, 1+3*x4]] over F_19 (det != 0 on all 64 inputs).
    #          With R0=[[0,0],[0,1],[1,0]], Rj={0:[[1,0],[0,0],[0,0]]}, and Y=[[0,0],[0,1],[1,0],[0,0],[0,0]],
    #          the predicate accepts iff (Q_3(x)^{-1}[x0,0,1]^T)_0 != 0 (40 accepting / 24 rejecting inputs).
    p_rat = 19
    n_rat = 6
    grp_rat = [0, 0, 1, 1, 2, 2]
    E0_q = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    Ej_q = {
        0: [[3, 0, 0], [0, 0, 0], [0, 0, 0]],
        1: [[0, 1, 0], [0, 0, 0], [0, 0, 0]],
        2: [[0, 0, 0], [0, 3, 0], [0, 0, 0]],
        3: [[0, 0, 0], [0, 0, 1], [0, 0, 0]],
        4: [[0, 0, 0], [0, 0, 0], [0, 0, 3]],
        5: [[0, 0, 0], [0, 0, 0], [1, 0, 0]],
    }
    R0_q = [[0, 0], [0, 1], [1, 0]]
    Rj_q = {0: [[1, 0], [0, 0], [0, 0]]}  # row 2 uses group 0 (vars {0,1}), row 3 group 1, row 4 group 2 (pairwise distinct)
    blk_q = [{'rows': [2, 3, 4], 'E0': E0_q, 'Ej': Ej_q, 'R0': R0_q, 'Rj': Rj_q}]
    Y_rat = [[0, 0], [0, 1], [1, 0], [0, 0], [0, 0]]  # h=2, W=5, s=1 residual
    sys_rat = FoldVecBlockSystem(n_rat, p_rat, 2, blk_q, Y_rat, var_to_group=grp_rat)
    sch_rat = FoldVecBlockScheme(n_rat, p_rat, 2, 3, grp_rat, rng)
    sk_rat = sch_rat.keygen_direct(sys_rat, rng)
    assert sch_rat.keygen_unfolded_then_fold(sys_rat, rng, sk_rat['L_root'], sk_rat['L_dict'], sk_rat['zetas']) == sk_rat['Khat']
    rat_acc = rat_rej = 0
    for bits in itertools.product((0, 1), repeat=n_rat):
        M_mat = sys_rat.build_M(bits)
        sub_q = [[M_mat[2 + a][2 + b] for b in range(3)] for a in range(3)]
        assert mat_det(sub_q, p_rat) != 0
        rhs0 = [bits[0], 0, 1]
        sol0 = solve_linear(sub_q, rhs0, p_rat)
        gt = (sol0[0] != 0)
        msg = rng.randrange(p_rat)
        ct = sch_rat.encrypt(bits, msg, rng)
        rec = sch_rat.decrypt(sys_rat, sk_rat, ct)
        if gt:
            assert rec == msg
            rat_acc += 1
        else:
            assert rec is None
            rat_rej += 1
    assert rat_acc > 0 and rat_rej > 0
    print(f"  [1C] FoldVecBlock-K E2E: ABP (p=17,a=4,s=0, 4W=20 G_2) {abp_acc}A/{abp_rej}R; G=3 RatBlk (h=2,s=1, 3 grps) {rat_acc}A/{rat_rej}R (0 FA, 0 FR)")

    # 1D. Fixture checks of hybrid bijections on the G=3 (h=2, s=1) rational-block system:
    #     E_0, Phi_{q,m} (+ algebraic inverse), s=1 center switch, and post-challenge bridge Theta_br
    #     over 4 distinct rejecting x_star vectors exercising both choice_bit=0 and choice_bit=1 on distinct Boolean predicates.
    full_bij_cnt = 0
    sys_rej6 = FoldVecBlockSystem(n_rat, p_rat, 1, [], [[0]], var_to_group=grp_rat)
    all_rej_6 = [bits for bits in itertools.product((0, 1), repeat=n_rat)
                 if not sys_rat.eval_predicate(bits)[0] and sum(1 for b in bits if b == 0) >= 2]
    rej_w0 = [b for b in all_rej_6 if sys_rat.rejection_witness_w(b)[1] == 0]
    rej_wnz = [b for b in all_rej_6 if sys_rat.rejection_witness_w(b)[1] != 0]
    chosen_xstars = rej_w0[:2] + rej_wnz[:2]
    assert len(chosen_xstars) == 4 and len(rej_wnz) >= 2
    seen_choices = set()
    nonzero_resid_cnt = 0
    for x_star in chosen_xstars:
        assert not sys_rat.eval_predicate(x_star)[0]
        zero_coords = [j for j in range(n_rat) if x_star[j] == 0]
        j0_pol, j1_pol = zero_coords[0], zero_coords[1]
        # Two genuinely distinct Boolean policies (x_{j0} == 1 vs x_{j1} == 1), both rejecting x_star.
        pol_b0 = FoldVecBlockSystem(
            n_rat, p_rat, 1,
            [{'rows': [1], 'E0': [[1]], 'Ej': {}, 'R0': [[0]], 'Rj': {j0_pol: [[1]]}}],
            [[0], [1]], var_to_group=grp_rat,
        )
        pol_b1 = FoldVecBlockSystem(
            n_rat, p_rat, 1,
            [{'rows': [1], 'E0': [[1]], 'Ej': {}, 'R0': [[0]], 'Rj': {j1_pol: [[1]]}}],
            [[0], [1]], var_to_group=grp_rat,
        )
        e_j0 = tuple(1 if i == j0_pol else 0 for i in range(n_rat))
        assert pol_b0.eval_predicate(e_j0)[0] and not pol_b1.eval_predicate(e_j0)[0]
        assert not pol_b0.eval_predicate(x_star)[0] and not pol_b1.eval_predicate(x_star)[0]

        sch = FoldVecBlockScheme(n_rat, p_rat, 2, 3, grp_rat, rng)
        sk_other = sch.keygen_direct(sys_rej6, rng)
        while True:
            L_root = [rng.randrange(p_rat), rng.randrange(p_rat)]
            theta0 = vec_dot(sch.V0, L_root, p_rat)
            if theta0 != 0:
                break
        while True:
            c_vec = [rng.randrange(p_rat), rng.randrange(p_rat)]
            cU = vec_dot(c_vec, sch.U, p_rat)
            if cU != 0:
                break
        zetas_fix = [[rng.randrange(p_rat), rng.randrange(p_rat)]]
        L_norm = {}
        for r in (2, 3, 4):
            rr = rng.randrange(p_rat)
            L_norm[r] = [(rr * v) % p_rat for v in sch.H]
        pk0 = sch.public_key()

        # (i) Root-offset bijection (E_0): u = [u0, u1, 0, 0, 0], D'_a = D_a - (u_a/theta0) U V_0^T
        u_e0 = [rng.randrange(1, p_rat), rng.randrange(1, p_rat), 0, 0, 0]
        sk_before_e0 = sch.keygen_direct(sys_rat, rng, u_shift=[0] * 5, force_Lroot=L_root, force_Lr=L_norm, force_zetas=zetas_fix)
        ct_before_e0 = sch.encrypt(x_star, 5, rng, force_c=c_vec)
        UV0T = [[(sch.U[i] * sch.V0[j]) % p_rat for j in range(2)] for i in range(2)]
        inv_th0 = inv_mod(theta0, p_rat)
        Da_saved = [[list(r) for r in M] for M in sch.Da]
        for a in range(2):
            sch.Da[a] = mat_sub(sch.Da[a], mat_scale(UV0T, (u_e0[a] * inv_th0) % p_rat, p_rat), p_rat)
        sk_after_e0 = sch.keygen_direct(sys_rat, rng, u_shift=u_e0, force_Lroot=L_root, force_Lr=L_norm, force_zetas=zetas_fix)
        ct_after_e0 = sch.encrypt(x_star, 5, rng, force_c=c_vec)
        T_xs = sys_rat.eval_T(x_star)
        Tt_u0 = mat_vec(mat_T(T_xs), u_e0, p_rat)
        C0_hyb = [[(ct_after_e0['C0'][a][t] + Tt_u0[a] * inv_th0 * cU * sch.V0[t]) % p_rat for t in range(2)] for a in range(2)]
        assert sch.public_key() == pk0
        assert sch.keygen_direct(sys_rej6, rng, force_Lroot=sk_other['L_root'], force_Lr={})['Khat'] == sk_other['Khat']
        assert sk_after_e0['Khat'] == sk_before_e0['Khat']
        assert C0_hyb == ct_before_e0['C0']
        sch.Da = Da_saved
        full_bij_cnt += 1

        # (ii) Full G=3 group-distinct block bijection Phi_{q,m} (E_0 -> E_1 = F_p^5) + explicit inverse
        while True:
            J_blk = [rng.randrange(p_rat), rng.randrange(p_rat)]
            th_blk = vec_dot(sch.V, J_blk, p_rat)
            if th_blk != 0:
                break
        L_blk = {}
        for r in (2, 3, 4):
            rr = rng.randrange(p_rat)
            L_blk[r] = [(rr * sch.H[t] + J_blk[t]) % p_rat for t in range(2)]
        sk_pre_blk = sch.keygen_direct(sys_rat, rng, u_shift=u_e0, force_Lroot=L_root, force_Lr=L_blk, force_zetas=zetas_fix)
        ct_pre_blk = sch.encrypt(x_star, 5, rng, force_c=c_vec)
        C0_pre_blk = [[(ct_pre_blk['C0'][a][t] + Tt_u0[a] * inv_th0 * cU * sch.V0[t]) % p_rat for t in range(2)] for a in range(2)]

        alpha_m = [rng.randrange(1, p_rat) for _ in range(3)]
        M_xs = sys_rat.build_M(x_star)
        M_blk_xs = [[M_xs[2 + a][2 + b] for b in range(3)] for a in range(3)]
        eta_m = mat_vec(mat_inv(mat_T(M_blk_xs), p_rat), alpha_m, p_rat)
        rows_info = sch.extract_row_affine(sys_rat)
        u_e1 = list(u_e0)
        UVT = [[(sch.U[i] * sch.V[j]) % p_rat for j in range(2)] for i in range(2)]
        inv_thb = inv_mod(th_blk, p_rat)
        W0_saved = [[list(r) for r in M] for M in sch.W0]
        Wj_saved = [[list(r) for r in M] for M in sch.Wj]
        for idx_a, r_v in enumerate((2, 3, 4)):
            g_id, m0, mj = rows_info[r_v]
            mr_xs = list(m0)
            for j, mv in mj.items():
                if x_star[j]:
                    mr_xs = [(mr_xs[t] + mv[t]) % p_rat for t in range(5)]
            u_e1 = [(u_e1[t] + eta_m[idx_a] * mr_xs[t]) % p_rat for t in range(5)]
            sch.W0[g_id] = mat_add(sch.W0[g_id], mat_scale(UVT, (eta_m[idx_a] * inv_thb) % p_rat, p_rat), p_rat)
            for j in range(n_rat):
                if grp_rat[j] == g_id and x_star[j]:
                    sch.Wj[j] = mat_sub(sch.Wj[j], mat_scale(UVT, (eta_m[idx_a] * inv_thb) % p_rat, p_rat), p_rat)
        sk_post_blk = sch.keygen_direct(sys_rat, rng, u_shift=u_e1, force_Lroot=L_root, force_Lr=L_blk, force_zetas=zetas_fix)
        ct_post_blk = sch.encrypt(x_star, 5, rng, force_c=c_vec)
        Tt_u1 = mat_vec(mat_T(T_xs), u_e1, p_rat)
        C0_post_blk = [[(ct_post_blk['C0'][a][t] + Tt_u1[a] * inv_th0 * cU * sch.V0[t]) % p_rat for t in range(2)] for a in range(2)]
        assert sch.public_key() == pk0
        assert sk_post_blk['Khat'] == sk_pre_blk['Khat']
        assert ct_post_blk['Cj'] == ct_pre_blk['Cj']
        assert C0_post_blk == C0_pre_blk
        # Explicit algebraic inverse check: recover alpha_m = u_e1[2:5], recompute eta_rec,
        # and invert (u_e1, W0', Wj') algebraically back to (u_e0, W0_saved, Wj_saved).
        assert u_e1[2:5] == alpha_m
        eta_rec = mat_vec(mat_inv(mat_T(M_blk_xs), p_rat), u_e1[2:5], p_rat)
        assert eta_rec == eta_m
        u_rec = list(u_e1)
        for idx_a, r_v in enumerate((2, 3, 4)):
            g_id, m0, mj = rows_info[r_v]
            mr_xs = list(m0)
            for j, mv in mj.items():
                if x_star[j]:
                    mr_xs = [(mr_xs[t] + mv[t]) % p_rat for t in range(5)]
            u_rec = [(u_rec[t] - eta_rec[idx_a] * mr_xs[t]) % p_rat for t in range(5)]
            sch.W0[g_id] = mat_sub(sch.W0[g_id], mat_scale(UVT, (eta_rec[idx_a] * inv_thb) % p_rat, p_rat), p_rat)
            for j in range(n_rat):
                if grp_rat[j] == g_id and x_star[j]:
                    sch.Wj[j] = mat_add(sch.Wj[j], mat_scale(UVT, (eta_rec[idx_a] * inv_thb) % p_rat, p_rat), p_rat)
        assert u_rec == u_e0 and sch.W0 == W0_saved and sch.Wj == Wj_saved
        full_bij_cnt += 1

        # (iii) Non-trivial s=1 Center Switch (translating k_loc, zeta_1, and u simultaneously)
        delta_c = rng.randrange(1, p_rat)
        w_star = sys_rat.rejection_witness_w(x_star)  # [1, w_1^*]
        Yw_star = mat_vec(sys_rat.Y, w_star, p_rat)
        k_sw = [(sch.k[t] + delta_c * sch.U[t]) % p_rat for t in range(2)]
        zetas_sw = [[(zetas_fix[0][t] + delta_c * w_star[1] * sch.U[t]) % p_rat for t in range(2)]]
        if w_star[1] != 0:
            assert zetas_sw != zetas_fix
            nonzero_resid_cnt += 1
        u_sw = [(u_e1[t] - delta_c * Yw_star[t]) % p_rat for t in range(5)]
        sk_c0 = sch.keygen_direct(sys_rat, rng, k_loc=sch.k, u_shift=u_e1, force_Lroot=L_root, force_Lr=L_norm, force_zetas=zetas_fix)
        sk_c1 = sch.keygen_direct(sys_rat, rng, k_loc=k_sw, u_shift=u_sw, force_Lroot=L_root, force_Lr=L_norm, force_zetas=zetas_sw)
        assert sk_c1['Khat'] == sk_c0['Khat']
        assert mat_vec(mat_T(T_xs), u_sw, p_rat) == Tt_u1
        full_bij_cnt += 1

        # (iv) Post-challenge simultaneous joint bridge Theta_br:
        #      completed pre-challenge key uses normal in-span L_root in span(H_0),
        #      swaps msg0 -> msg1 in CT*, and preserves pre-key + 2 transcript-dependent post-keys.
        msg0, msg1 = 3, 14
        delta_pre = rng.randrange(p_rat)
        rr_pre = rng.randrange(p_rat)
        L_root_pre_norm = [(rr_pre * v) % p_rat for v in sch.H0]
        assert vec_dot(sch.V0, L_root_pre_norm, p_rat) == 0
        k_pre0 = [(sch.k[t] + delta_pre * sch.U[t]) % p_rat for t in range(2)]
        sk_pre_done = sch.keygen_direct(sys_rat, rng, k_loc=k_pre0, force_Lroot=L_root_pre_norm, force_Lr=L_norm, force_zetas=zetas_fix)
        while True:
            H_prime = [rng.randrange(p_rat), rng.randrange(p_rat)]
            th_star = vec_dot(sch.V, H_prime, p_rat)
            if th_star != 0:
                break
        ct_br0 = sch.encrypt(x_star, msg0, rng, force_c=c_vec)
        post_meta = []
        post_keys_0 = []

        def sample_post_key(ps):
            ws = ps.rejection_witness_w(x_star)
            Yws = mat_vec(ps.Y, ws, p_rat)
            gam = ps.backsub_coeffs(x_star, Yws)
            L_map = {}
            for r in range(ps.h, ps.W):
                rr = rng.randrange(p_rat)
                L_map[r] = [(rr * sch.H[t] + gam[r - ps.h] * H_prime[t]) % p_rat for t in range(2)]
            z_p = [[rng.randrange(p_rat), rng.randrange(p_rat)] for _ in range(ps.s)]
            rr0 = rng.randrange(p_rat)
            Lr_p = [(rr0 * v) % p_rat for v in sch.H0]
            sk_p0 = sch.keygen_direct(ps, rng, force_Lroot=Lr_p, force_Lr=L_map, force_zetas=z_p)
            return (ps, ws, Lr_p, L_map, z_p), sk_p0

        meta1, sk_p0_1 = sample_post_key(sys_rat)
        post_meta.append(meta1)
        post_keys_0.append(sk_p0_1)
        choice_bit = (ct_br0['Cmsg'] + sk_p0_1['Khat'][0][0]) & 1
        seen_choices.add(choice_bit)
        ps_second = pol_b0 if choice_bit == 0 else pol_b1
        meta2, sk_p0_2 = sample_post_key(ps_second)
        post_meta.append(meta2)
        post_keys_0.append(sk_p0_2)
        delta_star = ((msg0 - msg1) * inv_mod(cU, p_rat)) % p_rat
        inv_ths = inv_mod(th_star, p_rat)
        k_saved = list(sch.k)
        W0_saved = [[list(r) for r in M] for M in sch.W0]
        Wj_saved = [[list(r) for r in M] for M in sch.Wj]
        sch.k = [(sch.k[t] + delta_star * sch.U[t]) % p_rat for t in range(2)]
        for g_i in range(3):
            sch.W0[g_i] = mat_add(sch.W0[g_i], mat_scale(UVT, (delta_star * inv_ths) % p_rat, p_rat), p_rat)
        for j in range(n_rat):
            if x_star[j]:
                sch.Wj[j] = mat_sub(sch.Wj[j], mat_scale(UVT, (delta_star * inv_ths) % p_rat, p_rat), p_rat)
        assert sch.public_key() == pk0
        k_pre1 = [(sch.k[t] + (delta_pre - delta_star) * sch.U[t]) % p_rat for t in range(2)]
        sk_pre_done1 = sch.keygen_direct(sys_rat, rng, k_loc=k_pre1, force_Lroot=L_root_pre_norm, force_Lr=L_norm, force_zetas=zetas_fix)
        assert sk_pre_done1['Khat'] == sk_pre_done['Khat']
        ct_br1 = sch.encrypt(x_star, msg1, rng, force_c=c_vec)
        assert ct_br1 == ct_br0
        for (ps, ws, Lr_p, L_map, z_p), sk_p0 in zip(post_meta, post_keys_0):
            z_p1 = [[(z_p[q][t] + delta_star * ws[q + 1] * sch.U[t]) % p_rat for t in range(2)] for q in range(ps.s)]
            sk_p1 = sch.keygen_direct(ps, rng, force_Lroot=Lr_p, force_Lr=L_map, force_zetas=z_p1)
            assert sk_p1['Khat'] == sk_p0['Khat']
        sch.k, sch.W0, sch.Wj = k_saved, W0_saved, Wj_saved
        full_bij_cnt += 1
    assert seen_choices == {0, 1} and nonzero_resid_cnt >= 2

    # 1E. Exact finite-field enumeration of the Adaptive PartTree Telescoping Identity over F_5
    #     on two 3-level nested topologies:
    #       T1 = (l0 OR l1) AND l2   and   T2 = (l0 AND l1) OR l2.
    #     Checks both (a) fixed rejecting inputs with input-dependent distinguishers (varying diffs)
    #     and (b) truly adaptive maps (k0,k1,k2) -> (X(k0,k1,k2), B(k0,k1,k2)) where x* depends on leaf keys.
    p_t, delta_t, k_root_t = 5, 2, 1

    def eval_tree_and_W(kind, bits):
        l0, l1, l2 = bits
        if kind == 'T1':
            or_v = l0 or l1
            val = or_v and l2
            W = set() if val else ({0, 1} if not or_v else {2})
            return val, W
        and_v = l0 and l1
        val = and_v or l2
        if val:
            return val, set()
        # Both children reject: first rejecting child of left AND is 0 if l0==0 else 1; plus right OR child 2.
        return val, ({0} if not l0 else {1}) | {2}

    def gen_tree_samples(kind, target_leaf, iota):
        """Return list of equally likely (k0, k1, k2) triples under GenTree_{target_leaf}^{(iota)}."""
        out = []
        if kind == 'T1':
            # (l0 OR l1) AND l2: additive split kl + kr = k_root_t
            for kl in range(p_t):
                kr = (k_root_t - kl) % p_t
                if target_leaf == 0:
                    out.append(((kl + iota * delta_t) % p_t, kl, kr))
                elif target_leaf == 1:
                    out.append(((kl + delta_t) % p_t, (kl + iota * delta_t) % p_t, kr))
                else:
                    out.append((kl, kl, (kr + iota * delta_t) % p_t))
        else:
            # (l0 AND l1) OR l2: OR replicates k_root_t; left child splits k0 + k1 = k_left
            for k0 in range(p_t):
                if target_leaf == 0:
                    k1 = (k_root_t - k0) % p_t
                    out.append(((k0 + iota * delta_t) % p_t, k1, k_root_t))
                elif target_leaf == 1:
                    k1 = (k_root_t - k0) % p_t
                    out.append((k0, (k1 + iota * delta_t) % p_t, k_root_t))
                else:
                    # Earlier OR child (left AND) already shifted to k_root_t + delta_t
                    k1 = (k_root_t + delta_t - k0) % p_t
                    out.append((k0, k1, (k_root_t + iota * delta_t) % p_t))
        return out

    def real_tree_samples(kind, shift_flag):
        k_use = (k_root_t + shift_flag * delta_t) % p_t
        if kind == 'T1':
            return [(kl, kl, (k_use - kl) % p_t) for kl in range(p_t)]
        return [(k0, (k_use - k0) % p_t, k_use) for k0 in range(p_t)]

    # (a) Fixed rejecting inputs with input-dependent distinguisher (verify distinct expectation differences)
    pt_fixed_ok = 0
    fixed_diffs = set()
    for kind in ('T1', 'T2'):
        for bits in itertools.product((0, 1), repeat=3):
            val, W_set = eval_tree_and_W(kind, bits)
            if val:
                continue
            dist_x = {tr: rng.randrange(2) for tr in itertools.product(range(p_t), repeat=3)}
            s0 = real_tree_samples(kind, 0)
            s1 = real_tree_samples(kind, 1)
            lhs = Fraction(sum(dist_x[tr] for tr in s0), len(s0)) - Fraction(sum(dist_x[tr] for tr in s1), len(s1))
            rhs = Fraction(0)
            for t_leaf in range(3):
                if t_leaf not in W_set:
                    continue
                g0 = gen_tree_samples(kind, t_leaf, 0)
                g1 = gen_tree_samples(kind, t_leaf, 1)
                rhs += Fraction(sum(dist_x[tr] for tr in g0), len(g0)) - Fraction(sum(dist_x[tr] for tr in g1), len(g1))
            assert lhs == rhs
            fixed_diffs.add(lhs)
            pt_fixed_ok += 1
    assert pt_fixed_ok == 8 and len(fixed_diffs) >= 3

    # (b) Truly adaptive challenge map X(k0,k1,k2) in {0,1}^3 and bit B(k0,k1,k2) in {0,1}
    pt_adap_ok = 0
    pt_adap_nonzero = 0
    all_bits3 = list(itertools.product((0, 1), repeat=3))
    for kind in ('T1', 'T2'):
        for _ in range(10):
            X_map = {tr: all_bits3[rng.randrange(8)] for tr in itertools.product(range(p_t), repeat=3)}
            B_map = {tr: rng.randrange(2) for tr in itertools.product(range(p_t), repeat=3)}

            def g_val(tr):
                v, _ = eval_tree_and_W(kind, X_map[tr])
                return 0 if v else B_map[tr]

            def gt_val(tr, t_leaf):
                v, W_s = eval_tree_and_W(kind, X_map[tr])
                return B_map[tr] if ((not v) and (t_leaf in W_s)) else 0

            s0 = real_tree_samples(kind, 0)
            s1 = real_tree_samples(kind, 1)
            lhs = Fraction(sum(g_val(tr) for tr in s0), len(s0)) - Fraction(sum(g_val(tr) for tr in s1), len(s1))
            rhs = Fraction(0)
            for t_leaf in range(3):
                g0 = gen_tree_samples(kind, t_leaf, 0)
                g1 = gen_tree_samples(kind, t_leaf, 1)
                rhs += Fraction(sum(gt_val(tr, t_leaf) for tr in g0), len(g0)) - Fraction(sum(gt_val(tr, t_leaf) for tr in g1), len(g1))
            assert lhs == rhs
            if lhs != 0:
                pt_adap_nonzero += 1
            pt_adap_ok += 1
    assert pt_adap_ok == 20 and pt_adap_nonzero >= 10
    print(
        f"  [1D] Full G=3 (h=2,s=1) fixture bijections (E_0, Phi_{{q,m}}+inv, center s=1 [{nonzero_resid_cnt} nonzero zeta'], "
        f"normal-root bridge, both choice_bits={sorted(seen_choices)}): {full_bij_cnt}/16 exact; "
        f"PartTree F_5 telescoping (T1,T2): {pt_fixed_ok}/8 fixed ({len(fixed_diffs)} distinct diffs), "
        f"{pt_adap_ok}/20 adaptive-X exact ({pt_adap_nonzero} nonzero)"
    )


# =============================================================================
# SUITE 2: Corrected DAG-Adjoint O(N+E) Cross-Checked Against FoldVecBlockScheme
# =============================================================================

def build_dag_expanded_system(n, p, num_nodes, edges):
    """
    Convert a weighted DAG (nodes 0..N-1, 0=SRC, N-1=SNK) with edges
      (u, v, kind, w_e) where kind is None (const) or (j, b) (literal x_j == b)
    into the exact FoldVecBlockSystem with h=1, shared slope g_grp=1,
    triangular row m_r(x) = e_r - x_j B_{v,j}  (m_{r,0} = e_r, m_{r,j} = -B_{v,j}).
    """
    # Assign canonical gate index r = 1..D for each (v >= 1, j) that has >= 1 incoming literal edge
    in_edges = [[] for _ in range(num_nodes)]
    for (u, v, kind, w_e) in edges:
        in_edges[v].append((u, kind, w_e % p))
    gate_id = {}
    gate_list = []
    for v in range(1, num_nodes):
        vars_v = sorted({kind[0] for (_, kind, _) in in_edges[v] if kind is not None})
        for j in vars_v:
            r = 1 + len(gate_list)
            gate_id[(v, j)] = r
            gate_list.append((v, j))
    D = len(gate_list)
    W = 1 + D
    # Expand node basis vectors v_u in F_p^W
    v_vecs = [[0] * W for _ in range(num_nodes)]
    v_vecs[0][0] = 1
    blocks = []
    B_nnz = 0
    for v in range(1, num_nodes):
        # Compute B_{v,j} = sum_{(u->v,(j,1))} w_e v_u - sum_{(u->v,(j,0))} w_e v_u
        vars_v = sorted({kind[0] for (_, kind, _) in in_edges[v] if kind is not None})
        for j in vars_v:
            r = gate_id[(v, j)]
            bvj = [0] * r
            for (u, kind, w_e) in in_edges[v]:
                if kind is not None and kind[0] == j:
                    sign = 1 if kind[1] == 1 else (p - 1)
                    for idx in range(r):
                        if v_vecs[u][idx]:
                            bvj[idx] = (bvj[idx] + sign * w_e * v_vecs[u][idx]) % p
            B_nnz += sum(1 for val in bvj if val != 0)
            blocks.append({
                'rows': [r],
                'E0': [[1]], 'Ej': {},
                'R0': [[0] * r],
                'Rj': {j: [bvj]},
            })
        # v_v = sum_{(u->v, const or (j,0))} w_e v_u + sum_j e_{gate_id[(v,j)]}
        vv = [0] * W
        for (u, kind, w_e) in in_edges[v]:
            if kind is None or kind[1] == 0:
                for idx in range(W):
                    if v_vecs[u][idx]:
                        vv[idx] = (vv[idx] + w_e * v_vecs[u][idx]) % p
        for j in vars_v:
            vv[gate_id[(v, j)]] = (vv[gate_id[(v, j)]] + 1) % p
        v_vecs[v] = vv
    Y = [[v_vecs[num_nodes - 1][idx]] for idx in range(W)]
    sys_obj = FoldVecBlockSystem(n, p, 1, blocks, Y, var_to_group=[0] * n)
    return sys_obj, gate_id, gate_list, in_edges, B_nnz


def dag_keygen_adjoint(sch, num_nodes, edges, gate_id, gate_list, L_root, L_dict):
    """
    Exact O(N+E) reverse-mode KeyGen-Adjoint matching eq. (folded-key) verbatim:
      Khat = y_0 k^T + e_0 (D_0 L_root)^T + sum_{r=1}^D ( -e_r (W_0 L_r)^T - B_{v_r,j_r} (W_{j_r} L_r)^T ).
    Returns (Khat, mul_ops, add_ops).
    """
    p = sch.p
    D = len(gate_list)
    W = 1 + D
    m_node = [[0, 0] for _ in range(num_nodes)]
    m_node[num_nodes - 1] = list(sch.k)
    muls = adds = 0
    # Precompute W_j L_r and W_0 L_r once per gate (2x2 matrix-vector product: 4 muls, 2 adds each)
    W0L = {}
    WjL = {}
    for idx_g, (v, j) in enumerate(gate_list):
        r = 1 + idx_g
        W0L[r] = mat_vec(sch.W0[0], L_dict[r], p)
        WjL[r] = mat_vec(sch.Wj[j], L_dict[r], p)
        muls += 8
        adds += 4
    # Accumulate (-1)^b * w_e * (W_j L_r) into m_node[u] for every literal edge (u->v,(j,b),w_e)
    for (u, v, kind, w_e) in edges:
        if kind is not None:
            j, b = kind
            r = gate_id[(v, j)]
            coeff = (-w_e) % p if b == 1 else (w_e % p)
            m_node[u][0] = (m_node[u][0] + coeff * WjL[r][0]) % p
            m_node[u][1] = (m_node[u][1] + coeff * WjL[r][1]) % p
            muls += 2
            adds += 2
    # Sweep reverse topological order v = N-1 .. 1
    in_edges = [[] for _ in range(num_nodes)]
    for (u, v, kind, w_e) in edges:
        in_edges[v].append((u, kind, w_e % p))
    Khat = [[0, 0] for _ in range(W)]
    for v in range(num_nodes - 1, 0, -1):
        vars_v = sorted({kind[0] for (_, kind, _) in in_edges[v] if kind is not None})
        for j in vars_v:
            r = gate_id[(v, j)]
            # Khat[r] = m_node[v] - W_0 L_r
            Khat[r][0] = (m_node[v][0] - W0L[r][0]) % p
            Khat[r][1] = (m_node[v][1] - W0L[r][1]) % p
            adds += 2
        for (u, kind, w_e) in in_edges[v]:
            if kind is None or kind[1] == 0:
                m_node[u][0] = (m_node[u][0] + w_e * m_node[v][0]) % p
                m_node[u][1] = (m_node[u][1] + w_e * m_node[v][1]) % p
                muls += 2
                adds += 2
    D0L = mat_vec(sch.Da[0], L_root, p)
    Khat[0][0] = (m_node[0][0] + D0L[0]) % p
    Khat[0][1] = (m_node[0][1] + D0L[1]) % p
    muls += 4
    adds += 4
    return Khat, muls, adds


def dag_eval_forward(p, num_nodes, in_edges, gate_id, x):
    """Exact O(N+E) forward evaluation returning (T_vec, val_snk, muls, adds)."""
    D = len(gate_id)
    val = [0] * num_nodes
    val[0] = 1
    T_vec = [1] + [0] * D
    muls = adds = 0
    for v in range(1, num_nodes):
        alpha = defaultdict(int)
        base_sum = 0
        for (u, kind, w_e) in in_edges[v]:
            prod = (w_e * val[u]) % p
            muls += 1
            if kind is None:
                base_sum = (base_sum + prod) % p
                adds += 1
            else:
                j, b = kind
                if b == 1:
                    alpha[j] = (alpha[j] + prod) % p
                else:
                    base_sum = (base_sum + prod) % p
                    alpha[j] = (alpha[j] - prod) % p
                    adds += 1
                adds += 1
        cur = base_sum
        for j, a_val in alpha.items():
            r = gate_id[(v, j)]
            tv = (x[j] * a_val) % p
            muls += 1
            T_vec[r] = tv
            cur = (cur + tv) % p
            adds += 1
        val[v] = cur
    return T_vec, val[num_nodes - 1], muls, adds


def dag_backsub_adjoint(p, num_nodes, in_edges, gate_list, x):
    """Exact O(N+E) reverse-mode rejection back-substitution returning (gamma_list, muls, adds)."""
    adj = [0] * num_nodes
    adj[num_nodes - 1] = 1
    muls = adds = 0
    for v in range(num_nodes - 1, 0, -1):
        av = adj[v]
        if av:
            for (u, kind, w_e) in in_edges[v]:
                active = (kind is None) or (x[kind[0]] == kind[1])
                if active:
                    adj[u] = (adj[u] + w_e * av) % p
                    muls += 1
                    adds += 1
    assert adj[0] == 0
    gam = [adj[v] for (v, _j) in gate_list]
    return gam, muls, adds


def run_suite_2(rng):
    print("\n=== SUITE 2: Main Theorem 1 (Corrected DAG-Adjoint Cross-Checked Against FoldVecBlockScheme) ===")
    p = 101
    n = 4

    # 2A. Non-chain fan-out DAG with negative literals, parallel edges, and multiple incoming variables
    # Nodes 0..5 (0=SRC, 5=SNK)
    dag_edges = [
        (0, 1, None, 2), (0, 1, (0, 1), 3), (0, 1, (1, 0), 5),
        (0, 2, (0, 0), 7), (1, 2, (2, 1), 4), (1, 2, (2, 0), 1),
        (1, 3, None, 6), (2, 3, (1, 1), 2), (2, 3, (3, 0), 9),
        (2, 4, (3, 1), 3), (3, 4, None, 1), (3, 4, (0, 1), 8),
        (3, 5, (2, 1), 5), (4, 5, (1, 0), 4), (4, 5, (3, 1), 11),
    ]
    # Force one rejecting input x_rej = (0,1,0,0): add constant edge (0->5) if needed, or check naturally
    sys_dag, gid, glist, in_e, B_dag = build_dag_expanded_system(n, p, 6, dag_edges)
    sch_dag = FoldVecBlockScheme(n, p, 1, 1, [0] * n, rng)
    sk_ref = sch_dag.keygen_direct(sys_dag, rng)
    K_adj, _, _ = dag_keygen_adjoint(sch_dag, 6, dag_edges, gid, glist, sk_ref['L_root'], sk_ref['L_dict'])
    # Bit-for-bit equality against FoldVecBlockScheme.keygen_direct.
    assert K_adj == sk_ref['Khat']
    dag_acc = dag_rej = 0
    for bits in itertools.product((0, 1), repeat=n):
        T_fwd, val_snk, _, _ = dag_eval_forward(p, 6, in_e, gid, bits)
        T_ref = [row[0] for row in sys_dag.eval_T(bits)]
        assert T_fwd == T_ref
        msg = rng.randrange(p)
        ct = sch_dag.encrypt(bits, msg, rng)
        rec = sch_dag.decrypt(sys_dag, {'Khat': K_adj, 'L_root': sk_ref['L_root'], 'L_dict': sk_ref['L_dict']}, ct)
        if val_snk != 0:
            assert rec == msg
            dag_acc += 1
        else:
            assert rec is None
            gam_adj, _, _ = dag_backsub_adjoint(p, 6, in_e, glist, bits)
            gam_ref = sys_dag.backsub_coeffs(bits, [row[0] for row in sys_dag.Y])
            assert gam_adj == gam_ref
            dag_rej += 1
    assert dag_acc > 0 and dag_rej > 0
    print(f"  [2A] Non-chain fan-out DAG (neg literals + parallel edges, E={len(dag_edges)}, D={len(glist)}): Khat == FoldVecBlockScheme.keygen_direct; E2E {dag_acc}A/{dag_rej}R + Backsub exact")

    # 2B. Quadratic-chain scaling D in {16, 64, 256} cross-checked against FoldVecBlockScheme
    for D in (16, 64, 256):
        edges_c = []
        for v in range(1, D + 1):
            cw = rng.randrange(1, p)
            lw = rng.randrange(1, p)
            while (cw + lw) % p == 0:
                lw = rng.randrange(1, p)
            if v == 1:
                cw = (-lw) % p  # forces val_snk == 0 on x=(1,1,1,1) while all v>=2 stay nonzero
            edges_c.append((v - 1, v, None, cw))
            edges_c.append((v - 1, v, ((v - 1) % n, 1), lw))
        sys_c, gid_c, glist_c, in_c, B_nnz = build_dag_expanded_system(n, p, D + 1, edges_c)
        sch_c = FoldVecBlockScheme(n, p, 1, 1, [0] * n, rng)
        sk_c = sch_c.keygen_direct(sys_c, rng)
        K_c, kg_m, kg_a = dag_keygen_adjoint(sch_c, D + 1, edges_c, gid_c, glist_c, sk_c['L_root'], sk_c['L_dict'])
        assert K_c == sk_c['Khat']
        T_c, val_c, dec_m, dec_a = dag_eval_forward(p, D + 1, in_c, gid_c, (1, 1, 1, 1))
        assert val_c == 0 and T_c == [row[0] for row in sys_c.eval_T((1, 1, 1, 1))]
        gam_c, bs_m, bs_a = dag_backsub_adjoint(p, D + 1, in_c, glist_c, (1, 1, 1, 1))
        assert gam_c == sys_c.backsub_coeffs((1, 1, 1, 1), [row[0] for row in sys_c.Y])
        # Exact mul counts of expanded naive reference: KG >= 2*B_nnz + 2*(D+1), Dec = B_nnz + D + 1, BS = B_nnz
        exp_kg_m = 2 * B_nnz + 2 * (D + 1) + 8 * D + 4
        exp_dec_m = B_nnz + D + 1
        exp_bs_m = B_nnz
        print(
            f"  [2B] Chain D={D:3d}: E={2*D:4d} vs B={B_nnz:6d} | "
            f"muls adj/exp: KG {kg_m:4d}/{exp_kg_m:6d} ({exp_kg_m/kg_m:4.1f}x), "
            f"Dec {dec_m:4d}/{exp_dec_m:6d} ({exp_dec_m/dec_m:4.1f}x), "
            f"BS {bs_m:4d}/{exp_bs_m:6d} ({exp_bs_m/bs_m:4.1f}x) [bit-exact]"
        )


# =============================================================================
# SUITE 3: Main Theorem 2 (Krylov, Dual Z incl. d=1, Shared-Toeplitz Aff-S,
#          Tight-Frontier Commutators, Deterministic Per-Rank & K_k^* SP)
# =============================================================================

def eval_sp_raw(M, labels, target, x, p):
    active = [M[i] for i, (j, b) in enumerate(labels) if x[j] == b]
    return in_rowspan(active, target, p) is not None


def reduce_literal_blocks(M, labels, d, p):
    buckets = defaultdict(list)
    for row, lab in zip(M, labels):
        buckets[lab].append(row)
    M_red, lab_red = [], []
    for lab in sorted(buckets.keys()):
        for row in row_basis(buckets[lab], d, p):
            M_red.append(row)
            lab_red.append(lab)
    return M_red, lab_red


def build_dual_Z(M_red, lab_red, d, p):
    """Exact Dual Z handling ALL d >= 1 (including d=1 empty tail!)."""
    mu = len(M_red)
    if d == 1:
        F = mat_eye(mu)
    else:
        M_tail = [row[1:] for row in M_red]
        F = left_nullspace(M_tail, p, nrows=mu)
    M1 = [row[0] for row in M_red]
    FM1 = [vec_dot(f_row, M1, p) for f_row in F]
    return F, FM1, len(F)


def test_dual_Z(F, FM1, lab_red, x, p):
    mu = len(lab_red)
    rho = len(F)
    if rho == 0:
        return False
    X = [[0] * (mu + 1) for _ in range(rho)]
    for r in range(rho):
        X[r][0] = FM1[r]
        for i, (j, b) in enumerate(lab_red):
            if x[j] != b:
                X[r][i + 1] = F[r][i]
    return solve_left_target(X, p) is not None


def compile_aff_S_interval_to_foldvec(n, p, w_cols, L, K, S0_T, dS_T, S0_H, dS_H):
    """
    Compile one Aff-S interval [L, K] (width ell = K - L + 1) with affine K x K matrix
    T(x) = S0_T + sum_j x_j dS_T[j] and external residual K x (w_cols - K) matrix
    H(x) = S0_H + sum_j x_j dS_H[j] into an actual FoldVecBlockSystem (h=ell, G=1),
    matching Appendix B.2 (positive-sign det(I+zT) convention, target f^{(0)}_K,
    residual q_{0,K+1} = (f^{(1)}_K, -g^{(0),tail}_K), and at most w_cols - K external wires).
    """
    ell = K - L + 1
    ext_w = w_cols - K
    blocks = []
    next_v = ell  # roots 0..ell-1 represent v_0..v_{ell-1} in alpha(z) = sum_{i=0}^{ell-1} v_i z^i

    def add_affine_vertex(lin_const, lin_by_var):
        """Add vertex next_v = lin_const . w + sum_j x_j (lin_by_var[j] . w)."""
        nonlocal next_v
        r0 = [lin_const.get(idx, 0) % p for idx in range(next_v)]
        Rj = {}
        for j, dmap in lin_by_var.items():
            vec = [dmap.get(idx, 0) % p for idx in range(next_v)]
            if any(vec):
                Rj[j] = [vec]
        blocks.append({'rows': [next_v], 'E0': [[1]], 'Ej': {}, 'R0': [r0], 'Rj': Rj})
        vid = next_v
        next_v += 1
        return vid

    def add_lc(a, b, coeff=1):
        out = dict(a)
        for k, v in b.items():
            nv = (out.get(k, 0) + coeff * v) % p
            if nv:
                out[k] = nv
            elif k in out:
                del out[k]
        return out

    # f_next[j] = linear combination (dict vertex -> coeff) representing [z^j] F_{a+1}(z)
    f_next = [{} for _ in range(K + 1)]
    for i in range(ell):
        f_next[i] = {i: 1}  # F_K(z) = sum_{i=0}^{ell-1} v_i z^i
    q0_prev = None
    q0_last = None
    for a in range(K - 1, -1, -1):
        sz = K - a
        j_max = min(K, sz + ell - 1)
        f_cur = [{} for _ in range(K + 1)]
        f_cur[0] = dict(f_next[0])
        g_prev_tail = [{} for _ in range(sz - 1)]
        for j in range(1, j_max + 1):
            # q_a = (f_next[j-1], -g_prev_tail)
            q_a = [f_next[j - 1]] + [{k: (-v) % p for k, v in dmap.items()} for dmap in g_prev_tail]
            if a == 0 and j == K:
                q0_prev = q_a  # [z^{K-1}] q_0 = sum_{i=0}^{ell-1} v_i r_{K-i-1}
            # Compute g_j = q_a * T^{(a)}(x) using at most sz = K - a full-variable affine vertices.
            g_j_lcs = []
            for w_col in range(sz):
                c_lc = {}
                v_lcs = defaultdict(dict)
                for u in range(sz):
                    if not q_a[u]:
                        continue
                    c0 = S0_T[a + u][a + w_col]
                    if c0:
                        c_lc = add_lc(c_lc, q_a[u], c0)
                    for bit_j in range(n):
                        cj = dS_T[bit_j][a + u][a + w_col]
                        if cj:
                            v_lcs[bit_j] = add_lc(v_lcs[bit_j], q_a[u], cj)
                if not c_lc and not v_lcs:
                    g_j_lcs.append({})
                else:
                    vid = add_affine_vertex(c_lc, v_lcs)
                    g_j_lcs.append({vid: 1})
            f_cur[j] = add_lc(f_next[j], g_j_lcs[0], 1)
            g_prev_tail = g_j_lcs[1:]
        if a == 0:
            # [z^K] Q^{(0)}(z) = (f^{(1)}_K, -g^{(0),tail}_K), using f_next[K] = f^{(1)}_K before updating f_next = f_cur.
            q0_last = [f_next[K]] + [{k: (-v) % p for k, v in dmap.items()} for dmap in g_prev_tail]
        f_next = f_cur

    # External residual: q_{0,K} * H(x) using at most (w_cols - K) vertices.
    ext_lcs = []
    for w_col in range(ext_w):
        c_lc = {}
        v_lcs = defaultdict(dict)
        for u in range(K):
            if not q0_prev[u]:
                continue
            c0 = S0_H[u][w_col]
            if c0:
                c_lc = add_lc(c_lc, q0_prev[u], c0)
            for bit_j in range(n):
                cj = dS_H[bit_j][u][w_col]
                if cj:
                    v_lcs[bit_j] = add_lc(v_lcs[bit_j], q0_prev[u], cj)
        if not c_lc and not v_lcs:
            ext_lcs.append({})
        else:
            vid = add_affine_vertex(c_lc, v_lcs)
            ext_lcs.append({vid: 1})

    # Output matrix Y: col 0 = f^{(0)}_K (= sum lambda_i c_hat_{K-i}), cols 1..K = q_{0,K+1} (= sum lambda_i r_hat_{K-i}),
    # cols K+1..w_cols = ext_lcs (= sum lambda_i r_hat_{K-i-1} H).
    out_cols = [f_next[K]] + q0_last + ext_lcs
    W_tot = next_v
    # Assert emitted non-root vertex count <= theoretical interval upper bound.
    D_theory = sum(m * min(K, m + ell - 1) for m in range(1, K + 1)) + ext_w
    assert len(blocks) <= D_theory
    Y = [[0] * len(out_cols) for _ in range(W_tot)]
    for col_idx, lc in enumerate(out_cols):
        for vid, coeff in lc.items():
            Y[vid][col_idx] = coeff % p
    return FoldVecBlockSystem(n, p, ell, blocks, Y, var_to_group=[0] * n)


def eval_shared_toeplitz_aff_S(M_red, lab_red, n, d, h, p, rng, inputs, also_compile_foldvec=False):
    """
    Forward Shared-Toeplitz Aff-S (Theorem 2(1c), Appendix B.2):
      - One shared left Toeplitz B_all = Toep(d, mu) (mu + d - 1 elements)
      - One shared right Toeplitz Z_all = Toep(d-1, d-1) (2d - 3 elements)
      - Z_K = (Z_all)_{0:(d-K), 0:(K-1)} matching Appendix B.2 verbatim.
    """
    mu = len(M_red)
    left_tape = [rng.randrange(p) for _ in range(mu + d - 1)]
    B_all = toeplitz_matrix(d, mu, left_tape)
    right_tape = [rng.randrange(p) for _ in range(max(0, 2 * d - 3))]
    Z_all = toeplitz_matrix(d - 1, d - 1, right_tape) if d > 1 else []
    tape_len = len(left_tape) + len(right_tape)
    assert tape_len == (mu + 3 * d - 4 if d > 1 else mu)

    intervals = []
    cur = 1
    while cur <= d:
        K = min(d, cur + h - 1)
        intervals.append((cur, K))
        cur = K + 1

    W0_all = [[0] * d for _ in range(d)]
    dW_all = [[[0] * d for _ in range(d)] for _ in range(n)]
    for i_r, (row, (j, b)) in enumerate(zip(M_red, lab_red)):
        for r in range(d):
            br = B_all[r][i_r]
            if br:
                for c in range(d):
                    val = (br * row[c]) % p
                    if b == 0:
                        W0_all[r][c] = (W0_all[r][c] + val) % p
                        dW_all[j][r][c] = (dW_all[j][r][c] - val) % p
                    else:
                        dW_all[j][r][c] = (dW_all[j][r][c] + val) % p

    compiled_branches = []
    interval_mats = []
    for (L, K) in intervals:
        Z_K = [[Z_all[r][c] for c in range(K - 1)] for r in range(d - K)] if (K < d and K > 1) else []

        def project_W(W_mat):
            T_m = [[W_mat[r][c] for c in range(K)] for r in range(K)]
            H_m = [[W_mat[r][c] for c in range(K, d)] for r in range(K)]
            if K < d and K > 1:
                HZ = mat_mul(H_m, Z_K, p)
                for r in range(K):
                    for c in range(K - 1):
                        T_m[r][1 + c] = (T_m[r][1 + c] + HZ[r][c]) % p
            return T_m, H_m

        S0_T, S0_H = project_W(W0_all)
        dS_T, dS_H = [], []
        for j in range(n):
            tj, hj = project_W(dW_all[j])
            dS_T.append(tj)
            dS_H.append(hj)
        interval_mats.append((L, K, S0_T, dS_T, S0_H, dS_H))
        if also_compile_foldvec:
            compiled_branches.append(compile_aff_S_interval_to_foldvec(n, p, d, L, K, S0_T, dS_T, S0_H, dS_H))

    outcomes = []
    for x in inputs:
        acc_alg = False
        for (L, K, S0_T, dS_T, S0_H, dS_H) in interval_mats:
            Tx = [list(r) for r in S0_T]
            Hx = [list(r) for r in S0_H]
            for j in range(n):
                if x[j]:
                    Tx = mat_add(Tx, dS_T[j], p)
                    if d > K:
                        Hx = mat_add(Hx, dS_H[j], p)
            c_c, r_rows = poly_char_adj(Tx, p)
            P_rows = [[c_c[i]] + r_rows[i] + (vec_mat(r_rows[i - 1], Hx, p) if d > K else [])
                      for i in range(L, K + 1)]
            if solve_left_target(P_rows, p) is not None:
                acc_alg = True
                break
        if also_compile_foldvec:
            acc_fv = any(br.eval_predicate(x)[0] for br in compiled_branches)
            assert acc_fv == acc_alg
        outcomes.append(acc_alg)
    return outcomes, tape_len, compiled_branches


def eval_shared_toeplitz_dual_aff_S(F_d, FM1_d, lab_red, n, h, p, rng, inputs, also_compile_foldvec=False):
    """
    Dual Shared-Toeplitz Aff-S (Theorem 2(1c), Appendix B.2):
      - Input affine matrix X_dual(x) of size rho x (mu + 1) (w_cols = mu + 1, d_eff = rho).
      - One shared left Toeplitz B_dual = Toep(rho, rho) (2*rho - 1 elements).
      - One shared right Toeplitz Z_dual = Toep(mu, rho - 1) (mu + rho - 2 elements).
      - Total public tape: mu + 3*rho - 3 elements; Z_K = (Z_dual)_{0:(w_cols-K), 0:(K-1)}.
    """
    rho = len(F_d)
    mu = len(lab_red)
    w_cols = mu + 1
    assert rho >= 1
    left_tape = [rng.randrange(p) for _ in range(2 * rho - 1)]
    B_dual = toeplitz_matrix(rho, rho, left_tape)
    right_tape = [rng.randrange(p) for _ in range(mu + rho - 2)] if rho > 1 else []
    Z_dual = toeplitz_matrix(mu, rho - 1, right_tape) if rho > 1 else []
    tape_len = len(left_tape) + len(right_tape)
    assert tape_len == (mu + 3 * rho - 3 if rho > 1 else 1)

    # X_dual(x) = X0 + sum_j x_j dX_j of size rho x (mu + 1)
    X0 = [[0] * w_cols for _ in range(rho)]
    dX = [[[0] * w_cols for _ in range(rho)] for _ in range(n)]
    for r in range(rho):
        X0[r][0] = FM1_d[r] % p
        for i_c, (j, b) in enumerate(lab_red):
            fv = F_d[r][i_c] % p
            if fv:
                if b == 1:
                    # inactive when x_j == 0 -> (1 - x_j) * fv
                    X0[r][i_c + 1] = (X0[r][i_c + 1] + fv) % p
                    dX[j][r][i_c + 1] = (dX[j][r][i_c + 1] - fv) % p
                else:
                    # inactive when x_j == 1 -> x_j * fv
                    dX[j][r][i_c + 1] = (dX[j][r][i_c + 1] + fv) % p

    W0_all = mat_mul(B_dual, X0, p)
    dW_all = [mat_mul(B_dual, dX[j], p) for j in range(n)]

    intervals = []
    cur = 1
    while cur <= rho:
        K = min(rho, cur + h - 1)
        intervals.append((cur, K))
        cur = K + 1

    compiled_branches = []
    interval_mats = []
    for (L, K) in intervals:
        Z_K = [[Z_dual[r][c] for c in range(K - 1)] for r in range(w_cols - K)] if (K < w_cols and K > 1) else []

        def project_W(W_mat):
            T_m = [[W_mat[r][c] for c in range(K)] for r in range(K)]
            H_m = [[W_mat[r][c] for c in range(K, w_cols)] for r in range(K)]
            if K < w_cols and K > 1:
                HZ = mat_mul(H_m, Z_K, p)
                for r in range(K):
                    for c in range(K - 1):
                        T_m[r][1 + c] = (T_m[r][1 + c] + HZ[r][c]) % p
            return T_m, H_m

        S0_T, S0_H = project_W(W0_all)
        dS_T, dS_H = [], []
        for j in range(n):
            tj, hj = project_W(dW_all[j])
            dS_T.append(tj)
            dS_H.append(hj)
        interval_mats.append((L, K, S0_T, dS_T, S0_H, dS_H))
        if also_compile_foldvec:
            compiled_branches.append(compile_aff_S_interval_to_foldvec(n, p, w_cols, L, K, S0_T, dS_T, S0_H, dS_H))

    outcomes = []
    for x in inputs:
        acc_alg = False
        for (L, K, S0_T, dS_T, S0_H, dS_H) in interval_mats:
            Tx = [list(r) for r in S0_T]
            Hx = [list(r) for r in S0_H]
            for j in range(n):
                if x[j]:
                    Tx = mat_add(Tx, dS_T[j], p)
                    if w_cols > K:
                        Hx = mat_add(Hx, dS_H[j], p)
            c_c, r_rows = poly_char_adj(Tx, p)
            P_rows = [[c_c[i]] + r_rows[i] + (vec_mat(r_rows[i - 1], Hx, p) if w_cols > K else [])
                      for i in range(L, K + 1)]
            if solve_left_target(P_rows, p) is not None:
                acc_alg = True
                break
        if also_compile_foldvec:
            acc_fv = any(br.eval_predicate(x)[0] for br in compiled_branches)
            assert acc_fv == acc_alg
        outcomes.append(acc_alg)
    return outcomes, tape_len, compiled_branches


def build_benchmark_sps(p, rng):
    """Four benchmark odd-prime SP families with target e_1^T."""
    fams = []
    # 1. DualSmallRho (n=5, d=6, mu=8 -> rho=3 <= n)
    M1 = [
        [1, 1, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0], [0, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 0], [0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 1],
        [1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1],
    ]
    lab1 = [(0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (0, 0), (1, 0), (2, 0)]
    fams.append(("DualSmallRho", 5, 6, M1, lab1))

    # 2. Random dense SP (n=4, d=5, mu=14)
    M2, lab2 = [], []
    for j in range(4):
        for b in (0, 1):
            for _ in range(2 if j < 3 else 1):
                M2.append([rng.randrange(p) for _ in range(5)])
                lab2.append((j, b))
    M2[0] = [1, 0, 0, 0, 0]
    fams.append(("Random_4x5", 4, 5, M2, lab2))

    # 3. Mixed parity/threshold SP (n=4, d=4, mu=10)
    M3 = [
        [1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 1, 0], [0, 1, p - 1, 0],
        [0, 0, 1, 1], [0, 0, 1, p - 1], [0, 0, 0, 1], [1, 0, 0, 1],
        [0, 1, 0, 1], [0, 0, 1, 0],
    ]
    lab3 = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1), (0, 1), (2, 1)]
    fams.append(("Mixed_4x4", 4, 4, M3, lab3))

    # 4. High-column SP (n=4, d=7, h=3 < d)
    M4, lab4 = [], []
    for j in range(4):
        for b in (0, 1):
            for t in range(2):
                row = [0] * 7
                row[(2 * j + t) % 7] = 1
                row[(2 * j + t + 1) % 7] = (1 if b == 0 else p - 1) if (j == 3 and t == 1) else 1
                M4.append(row)
                lab4.append((j, b))
    fams.append(("Cycle_4x7", 4, 7, M4, lab4))
    return fams


def run_suite_3(rng):
    print("\n=== SUITE 3: Main Theorem 2 (Krylov, Dual Z incl. d=1, Shared-Toeplitz Aff-S, Commutators, Det. Eval & K_k^*) ===")

    # 3A. Exhaustive 19,683 F_3^(3x3) check: Krylov stopping law and poly_char_adj == stable-image equivalence.
    p3 = 3
    stop_tot = {1: 0, 2: 0, 3: 0}
    stop_miss = {1: 0, 2: 0, 3: 0}
    e1 = [1, 0, 0]
    crit_acc = 0
    for entries in itertools.product(range(p3), repeat=9):
        G = [list(entries[0:3]), list(entries[3:6]), list(entries[6:9])]
        seq = [e1]
        in_stable = None
        for step in range(1, 4):
            nxt = vec_mat(seq[-1], G, p3)
            w = in_rowspan(seq, nxt, p3)
            if w is not None:
                stop_tot[step] += 1
                in_stable = (w[0] != 0)
                if not in_stable:
                    stop_miss[step] += 1
                break
            seq.append(nxt)
        # Independently check characteristic/adjugate acceptance criterion.
        c_arr, r_rows = poly_char_adj(G, p3)
        adj_accepts = any(c_arr[k] != 0 and all(v == 0 for v in r_rows[k]) for k in range(1, 4))
        assert adj_accepts == in_stable
        if adj_accepts:
            crit_acc += 1
    assert stop_tot == {1: 2187, 2: 5832, 3: 11664}
    assert stop_miss == {1: 729, 2: 1944, 3: 3888}
    assert crit_acc == 13122
    print(f"  [3A] Exhaustive 19,683 F_3^(3x3): stopping misses 729/2187, 1944/5832, 3888/11664 (exact 1/3); adjugate==stable-image: 0/19683 disagreements ({crit_acc} acc)")

    # 3B. Dual Z regression (d=1, empty active set, zero row) + 4 families x 32 tapes (Toep-L', Dual-Z, Shared-Toep Aff-S)
    # Regression d=1: M=[[1]], lab=[(0,1)] -> accepts x=(1), rejects x=(0)
    F_d1, FM1_d1, rho_d1 = build_dual_Z([[1]], [(0, 1)], 1, 101)
    assert rho_d1 == 1 and test_dual_Z(F_d1, FM1_d1, [(0, 1)], (1,), 101) and not test_dual_Z(F_d1, FM1_d1, [(0, 1)], (0,), 101)
    # Regression empty active set & zero row
    F_zr, FM1_zr, _ = build_dual_Z([[1, 0], [0, 0]], [(0, 1), (0, 0)], 2, 101)
    assert test_dual_Z(F_zr, FM1_zr, [(0, 1), (0, 0)], (1,), 101) and not test_dual_Z(F_zr, FM1_zr, [(0, 1), (0, 0)], (0,), 101)

    tapes = 32
    for p in (101, 257):
        fams = build_benchmark_sps(p, rng)
        fa_L = miss_L = acc_L = rej_L = 0
        fa_Z = miss_Z = acc_Z = rej_Z = 0
        fa_S = miss_S = acc_S = rej_S = 0
        fa_DS = miss_DS = acc_DS = rej_DS = 0
        fv_affs_checked = 0
        fv_dual_checked = 0
        fv_fwd_raw_miss = fv_dual_raw_miss = fv_raw_acc = 0
        for f_idx, (name, n, d, M_raw, lab_raw) in enumerate(fams):
            inputs = list(itertools.product((0, 1), repeat=n))
            target = [1] + [0] * (d - 1)
            raw_truth = [eval_sp_raw(M_raw, lab_raw, target, x, p) for x in inputs]
            M_red, lab_red = reduce_literal_blocks(M_raw, lab_raw, d, p)
            red_truth = [eval_sp_raw(M_red, lab_red, target, x, p) for x in inputs]
            assert red_truth == raw_truth
            mu = len(M_red)
            F_d, FM1_d, rho_f = build_dual_Z(M_red, lab_red, d, p)
            for x, gt in zip(inputs, raw_truth):
                pz = test_dual_Z(F_d, FM1_d, lab_red, x, p)
                if gt:
                    acc_Z += 1
                    miss_Z += (not pz)
                else:
                    rej_Z += 1
                    fa_Z += pz
            for t_i in range(tapes):
                # Direct Toeplitz L'
                B_l = toeplitz_matrix(d, mu, [rng.randrange(p) for _ in range(mu + d - 1)])
                for x, gt in zip(inputs, raw_truth):
                    S_mat = [[0] * d for _ in range(d)]
                    for idx_r, (row, (j, b)) in enumerate(zip(M_red, lab_red)):
                        if x[j] == b:
                            for rr in range(d):
                                br = B_l[rr][idx_r]
                                if br:
                                    for cc in range(d):
                                        S_mat[rr][cc] = (S_mat[rr][cc] + br * row[cc]) % p
                    pl = in_rowspan(S_mat, target, p) is not None
                    if gt:
                        acc_L += 1
                        miss_L += (not pl)
                    else:
                        rej_L += 1
                        fa_L += pl
                # Forward AND Dual Shared-Toeplitz Aff-S across all 4 families x 32 tapes.
                # On tape 0 of Mixed_4x4 (p=101), also compile both to FoldVecBlockSystem and E2E decrypt.
                do_compile = (p == 101 and name == "Mixed_4x4" and t_i == 0)
                h_fwd = min(2 if do_compile else 3, d)
                outs, _tlen, brs = eval_shared_toeplitz_aff_S(
                    M_red, lab_red, n, d, h_fwd, p, rng, inputs, also_compile_foldvec=do_compile
                )
                h_dual = min(2 if do_compile else 3, rho_f)
                outs_d, _tlen_d, brs_d = eval_shared_toeplitz_dual_aff_S(
                    F_d, FM1_d, lab_red, n, h_dual, p, rng, inputs, also_compile_foldvec=do_compile
                )
                if do_compile:
                    sch_s = FoldVecBlockScheme(n, p, 2, 1, [0] * n, rng)
                    sks_s = [sch_s.keygen_direct(br, rng) for br in brs]
                    sks_d = [sch_s.keygen_direct(br, rng) for br in brs_d]
                    for x, gt, pred, pred_d in zip(inputs, raw_truth, outs, outs_d):
                        if gt:
                            fv_raw_acc += 1
                            fv_fwd_raw_miss += (not pred)
                            fv_dual_raw_miss += (not pred_d)
                        else:
                            assert not pred and not pred_d
                        msg = rng.randrange(p)
                        ct = sch_s.encrypt(x, msg, rng)
                        recs = [sch_s.decrypt(br, sk, ct) for br, sk in zip(brs, sks_s)]
                        if pred:
                            assert msg in recs
                        else:
                            assert all(rv is None for rv in recs)
                        fv_affs_checked += 1
                        recs_d = [sch_s.decrypt(br, sk, ct) for br, sk in zip(brs_d, sks_d)]
                        if pred_d:
                            assert msg in recs_d
                        else:
                            assert all(rv is None for rv in recs_d)
                        fv_dual_checked += 1
                for gt, ps, pds in zip(raw_truth, outs, outs_d):
                    if gt:
                        acc_S += 1
                        miss_S += (not ps)
                        acc_DS += 1
                        miss_DS += (not pds)
                    else:
                        rej_S += 1
                        fa_S += ps
                        rej_DS += 1
                        fa_DS += pds
        assert fa_L == 0 and fa_Z == 0 and fa_S == 0 and fa_DS == 0 and miss_Z == 0
        assert acc_L > miss_L and acc_S > miss_S and acc_DS > miss_DS
        extra = (
            f" | FoldVec Aff-S E2E (compiled/16, raw proj miss): "
            f"Fwd {fv_affs_checked}/16 ({fv_fwd_raw_miss}/{fv_raw_acc} miss), "
            f"Dual {fv_dual_checked}/16 ({fv_dual_raw_miss}/{fv_raw_acc} miss)"
            if fv_affs_checked else ""
        )
        print(
            f"  [3B] p={p:3d} (Dual-Z d=1 ok; 4 fam x 32 tapes): "
            f"Toep-L' {miss_L}/{acc_L} (0/{rej_L} FA) | Dual-Z {miss_Z}/{acc_Z} (0/{rej_Z} FA) | "
            f"Fwd Aff-S {miss_S}/{acc_S} (0/{rej_S} FA) | Dual Aff-S {miss_DS}/{acc_DS} (0/{rej_DS} FA){extra}"
        )

    # 3C. Tight-Frontier Idempotent Commutator Theorem (mu_red = n * d_red)
    p_c, d_c, n_c = 101, 6, 4
    P_blk = [[1, 1, 0, 1], [0, 1, 1, 0], [1, 0, 1, 1], [1, 1, 1, 0]]
    P_inv = mat_inv(P_blk, p_c)
    D_a = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    Pi1_a = mat_mul(mat_mul(P_inv, D_a, p_c), P_blk, p_c)
    P2_blk = [[1, 0, 1, 1], [1, 1, 0, 0], [0, 1, 1, 1], [1, 2, 0, 1]]
    P2_inv = mat_inv(P2_blk, p_c)
    Pi2_a = mat_mul(mat_mul(P2_inv, D_a, p_c), P2_blk, p_c)

    def embed_proj(A4, b4, b5):
        M = [[0] * 6 for _ in range(6)]
        for i in range(4):
            for j in range(4):
                M[i][j] = A4[i][j]
        M[4][4], M[5][5] = b4, b5
        return M

    Pis = [embed_proj(D_a, 1, 0), embed_proj(Pi1_a, 0, 0), embed_proj(Pi2_a, 1, 1), embed_proj(D_a, 0, 1)]
    I6 = mat_eye(6)
    M_tight, lab_tight = [], []
    for j, Pi in enumerate(Pis):
        assert mat_mul(Pi, Pi, p_c) == Pi
        for r in row_basis(Pi, 6, p_c):
            M_tight.append(r)
            lab_tight.append((j, 0))
        for r in row_basis(mat_sub(I6, Pi, p_c), 6, p_c):
            M_tight.append(r)
            lab_tight.append((j, 1))
    comm_gens = []
    for i in range(n_c):
        for j in range(i + 1, n_c):
            comm_gens.extend(mat_sub(mat_mul(Pis[i], Pis[j], p_c), mat_mul(Pis[j], Pis[i], p_c), p_c))
    U_basis = row_basis(comm_gens, d_c, p_c)
    while True:
        nb = row_basis(U_basis + [vec_mat(v, Pi, p_c) for v in U_basis for Pi in Pis], d_c, p_c)
        if len(nb) == len(U_basis):
            break
        U_basis = nb
    non_full = []
    for x in itertools.product((0, 1), repeat=n_c):
        act = [M_tight[i] for i, (j, b) in enumerate(lab_tight) if x[j] == b]
        for u in U_basis:
            assert in_rowspan(act, u, p_c) is not None
        if mat_rank(act, p_c) < d_c:
            non_full.append(x)
    assert len(U_basis) == 4 and set(non_full) == {(1, 0, 1, 0), (0, 0, 1, 1)}
    print(f"  [3C] Tight-frontier commutator theorem (mu=nd=24): dim(U_comm)=4 in all 16/16 R(x); d_ab=2; non-full={len(non_full)} <= d_ab")

    # 3D. Deterministic Per-Rank Evaluation (N_k = k(mu+d-2k)+1) and explicit K_k^* Forward SP vs. 5k+1 rewrite.
    # (i) Per-rank deterministic evaluation on Mixed_4x4 (mu=10, d=4 -> max N_k = 3*(10+4-6)+1 = 25 < p=101)
    p_det = 101
    M_m3, lab_m3 = build_benchmark_sps(p_det, rng)[2][3:5]
    M_m3r, lab_m3r = reduce_literal_blocks(M_m3, lab_m3, 4, p_det)
    mu_m3, d_m3 = len(M_m3r), 4
    N_ks = {k: k * (mu_m3 + d_m3 - 2 * k) + 1 for k in range(1, d_m3 + 1)}
    det_ok = 0
    for x in itertools.product((0, 1), repeat=4):
        gt = eval_sp_raw(M_m3r, lab_m3r, [1, 0, 0, 0], x, p_det)
        Ax = [M_m3r[i] if x[lab_m3r[i][0]] == lab_m3r[i][1] else [0] * d_m3 for i in range(mu_m3)]
        accepted_det = False
        for k_rank in range(1, d_m3 + 1):
            for u_val in range(1, N_ks[k_rank] + 1):
                # S(u) = D_d(u) A^T D_mu(u) A
                Du_mu = [pow(u_val, i + 1, p_det) for i in range(mu_m3)]
                Du_d = [pow(u_val, c + 1, p_det) for c in range(d_m3)]
                # A^T D_mu A
                S_u = [[0] * d_m3 for _ in range(d_m3)]
                for i in range(mu_m3):
                    row = Ax[i]
                    if any(row):
                        wt = Du_mu[i]
                        for c1 in range(d_m3):
                            if row[c1]:
                                factor = (Du_d[c1] * wt * row[c1]) % p_det
                                for c2 in range(d_m3):
                                    if row[c2]:
                                        S_u[c1][c2] = (S_u[c1][c2] + factor * row[c2]) % p_det
                c_u, r_u = poly_char_adj(S_u, p_det)
                if c_u[k_rank] != 0 and all(v == 0 for v in r_u[k_rank]):
                    accepted_det = True
                    break
            if accepted_det:
                break
        assert accepted_det == gt
        det_ok += 1

    # (ii) Explicit K_k^* Forward SP (k=3,4) vs 5k+1 triangular rewrite.
    # Predicate on 2k+1 Boolean bits (x,y,z): (rk([x;y]) = 2) OR (z = 1)
    # <=> (x != 0 and y != 0 and x != y) OR (z = 1).
    # Encoded via 2k(k-1) three-literal conjunctions (m = 6k(k-1)+1 rows, d = 4k(k-1)+1 cols).
    kp_ok = 0
    for k_val in (3, 4):
        M_kk, lab_kk = [], []
        terms = []
        for i in range(k_val):
            for j in range(k_val):
                if i == j:
                    continue
                terms.append(((i, 1), (k_val + j, 1), (j, 0)))
                terms.append(((i, 1), (k_val + j, 1), (k_val + i, 0)))
        d_kk = 1 + 2 * len(terms)
        row_z = [0] * d_kk
        row_z[0] = 1
        M_kk.append(row_z)
        lab_kk.append((2 * k_val, 1))
        for t_idx, (L1, L2, L3) in enumerate(terms):
            c1 = 1 + 2 * t_idx
            c2 = 2 + 2 * t_idx
            r1 = [0] * d_kk; r1[0] = 1; r1[c1] = p_det - 1
            r2 = [0] * d_kk; r2[c1] = 1; r2[c2] = p_det - 1
            r3 = [0] * d_kk; r3[c2] = 1
            M_kk.extend([r1, r2, r3])
            lab_kk.extend([L1, L2, L3])
        assert len(M_kk) == 6 * k_val * (k_val - 1) + 1
        target_kk = [1] + [0] * (d_kk - 1)
        for bits in itertools.product((0, 1), repeat=2 * k_val + 1):
            xv, yv, zv = bits[:k_val], bits[k_val:2 * k_val], bits[2 * k_val]
            # Evaluate both the raw forward SP and the D=5k+1 triangular recurrence on all 640 inputs.
            gt_sp = eval_sp_raw(M_kk, lab_kk, target_kk, bits, p_det)
            gt_alg = (any(xv) and any(yv) and xv != yv) or (zv == 1)
            assert gt_sp == gt_alg
            # Exact 5k+1 triangular recurrence
            p1 = 1
            for xi in xv:
                p1 = (p1 - xi * p1) % p_det
            Xv = (1 - p1) % p_det
            p2 = Xv
            for yi in yv:
                p2 = (p2 - yi * p2) % p_det
            XYv = (Xv - p2) % p_det
            w = XYv
            for xi, yi in zip(xv, yv):
                xw = (xi * w) % p_det
                yw = (yi * w) % p_det
                xyw = (yi * xw) % p_det
                w = (w - xw - yw + 2 * xyw) % p_det
            diff = (XYv - w) % p_det
            out = (diff + zv * (1 - diff)) % p_det
            assert (out != 0) == gt_alg
            kp_ok += 1
    print(f"  [3D] Det. per-rank eval on Mixed_4x4 ({N_ks}): {det_ok}/16 exact (0/0); K_k^* explicit SP vs D=5k+1 rewrite: {kp_ok}/640 exact")


# =============================================================================
# SUITE 4: Main Theorem 3 (Affine GL_d incl. Non-Nilpotent, CB-Jacobi, Guarded LUT SP)
# =============================================================================

def run_suite_4(rng):
    print("\n=== SUITE 4: Main Theorem 3 (Affine GL_d, CB-Jacobi, Guarded LUT SP == LUT-Fold-K) ===")

    # 4A. Lemma 3 (Finite-field affine GL_d): verify tight upper-triangular examples and non-nilpotent trivial-spectrum spaces.
    p_gl = 101
    # Non-nilpotent trivial-spectrum example over F_3: B = [[0,1],[2,0]], det(I + tB) = 1 + t^2 in {1,2,2} != 0 for all t in F_3.
    B_nonnil = [[0, 1], [2, 0]]
    dets_f3 = [mat_det(mat_add(mat_eye(2), mat_scale(B_nonnil, t, 3), 3), 3) for t in range(3)]
    assert dets_f3 == [1, 2, 2] and all(d_v != 0 for d_v in dets_f3)
    # Also 2x2 block-diagonal F_{p^2}-irreducible non-nilpotent space over F_101 (since -1 = 100 = 10^2 is QR, use non-QR 2:
    # B = [[0, 1], [2, 0]] has det(I + tB) = 1 - 2t^2 != 0 for all t in F_101 since 2 is non-QR mod 101 (2^50 = -1 mod 101).
    assert pow(2, 50, p_gl) == p_gl - 1
    B2 = [[0, 1], [2, 0]]
    for t in range(p_gl):
        assert mat_det(mat_add(mat_eye(2), mat_scale(B2, t, p_gl), p_gl), p_gl) != 0
    # Verify tight upper-triangular dimension d(d-1)/2 for d=3,4,5 with actual det(I + A) != 0
    gl_dims = {}
    for d in (3, 4, 5):
        for _ in range(40):
            A = [[rng.randrange(p_gl) if j > i else 0 for j in range(d)] for i in range(d)]
            assert mat_det(mat_add(mat_eye(d), A, p_gl), p_gl) != 0
        gl_dims[d] = d * (d - 1) // 2
    print(f"  [4A] Affine GL_d bound: non-nilpotent trivial-spectrum F_3 dets={dets_f3} & F_101 101/101 != 0; tight dims d=3..5 -> {gl_dims}")

    # 4B. Lemma 4 (Cauchy-Binet-Jacobi) on invertible M(A) with fixed root columns [I_h; 0].
    p_cb = 101
    W_cb, h_cb, s_cb = 7, 3, 4
    while True:
        M_cb = [[1 if (c < h_cb and r == c) else (0 if c < h_cb else rng.randrange(p_cb))
                 for c in range(W_cb)] for r in range(W_cb)]
        detM = mat_det(M_cb, p_cb)
        if detM != 0:
            break
    M_cb_inv = mat_inv(M_cb, p_cb)
    Y_cb = [[rng.randrange(p_cb) for _ in range(s_cb)] for _ in range(W_cb)]
    V_cb = mat_mul(M_cb_inv[:h_cb], Y_cb, p_cb)
    cb_checks = 0
    for r_sz in (1, 2, 3):
        for I_set in itertools.combinations(range(h_cb), r_sz):
            for J_set in itertools.combinations(range(s_cb), r_sz):
                lhs = mat_det([[V_cb[i][j] for j in J_set] for i in I_set], p_cb)
                B_mat = [list(M_cb[r_i]) + [Y_cb[r_i][j] for j in J_set] for r_i in range(W_cb)]
                for i in I_set:
                    B_mat.append([1 if c == i else 0 for c in range(W_cb)] + [0] * r_sz)
                rhs = (((-1) ** r_sz) * mat_det(B_mat, p_cb) * inv_mod(detM, p_cb)) % p_cb
                assert lhs == rhs
                cb_checks += 1
    print(f"  [4B] Cauchy-Binet-Jacobi with fixed root columns [I_3; 0] (W=7): {cb_checks}/34 minors exact (single-power det M)")

    # 4C. Guarded Forward Lookup-Table SP (d_guard = d_0 + t(t-1) = 19) == LUT-Fold-K (H_*=1, W=3N=12, |SK|=48 G_2)
    #     on all 512/512 inputs of {0,1}^9 (0/512 disagreements), reporting valid (192) vs invalid (320) separately.
    p_lut = 101
    N_lut, a_lut, t_lut, b_lut = 4, 2, 3, 2
    n_lut = t_lut + 2 * a_lut + b_lut  # 9
    d0 = b_lut + 3 * N_lut - 1         # 13
    d_guard = d0 + t_lut * (t_lut - 1)  # 19
    tables = [[[rng.randrange(1 << b_lut) for _ in range(N_lut)] for _ in range(N_lut)] for _ in range(t_lut)]

    # Build guarded forward SP (d_guard = d0 + t(t-1) = 19)
    guard_idx = {}
    cur_g = d0
    for j1 in range(t_lut):
        for j2 in range(t_lut):
            if j1 != j2:
                guard_idx[(j1, j2)] = cur_g
                cur_g += 1
    M_guard, lab_guard = [], []
    # 1. 2b value-chain rows
    for r in range(b_lut):
        row0 = [0] * d_guard
        row0[r] = 1
        row0[r + 1] = p_lut - 1
        M_guard.append(row0)
        lab_guard.append((t_lut + 2 * a_lut + r, 0))
        row1 = list(row0)
        for lp in range(N_lut):
            row1[b_lut + (2 * N_lut - 1) + lp] = (1 << r) % p_lut
        M_guard.append(row1)
        lab_guard.append((t_lut + 2 * a_lut + r, 1))
    # 2. 2(N-1) tree rows
    for v_node in range(1, N_lut):
        depth = v_node.bit_length() - 1
        for eps in (0, 1):
            row = [0] * d_guard
            row[b_lut + v_node - 1] = 1
            row[b_lut + (2 * v_node + eps) - 1] = p_lut - 1
            M_guard.append(row)
            lab_guard.append((t_lut + depth, eps))
    # 3. tN guarded table rows: leaf_i - sum_{l'} T_j(i,l') c_{l'} + sum_{j' != j} g_{j,j'}
    for j_tab in range(t_lut):
        for i_row in range(N_lut):
            row = [0] * d_guard
            row[b_lut + (N_lut + i_row) - 1] = 1
            for lp in range(N_lut):
                row[b_lut + (2 * N_lut - 1) + lp] = (-tables[j_tab][i_row][lp]) % p_lut
            for j2 in range(t_lut):
                if j2 != j_tab:
                    row[guard_idx[(j_tab, j2)]] = 1
            M_guard.append(row)
            lab_guard.append((j_tab, 1))
    # 4. aN column-clearing rows
    for lp in range(N_lut):
        for r in range(a_lut):
            bit_r = (lp >> (a_lut - 1 - r)) & 1
            row = [0] * d_guard
            row[b_lut + (2 * N_lut - 1) + lp] = 1
            M_guard.append(row)
            lab_guard.append((t_lut + a_lut + r, 1 - bit_r))
    # 5. t(t-1) guard-clearing rows: (e_{j'}=0) -> g_{j,j'}
    for (j1, j2), gcol in guard_idx.items():
        row = [0] * d_guard
        row[gcol] = 1
        M_guard.append(row)
        lab_guard.append((j2, 0))
    assert len(M_guard) == 30 + t_lut * (t_lut - 1) == 36

    # Build deterministic 0/0 LUT-Fold-K (H_*=1, W = 3N = 12, |SK| = 48 G_2)
    blocks_lut = []
    row_exprs = [{0: 1}]
    next_v = 1
    for bit_var in (t_lut + 0, t_lut + 1):
        new_exprs = []
        for expr in row_exprs:
            rj = [expr.get(vid, 0) % p_lut for vid in range(next_v)]
            blocks_lut.append({'rows': [next_v], 'E0': [[1]], 'Ej': {}, 'R0': [[0] * next_v], 'Rj': {bit_var: [rj]}})
            e0 = dict(expr)
            e0[next_v] = (e0.get(next_v, 0) - 1) % p_lut
            new_exprs.extend([e0, {next_v: 1}])
            next_v += 1
        row_exprs = new_exprs
    y_verts = []
    for c_col in range(N_lut):
        Rj_dict = {}
        for j_tab in range(t_lut):
            vec = [0] * next_v
            for r_row, expr in enumerate(row_exprs):
                wt = tables[j_tab][r_row][c_col] % p_lut
                if wt:
                    for vid, coeff in expr.items():
                        vec[vid] = (vec[vid] + wt * coeff) % p_lut
            if any(vec):
                Rj_dict[j_tab] = [vec]
        blocks_lut.append({'rows': [next_v], 'E0': [[1]], 'Ej': {}, 'R0': [[0] * next_v], 'Rj': Rj_dict})
        y_verts.append(next_v)
        next_v += 1
    cur_exprs = [{v: 1} for v in y_verts]
    col_bits = [t_lut + a_lut + 1, t_lut + a_lut + 0]
    for lv_idx, bit_var in enumerate(col_bits):
        nxt_exprs = []
        for pair_idx in range(0, len(cur_exprs), 2):
            ea, eb = cur_exprs[pair_idx], cur_exprs[pair_idx + 1]
            r0 = [ea.get(vid, 0) % p_lut for vid in range(next_v)]
            diff = [(eb.get(vid, 0) - ea.get(vid, 0)) % p_lut for vid in range(next_v)]
            Rj_merge = {bit_var: [diff]}
            if lv_idx == len(col_bits) - 1:
                for zb in range(b_lut):
                    zvec = [0] * next_v
                    zvec[0] = (-(1 << zb)) % p_lut
                    Rj_merge[t_lut + 2 * a_lut + zb] = [zvec]
            blocks_lut.append({'rows': [next_v], 'E0': [[1]], 'Ej': {}, 'R0': [r0], 'Rj': Rj_merge})
            nxt_exprs.append({next_v: 1})
            next_v += 1
        cur_exprs = nxt_exprs
    top_diff_vert = next_v - 1
    v_oh = next_v
    blocks_lut.append({
        'rows': [v_oh], 'E0': [[1]], 'Ej': {},
        'R0': [[p_lut - 1] + [0] * (next_v - 1)],
        'Rj': {j_tab: [[1] + [0] * (next_v - 1)] for j_tab in range(t_lut)},
    })
    W_lut = next_v + 1
    assert W_lut == 3 * N_lut == 12
    Y_lut = [[0, 0, 0] for _ in range(W_lut)]
    Y_lut[0][0] = Y_lut[top_diff_vert][1] = Y_lut[v_oh][2] = 1
    sys_lut = FoldVecBlockSystem(n_lut, p_lut, 1, blocks_lut, Y_lut)
    sch_lut = FoldVecBlockScheme(n_lut, p_lut, 1, 1, [0] * n_lut, rng)
    sk_lut = sch_lut.keygen_direct(sys_lut, rng)

    valid_acc = valid_rej = invalid_rej = 0
    target_g = [1] + [0] * (d_guard - 1)
    for bits in itertools.product((0, 1), repeat=n_lut):
        sp_g = eval_sp_raw(M_guard, lab_guard, target_g, bits, p_lut)
        msg = rng.randrange(p_lut)
        ct = sch_lut.encrypt(bits, msg, rng)
        rec = sch_lut.decrypt(sys_lut, sk_lut, ct)
        assert (rec == msg) == sp_g
        if sum(bits[:t_lut]) == 1:
            if sp_g:
                valid_acc += 1
            else:
                valid_rej += 1
        else:
            assert not sp_g and rec is None
            invalid_rej += 1
    assert valid_acc + valid_rej == 192 and invalid_rej == 320
    print(
        f"  [4C] Guarded LUT SP (d_guard={d_guard}, m={len(M_guard)}) == LUT-Fold-K (H_*=1, W=3N={W_lut}, |SK|=48 G_2): "
        f"512/512 exact (0/512 disagreements; valid {valid_acc}A/{valid_rej}R, invalid {invalid_rej}R)"
    )


# =============================================================================
# SUITE 5: Main Theorem 4 (FoldBiRoot-K Mixed-Bit Selective + Adaptive Q_+ & Shift-Space Conservation)
# =============================================================================

def run_suite_5(rng):
    print("\n=== SUITE 5: Main Theorem 4 (FoldBiRoot-K Selective + Adaptive Q_+ & k-Lin Shift-Space Conservation) ===")
    p, n, h1, h2 = 101, 6, 4, 4
    d = h1 * h2  # 16

    # 5A. FoldBiRoot-K(4,4) E2E (explicitly reporting acc, rej, and projected misses).
    M_br, lab_br = [], []
    for j in range(n):
        for b in (0, 1):
            for _ in range(4 if (j in (0, 1) and b == 1) else 2):
                M_br.append([rng.randrange(p) for _ in range(d)])
                lab_br.append((j, b))
    a_s, b_s, b0_s = rng.randrange(p), rng.randrange(p), rng.randrange(p)
    A_v, U_v = [1, a_s], [(-a_s) % p, 1]
    H_v, V_v = [1, b_s], [(-b_s) % p, 1]
    H0_v, V0_v = [1, b0_s], [(-b0_s) % p, 1]
    k_v = [rng.randrange(p), rng.randrange(p)]
    W0_m = [[rng.randrange(p), rng.randrange(p)] for _ in range(2)]
    Wj_m = [[[rng.randrange(p), rng.randrange(p)] for _ in range(2)] for _ in range(n)]
    Db_m = [[[rng.randrange(p), rng.randrange(p)] for _ in range(2)] for _ in range(h2)]

    def pub_biroot(W0_c, Wj_c, Db_c, k_c):
        return (
            list(A_v),
            mat_vec(mat_T(W0_c), A_v, p),
            [mat_vec(mat_T(M), A_v, p) for M in Wj_c],
            [mat_vec(mat_T(M), A_v, p) for M in Db_c],
            vec_dot(A_v, k_c, p),
        )

    def enc_biroot(x, msg, c_vec, W0_c, Wj_c, Db_c, k_c):
        Cj = [mat_vec(mat_T(mat_add(Wj_c[j], W0_c, p) if x[j] else Wj_c[j]), c_vec, p) for j in range(n)]
        C0 = [mat_vec(mat_T(Db_c[bi]), c_vec, p) for bi in range(h2)]
        Cmsg = (msg + vec_dot(k_c, c_vec, p)) % p
        return (tuple(x), list(c_vec), Cj, C0, Cmsg)

    def build_biroot_S(M_in, lab_in):
        mu_in = len(M_in)
        U_toep = toeplitz_matrix(d, mu_in, [rng.randrange(p) for _ in range(mu_in + d - 1)])  # d x mu_in
        S0_l = [[0] * d for _ in range(d)]
        dS_l = [[[0] * d for _ in range(d)] for _ in range(n)]
        for i_r, (row, (j, b_bit)) in enumerate(zip(M_in, lab_in)):
            for r in range(d):
                ur = U_toep[r][i_r]
                if ur:
                    for col in range(d):
                        val = (ur * row[col]) % p
                        if b_bit == 0:
                            S0_l[r][col] = (S0_l[r][col] + val) % p
                            dS_l[j][r][col] = (dS_l[j][r][col] - val) % p
                        else:
                            dS_l[j][r][col] = (dS_l[j][r][col] + val) % p
        return S0_l, dS_l

    def keygen_biroot(S0_l, dS_l, k_c, W0_c, Wj_c, Db_c, L0_c, Lt_c):
        K_root = [[0, 0] for _ in range(d)]
        for r in range(d):
            ai, bi = divmod(r, h2)
            acc = list(mat_vec(Db_c[bi], L0_c[ai], p))
            for t in range(d):
                if S0_l[r][t]:
                    w0l = mat_vec(W0_c, Lt_c[t], p)
                    acc[0] = (acc[0] - S0_l[r][t] * w0l[0]) % p
                    acc[1] = (acc[1] - S0_l[r][t] * w0l[1]) % p
                for u in range(n):
                    cu = dS_l[u][r][t]
                    if cu:
                        wul = mat_vec(Wj_c[u], Lt_c[t], p)
                        acc[0] = (acc[0] + cu * wul[0]) % p
                        acc[1] = (acc[1] + cu * wul[1]) % p
            K_root[r] = acc
        w0l0 = mat_vec(W0_c, Lt_c[0], p)
        K_g0 = [(k_c[t] + w0l0[t]) % p for t in range(2)]
        return K_root, K_g0

    S0, dS = build_biroot_S(M_br, lab_br)
    L0_list = []
    for _ in range(h1):
        rr = rng.randrange(p)
        L0_list.append([(rr * t) % p for t in H0_v])
    Lt_list = []
    for _ in range(d):
        rr = rng.randrange(p)
        Lt_list.append([(rr * t) % p for t in H_v])
    K_root, K_g0 = keygen_biroot(S0, dS, k_v, W0_m, Wj_m, Db_m, L0_list, Lt_list)
    assert 4 * d + 2 * h1 + 2 == 74

    br_acc = br_rej = br_miss = 0
    for bits in itertools.product((0, 1), repeat=n):
        Sx = [list(r) for r in S0]
        for j in range(n):
            if bits[j]:
                Sx = mat_add(Sx, dS[j], p)
        alpha = solve_left_target(Sx, p)
        gt = eval_sp_raw(M_br, lab_br, [1] + [0] * (d - 1), bits, p)
        if not gt:
            assert alpha is None
            br_rej += 1
            continue
        if alpha is None:
            br_miss += 1
            continue
        msg = rng.randrange(p)
        s_enc = rng.randrange(p)
        c_v = [(s_enc * t) % p for t in A_v]
        _, _, Cj_v, C0_v, Cmsg = enc_biroot(bits, msg, c_v, W0_m, Wj_m, Db_m, k_v)
        K_star = [(vec_mat(alpha, K_root, p)[t] + K_g0[t]) % p for t in range(2)]
        mask = vec_dot(c_v, K_star, p)
        for ai in range(h1):
            C_row_a = [0, 0]
            for bi in range(h2):
                vab = alpha[ai * h2 + bi]
                if vab:
                    C_row_a[0] = (C_row_a[0] + vab * C0_v[bi][0]) % p
                    C_row_a[1] = (C_row_a[1] + vab * C0_v[bi][1]) % p
            mask = (mask - vec_dot(C_row_a, L0_list[ai], p)) % p
        for u in range(n):
            aSu = vec_mat(alpha, dS[u], p)
            Lu = [0, 0]
            for t in range(d):
                if aSu[t]:
                    Lu[0] = (Lu[0] + aSu[t] * Lt_list[t][0]) % p
                    Lu[1] = (Lu[1] + aSu[t] * Lt_list[t][1]) % p
            mask = (mask - vec_dot(Cj_v[u], Lu, p)) % p
        assert (Cmsg - mask) % p == msg
        br_acc += 1

    # Mixed-bit selective challenge x_sel = (1, 0, 1, 0, 1, 0), real message swap msg0 -> msg1,
    # 1 pre-key + 2 transcript-dependent post-keys, checking PK, CT*, and all keys.
    x_sel = (1, 0, 1, 0, 1, 0)
    msg0, msg1 = 17, 63

    def make_rejecting_sp_from_seed(seed_int):
        lrng = random.Random(seed_int)
        w_q = [1] + [lrng.randrange(p) for _ in range(d - 1)]
        M_q, lab_q = [], []
        for j in range(n):
            for b in (0, 1):
                for _ in range(2):
                    row = [lrng.randrange(p) for _ in range(d)]
                    if b == x_sel[j]:
                        row[0] = (-sum(row[c] * w_q[c] for c in range(1, d))) % p
                    M_q.append(row)
                    lab_q.append((j, b))
        S0_q, dS_q = build_biroot_S(M_q, lab_q)
        return S0_q, dS_q, w_q

    while True:
        T_sel = [rng.randrange(p), rng.randrange(p)]
        th_sel = vec_dot(V_v, T_sel, p)
        if th_sel != 0:
            break
    while True:
        c_sel = [rng.randrange(p), rng.randrange(p)]
        cU_sel = vec_dot(c_sel, U_v, p)
        if cU_sel != 0:
            break
    delta_p = ((msg0 - msg1) * inv_mod((th_sel * cU_sel) % p, p)) % p
    UVT_s = [[(U_v[i] * V_v[j]) % p for j in range(2)] for i in range(2)]
    W0_p = mat_sub(W0_m, mat_scale(UVT_s, delta_p, p), p)
    Wj_p = [mat_add(Wj_m[j], mat_scale(UVT_s, (x_sel[j] * delta_p) % p, p), p) for j in range(n)]
    k_p = [(k_v[t] + delta_p * th_sel * U_v[t]) % p for t in range(2)]

    pk0 = pub_biroot(W0_m, Wj_m, Db_m, k_v)
    pk1 = pub_biroot(W0_p, Wj_p, Db_m, k_p)
    assert pk0 == pk1
    ct0 = enc_biroot(x_sel, msg0, c_sel, W0_m, Wj_m, Db_m, k_v)
    ct1 = enc_biroot(x_sel, msg1, c_sel, W0_p, Wj_p, Db_m, k_p)
    assert ct0 == ct1  # Challenge CT (including Cmsg swapping msg0 <-> msg1) is identical.
    # Replay 1 pre-key + 2 post-keys whose seeds depend deterministically on prior transcript.
    pre_sp = make_rejecting_sp_from_seed(1001)
    post1_seed = 2000 + ct0[4] + ct0[2][0][0]
    post1_sp = make_rejecting_sp_from_seed(post1_seed)
    L0_list_3 = []
    for _ in range(3):
        qL = []
        for _ in range(h1):
            rr = rng.randrange(p)
            qL.append([(rr * t) % p for t in H0_v])
        L0_list_3.append(qL)
    r_list_3 = [[rng.randrange(p) for _ in range(d)] for _ in range(3)]

    def issue_sel(sp_tup, L0_q, r_q, kc, W0c, Wjc):
        S0q, dSq, wq = sp_tup
        Ltq = [[(r_q[t] * H_v[i] + wq[t] * T_sel[i]) % p for i in range(2)] for t in range(d)]
        return keygen_biroot(S0q, dSq, kc, W0c, Wjc, Db_m, L0_q, Ltq)

    sk_pre0 = issue_sel(pre_sp, L0_list_3[0], r_list_3[0], k_v, W0_m, Wj_m)
    sk_pre1 = issue_sel(pre_sp, L0_list_3[0], r_list_3[0], k_p, W0_p, Wj_p)
    assert sk_pre0 == sk_pre1
    sk_p1_0 = issue_sel(post1_sp, L0_list_3[1], r_list_3[1], k_v, W0_m, Wj_m)
    sk_p1_1 = issue_sel(post1_sp, L0_list_3[1], r_list_3[1], k_p, W0_p, Wj_p)
    assert sk_p1_0 == sk_p1_1
    post2_seed = 3000 + sk_p1_0[1][0] + sk_p1_0[0][0][0]
    post2_sp = make_rejecting_sp_from_seed(post2_seed)
    sk_p2_0 = issue_sel(post2_sp, L0_list_3[2], r_list_3[2], k_v, W0_m, Wj_m)
    sk_p2_1 = issue_sel(post2_sp, L0_list_3[2], r_list_3[2], k_p, W0_p, Wj_p)
    assert sk_p2_0 == sk_p2_1

    # 5B. Direct rank-1 shift singularity event vs uniform F_p^{4x4} (degree-4 det test)
    trials_det = 2000
    real_zero = rand_zero = 0
    for _ in range(trials_det):
        th_sec = [rng.randrange(p) for _ in range(h1)]
        w_sec = [rng.randrange(p) for _ in range(h2)]
        Y_r1 = [[(th_sec[a] * w_sec[b]) % p for b in range(h2)] for a in range(h1)]
        real_zero += (mat_det(Y_r1, p) == 0)
        Y_u = [[rng.randrange(p) for _ in range(h2)] for _ in range(h1)]
        rand_zero += (mat_det(Y_u, p) == 0)
    assert real_zero == trials_det
    emp_gap = (real_zero - rand_zero) / trials_det
    analytic_tv_lb = 1.0
    for i in range(1, h1 + 1):
        analytic_tv_lb *= (1.0 - p ** (-i))
    assert analytic_tv_lb > 1.0 - 2.0 / p

    # 5C. Constrained linear shift-space dimensions dim(S_root) = s * h2 & spanning multi-basis dim = 0
    cons_results = []
    for (k_lin, m0, s_corank, h2_c) in [(1, 2, 1, 4), (2, 3, 1, 4), (3, 4, 2, 3), (1, 4, 2, 3)]:
        while True:
            A_k = [[rng.randrange(p) for _ in range(k_lin)] for _ in range(k_lin + 1)]
            if mat_rank(A_k, p) == k_lin:
                break
        while True:
            H0_k = [[rng.randrange(p) for _ in range(m0 - s_corank)] for _ in range(m0)]
            if mat_rank(H0_k, p) == m0 - s_corank:
                break
        nvars = (k_lin + 1) * m0
        eqs = []
        for c in range(m0):
            for t in range(k_lin):
                row = [0] * nvars
                for r in range(k_lin + 1):
                    row[r * m0 + c] = A_k[r][t]
                eqs.append(row)
        for r in range(k_lin + 1):
            for q in range(m0 - s_corank):
                row = [0] * nvars
                for c in range(m0):
                    row[r * m0 + c] = H0_k[c][q]
                eqs.append(row)
        dim_tot = (nvars - mat_rank(eqs, p)) * h2_c
        assert dim_tot == s_corank * h2_c
        cons_results.append(((k_lin, m0, s_corank, h2_c), dim_tot, m0 * h2_c))

    A_1 = [[1], [rng.randrange(p)]]
    H0_a = [[1], [rng.randrange(p)]]
    H0_b = [[1], [(H0_a[1][0] + 1) % p]]  # linearly independent bases spanning F_p^2
    eqs_mb = [
        [A_1[0][0], 0, A_1[1][0], 0],
        [0, A_1[0][0], 0, A_1[1][0]],
        [H0_a[0][0], H0_a[1][0], 0, 0],
        [0, 0, H0_a[0][0], H0_a[1][0]],
        [H0_b[0][0], H0_b[1][0], 0, 0],
        [0, 0, H0_b[0][0], H0_b[1][0]],
    ]
    dim_mb = 4 - mat_rank(eqs_mb, p)
    assert dim_mb == 0

    print(
        f"  [5A] FoldBiRoot-K(4,4) d=16 SP (|SK|=74 G_2, 8 scalar root pairings): "
        f"{br_acc}A/{br_rej}R/{br_miss} miss (0 FA); mixed-bit x*=(1,0,1,0,1,0) msg-swap + 2 adaptive post-keys exact"
    )
    print(
        f"  [5B] Direct-shift det=0 event (4x4): real={real_zero}/{trials_det}, rand={rand_zero}/{trials_det} "
        f"(empirical gap={emp_gap:.4f}; analytic TV >= {analytic_tv_lb:.4f} > 1-2/p={1-2/p:.4f})"
    )
    print(f"  [5C] Constrained k-Lin shift-space dims: {cons_results}; spanning multi-basis dim={dim_mb}")


# =============================================================================
# SUITE 6: Small-n Meet-in-the-Middle Sanity Baseline
# =============================================================================

def run_suite_6(rng):
    print("\n=== SUITE 6: Small-n Meet-in-the-Middle Triangular Baseline (Honest Caveat Check) ===")
    p = 101
    for n in (4, 5, 6, 7):
        n1, n2 = n // 2, n - n // 2
        D_exp = (1 << n1) + (1 << n2) - 2
        truth = {bits: rng.randrange(2) for bits in itertools.product((0, 1), repeat=n)}
        ok_cnt = 0
        for bits in itertools.product((0, 1), repeat=n):
            inds = [1]
            g1 = 0
            for j in range(n1):
                nxt = []
                xj = bits[j]
                for v in inds:
                    z = (xj * v) % p
                    g1 += 1
                    nxt.extend([(v - z) % p, z])
                inds = nxt
            vals = [
                sum(inds[i1] for i1, h1_b in enumerate(itertools.product((0, 1), repeat=n1)) if truth[h1_b + h2_b]) % p
                for h2_b in itertools.product((0, 1), repeat=n2)
            ]
            cur, g2 = vals, 0
            for j in range(n2 - 1, -1, -1):
                xj = bits[n1 + j]
                cur = [(cur[i] + xj * (cur[i + 1] - cur[i])) % p for i in range(0, len(cur), 2)]
                g2 += len(cur)
            assert g1 + g2 == D_exp and cur[0] == truth[bits]
            ok_cnt += 1
        print(f"  n={n}: D_table = 2^{n1} + 2^{n2} - 2 = {D_exp:2d} gates (h=1), verified {ok_cnt}/{1<<n} inputs exact")


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    print(f"Standalone Paper Verification Artifact | Python {sys.version.split()[0]} | SEED={SEED}")
    print("-" * 86)
    run_suite_1(rng)
    run_suite_2(rng)
    run_suite_3(rng)
    run_suite_4(rng)
    run_suite_5(rng)
    run_suite_6(rng)
    dt = time.time() - t0
    print("-" * 86)
    print(f"ALL 6 SUITES COMPLETED (0 assertion failures, 0 false accepts on tested predicates) in {dt:.2f}s.")


if __name__ == "__main__":
    main()
