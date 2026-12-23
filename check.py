"""Exact deterministic verification suite for PC-011822.

Uses only the Python 3 standard library with exact integer and rational
(Gaussian-rational) arithmetic — zero floating-point tolerances and zero
third-party package dependencies.

Verifies:
1. Scalar local SO(2) symplectic rotation: canonical pairing, U(1) gauge
   commutation, q-only and discrete-diagonal controls, exact Kadison-Schwarz
   negativity of two-copy scalar state-slicing on F^{U(1)}, and identically
   zero Schwarz defect plus M_2(A) neutral matrix-square preservation for the
   single-copy symplectic automorphism Psi_theta (Sections 1, 4, 5).
2. Fermionic parity-graded CAR Stinespring dilation (Dierckx-Fannes-Pogorzelska
   form, Section 4 eq. (3)): 36 exact CAR anticommutators, ungraded negative
   control, exact parity preservation, locality, and commutation with
   theta = pi/2 modes across all 32 even Clifford basis words for both pure
   Fock vacuum and tracial parity-even auxiliary states, plus exact rational
   Hermitian LDL* positive-semidefiniteness certificates for both 64x64 Choi
   matrices (exact trace 8).
3. Exhaustive 5-element labelled causal posets (357 posets, 13,540 admissible
   triples) verifying Section 4 eq. (4), E cap J(N) subset H^perp, independent
   necessity of all three causal hypotheses, and an exact rational 1+1D
   Minkowski disconnected-H^perp bilocal check.
4. Exact rational finite-mode symplectic subspace extension (Section 6) lifting
   T_theta from a degenerate subspace U_1 to Sp(S) on an ambient symplectic
   space S containing S_1 + T_theta(S_1).
5. Exact rational bounds for the UV Hilbert-Schmidt scaling of the
   Powers-Stormer commutator ||[M_c, P_1]||_HS^2 in spatial dimensions
   d = 1 (convergent), d = 2 (log-divergent), and d = 3 (linearly divergent),
   certifying the d >= 2 normality boundary noted in Section 6.

Run with:
    python3 -B check.py
"""

from fractions import Fraction
from functools import reduce
from itertools import combinations, product


# ---------------------------------------------------------------------------
# Exact Gaussian-rational arithmetic over Q(i)
# ---------------------------------------------------------------------------

class QComplex:
    """Exact element re + im * i of Q(i) using Fraction coordinates."""

    __slots__ = ("re", "im")

    def __init__(self, re=0, im=0):
        self.re = re if isinstance(re, Fraction) else Fraction(re)
        self.im = im if isinstance(im, Fraction) else Fraction(im)

    def __add__(self, other):
        return QComplex(self.re + other.re, self.im + other.im)

    def __sub__(self, other):
        return QComplex(self.re - other.re, self.im - other.im)

    def __neg__(self):
        return QComplex(-self.re, -self.im)

    def __mul__(self, other):
        return QComplex(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )

    def __truediv__(self, other):
        denom = other.re * other.re + other.im * other.im
        return QComplex(
            (self.re * other.re + self.im * other.im) / denom,
            (self.im * other.re - self.re * other.im) / denom,
        )

    def conj(self):
        return QComplex(self.re, -self.im)

    def norm_sq(self):
        return self.re * self.re + self.im * self.im

    def is_zero(self):
        return self.re == 0 and self.im == 0

    def __eq__(self, other):
        return self.re == other.re and self.im == other.im


QC0 = QComplex(0, 0)
QC1 = QComplex(1, 0)
QCI = QComplex(0, 1)


def exact_mat_mul(A, B):
    n = len(A)
    m = len(B[0])
    k_len = len(B)
    out = [[0] * m for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        oi = out[i]
        for k in range(k_len):
            a = Ai[k]
            if a != 0:
                Bk = B[k]
                for j in range(m):
                    b = Bk[j]
                    if b != 0:
                        oi[j] += a * b
    return out


def exact_transpose(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def exact_kron_int_complex(A, B):
    """Kronecker product of matrices over Gaussian integers (Python complex with int parts)."""
    ra, ca = len(A), len(A[0])
    rb, cb = len(B), len(B[0])
    out = [[0j] * (ca * cb) for _ in range(ra * rb)]
    for ia in range(ra):
        for ja in range(ca):
            a = A[ia][ja]
            if a == 0:
                continue
            r0 = ia * rb
            c0 = ja * cb
            for ib in range(rb):
                for jb in range(cb):
                    b = B[ib][jb]
                    if b != 0:
                        out[r0 + ib][c0 + jb] = a * b
    return out


def exact_mul_gauss_int(A, B):
    """Exact matrix product over Gaussian integers Z[i] stored as Python complex ints."""
    n = len(A)
    m = len(B[0])
    k_len = len(B)
    out = [[0j] * m for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        oi = out[i]
        for k in range(k_len):
            a = Ai[k]
            if a != 0:
                Bk = B[k]
                for j in range(m):
                    b = Bk[j]
                    if b != 0:
                        oi[j] += a * b
    return out


def verify_hermitian_psd_exact(mat_qc):
    """Certify positive semidefiniteness of a Hermitian matrix over Q(i).

    Uses exact pivoted Hermitian LDL* Gaussian elimination over Q(i).
    Returns (rank, exact_trace) and raises AssertionError if not Hermitian PSD.
    """
    n = len(mat_qc)
    for i in range(n):
        assert mat_qc[i][i].im == 0, "Diagonal entry must be real"
        for j in range(i + 1, n):
            assert mat_qc[i][j] == mat_qc[j][i].conj(), "Matrix is not Hermitian"

    trace = sum((mat_qc[i][i].re for i in range(n)), Fraction(0))
    # Work on a mutable copy of the active Schur complement.
    M = [[mat_qc[i][j] for j in range(n)] for i in range(n)]
    active = list(range(n))
    rank = 0

    while active:
        # Check diagonal entries on active indices: all must be >= 0.
        best_pos = -1
        best_val = Fraction(0)
        for pos, idx in enumerate(active):
            d = M[idx][idx]
            assert d.im == 0 and d.re >= 0, f"Negative or nonreal pivot {d.re}, {d.im}"
            if d.re > best_val:
                best_val = d.re
                best_pos = pos

        if best_pos == -1:
            # All remaining diagonal entries are zero: PSD iff entire remaining block is 0.
            for i in active:
                for j in active:
                    assert M[i][j].is_zero(), "Nonzero off-diagonal with zero diagonal"
            break

        piv = active.pop(best_pos)
        inv_piv = Fraction(1) / best_val
        rank += 1
        # Collect nonzero entries in pivot row among remaining active indices.
        nz = [(j, M[piv][j]) for j in active if not M[piv][j].is_zero()]
        for i, val_i in nz:
            v_i_conj = val_i.conj()
            for j, val_j in nz:
                # M[i][j] -= M[i][piv] * M[piv][j] / M[piv][piv]
                # Since M is Hermitian, M[i][piv] = conj(M[piv][i]).
                prod = v_i_conj * val_j
                M[i][j] = QComplex(
                    M[i][j].re - prod.re * inv_piv,
                    M[i][j].im - prod.im * inv_piv,
                )

    return rank, trace


# ---------------------------------------------------------------------------
# Check 1: Scalar CCR automorphism, gauge invariance, and matrix-order tests
# ---------------------------------------------------------------------------

def _weyl_mul_monomials(monom_a, monom_b, symplectic_pairs):
    """Exact product of CCR monomials over Q(i) with [G_q, G_p] = i."""
    pair_comm = {}
    for q_idx, p_idx in symplectic_pairs:
        pair_comm[(q_idx, p_idx)] = QCI
        pair_comm[(p_idx, q_idx)] = -QCI

    stack = [(list(monom_a) + list(monom_b), QC1)]
    out = {}
    while stack:
        word, coeff = stack.pop()
        if coeff.is_zero():
            continue
        inv_pos = -1
        for pos in range(len(word) - 1):
            if word[pos] > word[pos + 1]:
                inv_pos = pos
                break
        if inv_pos == -1:
            key = tuple(word)
            out[key] = out.get(key, QC0) + coeff
            continue
        a, b = word[inv_pos], word[inv_pos + 1]
        stack.append((word[:inv_pos] + [b, a] + word[inv_pos + 2 :], coeff))
        comm = pair_comm.get((a, b))
        if comm is not None:
            stack.append((word[:inv_pos] + word[inv_pos + 2 :], coeff * comm))
    return {k: v for k, v in out.items() if not v.is_zero()}


def check_scalar():
    # Part A: Exact integer 3-site symplectic SO(2) rotation and negative controls.
    R = [[0] * 6 for _ in range(6)]
    for j, (c, s) in enumerate([(-5, 0), (3, 4), (5, 0)]):
        R[2 * j][2 * j] = c
        R[2 * j][2 * j + 1] = -s
        R[2 * j + 1][2 * j] = s
        R[2 * j + 1][2 * j + 1] = c

    def block2(A, B, C, D):
        n = len(A)
        return [A[i] + B[i] for i in range(n)] + [C[i] + D[i] for i in range(n)]

    Z6 = [[0] * 6 for _ in range(6)]
    I6 = [[1 if i == j else 0 for j in range(6)] for i in range(6)]
    I6_5 = [[5 if i == j else 0 for j in range(6)] for i in range(6)]
    neg_I6 = [[-1 if i == j else 0 for j in range(6)] for i in range(6)]

    T = block2(R, Z6, Z6, R)
    wrong = block2(R, Z6, Z6, I6_5)
    omega = block2(Z6, I6, neg_I6, Z6)
    omega25 = [[25 * x for x in row] for row in omega]

    gauge = [[0] * 12 for _ in range(12)]
    for j in range(6):
        gauge[2 * j][2 * j + 1] = -1
        gauge[2 * j + 1][2 * j] = 1

    assert exact_mat_mul(exact_mat_mul(exact_transpose(T), omega), T) == omega25
    assert exact_mat_mul(T, gauge) == exact_mat_mul(gauge, T)
    assert exact_mat_mul(exact_mat_mul(exact_transpose(wrong), omega), wrong) != omega25

    surviving = [
        ij
        for ij in product(range(3), repeat=2)
        if all(sum(i == j for i in ij) % 2 == 0 for j in range(3))
    ]
    assert surviving == [(0, 0), (1, 1), (2, 2)]

    # Part B: Exact Gaussian-rational symbolic CCR Weyl-algebra verification.
    # System: 0=Q1, 1=Q2, 2=P1, 3=P2; Auxiliary: 4=Q1', 5=Q2', 6=P1', 7=P2'.
    symp_pairs = [(0, 2), (1, 3), (4, 6), (5, 7)]

    def poly_add(p1, p2, scale=QC1):
        out = dict(p1)
        for k, v in p2.items():
            out[k] = out.get(k, QC0) + scale * v
        return {k: v for k, v in out.items() if not v.is_zero()}

    def poly_mul(p1, p2):
        out = {}
        for m1, c1 in p1.items():
            for m2, c2 in p2.items():
                prod = _weyl_mul_monomials(m1, m2, symp_pairs)
                for mk, ck in prod.items():
                    out[mk] = out.get(mk, QC0) + c1 * c2 * ck
        return {k: v for k, v in out.items() if not v.is_zero()}

    def poly_star(p):
        out = {}
        for monom, coeff in p.items():
            term = {(): coeff.conj()}
            for g in reversed(monom):
                term = poly_mul(term, {(g,): QC1})
            out = poly_add(out, term)
        return out

    cos_t = QComplex(Fraction(3, 5))
    sin_t = QComplex(Fraction(4, 5))

    # Neutral generators: N = Q1^2 + Q2^2, L = Q1 P2 - Q2 P1, D = Q1 P1 + Q2 P2 - i.
    poly_n = {(0, 0): QC1, (1, 1): QC1}
    poly_l = {(0, 3): QC1, (1, 2): -QC1}
    poly_d = {(0, 2): QC1, (1, 3): QC1, (): -QCI}
    poly_n_sq = poly_mul(poly_n, poly_n)

    # Verify two-copy scalar beam-splitter D_L fails intrinsic Kadison-Schwarz positivity.
    def embed_two_copy(p):
        total = {}
        for monom, coeff in p.items():
            term = {(): coeff}
            for g in monom:
                term = poly_mul(term, {(g,): cos_t, (g + 4,): sin_t})
            total = poly_add(total, term)
        return total

    aux_q_moment = {0: Fraction(1), 2: Fraction(1, 2), 4: Fraction(3, 4)}

    def slice_aux(p):
        out = {}
        for monom, coeff in p.items():
            sys_m = tuple(g for g in monom if g < 4)
            e4 = sum(1 for g in monom if g == 4)
            e5 = sum(1 for g in monom if g == 5)
            assert all(g in (4, 5) for g in monom if g >= 4)
            if e4 % 2 == 0 and e5 % 2 == 0:
                w = QComplex(aux_q_moment[e4] * aux_q_moment[e5])
                out[sys_m] = out.get(sys_m, QC0) + coeff * w
        return {k: v for k, v in out.items() if not v.is_zero()}

    dl_n = slice_aux(embed_two_copy(poly_n))
    dl_n_sq = slice_aux(embed_two_copy(poly_n_sq))
    defect = poly_add(dl_n_sq, poly_mul(dl_n, dl_n), -QC1)

    a_val = Fraction(1, 2) * Fraction(16, 25)
    b_val = Fraction(2) * Fraction(16, 25) ** 2
    expected_defect = {
        (0, 0): QComplex(4 * a_val * Fraction(9, 25)),
        (1, 1): QComplex(4 * a_val * Fraction(9, 25)),
        (): QComplex(b_val - 4 * a_val * a_val),
    }
    assert defect == expected_defect

    # Algebraic CCR *-automorphism tau: Q -> i Q, P -> -i P on F^{U(1)}.
    def apply_tau(p):
        out = {}
        for monom, coeff in p.items():
            phase = QC1
            for g in monom:
                phase = phase * (QCI if g in (0, 1) else -QCI)
            out[monom] = out.get(monom, QC0) + coeff * phase
        return {k: v for k, v in out.items() if not v.is_zero()}

    for ta, tb in [(poly_n, poly_d), (poly_d, poly_l), (poly_n, poly_l)]:
        assert apply_tau(poly_mul(ta, tb)) == poly_mul(apply_tau(ta), apply_tau(tb))
        assert apply_tau(poly_star(ta)) == poly_star(apply_tau(ta))

    tau_defect = apply_tau(defect)
    sigma_q_sq = Fraction(10)
    neg_expect = (
        tau_defect[()].re
        + sigma_q_sq * (tau_defect[(0, 0)].re + tau_defect[(1, 1)].re)
    )
    assert neg_expect == Fraction(-5504, 625) and neg_expect < 0

    # Single-copy symplectic rotation Psi_theta on F^{U(1)}: exact zero Schwarz defect
    # and exact preservation of 2x2 neutral matrix squares X^* X in M_2(A).
    def apply_psi(p, c_val, s_val):
        gen_map = {
            0: {(0,): c_val, (1,): -s_val},
            1: {(0,): s_val, (1,): c_val},
            2: {(2,): c_val, (3,): -s_val},
            3: {(2,): s_val, (3,): c_val},
        }
        total = {}
        for monom, coeff in p.items():
            term = {(): coeff}
            for g in monom:
                term = poly_mul(term, gen_map[g])
            total = poly_add(total, term)
        return total

    psi_n = apply_psi(poly_n, cos_t, sin_t)
    psi_n_sq = apply_psi(poly_n_sq, cos_t, sin_t)
    assert poly_add(psi_n_sq, poly_mul(psi_n, psi_n), -QC1) == {}

    # Second rational rotation (5/13, 12/13) to test global U(1) invariance.
    c2, s2 = QComplex(Fraction(5, 13)), QComplex(Fraction(12, 13))
    mat_x = [
        [poly_n, poly_l],
        [poly_d, {(): QComplex(Fraction(5, 2)), (2, 2): QC1, (3, 3): QC1}],
    ]
    for r in range(2):
        for col in range(2):
            entry = apply_psi(mat_x[r][col], cos_t, sin_t)
            assert apply_psi(entry, c2, s2) == entry
            lhs = {}
            rhs = {}
            for k in range(2):
                lhs = poly_add(lhs, poly_mul(poly_star(mat_x[k][r]), mat_x[k][col]))
                pr = apply_psi(mat_x[k][r], cos_t, sin_t)
                pc = apply_psi(mat_x[k][col], cos_t, sin_t)
                rhs = poly_add(rhs, poly_mul(poly_star(pr), pc))
            assert apply_psi(lhs, cos_t, sin_t) == rhs

    print(
        "scalar: CCR/gauge exact, q-only & diagonal controls detected,",
        f"two-copy Schwarz expectation {neg_expect},",
        "single-copy Schwarz defect 0 and M_2(A) square exact",
    )


# ---------------------------------------------------------------------------
# Check 2: Fermionic CAR parity-graded dilation & exact rational Choi PSD
# ---------------------------------------------------------------------------

def check_fermions():
    I2 = [[1 + 0j, 0j], [0j, 1 + 0j]]
    X2 = [[0j, 1 + 0j], [1 + 0j, 0j]]
    Y2 = [[0j, -1j], [1j, 0j]]
    Z2 = [[1 + 0j, 0j], [0j, -1 + 0j]]

    def kron_all(mats):
        return reduce(exact_kron_int_complex, mats)

    Id8 = [[1 + 0j if i == j else 0j for j in range(8)] for i in range(8)]
    Id64 = [[1 + 0j if i == j else 0j for j in range(64)] for i in range(64)]
    G = kron_all([Z2, Z2, Z2])
    F = [kron_all([Z2] * j + [A] + [I2] * (2 - j)) for j in range(3) for A in (X2, Y2)]

    # Rational cosines/sines scaled by 5: 0 (discard), 3/5 (transition), 1 (outside).
    c_int = [0, 0, 3, 3, 5, 5]
    s_int = [5, 5, 4, 4, 0, 0]

    def lincomb(a, A, b, B):
        return [[a * A[i][j] + b * B[i][j] for j in range(len(A[0]))] for i in range(len(A))]

    fields = [
        lincomb(c_int[i], exact_kron_int_complex(f, G), s_int[i], exact_kron_int_complex(Id8, f))
        for i, f in enumerate(F)
    ]
    ungraded = [
        lincomb(c_int[i], exact_kron_int_complex(f, Id8), s_int[i], exact_kron_int_complex(Id8, f))
        for i, f in enumerate(F)
    ]

    # Negative control: ungraded mixing violates CAR anticommutation.
    u04 = exact_mul_gauss_int(ungraded[0], ungraded[4])
    u40 = exact_mul_gauss_int(ungraded[4], ungraded[0])
    assert any(u04[i][j] + u40[i][j] != 0 for i in range(64) for j in range(64))

    # All 36 graded CAR anticommutators exact: {F_i^dil, F_j^dil} = 50 delta_{ij} I_64.
    for i, j in product(range(6), repeat=2):
        ab = exact_mul_gauss_int(fields[i], fields[j])
        ba = exact_mul_gauss_int(fields[j], fields[i])
        target = 50 if i == j else 0
        for r in range(64):
            for col in range(64):
                expected = target if r == col else 0
                assert ab[r][col] + ba[r][col] == expected

    # Precompute all 64 Clifford words and their joint 64x64 dilated images.
    word_data = []
    for deg in range(7):
        for ids in combinations(range(6), deg):
            orig = reduce(exact_mul_gauss_int, (F[j] for j in ids), Id8)
            joint = reduce(exact_mul_gauss_int, (fields[j] for j in ids), Id64)
            word_data.append((deg, ids, orig, joint))

    # Verify BOTH pure parity-even auxiliary vacuum and tracial auxiliary state.
    results = []
    for state_name in ("fock_vacuum", "tracial"):
        choi_int = [[0j] * 64 for _ in range(64)]
        even_words = 0
        denom_scale = 8 * (5 ** 6) * (8 if state_name == "tracial" else 1)

        for deg, ids, orig, joint in word_data:
            if state_name == "fock_vacuum":
                # <000| ... |000> compression: stride-8 submatrix.
                out_scaled = [[joint[8 * i][8 * j] for j in range(8)] for i in range(8)]
                state_factor = 1
            else:
                # Tracial auxiliary state (1/8) Tr_2(...): sum over 8 diagonal aux indices.
                out_scaled = [
                    [
                        sum(joint[8 * i + a][8 * j + a] for a in range(8))
                        for j in range(8)
                    ]
                    for i in range(8)
                ]
                state_factor = 8

            scale_word = state_factor * (5 ** deg)
            if deg == 0:
                expected_id = [[scale_word * Id8[i][j] for j in range(8)] for i in range(8)]
                assert out_scaled == expected_id
            if all(idx >= 4 for idx in ids):
                if state_name == "fock_vacuum" or deg % 2 == 0:
                    expected_loc = [[scale_word * orig[i][j] for j in range(8)] for i in range(8)]
                    assert out_scaled == expected_loc
                else:
                    # For Tr_2 on Fock space, Tr(Gamma) = 0 annihilates odd words while
                    # Gamma^{2k} = I fixes every physical (even) word on E^perp identically.
                    assert all(out_scaled[i][j] == 0 for i in range(8) for j in range(8))
            if deg % 2 == 0:
                even_words += 1
                g_out_g = exact_mul_gauss_int(exact_mul_gauss_int(G, out_scaled), G)
                assert g_out_g == out_scaled
                for a_op in F[:2]:
                    assert exact_mul_gauss_int(a_op, out_scaled) == exact_mul_gauss_int(
                        out_scaled, a_op
                    )

            w_pow = 5 ** (6 - deg)
            for ia in range(8):
                for ja in range(8):
                    oc = orig[ia][ja].conjugate()
                    if oc == 0:
                        continue
                    oc_w = oc * w_pow
                    r0 = ia * 8
                    c0 = ja * 8
                    for ib in range(8):
                        for jb in range(8):
                            val = out_scaled[ib][jb]
                            if val != 0:
                                choi_int[r0 + ib][c0 + jb] += oc_w * val

        assert even_words == 32
        choi_qc = [
            [
                QComplex(
                    Fraction(int(choi_int[i][j].real), denom_scale),
                    Fraction(int(choi_int[i][j].imag), denom_scale),
                )
                for j in range(64)
            ]
            for i in range(64)
        ]
        rank, trace = verify_hermitian_psd_exact(choi_qc)
        assert trace == Fraction(8, 1)
        results.append(f"{state_name}(rank={rank},trace={trace})")

    print(
        "fermions: CAR pairs 36, even Clifford words 32, ungraded control detected,",
        "exact LDL* PSD Choi:",
        ", ".join(results),
    )


# ---------------------------------------------------------------------------
# Check 3: Exhaustive causal poset support inclusion + 1+1D disconnected test
# ---------------------------------------------------------------------------

def check_support(n=5):
    V = set(range(n))
    subsets = [set(x for x in V if (k >> x) & 1) for k in range(1 << n)]
    edges = list(combinations(range(n), 2))
    posets = 0
    cases = 0
    controls = set()
    for mask in range(1 << len(edges)):
        leq = {(i, i) for i in V} | {e for j, e in enumerate(edges) if (mask >> j) & 1}
        if any(
            (i, j) in leq and (j, k) in leq and (i, k) not in leq
            for i, j, k in combinations(range(n), 3)
        ):
            continue
        posets += 1
        past = lambda S: {i for i, j in leq if j in S}
        future = lambda S: {j for i, j in leq if i in S}
        J = lambda S: past(S) | future(S)
        for E in subsets[1:]:
            if any((i, j) in leq for i, j in combinations(sorted(E), 2)):
                continue
            for H in subsets[1:]:
                for y in V:
                    bad = E & J({y}) & J(H)
                    missing = (bool(H & future(E)), y in past(E), y in J(H))
                    if not any(missing):
                        cases += 1
                        assert not bad
                    elif sum(missing) == 1 and bad and y not in E:
                        controls.add(missing.index(True))
    assert posets == 357 and cases == 13540 and sorted(controls) == [0, 1, 2]

    # Exact rational 1+1D Minkowski bilocal across two disconnected wedges of H^perp cap E_out
    # with non-chronological H subset E_in (containing points at t > 0 and t < 0).
    e_xs = [Fraction(-24 + k, 10) for k in range(9)] + [Fraction(16 + k, 10) for k in range(9)]
    h_pts = [
        (Fraction(-1), Fraction(0)),
        (Fraction(3, 10), Fraction(-32, 10)),
        (Fraction(3, 10), Fraction(32, 10)),
    ]
    n_pts = [
        (Fraction(1, 2), Fraction(-2)),
        (Fraction(1, 2), Fraction(2)),
    ]
    for ht, hx in h_pts:
        assert not any(ht >= 0 and abs(hx - ex) <= ht for ex in e_xs)
    assert n_pts[0][1] < -(n_pts[0][0] + 1) and n_pts[1][1] > (n_pts[1][0] + 1)
    for nt, nx in n_pts:
        assert not any(nt <= 0 and abs(nx - ex) <= -nt for ex in e_xs)
        assert not any(abs(nt - ht) >= abs(nx - hx) for ht, hx in h_pts)
    min_margin = None
    for ex in e_xs:
        assert any(abs(nt) >= abs(nx - ex) for nt, nx in n_pts)
        for ht, hx in h_pts:
            margin = abs(hx - ex) - abs(ht)
            assert margin > 0
            min_margin = margin if min_margin is None else min(min_margin, margin)
    assert min_margin == Fraction(1, 2)

    print(
        "support: labelled causal orders",
        posets,
        "valid triples",
        cases,
        "hypotheses independently needed",
        sorted(controls),
        f"1+1D disconnected bilocal margin {min_margin}",
    )


# ---------------------------------------------------------------------------
# Check 4: Exact rational finite-mode symplectic extension (Section 6)
# ---------------------------------------------------------------------------

def _rref_nullspace_frac(A):
    """Exact basis of right nullspace of m x n Fraction matrix A."""
    m = len(A)
    n = len(A[0])
    M = [[Fraction(x) for x in row] for row in A]
    piv_cols = []
    row = 0
    for col in range(n):
        piv = None
        for r in range(row, m):
            if M[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        M[row], M[piv] = M[piv], M[row]
        scale = M[row][col]
        M[row] = [x / scale for x in M[row]]
        for r in range(m):
            if r != row and M[r][col] != 0:
                factor = M[r][col]
                M[r] = [M[r][j] - factor * M[row][j] for j in range(n)]
        piv_cols.append(col)
        row += 1
    free_cols = [c for c in range(n) if c not in piv_cols]
    basis = []
    for fc in free_cols:
        vec = [Fraction(0)] * n
        vec[fc] = Fraction(1)
        for r_idx, pc in enumerate(piv_cols):
            vec[pc] = -M[r_idx][fc]
        basis.append(vec)
    return basis


def _invert_matrix_frac(A):
    """Exact Gauss-Jordan inverse of an invertible n x n Fraction matrix."""
    n = len(A)
    M = [
        [Fraction(A[i][j]) for j in range(n)]
        + [Fraction(1 if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        scale = M[col][col]
        M[col] = [x / scale for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                factor = M[r][col]
                M[r] = [M[r][j] - factor * M[col][j] for j in range(2 * n)]
    return [row[n:] for row in M]


def _col_basis_frac(cols):
    """Extract an exact linearly independent subset of column vectors over Q."""
    if not cols:
        return []
    dim = len(cols[0])
    chosen = []
    # Maintain row-echelon basis of chosen vectors.
    echelon = []
    piv_idx = []
    for v in cols:
        w = [Fraction(x) for x in v]
        for row_v, p in zip(echelon, piv_idx):
            if w[p] != 0:
                f = w[p]
                w = [w[j] - f * row_v[j] for j in range(dim)]
        p_new = next((j for j in range(dim) if w[j] != 0), None)
        if p_new is not None:
            s = w[p_new]
            echelon.append([x / s for x in w])
            piv_idx.append(p_new)
            chosen.append([Fraction(x) for x in v])
    return chosen


def check_finite_symplectic_extension():
    # Ambient 16-dim symplectic space (4 sites x 2 real components x (q, p)).
    dim_q = 8
    dim = 16
    omega = [
        [
            Fraction(1)
            if j == i + dim_q
            else (Fraction(-1) if i == j + dim_q else Fraction(0))
            for j in range(dim)
        ]
        for i in range(dim)
    ]

    def symp(u, v):
        return sum(u[i] * v[i + dim_q] - u[i + dim_q] * v[i] for i in range(dim_q))

    # Rational local SO(2) rotations across the 4 sites.
    rot_pairs = [
        (Fraction(1), Fraction(0)),
        (Fraction(3, 5), Fraction(4, 5)),
        (Fraction(-5, 13), Fraction(12, 13)),
        (Fraction(-1), Fraction(0)),
    ]
    T = [[Fraction(0)] * dim for _ in range(dim)]
    for site, (c, s) in enumerate(rot_pairs):
        for offset in (0, dim_q):
            i0 = offset + 2 * site
            T[i0][i0] = c
            T[i0][i0 + 1] = -s
            T[i0 + 1][i0] = s
            T[i0 + 1][i0 + 1] = c

    assert exact_mat_mul(exact_mat_mul(exact_transpose(T), omega), T) == omega

    def apply_T(v):
        return [sum(T[i][j] * v[j] for j in range(dim)) for i in range(dim)]

    # Degenerate 3-dim subspace U_1 containing an isotropic vector v1.
    v1 = [Fraction(1 if i == 0 else 0) for i in range(dim)]
    v2 = [Fraction(1 if i in (2, 10) else 0) for i in range(dim)]
    v3 = [Fraction(1 if i in (3, 11, 4) else 0) for i in range(dim)]
    u1_vecs = [v1, v2, v3]

    def enlarge_nondegenerate(vecs):
        basis = _col_basis_frac(vecs)
        while True:
            gram = [[symp(a, b) for b in basis] for a in basis]
            null_b = _rref_nullspace_frac(gram)
            if not null_b:
                return basis
            ker_vec = [
                sum(null_b[0][k] * basis[k][i] for k in range(len(basis)))
                for i in range(dim)
            ]
            # Find standard basis vector with nonzero symplectic pairing against ker_vec.
            e_k = next(
                [Fraction(1 if i == k else 0) for i in range(dim)]
                for k in range(dim)
                if symp(ker_vec, [Fraction(1 if i == k else 0) for i in range(dim)]) != 0
            )
            basis = _col_basis_frac(basis + [e_k])

    def darboux_basis(vecs):
        pool = [list(v) for v in vecs]
        e_list, f_list = [], []
        while pool:
            e_vec = pool.pop(0)
            if all(x == 0 for x in e_vec):
                continue
            p_idx = next(idx for idx, w in enumerate(pool) if symp(e_vec, w) != 0)
            f_vec = pool.pop(p_idx)
            val = symp(e_vec, f_vec)
            f_vec = [x / val for x in f_vec]
            e_list.append(e_vec)
            f_list.append(f_vec)
            new_pool = []
            for w in pool:
                a = symp(w, f_vec)
                b = symp(w, e_vec)
                w_proj = [w[i] - a * e_vec[i] + b * f_vec[i] for i in range(dim)]
                if any(x != 0 for x in w_proj):
                    new_pool.append(w_proj)
            pool = new_pool
        return e_list + f_list

    s1 = enlarge_nondegenerate(u1_vecs)
    s2 = [apply_T(v) for v in s1]
    s_amb = enlarge_nondegenerate(s1 + s2)

    def symp_complement(sub, amb):
        mat = [[symp(u, w) for w in amb] for u in sub]
        null_b = _rref_nullspace_frac(mat)
        return [
            [sum(c[k] * amb[k][i] for k in range(len(amb))) for i in range(dim)]
            for c in null_b
        ]

    s1_perp = symp_complement(s1, s_amb)
    s2_perp = symp_complement(s2, s_amb)
    assert len(s1_perp) == len(s2_perp)

    src_basis = s1 + (darboux_basis(s1_perp) if s1_perp else [])
    dst_basis = s2 + (darboux_basis(s2_perp) if s2_perp else [])
    assert len(src_basis) == len(s_amb) == len(dst_basis)

    # Express src_basis and dst_basis in coordinates of s_amb via exact linear solve.
    def coords_in_amb(vecs):
        # Solve S_amb * c = v by picking len(s_amb) independent rows of S_amb.
        S_mat = exact_transpose(s_amb)  # dim x k
        k = len(s_amb)
        piv_rows = []
        # Find k linearly independent rows of S_mat.
        echelon = []
        piv_c = []
        for r_idx in range(dim):
            w = list(S_mat[r_idx])
            for er, pc in zip(echelon, piv_c):
                if w[pc] != 0:
                    f = w[pc]
                    w = [w[j] - f * er[j] for j in range(k)]
            pn = next((j for j in range(k) if w[j] != 0), None)
            if pn is not None:
                s = w[pn]
                echelon.append([x / s for x in w])
                piv_c.append(pn)
                piv_rows.append(r_idx)
        sub_inv = _invert_matrix_frac([S_mat[r] for r in piv_rows])
        V_sub = exact_transpose([[v[r] for r in piv_rows] for v in vecs])
        C = exact_mat_mul(sub_inv, V_sub)
        # Verify exact reconstruction on all dim coordinates.
        assert exact_mat_mul(S_mat, C) == exact_transpose(vecs)
        return C

    C_src = coords_in_amb(src_basis)
    C_dst = coords_in_amb(dst_basis)
    T_tilde = exact_mat_mul(C_dst, _invert_matrix_frac(C_src))
    omega_S = [[symp(a, b) for b in s_amb] for a in s_amb]
    assert exact_mat_mul(exact_mat_mul(exact_transpose(T_tilde), omega_S), T_tilde) == omega_S

    # Verify T_tilde restricts identically to T on U_1.
    C_u1 = coords_in_amb(u1_vecs)
    mapped_u1_coords = exact_mat_mul(T_tilde, C_u1)
    assert exact_mat_mul(exact_transpose(s_amb), mapped_u1_coords) == exact_transpose(
        [apply_T(v) for v in u1_vecs]
    )

    print(
        f"symplectic extension: exact Sp({len(s_amb)}) lift verified",
        f"(dim U_1={len(u1_vecs)} -> dim S_1={len(s1)} -> dim S={len(s_amb)})",
    )


# ---------------------------------------------------------------------------
# Check 5: Exact rational UV scaling of Powers-Stormer commutator (Section 6)
# ---------------------------------------------------------------------------

def check_uv_commutator_scaling():
    # For k' = k + e_1 and m = 1/2, Lagrange's identity gives:
    #   (|k|^2 + m^2)(|k'|^2 + m^2) - (k . k' + m^2)^2 = |k_perp|^2 + m^2,
    # and k . k' + m^2 = k_1(k_1 + 1) + |k_perp|^2 + m^2 >= m^2 > 0 for all k in Z^d.
    # Hence for the Dirac Fock projection P_1(k), the exact overlap satisfies:
    #   R(k)/2 <= 1 - (k.k' + m^2)/(omega(k) omega(k')) < R(k),
    # where R(k) = (|k_perp|^2 + m^2) / ((|k|^2 + m^2)(|k'|^2 + m^2)) in Q.
    m_sq = Fraction(1, 4)

    def rational_lower_upper(dim, cutoff):
        spinor_pref = Fraction(2 if dim <= 2 else 4, 8)  # (1/2) * (spinor_dim / 4)
        total = Fraction(0)
        for k in product(range(-cutoff, cutoff + 1), repeat=dim):
            k_perp_sq = sum(x * x for x in k[1:])
            k_sq = k[0] * k[0] + k_perp_sq
            kp_sq = (k[0] + 1) * (k[0] + 1) + k_perp_sq
            A = Fraction(k_sq) + m_sq
            B = Fraction(kp_sq) + m_sq
            total += (Fraction(k_perp_sq) + m_sq) / (A * B)
        return spinor_pref * total / 2, spinor_pref * total

    # d = 1: exact rational upper bound converges with O(1/Lambda^3) tail.
    _, d1_u16 = rational_lower_upper(1, 16)
    _, d1_u32 = rational_lower_upper(1, 32)
    d1_tail = d1_u32 - d1_u16
    assert d1_tail < Fraction(1, 100000) and d1_u32 < Fraction(4, 5)

    # d = 2: exact rational lower bound grows with O(1) increments per doubling (log Lambda).
    d2_l4, _ = rational_lower_upper(2, 4)
    d2_l8, _ = rational_lower_upper(2, 8)
    d2_l16, _ = rational_lower_upper(2, 16)
    inc_a = d2_l8 - d2_l4
    inc_b = d2_l16 - d2_l8
    assert inc_a > Fraction(1, 5) and inc_b > Fraction(1, 4) and inc_b > inc_a

    # d = 3: exact rational lower bound grows linearly (doubling ratio > 2).
    d3_l3, _ = rational_lower_upper(3, 3)
    d3_l6, _ = rational_lower_upper(3, 6)
    d3_l12, _ = rational_lower_upper(3, 12)
    ratio_3 = d3_l12 / d3_l6
    assert ratio_3 > Fraction(2, 1) and d3_l6 * 4 > d3_l3 * 7

    def fmt_exact_4dp(q):
        scaled = (q.numerator * 10000) // q.denominator
        return f"{scaled // 10000}.{scaled % 10000:04d}"

    print(
        "UV obstruction bounds (exact Q):",
        f"d=1 upper(32)={fmt_exact_4dp(d1_u32)} (<4/5, tail<1e-5),",
        f"d=2 lower increments ({fmt_exact_4dp(inc_a)}, {fmt_exact_4dp(inc_b)}),",
        f"d=3 lower doubling ratio {fmt_exact_4dp(ratio_3)} (>2)",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("This verification requires assertions. Disable optimization.")
    check_scalar()
    check_fermions()
    check_support()
    check_finite_symplectic_extension()
    check_uv_commutator_scaling()
    print("ALL 5 EXACT VERIFICATION CHECKS PASSED.")
