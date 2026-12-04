"""260-digit centered Stieltjes Hankel Gram-matrix certifier & negative-norm witness extractor.

Eliminates catastrophic cancellation at large weak-coupling parameter P = pi/(2 e^2)
by applying the exact unimodular shift congruence Y = O_eta - kappa_1
(L_{ab} = binom(a, b) * (-kappa_1)^(a-b), det L = 1), transforming raw moment
Hankel matrices G^(0)_{ab} = E[O_eta^(a+b)] and G^(1)_{ab} = E[O_eta^(a+b+1)] into
centered matrices C^(0)_{ab} = E[Y^(a+b)] and M^(1)_{ab} = kappa_1 C^(0)_{ab} + E[Y^(a+b+1)]
with identical leading principal minors and Sylvester inertia.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

DECIMAL_PREC = 260
SERIALIZE_SIG_DIGITS = 180
ZERO_TOL = Decimal("1e-5000")


class CertificateTamperError(ValueError):
    """Raised when a PatchCertificate fails SHA-256, algebraic LDLT, witness, or status verification."""


def _fmt_dec(x: Decimal) -> str:
    if x == 0:
        return "0"
    return f"{x:.{SERIALIZE_SIG_DIGITS}e}"


def _parse_dec(s: str) -> Decimal:
    return Decimal(str(s))


def _log10_abs_over_p(x: Decimal, p_coupling: float) -> Optional[float]:
    """Return signed natural log(|x|) / P, or None if x == 0."""
    if x == 0:
        return None
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        val = float(abs(x).ln() / Decimal(str(p_coupling)))
    return val


def cumulants_from_log_over_p(
    log_kappa_over_p: Sequence[Optional[float]],
    p_coupling: float,
) -> List[Decimal]:
    """Build exact 260-digit Decimal cumulants [kappa_1, ..., kappa_5] from log(kappa_n)/P.

    A `None` entry denotes exact zero cumulant (used for factorized flat-screen models).
    """
    if len(log_kappa_over_p) != 5:
        raise ValueError(f"Expected 5 cumulant exponents [k1..k5], got {len(log_kappa_over_p)}")
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        p_dec = Decimal(str(p_coupling))
        out: List[Decimal] = []
        for lk in log_kappa_over_p:
            if lk is None:
                out.append(Decimal(0))
            else:
                out.append((Decimal(str(lk)) * p_dec).exp())
        return out


def build_centered_stieltjes_matrices(
    cumulants: Sequence[Decimal],
) -> Tuple[List[List[Decimal]], List[List[Decimal]], List[Decimal]]:
    """Construct exact 3x3 centered Hamburger C^(0) and Stieltjes M^(1) matrices from [k1..k5]."""
    if len(cumulants) != 5:
        raise ValueError("Require exactly 5 cumulants [k1, k2, k3, k4, k5] for 3x3 Stieltjes matrices.")
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        k1, k2, k3, k4, k5 = [Decimal(x) for x in cumulants]
        # Exact central moments c_n = E[(O_eta - kappa_1)^n]
        c0 = Decimal(1)
        c1 = Decimal(0)
        c2 = k2
        c3 = k3
        c4 = k4 + Decimal(3) * k2 * k2
        c5 = k5 + Decimal(10) * k3 * k2
        c = [c0, c1, c2, c3, c4, c5]

        c0_mat = [[c[a + b] for b in range(3)] for a in range(3)]
        m1_mat = [[k1 * c[a + b] + c[a + b + 1] for b in range(3)] for a in range(3)]
        return c0_mat, m1_mat, c


def det3_decimal(mat: Sequence[Sequence[Decimal]]) -> Decimal:
    """Exact 260-digit determinant of a 3x3 Decimal matrix."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        a = mat
        return (
            a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
        )


def _mat_vec_quad(mat: Sequence[Sequence[Decimal]], vec: Sequence[Decimal]) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        n = len(vec)
        total = Decimal(0)
        for i in range(n):
            row_s = Decimal(0)
            for j in range(n):
                row_s += mat[i][j] * vec[j]
            total += vec[i] * row_s
        return total


def _ldlt_relative_residual(
    mat: Sequence[Sequence[Decimal]],
    l_mat: Sequence[Sequence[Decimal]],
    d_vec: Sequence[Decimal],
) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        n = len(mat)
        max_rel = Decimal(0)
        tiny = Decimal("1e-120")
        for i in range(n):
            for j in range(n):
                rec = Decimal(0)
                for k in range(min(i, j) + 1):
                    rec += l_mat[i][k] * d_vec[k] * l_mat[j][k]
                diff = abs(rec - mat[i][j])
                diag_geom = (abs(mat[i][i]) * abs(mat[j][j])).sqrt()
                scale = max(abs(mat[i][j]), diag_geom, tiny)
                rel = diff / scale
                if rel > max_rel:
                    max_rel = rel
        return max_rel


def exact_ldlt_or_witness(
    mat: Sequence[Sequence[Decimal]],
    kappa1: Decimal,
) -> Dict[str, Any]:
    """Run exact 260-digit sequential LDLT on symmetric 3x3 matrix `mat`.

    Returns:
      - `classification`: `"STRICT_PSD_CERTIFIED"`, `"RANK1_FACTORIZED"`, or `"INDEFINITE_CRASH"`
      - `L`: 3x3 unit lower-triangular factor
      - `D`: length-3 pivot vector
      - `sos_max_rel_err`: max scaled relative residual |L D L^T - A|
      - `witness_centered`: if any pivot D_k < 0, exact vector v solving L_{0..k}^T v = e_k so v^T A v = D_k < 0
      - `witness_uncentered_bubble_poly`: u = L_shift^T v in raw monomial basis {1, O_eta, O_eta^2}
      - `witness_quad_form`: exact v^T A v
    """
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        n = len(mat)
        l_mat = [[Decimal(1 if i == j else 0) for j in range(n)] for i in range(n)]
        d_vec = [Decimal(0) for _ in range(n)]
        zero_tol = ZERO_TOL

        # Check exact rank-1 factorized case (D_0 > 0, all other entries 0)
        is_rank1_zero = mat[0][0] > 0
        for i in range(n):
            for j in range(n):
                if (i > 0 or j > 0) and abs(mat[i][j]) > zero_tol:
                    is_rank1_zero = False
                    break
        if is_rank1_zero:
            d_vec[0] = mat[0][0]
            return {
                "classification": "RANK1_FACTORIZED",
                "L": l_mat,
                "D": d_vec,
                "sos_max_rel_err": Decimal(0),
                "first_negative_pivot_index": None,
                "witness_centered": None,
                "witness_uncentered_bubble_poly": None,
                "witness_quad_form": None,
            }

        first_neg_idx: Optional[int] = None
        for i in range(n):
            s_diag = Decimal(0)
            for k in range(i):
                s_diag += l_mat[i][k] * l_mat[i][k] * d_vec[k]
            d_i = mat[i][i] - s_diag
            d_vec[i] = d_i
            if d_i < 0 and first_neg_idx is None:
                first_neg_idx = i
            if abs(d_i) <= zero_tol:
                # Singular pivot before end; zero out column below
                for j in range(i + 1, n):
                    l_mat[j][i] = Decimal(0)
            else:
                for j in range(i + 1, n):
                    s_off = Decimal(0)
                    for k in range(i):
                        s_off += l_mat[j][k] * l_mat[i][k] * d_vec[k]
                    l_mat[j][i] = (mat[j][i] - s_off) / d_i

        rel_err = _ldlt_relative_residual(mat, l_mat, d_vec)

        if first_neg_idx is not None:
            k_neg = first_neg_idx
            # Back-substitute L_{0..k, 0..k}^T v = e_k so v^T A v = D_k < 0 identically
            v_cent = [Decimal(0) for _ in range(n)]
            v_cent[k_neg] = Decimal(1)
            for row in range(k_neg - 1, -1, -1):
                acc = Decimal(0)
                for col in range(row + 1, k_neg + 1):
                    acc += l_mat[col][row] * v_cent[col]
                v_cent[row] = -acc

            q_val = _mat_vec_quad(mat, v_cent)

            # Map centered witness back to uncentered bubble polynomial u = L_shift^T v
            # L_shift[a][b] = binom(a, b) * (-kappa1)^(a - b) for a >= b
            u_raw = [Decimal(0) for _ in range(n)]
            for b in range(n):
                s_u = Decimal(0)
                for a in range(b, n):
                    binom_ab = Decimal(math.comb(a, b))
                    s_u += binom_ab * ((-kappa1) ** (a - b)) * v_cent[a]
                u_raw[b] = s_u

            return {
                "classification": "INDEFINITE_CRASH",
                "L": l_mat,
                "D": d_vec,
                "sos_max_rel_err": rel_err,
                "first_negative_pivot_index": k_neg,
                "witness_centered": v_cent,
                "witness_uncentered_bubble_poly": u_raw,
                "witness_quad_form": q_val,
            }

        if all(d > zero_tol for d in d_vec):
            classification = "STRICT_PSD_CERTIFIED"
        else:
            classification = "RANK1_FACTORIZED"

        return {
            "classification": classification,
            "L": l_mat,
            "D": d_vec,
            "sos_max_rel_err": rel_err,
            "first_negative_pivot_index": None,
            "witness_centered": None,
            "witness_uncentered_bubble_poly": None,
            "witness_quad_form": None,
        }


def _canonical_sha256(payload_without_hash: Dict[str, Any]) -> str:
    canonical = json.dumps(payload_without_hash, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def emit_patch_certificate(
    model_id: str,
    description: str,
    wall_params: Dict[str, Any],
    p_coupling: float,
    log_kappa_over_p: Sequence[Optional[float]],
    vacuum_stable: bool,
    core_fits: bool,
    extra_diagnostics: Optional[Dict[str, Any]] = None,
    mode_stable: bool = True,
) -> Dict[str, Any]:
    """Assemble and SHA-256-sign a self-verifying 260-digit PatchCertificate."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        cumulants = cumulants_from_log_over_p(log_kappa_over_p, p_coupling)
        c0_mat, m1_mat, _ = build_centered_stieltjes_matrices(cumulants)
        c0_res = exact_ldlt_or_witness(c0_mat, cumulants[0])
        m1_res = exact_ldlt_or_witness(m1_mat, cumulants[0])

        det_c0 = det3_decimal(c0_mat)
        det_m1 = det3_decimal(m1_mat)
        two_k2_cubed = Decimal(2) * (cumulants[1] ** 3)
        euler_rel_err = (
            abs(det_c0 - two_k2_cubed) / max(abs(two_k2_cubed), ZERO_TOL)
            if cumulants[1] > 0
            else Decimal(0)
        )

        positivity_crashed = (
            c0_res["classification"] == "INDEFINITE_CRASH"
            or m1_res["classification"] == "INDEFINITE_CRASH"
        )
        factorized = (
            cumulants[1] == 0
            and cumulants[2] == 0
            and cumulants[3] == 0
            and cumulants[4] == 0
            and c0_res["classification"] == "RANK1_FACTORIZED"
            and m1_res["classification"] == "RANK1_FACTORIZED"
        )

        if factorized:
            status = "DIAGNOSED_FACTORIZED_FLAT_SCREEN"
        elif (not positivity_crashed) and vacuum_stable and core_fits and mode_stable and (
            c0_res["classification"] == "STRICT_PSD_CERTIFIED"
            and m1_res["classification"] == "STRICT_PSD_CERTIFIED"
        ):
            status = "CERTIFIED_GRAVITATIONAL"
        else:
            status = "REJECTED_POSITIVITY_OR_STABILITY"

        def pack_ldlt(res: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "classification": res["classification"],
                "L_str": [[_fmt_dec(x) for x in row] for row in res["L"]],
                "D_str": [_fmt_dec(x) for x in res["D"]],
                "D_signs": [1 if x > 0 else (-1 if x < 0 else 0) for x in res["D"]],
                "D_log_abs_over_P": [_log10_abs_over_p(x, p_coupling) for x in res["D"]],
                "sos_max_rel_err_str": _fmt_dec(res["sos_max_rel_err"]),
                "first_negative_pivot_index": res["first_negative_pivot_index"],
                "witness_centered_str": (
                    [_fmt_dec(x) for x in res["witness_centered"]]
                    if res["witness_centered"] is not None
                    else None
                ),
                "witness_uncentered_bubble_poly_str": (
                    [_fmt_dec(x) for x in res["witness_uncentered_bubble_poly"]]
                    if res["witness_uncentered_bubble_poly"] is not None
                    else None
                ),
                "witness_quad_form_str": (
                    _fmt_dec(res["witness_quad_form"])
                    if res["witness_quad_form"] is not None
                    else None
                ),
            }

        payload: Dict[str, Any] = {
            "schema_version": "certified_patch_bounds.v0.5",
            "model_id": str(model_id),
            "description": str(description),
            "status": status,
            "P_coupling": float(p_coupling),
            "wall_params": dict(wall_params),
            "gates": {
                "vacuum_stable": bool(vacuum_stable),
                "core_fits": bool(core_fits),
                "mode_stable": bool(mode_stable),
                "positivity_crashed": bool(positivity_crashed),
                "has_wormhole_variance": bool(cumulants[1] > 0),
            },
            "log_kappa_over_P": [None if x is None else float(x) for x in log_kappa_over_p],
            "cumulants_str": [_fmt_dec(x) for x in cumulants],
            "C0_ldlt": pack_ldlt(c0_res),
            "M1_ldlt": pack_ldlt(m1_res),
            "determinants_summary": {
                "det_C0_sign": 1 if det_c0 > 0 else (-1 if det_c0 < 0 else 0),
                "det_C0_log_abs_over_P": _log10_abs_over_p(det_c0, p_coupling),
                "det_M1_sign": 1 if det_m1 > 0 else (-1 if det_m1 < 0 else 0),
                "det_M1_log_abs_over_P": _log10_abs_over_p(det_m1, p_coupling),
                "euler_det_C0_vs_2k2_cubed_rel_err": float(euler_rel_err),
            },
            "extra_diagnostics": dict(extra_diagnostics or {}),
        }
        payload["sha256"] = _canonical_sha256(payload)
        return payload


def verify_patch_certificate(cert: Dict[str, Any]) -> bool:
    """Independently re-verify SHA-256, 160-digit LDLT algebra, negative witness, and status.

    Raises `CertificateTamperError` on any cryptographic, algebraic, or logical forgery.
    """
    if "sha256" not in cert:
        raise CertificateTamperError("Missing sha256 digest in certificate.")
    claimed_hash = cert["sha256"]
    body = {k: v for k, v in cert.items() if k != "sha256"}
    expected_hash = _canonical_sha256(body)
    if claimed_hash != expected_hash:
        raise CertificateTamperError(
            f"SHA-256 mismatch: expected {expected_hash[:16]}..., got {str(claimed_hash)[:16]}..."
        )

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        try:
            cumulants = [_parse_dec(s) for s in cert["cumulants_str"]]
        except Exception as exc:
            raise CertificateTamperError(f"Malformed cumulants_str: {exc}") from exc

        if len(cumulants) != 5:
            raise CertificateTamperError("Certificate must contain exactly 5 cumulants.")

        c0_mat, m1_mat, _ = build_centered_stieltjes_matrices(cumulants)
        rel_tol = Decimal("1e-80")
        zero_tol = ZERO_TOL

        def verify_ldlt_block(
            name: str,
            mat: List[List[Decimal]],
            block: Dict[str, Any],
        ) -> Tuple[List[Decimal], bool, bool]:
            l_str = block["L_str"]
            d_str = block["D_str"]
            if len(l_str) != 3 or len(d_str) != 3:
                raise CertificateTamperError(f"{name}: LDLT must be 3x3.")
            l_mat = [[_parse_dec(x) for x in row] for row in l_str]
            d_vec = [_parse_dec(x) for x in d_str]

            # Check unit lower-triangular structure of L
            for i in range(3):
                if abs(l_mat[i][i] - Decimal(1)) > rel_tol:
                    raise CertificateTamperError(f"{name}: L[{i},{i}] != 1.")
                for j in range(i + 1, 3):
                    if abs(l_mat[i][j]) > zero_tol:
                        raise CertificateTamperError(f"{name}: L[{i},{j}] nonzero above diagonal.")

            # Verify exact algebraic replay L D L^T == mat
            rel_err = _ldlt_relative_residual(mat, l_mat, d_vec)
            if rel_err > rel_tol:
                raise CertificateTamperError(
                    f"{name}: forged LDLT factor (max scaled rel residual {float(rel_err):.3e} > 1e-80)."
                )

            has_neg = any(d < -zero_tol for d in d_vec)
            is_rank1 = (
                d_vec[0] > zero_tol
                and abs(d_vec[1]) <= zero_tol
                and abs(d_vec[2]) <= zero_tol
            )

            # Verify claimed witness if negative pivot exists or witness provided
            if has_neg or block.get("witness_centered_str") is not None:
                if block.get("witness_centered_str") is None:
                    raise CertificateTamperError(f"{name}: negative pivot present but missing witness.")
                w_vec = [_parse_dec(x) for x in block["witness_centered_str"]]
                if len(w_vec) != 3:
                    raise CertificateTamperError(f"{name}: witness vector must have length 3.")
                q_actual = _mat_vec_quad(mat, w_vec)
                if q_actual >= 0:
                    raise CertificateTamperError(
                        f"{name}: forged negative-norm witness has v^T A v = {q_actual} >= 0."
                    )
                if block.get("witness_quad_form_str") is None:
                    raise CertificateTamperError(f"{name}: missing witness_quad_form_str.")
                q_claimed = _parse_dec(block["witness_quad_form_str"])
                q_scale = max(abs(q_actual), abs(q_claimed), zero_tol)
                if abs(q_actual - q_claimed) / q_scale > rel_tol:
                    raise CertificateTamperError(f"{name}: forged witness quadratic form.")

            return d_vec, has_neg, is_rank1

        d_c0, neg_c0, rank1_c0 = verify_ldlt_block("C0", c0_mat, cert["C0_ldlt"])
        d_m1, neg_m1, rank1_m1 = verify_ldlt_block("M1", m1_mat, cert["M1_ldlt"])

        gates = cert["gates"]
        status = cert["status"]
        pos_crashed = neg_c0 or neg_m1
        mode_ok = bool(gates.get("mode_stable", True))

        if bool(gates["positivity_crashed"]) != bool(pos_crashed):
            raise CertificateTamperError(
                f"Gate mismatch: gates.positivity_crashed={gates['positivity_crashed']} vs actual={pos_crashed}."
            )

        # Cross-check mode_stable and core_fits against recorded diagnostics when present
        diag = cert.get("extra_diagnostics", {})
        if "theta1_kink" in diag and float(diag["theta1_kink"]) < -1.0e-6 and mode_ok:
            raise CertificateTamperError(
                f"Forged mode_stable=True despite reflex kink angle theta1={diag['theta1_kink']} < 0."
            )
        if "wall_maxwell_dev" in diag and float(diag["wall_maxwell_dev"]) > 0.01 and bool(gates["core_fits"]):
            raise CertificateTamperError(
                f"Forged core_fits=True despite wall Maxwell violation {diag['wall_maxwell_dev']} > 0.01."
            )
        if "multipatch_walls_passed" in diag and int(diag["multipatch_walls_passed"]) < 16 and (bool(gates["core_fits"]) and mode_ok):
            raise CertificateTamperError(
                f"Forged universal pass despite failing {16 - int(diag['multipatch_walls_passed'])}/16 observer walls."
            )

        if status == "CERTIFIED_GRAVITATIONAL":
            if not (gates["vacuum_stable"] and gates["core_fits"] and mode_ok and cumulants[1] > zero_tol):
                raise CertificateTamperError("Forged CERTIFIED_GRAVITATIONAL status despite failed gate.")
            if pos_crashed or not (all(d > zero_tol for d in d_c0) and all(d > zero_tol for d in d_m1)):
                raise CertificateTamperError("Forged CERTIFIED_GRAVITATIONAL status with non-positive LDLT pivot.")
        elif status == "DIAGNOSED_FACTORIZED_FLAT_SCREEN":
            if not (
                all(abs(k) <= zero_tol for k in cumulants[1:])
                and rank1_c0
                and rank1_m1
            ):
                raise CertificateTamperError("Forged DIAGNOSED_FACTORIZED_FLAT_SCREEN status on non-factorized state.")
        elif status == "REJECTED_POSITIVITY_OR_STABILITY":
            if gates["vacuum_stable"] and gates["core_fits"] and mode_ok and (not pos_crashed):
                raise CertificateTamperError("Forged REJECTED status when all gates passed.")
        else:
            raise CertificateTamperError(f"Unknown certificate status: {status}")

    return True


def audit_one_loop_prefactor_robustness(
    i_cap_over_p: float,
    i_mono_over_p: float,
    p_coupling: float = 25.0,
    w_eta: float = 5.5,
) -> Dict[str, Any]:
    """Audit 1-loop prefactor robustness of Stieltjes pure-EM crash & monopole rescue (v0.8).

    Tests:
      1. Tree level: N_n = 1.
      2. Canonical 1-loop zero-mode scaling: N_n = (2*pi*P)^(1 - n/2) (still satisfies N_2*N_4 == N_3^2).
      3. O(10) perturbations explicitly breaking N_2*N_4 == N_3^2 in both directions, plus
         worst-case adversarial O(10) shifts across all 5 cumulants kappa_1..kappa_5.
    """
    scenarios: List[Tuple[str, Tuple[float, float, float, float, float], bool]] = [
        ("tree_level", (1.0, 1.0, 1.0, 1.0, 1.0), False),
        ("canonical_1loop_2piP", (1.0, 1.0, 1.0, 1.0, 1.0), True),
        ("o10_break_N3_x10", (1.0, 1.0, 10.0, 1.0, 1.0), True),
        ("o10_break_N3_div10", (1.0, 1.0, 0.1, 1.0, 1.0), True),
        ("o10_break_N2x10_N4div10", (1.0, 10.0, 1.0, 0.1, 1.0), True),
        ("o10_break_N2div10_N4x10", (1.0, 0.1, 1.0, 10.0, 1.0), True),
        ("o10_adversarial_favor_cap", (10.0, 0.1, 0.1, 10.0, 0.1), True),
        ("o10_adversarial_stress_mono", (0.1, 10.0, 10.0, 0.1, 10.0), True),
    ]

    def _eval_signs(i1_val: float, mults: Tuple[float, ...], canonical: bool) -> Dict[str, Any]:
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            p_dec = Decimal(str(p_coupling))
            two_pi_p = Decimal(str(2.0 * math.pi * p_coupling))
            exps = [
                -float(i1_val),
                2.0 * float(w_eta),
                -2.0 * math.pi + 3.0 * float(w_eta),
                -4.0 * math.pi + 4.0 * float(w_eta),
                -6.0 * math.pi + 5.0 * float(w_eta),
            ]
            cumulants: List[Decimal] = []
            prefs: List[float] = []
            for n_idx, (ex, mu) in enumerate(zip(exps, mults), start=1):
                pref = Decimal(str(mu))
                if canonical:
                    pref *= two_pi_p ** (Decimal(1) - Decimal(n_idx) / Decimal(2))
                prefs.append(float(pref))
                cumulants.append(pref * (Decimal(str(ex)) * p_dec).exp())
            c0_mat, m1_mat, _ = build_centered_stieltjes_matrices(cumulants)
            c0_res = exact_ldlt_or_witness(c0_mat, cumulants[0])
            m1_res = exact_ldlt_or_witness(m1_mat, cumulants[0])
            c0_signs = [1 if d > 0 else (-1 if d < 0 else 0) for d in c0_res["D"]]
            m1_signs = [1 if d > 0 else (-1 if d < 0 else 0) for d in m1_res["D"]]
            n2n4_over_n3sq = (prefs[1] * prefs[3]) / (prefs[2] * prefs[2])
            return {
                "C0_signs": c0_signs,
                "M1_signs": m1_signs,
                "C0_classification": c0_res["classification"],
                "M1_classification": m1_res["classification"],
                "N2_N4_over_N3_sq": n2n4_over_n3sq,
            }

    rows: List[Dict[str, Any]] = []
    for name, mults, canonical in scenarios:
        cap_r = _eval_signs(i_cap_over_p, mults, canonical)
        mono_r = _eval_signs(i_mono_over_p, mults, canonical)
        rows.append(
            {
                "scenario": name,
                "canonical_2piP_scaling": canonical,
                "multipliers": list(mults),
                "N2_N4_over_N3_sq": cap_r["N2_N4_over_N3_sq"],
                "pure_em_C0_signs": cap_r["C0_signs"],
                "pure_em_M1_signs": cap_r["M1_signs"],
                "pure_em_crashed": bool(cap_r["M1_classification"] == "INDEFINITE_CRASH"),
                "monopole_C0_signs": mono_r["C0_signs"],
                "monopole_M1_signs": mono_r["M1_signs"],
                "monopole_strict_psd": bool(
                    mono_r["C0_classification"] == "STRICT_PSD_CERTIFIED"
                    and mono_r["M1_classification"] == "STRICT_PSD_CERTIFIED"
                ),
            }
        )

    return {
        "P_coupling": float(p_coupling),
        "w_eta": float(w_eta),
        "i_cap_over_P": float(i_cap_over_p),
        "i_mono_over_P": float(i_mono_over_p),
        "rows": rows,
        "pure_em_crash_survives_all": all(r["pure_em_crashed"] for r in rows),
        "monopole_rescue_survives_all": all(r["monopole_strict_psd"] for r in rows),
    }
