"""
derivative_app.py
=================
Author  : David Ngo
Updated : 16/06/2026
Version : 2.7 Streamlit Professional

Professional Derivative Analyser
---------------------------------
Show full working for the first derivative
Computes symbolic derivatives up to order 5, classifies all critical and
inflection points, and produces a publication-quality matplotlib figure.

"""

from __future__ import annotations

import re
import io

import streamlit as st
import sys
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib
# Streamlit does not use the TkAgg desktop backend.
# Use the non-interactive Agg backend so the app works locally and online.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

# ── optional dependencies (graceful fallback) ──────────────────────────────
try:
    from scipy import optimize as _scipy_opt
    HAS_SCIPY = True
except ImportError:
    _scipy_opt = None          # type: ignore
    HAS_SCIPY = False

try:
    import colorama
    colorama.init(autoreset=True)
    C_RESET  = colorama.Style.RESET_ALL
    C_BOLD   = colorama.Style.BRIGHT
    C_CYAN   = colorama.Fore.CYAN
    C_GREEN  = colorama.Fore.GREEN
    C_YELLOW = colorama.Fore.YELLOW
    C_RED    = colorama.Fore.RED
    C_BLUE   = colorama.Fore.BLUE
    C_MAGENTA= colorama.Fore.MAGENTA
    HAS_COLOR = True
except ImportError:
    C_RESET = C_BOLD = C_CYAN = C_GREEN = ""
    C_YELLOW = C_RED = C_BLUE = C_MAGENTA = ""
    HAS_COLOR = False

from sympy import (
    Symbol, Expr, sympify, diff, lambdify, solve, simplify, expand, Derivative, Mul,
    sin, cos, tan, exp, log, sqrt, pi, E, oo, zoo, nan,
    symbols as sym_symbols,
)
from sympy import latex as sym_latex

# ── suppress noisy SymPy/NumPy warnings ────────────────────────────────────
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class AppConfig:
    """All tuneable constants for the derivative analyser."""

    # Numerical accuracy
    n_plot_pts: int    = 2000    # points for plotting curves
    n_root_pts: int    = 9000    # points for root scanning
    root_tol:   float  = 1e-5   # |f(x)| threshold to accept a root
    merge_tol_factor: float = 1e-3  # fraction of x-range for deduplication
    zero_snap_factor: float = 1e-3  # fraction of x-range for snapping near-zero

    # Sign-probing steps (fraction of x-range)
    sign_steps: Tuple[float, ...] = (2e-3, 5e-3, 1e-2, 2e-2, 4e-2, 8e-2)

    # Tangent-root |f(x)| threshold
    tangent_threshold: float = 1e-3

    # Plot appearance
    fig_width:  float = 19.0
    fig_height: float = 10.0
    lw_main:    float = 2.5
    lw_deriv:   float = 1.8
    marker_size: int  = 90
    y_pad_frac: float = 0.15   # padding as fraction of y-range
    y_percentile_lo: float = 2.0
    y_percentile_hi: float = 98.0
    y_clip: float = 200.0       # hard clip for y-axis limits

    # Colours (index 0 = original function)
    colors: Tuple[str, ...] = (
        "#2563EB",  # blue   – f(x)
        "#DC2626",  # red    – f′
        "#16A34A",  # green  – f″
        "#9333EA",  # purple – f‴
        "#F97316",  # orange – f⁽⁴⁾
        "#0891B2",  # teal   – f⁽⁵⁾
    )

    # Session
    max_retries: int = 5   # max bad inputs before aborting a prompt


CFG = AppConfig()


# ═══════════════════════════════════════════════════════════════════════════
# HUMAN-READABLE MATH FORMAT
# ═══════════════════════════════════════════════════════════════════════════

_SUPERSCRIPTS = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def to_superscript(value: str | int) -> str:
    return str(value).translate(_SUPERSCRIPTS)


def human_math(expr: Expr) -> str:
    """Return a human-readable Unicode string for a SymPy expression."""
    s = str(expr)
    s = re.sub(r"x\*\*(-?\d+)", lambda m: "x" + to_superscript(m.group(1)), s)
    s = s.replace("exp(x)", "eˣ")
    s = s.replace("log(x)", "ln(x)")
    s = s.replace("sqrt(x)", "√x")
    s = s.replace("sin(x)**2", "sin²(x)")
    s = s.replace("cos(x)**2", "cos²(x)")
    s = s.replace("tan(x)**2", "tan²(x)")
    s = re.sub(r"(\d+)\*x", r"\1x", s)
    for name in ("sin", "cos", "tan", "exp", "log", "sqrt"):
        s = s.replace("*" + name, name)
    s = s.replace("**", "^")
    s = s.replace("*", " × ")
    return s


def readable_derivative(expr: Expr, derivative_order: int = 1) -> Expr:
    """
    Return a display-friendly derivative expression.

    For the first derivative, use EXPANDED form and do not call simplify()
    afterwards.  SymPy simplify() may factor the expression again, producing
    beginner-unfriendly output such as:
        2*x*(x**2*cos(x**2) + sin(x**2))

    Expanded form is clearer for teaching:
        2*x**3*cos(x**2) + 2*x*sin(x**2)
    """
    if derivative_order == 1:
        return expand(expr)
    return expr


def _deriv_label(n: int) -> str:
    labels = {1: "f′(x)", 2: "f″(x)", 3: "f‴(x)", 4: "f⁽⁴⁾(x)", 5: "f⁽⁵⁾(x)"}
    return labels.get(n, f"f⁽{n}⁾(x)")


def _deriv_title(n: int) -> str:
    titles = {
        1: "FIRST DERIVATIVE",
        2: "SECOND DERIVATIVE",
        3: "THIRD DERIVATIVE",
        4: "FOURTH DERIVATIVE",
        5: "FIFTH DERIVATIVE",
    }
    return titles.get(n, f"DERIVATIVE ORDER {n}")


# ═══════════════════════════════════════════════════════════════════════════
# FIRST-DERIVATIVE TEACHING STEPS
# ═══════════════════════════════════════════════════════════════════════════

def _safe_expand(expr: Expr) -> Expr:
    """Expand an expression for display, but fall back safely if expansion fails."""
    try:
        return expand(expr)
    except Exception:
        return expr


def first_derivative_working(expr: Expr, d1: Expr, x: Symbol) -> List[str]:
    """
    Return beginner-friendly working lines for the FIRST derivative only.

    Version 2.6 change:
    - No artificial truncation.
    - Product-rule examples show the full substitution, expansion, and final answer.
    - The derivative table is kept below the working in the plotting panel.
    """
    hm = human_math
    d1_display = readable_derivative(d1, 1)
    d1_expanded = _safe_expand(d1_display)

    # Sum / difference: apply the sum rule term by term.
    if expr.is_Add:
        terms = list(expr.args)
        lines = [
            "First derivative working:",
            "Rule applied: SUM / DIFFERENCE RULE",
            "Differentiate each term separately.",
            "",
            "Step 1 — Start with the function:",
            f"f(x) = {hm(expr)}",
            "",
            "Step 2 — Differentiate term by term:",
        ]
        for t in terms:
            try:
                lines.append(f"d/dx[{hm(t)}] = {hm(_safe_expand(diff(t, x)))}")
            except Exception:
                pass
        lines += [
            "",
            "Step 3 — Combine the derivative terms:",
            f"f′(x) = {hm(d1_expanded)}",
            "",
            "Final Answer:",
            f"f′(x) = {hm(d1_expanded)}",
        ]
        return lines

    # Product rule: u*v.  This is the main classroom working example.
    if expr.is_Mul:
        factors = [f for f in expr.args if not f.is_number]

        # Quotient-like expression: something times denominator**(-n)
        denom_pows = [
            f for f in factors
            if getattr(f, "is_Pow", False) and f.exp.is_number and float(f.exp) < 0
        ]
        if denom_pows:
            den_pow = denom_pows[0]
            denominator = den_pow.base ** (-den_pow.exp)
            numerator_factors = [f for f in expr.args if f != den_pow]
            numerator = simplify(Mul(*numerator_factors)) if numerator_factors else 1
            du = simplify(diff(numerator, x))
            dv = simplify(diff(denominator, x))
            return [
                "First derivative working:",
                "Rule applied: QUOTIENT RULE",
                "(u/v)′ = (u′v − uv′) / v²",
                "",
                "Step 1 — Identify u and v:",
                f"u = {hm(numerator)}",
                f"v = {hm(denominator)}",
                "",
                "Step 2 — Differentiate u and v separately:",
                f"u′ = {hm(du)}",
                f"v′ = {hm(dv)}",
                "",
                "Step 3 — Substitute into the quotient rule:",
                f"f′(x) = [({hm(du)})({hm(denominator)}) − ({hm(numerator)})({hm(dv)})] / ({hm(denominator)})²",
                "",
                "Step 4 — Simplify / expand:",
                f"f′(x) = {hm(d1_expanded)}",
                "",
                "Final Answer:",
                f"f′(x) = {hm(d1_expanded)}",
            ]

        if len(factors) >= 2:
            u = factors[0]
            v = simplify(expr / u)
            du = simplify(diff(u, x))
            dv = simplify(diff(v, x))
            product_rule_expr = du * v + u * dv
            first_product = _safe_expand(du * v)
            second_product = _safe_expand(u * dv)
            combined = _safe_expand(product_rule_expr)

            lines = [
                "First derivative working:",
                "Rule applied: PRODUCT RULE",
                "(u·v)′ = u′v + uv′",
                "",
                "Step 1 — Identify u and v:",
                f"u = {hm(u)}",
                f"v = {hm(v)}",
                "",
                "Step 2 — Differentiate u and v separately:",
                f"u′ = d/dx[{hm(u)}] = {hm(du)}",
                f"v′ = d/dx[{hm(v)}] = {hm(dv)}",
                "",
                "Step 3 — Substitute into the product rule:",
                "f′(x) = u′v + uv′",
                f"      = ({hm(du)})({hm(v)}) + ({hm(u)})({hm(dv)})",
                "",
                "Step 4 — Expand each product:",
                f"      = {hm(first_product)} + {hm(second_product)}",
                "",
                "Step 5 — Combine like terms:",
                f"      = {hm(combined)}",
                "",
                "Final Answer:",
                f"f′(x) = {hm(combined)}",
            ]
            return lines

    # Chain rule: sin(g), cos(g), exp(g), log(g), sqrt(g), tan(g)
    if expr.func in (sin, cos, tan, exp, log, sqrt) and len(expr.args) == 1:
        g = expr.args[0]
        if g != x:
            dg = simplify(diff(g, x))
            return [
                "First derivative working:",
                "Rule applied: CHAIN RULE",
                "Differentiate the outside function, then multiply by the inside derivative.",
                "",
                "Step 1 — Identify the inside function:",
                f"g(x) = {hm(g)}",
                "",
                "Step 2 — Differentiate the inside function:",
                f"g′(x) = {hm(dg)}",
                "",
                "Step 3 — Apply the chain rule:",
                f"f′(x) = outside derivative × {hm(dg)}",
                "",
                "Final Answer:",
                f"f′(x) = {hm(d1_expanded)}",
            ]

    # Power rule: x^n or [g(x)]^n
    if expr.is_Pow:
        base, power = expr.base, expr.exp
        if base == x and power.is_number:
            return [
                "First derivative working:",
                "Rule applied: POWER RULE",
                "d/dx[xⁿ] = n xⁿ⁻¹",
                "",
                "Step 1 — Identify the power:",
                f"n = {hm(power)}",
                "",
                "Step 2 — Bring the power down and subtract 1:",
                f"f′(x) = {hm(power)}x{to_superscript(str(simplify(power - 1)))}",
                "",
                "Final Answer:",
                f"f′(x) = {hm(d1_expanded)}",
            ]
        else:
            db = simplify(diff(base, x))
            return [
                "First derivative working:",
                "Rule applied: POWER RULE + CHAIN RULE",
                "",
                "Step 1 — Identify the outside power and inside function:",
                f"Outside power = {hm(power)}",
                f"Inside function = {hm(base)}",
                "",
                "Step 2 — Differentiate the inside function:",
                f"Inside derivative = {hm(db)}",
                "",
                "Final Answer:",
                f"f′(x) = {hm(d1_expanded)}",
            ]

    # Common simple rules.
    simple_rules = {
        sin(x): "d/dx[sin(x)] = cos(x)",
        cos(x): "d/dx[cos(x)] = −sin(x)",
        tan(x): "d/dx[tan(x)] = sec²(x)",
        exp(x): "d/dx[eˣ] = eˣ",
        log(x): "d/dx[ln(x)] = 1/x",
        sqrt(x): "d/dx[√x] = 1/(2√x)",
    }
    rule = simple_rules.get(expr, "Apply the standard derivative rules.")
    return [
        "First derivative working:",
        f"Rule applied: {rule}",
        "",
        "Step 1 — Start with the function:",
        f"f(x) = {hm(expr)}",
        "",
        "Step 2 — Differentiate:",
        f"f′(x) = d/dx[{hm(expr)}]",
        "",
        "Final Answer:",
        f"f′(x) = {hm(d1_expanded)}",
    ]


# ═══════════════════════════════════════════════════════════════════════════
# TERMINAL HELPERS
# ═══════════════════════════════════════════════════════════════════════════

_WIDTH = 78


def _hr(ch: str = "═") -> str:
    return ch * _WIDTH


def _section(title: str, ch: str = "─") -> str:
    return f"\n{C_CYAN}{C_BOLD}{title}{C_RESET}\n{ch * _WIDTH}"


def _banner() -> str:
    lines = [
        _hr("╔" if False else "═"),
        f"{'PROFESSIONAL DERIVATIVE ANALYSER  v2.6':^{_WIDTH}}",
        _hr("═"),
        "  Enter f(x) in Python / SymPy notation.",
        "  Examples:  x**3 - 2*x + 1   |   sin(x**2)   |   exp(x)*log(x)",
        "             (x**2 + 1)*cos(x)   |   sqrt(x)   |   tan(x)",
        "",
        "  Operators:  ** power,  * multiply,  / divide,  + -",
        "  Functions:  sin  cos  tan  exp  log  sqrt  pi  E",
        "",
        "  Commands:   'help'  show this banner",
        "              'quit' / 'exit'  close the app",
        _hr("═"),
    ]
    return "\n".join(f"{C_BLUE}{l}{C_RESET}" for l in lines)


# ═══════════════════════════════════════════════════════════════════════════
# INPUT / PARSING
# ═══════════════════════════════════════════════════════════════════════════

_SYMPY_LOCALS: Dict[str, object] = {
    "sin": sin, "cos": cos, "tan": tan,
    "exp": exp, "log": log, "sqrt": sqrt,
    "pi": pi,   "E": E,
}


def normalise_input(raw: str) -> str:
    """
    Convert common classroom/user notation into valid SymPy/Python notation.

    Examples
    --------
    X^3 × Cos(x)  ->  x**3 * cos(x)
    3x^2          ->  3*x**2
    """
    s = raw.strip()

    # Common symbols and uppercase variable
    s = s.replace("×", "*")
    s = s.replace("^", "**")
    s = re.sub(r"\bX\b", "x", s)

    # Common capitalised functions
    function_map = {
        "Sin": "sin", "Cos": "cos", "Tan": "tan",
        "Exp": "exp", "Log": "log", "Ln": "log", "Sqrt": "sqrt",
        "SIN": "sin", "COS": "cos", "TAN": "tan",
        "EXP": "exp", "LOG": "log", "LN": "log", "SQRT": "sqrt",
    }
    for old_name, new_name in function_map.items():
        s = re.sub(rf"\b{old_name}\b", new_name, s)

    # Allow simple implicit multiplication: 3x, 2(x+1), x(x+1), 3sin(x)
    s = re.sub(r"(\d)(x)", r"\1*\2", s)
    s = re.sub(r"(\d)\(", r"\1*(", s)
    s = re.sub(r"(x)\(", r"\1*(", s)
    s = re.sub(r"(\d)(sin|cos|tan|exp|log|sqrt)", r"\1*\2", s)

    return s


def parse_function(raw: str, x: Symbol) -> Optional[Expr]:
    """
    Parse *raw* as a SymPy expression in *x*.

    Bad or unsafe input returns None, so the session asks the user again
    instead of producing an incorrect graph/result.
    """
    try:
        normalised = normalise_input(raw)

        expr = sympify(normalised, locals={"x": x, **_SYMPY_LOCALS})

        # Reject expressions that are undefined everywhere
        if expr in (oo, -oo, zoo, nan):
            print(f"{C_RED}  Input error: expression is undefined.{C_RESET}")
            return None

        # Reject unknown variables, such as y, t, X after normalisation, etc.
        allowed_symbols = {x}
        if not expr.free_symbols.issubset(allowed_symbols):
            bad = sorted(str(v) for v in (expr.free_symbols - allowed_symbols))
            print(f"{C_RED}  Input error: unknown variable(s): {', '.join(bad)}. Use only x.{C_RESET}")
            return None

        # Reject unknown/unevaluated functions that create bad derivatives
        if expr.has(Derivative):
            print(f"{C_RED}  Input error: unknown function name. Use sin, cos, tan, exp, log, sqrt.{C_RESET}")
            return None

        # Reject any undefined custom functions such as Cos(x) if not normalised
        if expr.atoms():
            undefined_funcs = [str(a) for a in expr.atoms() if a.__class__.__name__ == "AppliedUndef"]
            if undefined_funcs:
                print(f"{C_RED}  Input error: unknown function(s): {', '.join(undefined_funcs)}.{C_RESET}")
                return None

        # Test derivative can be computed safely
        test_d = simplify(diff(expr, x))
        if test_d.has(Derivative):
            print(f"{C_RED}  Input error: derivative could not be evaluated. Please check the function.{C_RESET}")
            return None

        return expr

    except Exception as err:
        print(f"{C_RED}  Input error: {err}{C_RESET}")
        return None


def prompt_function(x: Symbol) -> Tuple[Expr, str]:
    """
    Interactively prompt for f(x) with retry and 'help' / 'quit' support.

    Returns
    -------
    (expr, raw_string)
    """
    for attempt in range(CFG.max_retries):
        try:
            raw = input(f"{C_GREEN}Enter f(x): {C_RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.")
            sys.exit(0)

        if raw.lower() in ("quit", "exit"):
            print("Goodbye.")
            sys.exit(0)

        if raw.lower() == "help":
            print(_banner())
            continue

        if not raw:
            print(f"{C_YELLOW}  Please enter a non-empty expression.{C_RESET}")
            continue

        expr = parse_function(raw, x)
        if expr is None:
            print(f"{C_YELLOW}  Please enter a correct function, for example: x**3*cos(x) or x^3*Cos(x).{C_RESET}")
            continue

        return expr, raw

    print(f"{C_RED}Too many invalid inputs. Exiting.{C_RESET}")
    sys.exit(1)


def prompt_int(prompt: str, default: int, lo: int, hi: int) -> int:
    """Prompt for an integer in [lo, hi] with a default."""
    for _ in range(CFG.max_retries):
        try:
            raw = input(f"{C_GREEN}{prompt} [{default}]: {C_RESET}").strip() or str(default)
            val = int(raw)
            if lo <= val <= hi:
                return val
            print(f"{C_YELLOW}  Enter an integer between {lo} and {hi}.{C_RESET}")
        except (ValueError, EOFError, KeyboardInterrupt):
            print(f"{C_YELLOW}  Enter an integer between {lo} and {hi}.{C_RESET}")
    return default


def prompt_float(prompt: str, default: float) -> float:
    """Prompt for a float with a default."""
    for _ in range(CFG.max_retries):
        try:
            raw = input(f"{C_GREEN}{prompt} [{default}]: {C_RESET}").strip() or str(default)
            return float(raw)
        except (ValueError, EOFError, KeyboardInterrupt):
            print(f"{C_YELLOW}  Enter a valid number.{C_RESET}")
    return default


def prompt_yes_no(prompt: str, default: bool = False) -> bool:
    hint = "[Y/n]" if default else "[y/N]"
    for _ in range(CFG.max_retries):
        try:
            raw = input(f"{C_GREEN}{prompt} {hint}: {C_RESET}").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return default
        if raw in ("", None):
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print(f"{C_YELLOW}  Please answer y or n.{C_RESET}")
    return default


# ═══════════════════════════════════════════════════════════════════════════
# SYMBOLIC DERIVATIVES
# ═══════════════════════════════════════════════════════════════════════════

def compute_derivatives(expr: Expr, x: Symbol, order: int = 4) -> Dict[int, Expr]:
    """
    Compute symbolic derivatives of *expr* up to *order*.

    Returns
    -------
    dict mapping order → simplified derivative
    """
    result: Dict[int, Expr] = {}
    current = expr
    for n in range(1, order + 1):
        current = simplify(diff(current, x))
        result[n] = current
    return result


# ═══════════════════════════════════════════════════════════════════════════
# NUMERICAL UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def safe_eval(func, x_vals: np.ndarray) -> np.ndarray:
    """
    Evaluate *func* over *x_vals*, replacing non-finite values with NaN.

    Also masks discontinuities: large adjacent jumps (> 100× local scale)
    are replaced with NaN to prevent "spike" artefacts from asymptotes.
    """
    with np.errstate(all="ignore"):
        y = func(x_vals)

    if np.isscalar(y):
        y = np.full_like(x_vals, float(y), dtype=float)
    y = np.asarray(y, dtype=float)
    y = np.where(np.isfinite(y), y, np.nan)

    # Mask discontinuity spikes
    finite = np.isfinite(y)
    if finite.sum() > 2:
        median_abs = np.nanmedian(np.abs(y))
        if median_abs > 0:
            spike_thresh = max(median_abs * 100, 1e4)
            jumps = np.abs(np.diff(y, prepend=y[0]))
            y[jumps > spike_thresh] = np.nan

    return y


def _snap_zero(v: float, tol: float) -> float:
    return 0.0 if abs(v) < tol else v


def _merge_tol(x_lo: float, x_hi: float) -> float:
    return max((x_hi - x_lo) * CFG.merge_tol_factor, 1e-3)


def _zero_tol(x_lo: float, x_hi: float) -> float:
    return max((x_hi - x_lo) * CFG.zero_snap_factor, 1e-3)


def dedupe_sorted(values: List[float], x_lo: float, x_hi: float) -> List[float]:
    """
    Remove near-duplicate floats and snap near-zero values to 0.

    Groups values within *merge_tol* of each other, returning the group mean
    (or 0 if any member is within *zero_tol* of zero).
    """
    mtol = _merge_tol(x_lo, x_hi)
    ztol = _zero_tol(x_lo, x_hi)

    cleaned = sorted(
        _snap_zero(float(v), ztol)
        for v in values
        if np.isfinite(v)
    )

    groups: List[List[float]] = []
    for v in cleaned:
        if not groups or abs(v - groups[-1][-1]) > mtol:
            groups.append([v])
        else:
            groups[-1].append(v)

    result: List[float] = []
    for g in groups:
        if any(abs(v) < ztol for v in g):
            result.append(0.0)
        else:
            result.append(float(np.mean(g)))

    return result


def validate_root(f_num, xv: float, tol: float = None) -> bool:
    """Return True if |f(xv)| ≤ tol and the value is finite."""
    tol = tol or CFG.root_tol
    try:
        yv = float(f_num(xv))
        return np.isfinite(yv) and abs(yv) <= tol
    except Exception:
        return False


def numerical_roots(
    sym_expr: Expr,
    x_sym: Symbol,
    x_lo: float,
    x_hi: float,
    n_samples: int = None,
) -> List[float]:
    """
    Find all real roots of *sym_expr* in [*x_lo*, *x_hi*].

    Strategy
    --------
    1. Sign-change bracketing (Brent's method via SciPy when available).
    2. Tangent / flat-root detection via |f| local-minima clustering.
    3. SymPy ``solve`` for analytical roots.
    4. Final validation and robust deduplication.
    """
    n_samples = n_samples or CFG.n_root_pts

    try:
        f_num = lambdify(x_sym, sym_expr, modules=["numpy"])
    except Exception:
        return []

    xs  = np.linspace(x_lo, x_hi, n_samples)
    ys  = safe_eval(f_num, xs)
    roots: List[float] = []

    mtol = _merge_tol(x_lo, x_hi)
    ztol = _zero_tol(x_lo, x_hi)

    # ── 1) Sign-change roots ──────────────────────────────────────────────
    if HAS_SCIPY:
        for i in range(len(xs) - 1):
            ya, yb = ys[i], ys[i + 1]
            if not (np.isfinite(ya) and np.isfinite(yb)):
                continue
            if ya == 0.0:
                roots.append(float(xs[i]))
            elif ya * yb < 0:
                try:
                    root = _scipy_opt.brentq(
                        lambda z: float(f_num(z)),
                        xs[i], xs[i + 1],
                        xtol=1e-12, maxiter=200,
                    )
                    roots.append(root)
                except Exception:
                    pass
    else:
        # Fallback: midpoint of sign-change intervals
        for i in range(len(xs) - 1):
            ya, yb = ys[i], ys[i + 1]
            if np.isfinite(ya) and np.isfinite(yb) and ya * yb < 0:
                roots.append(float((xs[i] + xs[i + 1]) / 2))

    # ── 2) Tangent / flat roots (|f| local minima) ────────────────────────
    if HAS_SCIPY:
        abs_y = np.abs(ys)
        finite = np.isfinite(abs_y)
        candidate_idxs: List[int] = []

        for i in range(1, len(xs) - 1):
            if not (finite[i - 1] and finite[i] and finite[i + 1]):
                continue
            if (abs_y[i] <= abs_y[i - 1]
                    and abs_y[i] <= abs_y[i + 1]
                    and abs_y[i] < CFG.tangent_threshold):
                candidate_idxs.append(i)

        # Cluster close candidates → one optimisation per cluster
        clusters: List[List[int]] = []
        for idx in candidate_idxs:
            if not clusters or abs(xs[idx] - xs[clusters[-1][-1]]) > mtol:
                clusters.append([idx])
            else:
                clusters[-1].append(idx)

        for cluster in clusters:
            a = xs[max(0, cluster[0] - 2)]
            b = xs[min(len(xs) - 1, cluster[-1] + 2)]
            try:
                res = _scipy_opt.minimize_scalar(
                    lambda z: abs(float(f_num(z))),
                    bounds=(a, b), method="bounded",
                )
                if res.success and validate_root(f_num, res.x, tol=1e-5):
                    roots.append(float(res.x))
            except Exception:
                pass

    # ── 3) Symbolic roots ─────────────────────────────────────────────────
    try:
        for r in solve(sym_expr, x_sym):
            if r.is_real:
                rv = float(r.evalf())
                if x_lo <= rv <= x_hi:
                    roots.append(rv)
    except Exception:
        pass

    # ── 4) Validate + deduplicate ─────────────────────────────────────────
    roots = [_snap_zero(r, ztol) for r in roots]
    roots = [r for r in roots if x_lo <= r <= x_hi
             and validate_root(f_num, r, tol=1e-4)]
    return dedupe_sorted(roots, x_lo, x_hi)


def sign_on_sides(
    sym_expr: Expr,
    x_sym: Symbol,
    xv: float,
    x_lo: float,
    x_hi: float,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Return the sign of *sym_expr* just left and right of *xv*.

    Uses progressively larger step sizes until both sides give a reliable
    non-near-zero value, to avoid being fooled by a local flat region.
    """
    try:
        f_num = lambdify(x_sym, sym_expr, modules=["numpy"])
    except Exception:
        return None, None

    span = x_hi - x_lo

    for scale in CFG.sign_steps:
        h = max(span * scale, 1e-5)
        lx, rx = xv - h, xv + h

        if lx < x_lo or rx > x_hi:
            continue

        try:
            ly = float(f_num(lx))
            ry = float(f_num(rx))

            if (np.isfinite(ly) and np.isfinite(ry)
                    and abs(ly) > 1e-8 and abs(ry) > 1e-8):
                return float(np.sign(ly)), float(np.sign(ry))
        except Exception:
            pass

    return None, None


# ═══════════════════════════════════════════════════════════════════════════
# SPECIAL POINTS
# ═══════════════════════════════════════════════════════════════════════════

SpecialPoint   = Tuple[float, float, str]          # (x, y, kind)
InflectionPt   = Tuple[float, float]               # (x, y)

_POINT_PRIORITY = {
    "Local Maximum":       1,
    "Local Minimum":       1,
    "Stationary Flat Point": 2,
    "Critical Point":      3,
    "Inflection Point":    4,
}


def _final_dedupe(
    points: List[SpecialPoint],
    x_lo: float,
    x_hi: float,
) -> List[SpecialPoint]:
    """
    Merge near-duplicate points of the same kind, snap zeros, sort by x.
    """
    mtol = _merge_tol(x_lo, x_hi)
    ztol = _zero_tol(x_lo, x_hi)

    cleaned: List[SpecialPoint] = [
        (_snap_zero(float(xv), ztol), float(yv), kind)
        for xv, yv, kind in points
        if np.isfinite(xv) and np.isfinite(yv)
    ]
    cleaned.sort(key=lambda p: (p[0], _POINT_PRIORITY.get(p[2], 9)))

    final: List[SpecialPoint] = []
    for xv, yv, kind in cleaned:
        merged = False
        for i, (xo, yo, ko) in enumerate(final):
            if abs(xv - xo) <= mtol and kind == ko:
                nx = 0.0 if (abs(xo) < ztol or abs(xv) < ztol) else (xo + xv) / 2
                final[i] = (nx, (yo + yv) / 2, ko)
                merged = True
                break
        if not merged:
            final.append((xv, yv, kind))

    final.sort(key=lambda p: p[0])
    return final


def find_special_points(
    expr: Expr,
    derivatives: Dict[int, Expr],
    x: Symbol,
    x_lo: float = -6.0,
    x_hi: float =  6.0,
) -> Tuple[List[SpecialPoint], List[InflectionPt]]:
    """
    Locate and classify all critical and inflection points of *expr* in
    [*x_lo*, *x_hi*].

    Critical point classification
    ------------------------------
    * f′ changes + → −  ⟹  Local Maximum
    * f′ changes − → +  ⟹  Local Minimum
    * f′ has no sign change ⟹  Stationary Flat Point
    * Sign test inconclusive ⟹  Critical Point (labelled generically)

    Inflection points
    -----------------
    Roots of f″ where f″ changes sign.
    """
    f1 = derivatives.get(1)
    f2 = derivatives.get(2)

    # ── Critical points (roots of f′) ────────────────────────────────────
    raw_critical: List[SpecialPoint] = []

    if f1 is not None:
        for xv in numerical_roots(f1, x, x_lo, x_hi):
            try:
                xv = _snap_zero(xv, _zero_tol(x_lo, x_hi))
                yv = float(expr.subs(x, xv).evalf())
                if not np.isfinite(yv):
                    continue

                ls, rs = sign_on_sides(f1, x, xv, x_lo, x_hi)

                if ls is not None and rs is not None:
                    if   ls > 0 and rs < 0: kind = "Local Maximum"
                    elif ls < 0 and rs > 0: kind = "Local Minimum"
                    else:                    kind = "Stationary Flat Point"
                else:
                    kind = "Critical Point"

                raw_critical.append((xv, yv, kind))
            except Exception:
                pass

    # ── Inflection points (roots of f″ with sign change) ─────────────────
    raw_inflection: List[InflectionPt] = []

    if f2 is not None:
        for xv in numerical_roots(f2, x, x_lo, x_hi):
            try:
                xv = _snap_zero(xv, _zero_tol(x_lo, x_hi))
                ls, rs = sign_on_sides(f2, x, xv, x_lo, x_hi)

                if ls is not None and rs is not None and ls != rs:
                    yv = float(expr.subs(x, xv).evalf())
                    if np.isfinite(yv):
                        raw_inflection.append((xv, yv))
            except Exception:
                pass

    # ── Deduplicate ───────────────────────────────────────────────────────
    critical  = _final_dedupe(raw_critical, x_lo, x_hi)

    infl_full = _final_dedupe(
        [(xv, yv, "Inflection Point") for xv, yv in raw_inflection],
        x_lo, x_hi,
    )
    inflection: List[InflectionPt] = [(xv, yv) for xv, yv, _ in infl_full]

    return critical, inflection


# ═══════════════════════════════════════════════════════════════════════════
# TERMINAL OUTPUT
# ═══════════════════════════════════════════════════════════════════════════

def _fmt_point(kind: str, xv: float, yv: float) -> str:
    colours = {
        "Local Maximum":         C_RED,
        "Local Minimum":         C_GREEN,
        "Stationary Flat Point": C_MAGENTA,
        "Inflection Point":      C_YELLOW,
        "Critical Point":        C_CYAN,
    }
    col = colours.get(kind, "")
    return f"  {col}{kind:<24s}{C_RESET}  x = {xv: .6f},   f(x) = {yv: .6f}"


def print_results(
    expr: Expr,
    derivatives: Dict[int, Expr],
    critical_info: List[SpecialPoint],
    inflection_info: List[InflectionPt],
    elapsed: float,
) -> None:
    """Print a formatted summary to stdout."""
    print("\n" + _hr())
    print(_section("FUNCTION"))
    print(f"  f(x) = {C_BOLD}{human_math(expr)}{C_RESET}")

    for n, dn in derivatives.items():
        print(_section(_deriv_title(n)))
        display_dn = readable_derivative(dn, n)
        print(f"  {_deriv_label(n)} = {C_BOLD}{human_math(display_dn)}{C_RESET}")

    print(_section("SPECIAL POINTS"))
    total = len(critical_info) + len(inflection_info)
    print(f"  Total unique special points found: {C_BOLD}{total}{C_RESET}")

    if critical_info:
        for xv, yv, kind in critical_info:
            print(_fmt_point(kind, xv, yv))
    else:
        print(f"  {C_YELLOW}No critical points found in x-range.{C_RESET}")

    if inflection_info:
        for xv, yv in inflection_info:
            print(_fmt_point("Inflection Point", xv, yv))
    else:
        print(f"  {C_YELLOW}No inflection points found in x-range.{C_RESET}")

    print(_section("PROCESSING TIME"))
    print(f"  {elapsed:.4f} seconds")
    print(_hr() + "\n")


# ═══════════════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════════════

def _smart_ylim(
    y_arrays: List[Optional[np.ndarray]],
    special_ys: List[float],
) -> Tuple[float, float]:
    """Compute sensible y-axis limits using percentiles + special-point inclusion."""
    parts: List[np.ndarray] = [
        a[np.isfinite(a)] for a in y_arrays
        if a is not None and np.any(np.isfinite(a))
    ]
    if special_ys:
        sy = np.array([v for v in special_ys if np.isfinite(v)])
        if sy.size:
            parts.append(sy)

    if not parts:
        return -10.0, 10.0

    data = np.concatenate(parts)
    lo, hi = np.nanpercentile(data, [CFG.y_percentile_lo, CFG.y_percentile_hi])

    if special_ys:
        finite_sp = [v for v in special_ys if np.isfinite(v)]
        if finite_sp:
            lo = min(lo, min(finite_sp))
            hi = max(hi, max(finite_sp))

    if abs(hi - lo) < 1e-8:
        lo, hi = lo - 1.0, hi + 1.0

    pad = CFG.y_pad_frac * (hi - lo)
    return max(lo - pad, -CFG.y_clip), min(hi + pad, CFG.y_clip)


_MARKER_STYLES: Dict[str, Tuple[str, str]] = {
    "Local Maximum":         ("^", "#DC2626"),
    "Local Minimum":         ("v", "#16A34A"),
    "Stationary Flat Point": ("o", "#9333EA"),
    "Critical Point":        ("o", "#9333EA"),
    "Inflection Point":      ("D", "#F97316"),
}

_SHORT_MEANINGS = {
    1: "Slope / rate of change",
    2: "Concavity / curvature",
    3: "Change of acceleration (jerk)",
    4: "Advanced curve behaviour",
    5: "Higher-order curve behaviour",
}

_SHORT_APPS = {
    1: "speed, growth, max/min, marginal cost",
    2: "acceleration, inflection, optimisation",
    3: "motion smoothness, robotics, ride comfort",
    4: "vibration, structural beam analysis",
    5: "Taylor series, advanced modelling",
}


def plot_results(
    expr: Expr,
    derivatives: Dict[int, Expr],
    critical_info: List[SpecialPoint],
    inflection_info: List[InflectionPt],
    x: Symbol,
    order: int,
    x_range: Tuple[float, float] = (-6.0, 6.0),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Render the main teaching figure.

    Left panel  : function, derivatives, and classified special points.
    Right panel : classroom-friendly explanation boxes.

    This version uses constrained_layout=True and therefore does NOT call
    plt.tight_layout(). That removes the common Matplotlib warning:
    "Axes that are not compatible with tight_layout".
    """
    x_lo, x_hi = x_range
    x_vals = np.linspace(x_lo, x_hi, CFG.n_plot_pts)

    # Recommended teaching layout: constrained_layout avoids tight_layout warnings.
    fig = plt.figure(
        figsize=(CFG.fig_width, CFG.fig_height),
        constrained_layout=True,
    )
    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.45, 1.15],
        wspace=0.08,
    )
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis("off")

    # ── Plot curves ───────────────────────────────────────────────────────
    y_arrays: List[Optional[np.ndarray]] = []

    def _plot_curve(sym_e: Expr, label: str, color: str, lw: float, ls: str) -> None:
        try:
            fn = lambdify(x, sym_e, modules=["numpy"])
            y = safe_eval(fn, x_vals)
            y_arrays.append(y)
            ax.plot(x_vals, y, color=color, lw=lw, linestyle=ls, label=label)
        except Exception as err:
            print(f"{C_YELLOW}  Could not plot {label}: {err}{C_RESET}")
            y_arrays.append(None)

    _plot_curve(expr, "f(x)", CFG.colors[0], CFG.lw_main, "-")

    for n in range(1, min(order, 5) + 1):
        _plot_curve(
            derivatives[n],
            _deriv_label(n),
            CFG.colors[n],
            CFG.lw_deriv,
            "--" if n > 1 else "-",
        )

    # ── Axis limits ───────────────────────────────────────────────────────
    sp_ys = [yv for _, yv, _ in critical_info] + [yv for _, yv in inflection_info]
    y_lo, y_hi = _smart_ylim(y_arrays, sp_ys)

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.axhline(0, color="black", lw=0.8, linestyle="--", alpha=0.5)
    ax.axvline(0, color="black", lw=0.8, linestyle="--", alpha=0.5)

    # ── Special-point markers ─────────────────────────────────────────────
    legend_used: set = set()

    def _add_marker(xv: float, yv: float, kind: str) -> None:
        if not (x_lo <= xv <= x_hi) or not (y_lo <= yv <= y_hi):
            return

        marker, color = _MARKER_STYLES.get(kind, ("o", "#9333EA"))
        lbl = kind if kind not in legend_used else None
        legend_used.add(kind)

        ax.scatter(
            xv, yv,
            marker=marker, color=color,
            s=CFG.marker_size,
            edgecolors="white", linewidths=0.8,
            zorder=6, label=lbl,
        )

        offset = 0.045 * (y_hi - y_lo)
        ax.annotate(
            f"{kind}\n({xv:.3f}, {yv:.3f})",
            xy=(xv, yv),
            xytext=(xv, yv + offset),
            fontsize=7.8, ha="center", va="bottom",
            color=color, fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="white", edgecolor=color,
                linewidth=0.9, alpha=0.9,
            ),
            arrowprops=dict(arrowstyle="-", color=color, lw=0.9, alpha=0.7),
        )

    for xv, yv, kind in critical_info:
        _add_marker(xv, yv, kind)
    for xv, yv in inflection_info:
        _add_marker(xv, yv, "Inflection Point")

    ax.set_title(
        f"Function and Derivatives\nf(x) = {human_math(expr)}",
        fontsize=15, pad=10,
    )
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("y", fontsize=11)
    ax.grid(True, alpha=0.30, linestyle=":")
    ax.legend(fontsize=9, loc="upper right", framealpha=0.9)

    # ── Teaching summary panel ────────────────────────────────────────────
    # Keep each box readable for classroom presentation.
    derivative_lines = [f"f(x) = {human_math(expr)}"]
    derivative_lines.extend(first_derivative_working(expr, derivatives[1], x))
    derivative_lines.append("")
    derivative_lines.append("Derivative result table:")
    for n in range(1, min(order, 5) + 1):
        display_derivative = readable_derivative(derivatives[n], n)
        derivative_lines.append(f"{_deriv_label(n)} = {human_math(display_derivative)}")

    point_lines = [f"Total special points: {len(critical_info) + len(inflection_info)}"]
    if critical_info:
        for xv, yv, kind in critical_info:
            point_lines.append(f"{kind}: x={xv:.4g}, y={yv:.4g}")
    else:
        point_lines.append("Critical points: none in this range")

    if inflection_info:
        for xv, yv in inflection_info:
            point_lines.append(f"Inflection: x={xv:.4g}, y={yv:.4g}")
    else:
        point_lines.append("Inflection points: none in this range")

    if len(point_lines) > 9:
        point_lines = point_lines[:9] + ["… more points hidden for readability"]

    meaning_lines = []
    for n in range(1, min(order, 5) + 1):
        meaning_lines.append(f"{_deriv_label(n)}: {_SHORT_MEANINGS.get(n, 'Advanced analysis')}")
    meaning_lines.append("Max/Min: f′ changes sign")
    meaning_lines.append("Inflection: f″ changes sign")

    def _panel(y_top: float, title: str, body: List[str], height: float) -> None:
        ax2.text(
            0.02, y_top, title,
            transform=ax2.transAxes,
            fontsize=12.5 if title.startswith("1.") else 12.0, fontweight="bold",
            va="top", ha="left",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="#E0F2FE", edgecolor="#0369A1",
                linewidth=1.1,
            ),
        )
        ax2.text(
            0.02, y_top - 0.055, "\n".join(body),
            transform=ax2.transAxes,
            fontsize=8.9 if title.startswith("1.") else 9.2,
            va="top", ha="left",
            family="DejaVu Sans",
            linespacing=1.08 if title.startswith("1.") else 1.18,
            bbox=dict(
                boxstyle="round,pad=0.55",
                facecolor="#F8FAFC", edgecolor="#334155",
                linewidth=1.0,
            ),
        )

    ax2.set_title("Classroom Explanation", fontsize=15, pad=10)
    _panel(0.98, "1. First Derivative Working", derivative_lines, 0.68)
    _panel(0.25, "2. Special Points Found", point_lines, 0.17)
    _panel(0.10, "3. How to Read the Graph", meaning_lines, 0.10)

    # ── Save if requested ─────────────────────────────────────────────────
    if save_path:
        try:
            fig.savefig(save_path, dpi=180, bbox_inches="tight")
            print(f"{C_GREEN}  Figure saved → {save_path}{C_RESET}")
        except Exception as err:
            print(f"{C_RED}  Could not save figure: {err}{C_RESET}")

    # Important: do NOT use plt.tight_layout() here.
    # constrained_layout=True already controls the spacing.
    # In Streamlit we return the figure and display it with st.pyplot(fig).
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# PUBLIC API  (usable as import)
# ═══════════════════════════════════════════════════════════════════════════

def analyse(
    func_str: str,
    order: int = 4,
    x_range: Tuple[float, float] = (-6.0, 6.0),
    plot: bool = True,
    save_path: Optional[str] = None,
) -> Dict:
    """
    Programmatic entry-point.

    Parameters
    ----------
    func_str : str
        SymPy-parseable string for f(x), e.g. ``"x**3 - 3*x"``.
    order : int
        Maximum derivative order (1–5).
    x_range : (float, float)
        (x_min, x_max) for analysis and plotting.
    plot : bool
        Whether to display the matplotlib figure.
    save_path : str or None
        Optional file path (.png / .pdf) to save the figure.

    Returns
    -------
    dict with keys: expr, derivatives, critical_points, inflection_points,
                    elapsed_time.
    """
    x = sym_symbols("x")
    expr = parse_function(func_str, x)
    if expr is None:
        raise ValueError(f"Could not parse function: {func_str!r}")

    x_lo, x_hi = x_range
    start = time.perf_counter()
    derivs    = compute_derivatives(expr, x, order)
    critical, inflection = find_special_points(expr, derivs, x, x_lo, x_hi)
    elapsed   = time.perf_counter() - start

    print_results(expr, derivs, critical, inflection, elapsed)

    if plot:
        plot_results(expr, derivs, critical, inflection, x, order,
                     x_range, save_path)

    return {
        "expr":             expr,
        "derivatives":      derivs,
        "critical_points":  critical,
        "inflection_points": inflection,
        "elapsed_time":     elapsed,
    }


# ═══════════════════════════════════════════════════════════════════════════
# INTERACTIVE SESSION LOOP
# ═══════════════════════════════════════════════════════════════════════════

def _run_session() -> None:
    x = sym_symbols("x")

    print(_banner())

    while True:
        # ── function input ────────────────────────────────────────────────
        expr, _ = prompt_function(x)

        # ── derivative order ──────────────────────────────────────────────
        order = prompt_int(
            "Calculate derivatives up to which order? (1–5)",
            default=4, lo=1, hi=5,
        )

        # ── x-range ───────────────────────────────────────────────────────
        while True:
            xmin = prompt_float("Graph x_min", default=-6.0)
            xmax = prompt_float("Graph x_max", default= 6.0)
            if xmin < xmax:
                break
            print(f"{C_YELLOW}  x_min must be less than x_max.{C_RESET}")

        # ── compute ───────────────────────────────────────────────────────
        print(f"\n{C_CYAN}  Calculating …{C_RESET}\n")
        start = time.perf_counter()

        derivs             = compute_derivatives(expr, x, order)
        critical, inflection = find_special_points(expr, derivs, x, xmin, xmax)

        elapsed = time.perf_counter() - start

        print_results(expr, derivs, critical, inflection, elapsed)

        # ── optional export ───────────────────────────────────────────────
        save_path: Optional[str] = None
        if prompt_yes_no("Save figure to file?", default=False):
            try:
                raw_path = input(
                    f"{C_GREEN}  File path (e.g. result.png or result.pdf): {C_RESET}"
                ).strip()
                save_path = raw_path if raw_path else None
            except (EOFError, KeyboardInterrupt):
                pass

        plot_results(expr, derivs, critical, inflection, x, order,
                     (xmin, xmax), save_path)

        # ── session continue ──────────────────────────────────────────────
        if not prompt_yes_no("Analyse another function?", default=True):
            print(f"\n{C_CYAN}Session ended. Goodbye!{C_RESET}\n")
            break


# ═══════════════════════════════════════════════════════════════════════════
# STREAMLIT WEB APP
# ═══════════════════════════════════════════════════════════════════════════




def student_math(expr: Expr | str) -> str:
    """
    Student-friendly display:
    - 𝑥 means the variable
    - × means multiplication
    This avoids confusion between the variable x and the multiplication sign.
    """
    try:
        text = human_math(expr) if not isinstance(expr, str) else expr
    except Exception:
        text = str(expr)

    # Make the variable visually different from normal letters.
    # Do this after human_math() so multiplication has already become ×.
    text = re.sub(r"(?<![A-Za-z])x(?![A-Za-z])", "𝑥", text)
    text = text.replace("f(x)", "f(𝑥)")
    text = text.replace("sin(x)", "sin(𝑥)")
    text = text.replace("cos(x)", "cos(𝑥)")
    text = text.replace("tan(x)", "tan(𝑥)")
    text = text.replace("ln(x)", "ln(𝑥)")
    text = text.replace("√x", "√𝑥")
    return text


def _input_guide_rows() -> List[Dict[str, str]]:
    """Professional guide table to reduce input errors."""
    return [
        {"Mathematics": "𝑥²", "Meaning": "variable 𝑥 squared", "Enter in app": "x**2"},
        {"Mathematics": "𝑥³", "Meaning": "variable 𝑥 cubed", "Enter in app": "x**3"},
        {"Mathematics": "3𝑥", "Meaning": "3 multiplied by 𝑥", "Enter in app": "3*x"},
        {"Mathematics": "3𝑥²", "Meaning": "3 multiplied by 𝑥 squared", "Enter in app": "3*x**2"},
        {"Mathematics": "𝑥² + 3𝑥 − 2", "Meaning": "polynomial", "Enter in app": "x**2 + 3*x - 2"},
        {"Mathematics": "sin(𝑥)", "Meaning": "sine function", "Enter in app": "sin(x)"},
        {"Mathematics": "cos(𝑥)", "Meaning": "cosine function", "Enter in app": "cos(x)"},
        {"Mathematics": "𝑥 sin(𝑥)", "Meaning": "𝑥 multiplied by sin(𝑥)", "Enter in app": "x*sin(x)"},
        {"Mathematics": "𝑥² sin(𝑥)", "Meaning": "𝑥² multiplied by sin(𝑥)", "Enter in app": "x**2*sin(x)"},
        {"Mathematics": "eˣ", "Meaning": "exponential function", "Enter in app": "exp(x)"},
        {"Mathematics": "ln(𝑥)", "Meaning": "natural logarithm", "Enter in app": "log(x)"},
        {"Mathematics": "√𝑥", "Meaning": "square root", "Enter in app": "sqrt(x)"},
        {"Mathematics": "𝑥² / (𝑥 + 1)", "Meaning": "fraction / quotient", "Enter in app": "(x**2)/(x + 1)"},
        {"Mathematics": "sin(𝑥²)", "Meaning": "chain rule example", "Enter in app": "sin(x**2)"},
    ]


def _symbol_guide_rows() -> List[Dict[str, str]]:
    return [
        {"Symbol": "x", "Means": "the variable 𝑥", "Example": "x**2 means 𝑥²"},
        {"Symbol": "*", "Means": "multiplication", "Example": "3*x means 3 × 𝑥"},
        {"Symbol": "**", "Means": "power / exponent", "Example": "x**3 means 𝑥³"},
        {"Symbol": "()", "Means": "brackets for grouping", "Example": "sin(x), (x+1)*(x-2)"},
        {"Symbol": "/", "Means": "division", "Example": "(x**2)/(x+1)"},
    ]


def _sample_functions() -> Dict[str, str]:
    return {
        "Polynomial — turning points": "x**3 - 6*x**2 + 9*x + 1",
        "Product rule": "x**2*sin(x)",
        "Quotient rule": "(x**2)/(x + 1)",
        "Chain rule": "sin(x**2)",
        "Exponential × logarithm": "exp(x)*log(x)",
        "Original example": "x**4*(x**2 + 8*x - 10)",
    }

def _make_points_table(critical_info: List[SpecialPoint], inflection_info: List[InflectionPt]) -> List[Dict[str, object]]:
    """Convert special points into a simple table for Streamlit."""
    rows: List[Dict[str, object]] = []

    for xv, yv, kind in critical_info:
        rows.append({
            "Type": kind,
            "x": round(float(xv), 6),
            "f(x)": round(float(yv), 6),
        })

    for xv, yv in inflection_info:
        rows.append({
            "Type": "Inflection Point",
            "x": round(float(xv), 6),
            "f(x)": round(float(yv), 6),
        })

    return sorted(rows, key=lambda r: float(r["x"]))


def _make_derivative_table(derivatives: Dict[int, Expr]) -> List[Dict[str, str]]:
    """Convert derivatives into a student-friendly table for Streamlit."""
    rows: List[Dict[str, str]] = []

    for n, dn in derivatives.items():
        display_dn = readable_derivative(dn, n)
        rows.append({
            "Order": str(n),
            "Notation": _deriv_label(n).replace("x", "𝑥"),
            "Student-friendly result": student_math(display_dn),
            "Python/SymPy form": str(display_dn),
        })

    return rows


def _run_streamlit_app() -> None:
    """Streamlit entry-point. Run with: python -m streamlit run app.py"""
    st.set_page_config(
        page_title="Professional Derivative Analyser",
        page_icon="📈",
        layout="wide",
    )

    st.title("Professional Derivative Analyser")
    st.caption("A classroom-ready Streamlit app for derivatives, graphs, critical points, and inflection points.")

    st.markdown(
        """
        **Important notation:** in this app, `x` is the variable **𝑥**, `*` means multiplication **×**,
        and `**` means power. For example, type `3*x**2`, not `3x^2`.
        """
    )

    with st.expander("Input Format Guide — read this first", expanded=True):
        col_a, col_b = st.columns([2, 1])
        with col_a:
            st.subheader("Common mathematical expressions")
            st.dataframe(_input_guide_rows(), use_container_width=True, hide_index=True)
        with col_b:
            st.subheader("Symbol meanings")
            st.dataframe(_symbol_guide_rows(), use_container_width=True, hide_index=True)

        st.warning(
            "Avoid typing `3x`, `xsin(x)`, or `x^2` unless you know the parser can convert it. "
            "The safest professional format is: `3*x`, `x*sin(x)`, and `x**2`."
        )

    samples = _sample_functions()

    with st.sidebar:
        st.header("Analysis Settings")

        selected_example = st.selectbox(
            "Choose a sample function",
            list(samples.keys()),
            index=5,
            help="Use this to learn the input format before typing your own function.",
        )

        use_example = st.checkbox("Use selected sample", value=True)
        default_function = samples[selected_example] if use_example else ""

        func_str = st.text_input(
            "Enter f(𝑥)",
            value=default_function,
            placeholder="Example: x**2*sin(x)",
            help="Use x for the variable, * for multiplication, and ** for powers.",
        )

        st.markdown("**Quick reminder**")
        st.code("x = variable 𝑥\n* = multiplication ×\n** = power", language="text")

        order = st.slider("Derivative order", min_value=1, max_value=5, value=4)
        xmin = st.number_input("x minimum", value=-6.0, step=1.0)
        xmax = st.number_input("x maximum", value=6.0, step=1.0)
        analyse_button = st.button("Analyse", type="primary")

    if func_str.strip():
        normalised_preview = normalise_input(func_str)
        st.info(f"Input preview: you typed `{func_str}` → app reads it as `{normalised_preview}`")

    if not analyse_button:
        st.write("Enter a function in the sidebar, then click **Analyse**.")
        st.stop()

    if not func_str.strip():
        st.error("Please enter a function first.")
        st.stop()

    if xmin >= xmax:
        st.error("x minimum must be less than x maximum.")
        st.stop()

    try:
        result = analyse(func_str=func_str, order=order, x_range=(xmin, xmax), plot=False)

        expr: Expr = result["expr"]
        derivatives: Dict[int, Expr] = result["derivatives"]
        critical_info: List[SpecialPoint] = result["critical_points"]
        inflection_info: List[InflectionPt] = result["inflection_points"]
        elapsed = float(result["elapsed_time"])

        st.success(f"Analysis completed in {elapsed:.4f} seconds.")

        st.subheader("Recognised Function")
        st.markdown(f"**Student-friendly display:** `{student_math(expr)}`")
        st.markdown(f"**Exact Python/SymPy form:** `{str(expr)}`")

        tab_graph, tab_working, tab_tables, tab_code_notes = st.tabs([
            "Graph", "First Derivative Working", "Tables", "What Changed for Streamlit"
        ])

        with tab_graph:
            x = sym_symbols("x")
            fig = plot_results(expr, derivatives, critical_info, inflection_info, x, order, (xmin, xmax))
            st.pyplot(fig, clear_figure=True)

            png_buffer = io.BytesIO()
            fig.savefig(png_buffer, format="png", dpi=180, bbox_inches="tight")
            st.download_button(
                "Download graph as PNG",
                data=png_buffer.getvalue(),
                file_name="derivative_analysis.png",
                mime="image/png",
            )

        with tab_working:
            st.subheader("Function")
            st.write(f"f(𝑥) = {student_math(expr)}")
            st.subheader("First derivative working")
            working_lines = first_derivative_working(expr, derivatives[1], sym_symbols("x"))
            working_lines = [line.replace("x", "𝑥").replace("*", "×") for line in working_lines]
            st.text("\n".join(working_lines))

        with tab_tables:
            st.subheader("Derivative Results")
            st.caption("In the table below, **𝑥** is the variable and **×** is multiplication. The Python/SymPy form is also shown for checking.")
            st.dataframe(_make_derivative_table(derivatives), use_container_width=True, hide_index=True)

            st.subheader("Special Points")
            points_table = _make_points_table(critical_info, inflection_info)
            if points_table:
                st.dataframe(points_table, use_container_width=True, hide_index=True)
            else:
                st.warning("No special points found in this x-range.")

        with tab_code_notes:
            st.subheader("Main conversion changes")
            st.markdown(
                """
                The calculation engine stayed mostly the same. The Streamlit changes are mainly:

                1. Added `import streamlit as st`.
                2. Changed Matplotlib backend from `TkAgg` to `Agg`.
                3. Replaced terminal `input()` with `st.text_input()`, `st.slider()`, and `st.number_input()`.
                4. Replaced terminal `print()` display with `st.write()`, `st.dataframe()`, and `st.text()`.
                5. Changed `plot_results()` so it returns `fig` instead of using `plt.show()`.
                6. Displayed the graph with `st.pyplot(fig)`.
                7. Added a professional input guide, sample functions, and a clear distinction between variable **𝑥** and multiplication **×**.
                """
            )

    except Exception as err:
        st.error(f"Could not complete the analysis: {err}")
        st.exception(err)


# ═══════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    _run_streamlit_app()
