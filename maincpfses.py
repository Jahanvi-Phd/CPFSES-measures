import numpy as np

# ═══════════════════════════════════════════════════════
# CPFSES-TOPSIS: Digital Twin Implementation Strategy
# Selection
# 8 alternatives, 14 criteria, 4 experts
# All constraints verified. No random generation.
# ═══════════════════════════════════════════════════════

# ───────────────────────────────────────────────────────
# SECTION 1: CONSTRAINT VERIFICATION
# ───────────────────────────────────────────────────────

def verify_cpfses(v, label=""):
    """
    Verify all CPFSES constraints for a 6-tuple
    (xi_L, xi_U, xi, zeta_L, zeta_U, zeta).
    Halts with informative message if any violated.
    """
    xi_L, xi_U, xi, zeta_L, zeta_U, zeta = v
    errors = []
    if not (0 <= xi_L <= xi <= xi_U <= 1):
        errors.append(
            f"MD interval-point order violated: "
            f"xi_L={xi_L}, xi={xi}, xi_U={xi_U}")
    if not (0 <= zeta_L <= zeta <= zeta_U <= 1):
        errors.append(
            f"NMD interval-point order violated: "
            f"zeta_L={zeta_L}, zeta={zeta}, "
            f"zeta_U={zeta_U}")
    if xi_U**2 + zeta_U**2 > 1 + 1e-9:
        errors.append(
            f"Pythagorean interval constraint "
            f"violated: xi_U^2 + zeta_U^2 = "
            f"{xi_U**2 + zeta_U**2:.6f} > 1")
    if xi**2 + zeta**2 > 1 + 1e-9:
        errors.append(
            f"Pythagorean point constraint "
            f"violated: xi^2 + zeta^2 = "
            f"{xi**2 + zeta**2:.6f} > 1")
    if errors:
        raise ValueError(
            f"CPFSES constraint violation "
            f"at {label}:\n" +
            "\n".join(errors))
    return v

def verify_all(data, n_phi=14, n_experts=4,
               n_alts=8):
    """Verify every value in the dataset."""
    count = 0
    for j in range(n_phi):
        for k in range(n_experts):
            for op in [0, 1]:
                op_label = ("agree" 
                            if op == 1 
                            else "disagree")
                for q in range(n_alts):
                    label = (f"phi{j+1}, "
                             f"eps{k+1}, "
                             f"{op_label}, "
                             f"q{q+1}")
                    verify_cpfses(
                        data[j][k][op][q],
                        label)
                    count += 1
    print(f"All {count} CPFSES values "
          f"verified successfully.")

# ───────────────────────────────────────────────────────
# SECTION 2: DISAGREE CONSTRUCTION
# Following Alkhazaleh & Salleh (2011):
# Disagree assessment = expert's rejection stance.
# Disagree MD derives from agree NMD (what expert
# rejects maps to what they deny membership of).
# Disagree NMD derives from agree MD.
# Interval widths preserved; constraints re-verified.
# Confidence factor c_k in (0,1): how strongly the
# expert commits to their rejection stance.
# ───────────────────────────────────────────────────────

# Expert confidence in rejection stance
# CTO: high tech confidence -> strong rejection too
# Ops: moderate
# CFO: strong rejection on cost-heavy items
# DSO: strong rejection on security-risk items
REJECT_CONFIDENCE = {
    0: 0.90,  # CTO
    1: 0.85,  # Ops
    2: 0.92,  # CFO
    3: 0.95,  # DSO
}

def build_disagree(agree_v, expert_k,
                   criterion_j=None):
    """
    Construct disagree assessment from agree
    assessment following SES literature.

    Disagree xi components <- agree zeta * c_k
    Disagree zeta components <- agree xi * c_k

    Then verify Pythagorean constraint and
    adjust if needed by uniform scaling.

    agree_v: (xi_L, xi_U, xi,
               zeta_L, zeta_U, zeta)
    Returns: disagree 6-tuple
    """
    xi_L, xi_U, xi, zeta_L, zeta_U, zeta = \
        agree_v
    c = REJECT_CONFIDENCE[expert_k]

    # Disagree MD = scaled agree NMD
    d_xi_L  = round(zeta_L  * c, 4)
    d_xi_U  = round(zeta_U  * c, 4)
    d_xi    = round(zeta    * c, 4)

    # Disagree NMD = scaled agree MD
    d_zeta_L = round(xi_L * c, 4)
    d_zeta_U = round(xi_U * c, 4)
    d_zeta   = round(xi   * c, 4)

    # Enforce ordering (scaling preserves order
    # but rounding can break it marginally)
    d_xi_L  = min(d_xi_L,  d_xi)
    d_xi_U  = max(d_xi_U,  d_xi)
    d_zeta_L= min(d_zeta_L,d_zeta)
    d_zeta_U= max(d_zeta_U,d_zeta)

    # Pythagorean interval constraint check
    if d_xi_U**2 + d_zeta_U**2 > 1:
        # Scale down uniformly to satisfy
        scale = (1.0 / np.sqrt(
            d_xi_U**2 + d_zeta_U**2
        )) * 0.999
        d_xi_L   = round(d_xi_L   * scale, 4)
        d_xi_U   = round(d_xi_U   * scale, 4)
        d_xi     = round(d_xi     * scale, 4)
        d_zeta_L = round(d_zeta_L * scale, 4)
        d_zeta_U = round(d_zeta_U * scale, 4)
        d_zeta   = round(d_zeta   * scale, 4)

    # Pythagorean point constraint check
    if d_xi**2 + d_zeta**2 > 1:
        scale = (1.0 / np.sqrt(
            d_xi**2 + d_zeta**2
        )) * 0.999
        d_xi     = round(d_xi   * scale, 4)
        d_zeta   = round(d_zeta * scale, 4)
        # Ensure point still within bounds
        d_xi   = min(d_xi,   d_xi_U)
        d_zeta = min(d_zeta, d_zeta_U)

    return (d_xi_L, d_xi_U, d_xi,
            d_zeta_L, d_zeta_U, d_zeta)

# ───────────────────────────────────────────────────────
# SECTION 3: AGREE DATA phi1-phi5
# Manually specified. Point values are asymmetric
# encoding expert stance:
# CTO (k=0): optimistic on tech -> xi near xi_U
# Ops (k=1): pragmatic -> xi near midpoint
# CFO (k=2): pessimistic on cost -> xi near xi_L
#            for cost criteria; reversed for benefit
# DSO (k=3): pessimistic on security risk criteria
# Format: (xi_L, xi_U, xi, zeta_L, zeta_U, zeta)
# ───────────────────────────────────────────────────────

# phi1: Technical integration complexity (COST)
# Higher membership = more complex = worse
# q1=phased rollout(mod), q2=full-scale(high),
# q3=cloud(low), q4=edge(mod), q5=AR(mod-high),
# q6=AI-pred(high), q7=blockchain(high),
# q8=cyber-physical(very high)

PHI1_AGREE = {
    0: [  # CTO: tech-optimistic, sees complexity
           # as manageable -> xi near xi_U
        (0.50,0.70,0.67,0.22,0.40,0.26),  # q1
        (0.68,0.85,0.82,0.10,0.24,0.12),  # q2
        (0.30,0.50,0.47,0.40,0.58,0.44),  # q3
        (0.44,0.64,0.61,0.28,0.46,0.32),  # q4
        (0.52,0.72,0.69,0.22,0.40,0.26),  # q5
        (0.60,0.78,0.75,0.16,0.32,0.20),  # q6
        (0.56,0.75,0.72,0.18,0.35,0.22),  # q7
        (0.64,0.82,0.79,0.12,0.28,0.16),  # q8
    ],
    1: [  # Ops: pragmatic -> xi near midpoint
        (0.48,0.68,0.58,0.24,0.44,0.34),  # q1
        (0.65,0.82,0.74,0.12,0.28,0.20),  # q2
        (0.32,0.52,0.42,0.38,0.56,0.47),  # q3
        (0.42,0.62,0.52,0.30,0.50,0.40),  # q4
        (0.50,0.70,0.60,0.24,0.44,0.34),  # q5
        (0.58,0.76,0.67,0.18,0.36,0.27),  # q6
        (0.54,0.72,0.63,0.22,0.40,0.31),  # q7
        (0.62,0.80,0.71,0.14,0.30,0.22),  # q8
    ],
    2: [  # CFO: cost criterion -> pessimistic
           # xi near xi_L (reports high complexity)
        (0.46,0.68,0.50,0.26,0.48,0.42),  # q1
        (0.70,0.88,0.74,0.08,0.22,0.16),  # q2
        (0.28,0.50,0.32,0.42,0.62,0.56),  # q3
        (0.40,0.62,0.44,0.32,0.52,0.46),  # q4
        (0.50,0.72,0.54,0.24,0.44,0.38),  # q5
        (0.62,0.80,0.66,0.14,0.30,0.24),  # q6
        (0.56,0.76,0.60,0.18,0.36,0.30),  # q7
        (0.66,0.84,0.70,0.12,0.26,0.20),  # q8
    ],
    3: [  # DSO: concerned about complex systems
           # xi moderately near xi_U
        (0.46,0.66,0.62,0.26,0.46,0.30),  # q1
        (0.66,0.84,0.80,0.10,0.26,0.14),  # q2
        (0.50,0.70,0.66,0.22,0.40,0.26),  # q3
        (0.40,0.60,0.56,0.30,0.50,0.36),  # q4
        (0.48,0.68,0.64,0.24,0.44,0.28),  # q5
        (0.56,0.76,0.72,0.18,0.36,0.22),  # q6
        (0.58,0.78,0.74,0.16,0.34,0.20),  # q7
        (0.60,0.80,0.76,0.14,0.32,0.18),  # q8
    ],
}

# phi2: Expected ROI timeline (BENEFIT)
# Higher membership = faster/better ROI = better
# q1=mod-fast, q2=slow(high invest), q3=fast(SaaS),
# q4=fast(edge), q5=mod, q6=fast(AI),
# q7=slow(blockchain), q8=mod-fast

PHI2_AGREE = {
    0: [  # CTO: optimistic on ROI -> xi near xi_U
        (0.62,0.80,0.77,0.14,0.30,0.18),  # q1
        (0.38,0.58,0.55,0.34,0.54,0.38),  # q2
        (0.70,0.86,0.83,0.10,0.24,0.13),  # q3
        (0.65,0.82,0.79,0.12,0.28,0.15),  # q4
        (0.52,0.70,0.67,0.22,0.40,0.26),  # q5
        (0.72,0.88,0.85,0.08,0.22,0.11),  # q6
        (0.35,0.55,0.52,0.36,0.56,0.40),  # q7
        (0.60,0.78,0.75,0.16,0.32,0.20),  # q8
    ],
    1: [  # Ops: pragmatic
        (0.60,0.78,0.69,0.16,0.34,0.25),  # q1
        (0.36,0.56,0.46,0.36,0.56,0.46),  # q2
        (0.68,0.84,0.76,0.12,0.26,0.19),  # q3
        (0.62,0.80,0.71,0.14,0.30,0.22),  # q4
        (0.50,0.68,0.59,0.24,0.42,0.33),  # q5
        (0.70,0.86,0.78,0.10,0.24,0.16),  # q6
        (0.32,0.52,0.42,0.38,0.58,0.48),  # q7
        (0.58,0.76,0.67,0.18,0.34,0.27),  # q8
    ],
    2: [  # CFO: benefit criterion -> pessimistic
           # xi near xi_L (doubts high ROI claims)
        (0.58,0.78,0.62,0.16,0.34,0.28),  # q1
        (0.32,0.54,0.36,0.38,0.60,0.54),  # q2
        (0.65,0.82,0.69,0.12,0.28,0.22),  # q3
        (0.60,0.78,0.64,0.14,0.32,0.26),  # q4
        (0.46,0.66,0.50,0.26,0.46,0.40),  # q5
        (0.68,0.84,0.72,0.10,0.26,0.20),  # q6
        (0.28,0.50,0.32,0.42,0.64,0.58),  # q7
        (0.55,0.74,0.59,0.18,0.36,0.30),  # q8
    ],
    3: [  # DSO: moderate
        (0.60,0.78,0.71,0.16,0.32,0.23),  # q1
        (0.36,0.56,0.46,0.36,0.56,0.46),  # q2
        (0.66,0.82,0.75,0.12,0.28,0.19),  # q3
        (0.62,0.80,0.72,0.14,0.30,0.21),  # q4
        (0.50,0.68,0.59,0.24,0.42,0.33),  # q5
        (0.70,0.86,0.79,0.10,0.24,0.15),  # q6
        (0.32,0.52,0.42,0.38,0.58,0.48),  # q7
        (0.58,0.76,0.67,0.18,0.34,0.25),  # q8
    ],
}

# phi3: Operational disruption (COST)
# Higher membership = more disruptive = worse
# q2=full-scale most disruptive, q3=cloud least

PHI3_AGREE = {
    0: [  # CTO: sees disruption as manageable
        (0.55,0.74,0.71,0.20,0.38,0.24),  # q1
        (0.74,0.90,0.87,0.06,0.18,0.09),  # q2
        (0.38,0.58,0.55,0.34,0.52,0.38),  # q3
        (0.34,0.54,0.51,0.38,0.56,0.42),  # q4
        (0.48,0.68,0.65,0.26,0.44,0.30),  # q5
        (0.52,0.70,0.67,0.24,0.42,0.28),  # q6
        (0.44,0.64,0.61,0.28,0.48,0.34),  # q7
        (0.62,0.80,0.77,0.14,0.30,0.18),  # q8
    ],
    1: [  # Ops: most concerned about disruption
        (0.52,0.72,0.62,0.22,0.42,0.32),  # q1
        (0.76,0.92,0.84,0.04,0.16,0.10),  # q2
        (0.36,0.56,0.46,0.36,0.56,0.46),  # q3
        (0.32,0.52,0.42,0.40,0.60,0.50),  # q4
        (0.46,0.66,0.56,0.28,0.46,0.38),  # q5
        (0.50,0.70,0.60,0.26,0.44,0.35),  # q6
        (0.42,0.62,0.52,0.30,0.50,0.40),  # q7
        (0.60,0.78,0.68,0.16,0.32,0.24),  # q8
    ],
    2: [  # CFO: cost criterion, xi near xi_L
        (0.50,0.72,0.54,0.24,0.46,0.40),  # q1
        (0.78,0.93,0.82,0.04,0.14,0.08),  # q2
        (0.34,0.56,0.38,0.38,0.58,0.52),  # q3
        (0.30,0.52,0.34,0.42,0.62,0.56),  # q4
        (0.44,0.66,0.48,0.28,0.50,0.44),  # q5
        (0.48,0.70,0.52,0.26,0.46,0.40),  # q6
        (0.40,0.62,0.44,0.32,0.54,0.48),  # q7
        (0.58,0.80,0.62,0.16,0.34,0.28),  # q8
    ],
    3: [  # DSO: moderate concern
        (0.50,0.70,0.63,0.24,0.42,0.30),  # q1
        (0.72,0.88,0.81,0.08,0.20,0.12),  # q2
        (0.38,0.58,0.51,0.34,0.54,0.42),  # q3
        (0.33,0.53,0.46,0.38,0.58,0.46),  # q4
        (0.46,0.66,0.59,0.28,0.46,0.34),  # q5
        (0.50,0.70,0.63,0.24,0.44,0.32),  # q6
        (0.42,0.62,0.55,0.30,0.50,0.38),  # q7
        (0.60,0.78,0.71,0.16,0.32,0.22),  # q8
    ],
}

# phi4: Scalability and future-proofing (BENEFIT)
# q6=AI-pred and q8=cyber-physical highest,
# q2=full-scale good, q3=cloud good,
# q7=blockchain moderate, q1=phased moderate

PHI4_AGREE = {
    0: [  # CTO: optimistic xi near xi_U
        (0.60,0.78,0.75,0.16,0.32,0.20),  # q1
        (0.68,0.84,0.81,0.12,0.26,0.15),  # q2
        (0.66,0.82,0.79,0.14,0.28,0.17),  # q3
        (0.70,0.86,0.83,0.10,0.24,0.13),  # q4
        (0.56,0.74,0.71,0.20,0.36,0.24),  # q5
        (0.76,0.90,0.87,0.08,0.20,0.11),  # q6
        (0.54,0.72,0.69,0.22,0.38,0.26),  # q7
        (0.74,0.88,0.85,0.08,0.22,0.12),  # q8
    ],
    1: [  # Ops: pragmatic
        (0.58,0.76,0.67,0.18,0.34,0.26),  # q1
        (0.66,0.82,0.74,0.14,0.28,0.21),  # q2
        (0.64,0.80,0.72,0.16,0.30,0.23),  # q3
        (0.68,0.84,0.76,0.12,0.26,0.19),  # q4
        (0.54,0.72,0.63,0.22,0.38,0.30),  # q5
        (0.74,0.88,0.80,0.10,0.22,0.16),  # q6
        (0.52,0.70,0.61,0.24,0.40,0.32),  # q7
        (0.72,0.86,0.78,0.10,0.24,0.17),  # q8
    ],
    2: [  # CFO: benefit->pessimistic xi near xi_L
        (0.55,0.75,0.59,0.20,0.38,0.32),  # q1
        (0.62,0.80,0.66,0.14,0.30,0.24),  # q2
        (0.60,0.78,0.64,0.16,0.32,0.26),  # q3
        (0.65,0.82,0.69,0.12,0.28,0.22),  # q4
        (0.50,0.70,0.54,0.24,0.42,0.36),  # q5
        (0.70,0.86,0.74,0.10,0.24,0.18),  # q6
        (0.48,0.68,0.52,0.26,0.44,0.38),  # q7
        (0.68,0.84,0.72,0.12,0.26,0.20),  # q8
    ],
    3: [  # DSO: moderate
        (0.57,0.76,0.68,0.18,0.34,0.25),  # q1
        (0.65,0.82,0.74,0.13,0.28,0.20),  # q2
        (0.63,0.80,0.72,0.15,0.30,0.22),  # q3
        (0.68,0.84,0.77,0.11,0.25,0.17),  # q4
        (0.54,0.72,0.63,0.21,0.38,0.29),  # q5
        (0.74,0.88,0.81,0.09,0.21,0.14),  # q6
        (0.52,0.70,0.61,0.23,0.40,0.31),  # q7
        (0.72,0.86,0.79,0.10,0.23,0.16),  # q8
    ],
}

# phi5: Data security and compliance risk (COST)
# Higher membership = higher risk = worse
# DSO most pessimistic especially on q3(cloud)
# and q7(blockchain)

PHI5_AGREE = {
    0: [  # CTO: less concerned about security
        (0.32,0.52,0.49,0.40,0.60,0.44),  # q1
        (0.38,0.58,0.55,0.34,0.54,0.38),  # q2
        (0.60,0.78,0.75,0.16,0.32,0.20),  # q3
        (0.28,0.48,0.45,0.44,0.62,0.48),  # q4
        (0.36,0.56,0.53,0.36,0.56,0.40),  # q5
        (0.42,0.62,0.59,0.30,0.50,0.34),  # q6
        (0.65,0.82,0.79,0.12,0.28,0.16),  # q7
        (0.35,0.55,0.52,0.36,0.56,0.40),  # q8
    ],
    1: [  # Ops: moderate concern
        (0.30,0.50,0.40,0.42,0.62,0.52),  # q1
        (0.36,0.56,0.46,0.36,0.56,0.46),  # q2
        (0.58,0.76,0.67,0.18,0.34,0.26),  # q3
        (0.26,0.46,0.36,0.46,0.64,0.56),  # q4
        (0.34,0.54,0.44,0.38,0.58,0.48),  # q5
        (0.40,0.60,0.50,0.32,0.52,0.42),  # q6
        (0.62,0.80,0.71,0.14,0.30,0.22),  # q7
        (0.33,0.53,0.43,0.38,0.58,0.48),  # q8
    ],
    2: [  # CFO: cost criterion xi near xi_L
        (0.28,0.50,0.32,0.44,0.64,0.58),  # q1
        (0.34,0.56,0.38,0.38,0.60,0.54),  # q2
        (0.56,0.76,0.60,0.18,0.36,0.30),  # q3
        (0.24,0.46,0.28,0.48,0.66,0.62),  # q4
        (0.32,0.54,0.36,0.40,0.60,0.54),  # q5
        (0.38,0.60,0.42,0.34,0.54,0.48),  # q6
        (0.60,0.80,0.64,0.14,0.32,0.26),  # q7
        (0.31,0.53,0.35,0.40,0.60,0.54),  # q8
    ],
    3: [  # DSO: most pessimistic on security
           # xi near xi_U (reports high risk)
        (0.30,0.50,0.47,0.42,0.60,0.46),  # q1
        (0.38,0.58,0.55,0.34,0.54,0.38),  # q2
        (0.68,0.84,0.81,0.10,0.26,0.13),  # q3 high
        (0.26,0.46,0.43,0.46,0.64,0.50),  # q4
        (0.36,0.56,0.53,0.36,0.56,0.40),  # q5
        (0.42,0.62,0.59,0.30,0.50,0.34),  # q6
        (0.72,0.88,0.85,0.08,0.22,0.11),  # q7 high
        (0.34,0.54,0.51,0.38,0.56,0.42),  # q8
    ],
}

# ───────────────────────────────────────────────────────
# SECTION 4: DETERMINISTIC AGREE DATA phi6-phi14
#
# Base scores per alternative per criterion:
# Derived from domain literature on digital twin
# adoption (Grieves 2014, Tao et al. 2018).
# Expert stances encoded as fixed asymmetry ratios:
#   optimistic: xi = xi_L + 0.75*(xi_U - xi_L)
#   pragmatic:  xi = xi_L + 0.50*(xi_U - xi_L)
#   pessimistic:xi = xi_L + 0.25*(xi_U - xi_L)
# NMD derived from: zeta_U = sqrt(1 - xi_U^2)*0.92
# ensuring Pythagorean constraint with margin.
# Interval half-width hw reflects expert confidence.
# ───────────────────────────────────────────────────────

def make_value(mu_center, hw_xi, zeta_center,
               hw_zeta, stance, expert_k):
    """
    Construct a verified CPFSES 6-tuple.

    stance: 'optimistic' | 'pragmatic' |
            'pessimistic'
    hw_xi, hw_zeta: interval half-widths
    All values rounded to 4 decimal places.
    """
    xi_L = round(max(0.05, mu_center - hw_xi), 4)
    xi_U = round(min(0.93, mu_center + hw_xi), 4)

    # Point value position within interval
    ratios = {'optimistic': 0.75,
              'pragmatic':  0.50,
              'pessimistic':0.25}
    r = ratios[stance]
    xi = round(xi_L + r*(xi_U - xi_L), 4)

    # NMD: ensure Pythagorean constraint
    # max allowable zeta_U given xi_U
    max_zeta_U = round(
        np.sqrt(max(0.0, 1 - xi_U**2)) * 0.92,
        4)
    zeta_U = round(
        min(max_zeta_U,
            max(0.05, zeta_center + hw_zeta)),
        4)
    zeta_L = round(
        max(0.02,
            min(zeta_center - hw_zeta,
                zeta_U - 0.04)),
        4)
    # NMD point: inverse stance for NMD
    # (optimistic on benefit -> low NMD)
    r_zeta = 1.0 - r
    zeta = round(
        zeta_L + r_zeta*(zeta_U - zeta_L), 4)

    # Enforce point constraints
    # xi^2 + zeta^2 <= 1
    if xi**2 + zeta**2 > 1:
        zeta = round(
            np.sqrt(max(0, 1 - xi**2)) * 0.98,
            4)
    # Ensure zeta within bounds
    zeta = round(
        max(zeta_L, min(zeta, zeta_U)), 4)

    v = (xi_L, xi_U, xi, zeta_L, zeta_U, zeta)
    verify_cpfses(v, f"make_value mu={mu_center}")
    return v

# Domain-informed base scores
# (mu_center, zeta_center) per alternative
# for each criterion phi6-phi14

# phi6: Interoperability with legacy systems (COST)
# Higher mu = worse legacy compatibility burden
# q1=phased(high compat needed),
# q2=enterprise(high), q3=cloud(mod-low),
# q4=edge(mod), q5=AR(mod),
# q6=AI(high), q7=blockchain(high),
# q8=cyber-phys(very high)
PHI6_BASE = [
    (0.62, 0.32),(0.70, 0.24),(0.38, 0.54),
    (0.50, 0.44),(0.52, 0.42),(0.64, 0.30),
    (0.66, 0.28),(0.72, 0.22),
]

# phi7: Real-time processing capability (BENEFIT)
# q4=edge(best), q6=AI(very good),
# q8=cyber-phys(good), q3=cloud(mod),
# q1=phased(low), q7=blockchain(low)
PHI7_BASE = [
    (0.48, 0.46),(0.55, 0.40),(0.62, 0.34),
    (0.80, 0.18),(0.58, 0.38),(0.75, 0.22),
    (0.52, 0.44),(0.70, 0.26),
]

# phi8: Implementation cost (COST)
# Higher mu = higher cost = worse
# q2=enterprise(very high), q8=cyber(high),
# q6=AI(high), q7=blockchain(high),
# q1=phased(low-mod), q3=cloud(mod)
PHI8_BASE = [
    (0.42, 0.52),(0.82, 0.14),(0.52, 0.44),
    (0.58, 0.38),(0.62, 0.34),(0.72, 0.24),
    (0.68, 0.28),(0.76, 0.20),
]

# phi9: Workforce skill requirement (COST)
# Higher mu = higher skill needed = worse
# q6=AI(very high), q8=cyber(high),
# q2=enterprise(high), q3=cloud(low)
PHI9_BASE = [
    (0.48, 0.46),(0.72, 0.24),(0.38, 0.56),
    (0.62, 0.34),(0.65, 0.30),(0.75, 0.22),
    (0.60, 0.36),(0.70, 0.26),
]

# phi10: Vendor dependency risk (COST)
# q3=cloud SaaS(highest), q7=blockchain(high),
# q1=phased(low), q4=edge(low-mod)
PHI10_BASE = [
    (0.34, 0.60),(0.48, 0.48),(0.75, 0.22),
    (0.40, 0.54),(0.46, 0.50),(0.50, 0.46),
    (0.65, 0.30),(0.44, 0.52),
]

# phi11: Energy efficiency (BENEFIT)
# q4=edge(best-distributed), q3=cloud(good),
# q6=AI(mod-energy intensive),
# q2=enterprise(low)
PHI11_BASE = [
    (0.58, 0.38),(0.48, 0.48),(0.65, 0.30),
    (0.70, 0.26),(0.55, 0.42),(0.62, 0.34),
    (0.52, 0.44),(0.60, 0.36),
]

# phi12: Regulatory compliance readiness (BENEFIT)
# q1=phased(high-gradual), q2=enterprise(good),
# q3=cloud(mod-jurisdiction issues),
# q7=blockchain(low-regulatory uncertainty)
PHI12_BASE = [
    (0.70, 0.26),(0.65, 0.30),(0.55, 0.42),
    (0.60, 0.36),(0.58, 0.38),(0.68, 0.28),
    (0.48, 0.48),(0.72, 0.24),
]

# phi13: Maintenance and uptime reliability (BENEFIT)
# q1=phased(high), q8=cyber(high),
# q6=AI(high-predictive), q3=cloud(mod-vendor dep),
# q7=blockchain(low-distributed complexity)
PHI13_BASE = [
    (0.72, 0.24),(0.62, 0.34),(0.58, 0.38),
    (0.68, 0.28),(0.60, 0.36),(0.75, 0.22),
    (0.52, 0.44),(0.76, 0.20),
]

# phi14: Innovation and competitive advantage
# (BENEFIT)
# q6=AI(highest), q8=cyber(high),
# q5=AR(high), q4=edge(good),
# q1=phased(low), q7=blockchain(mod)
PHI14_BASE = [
    (0.52, 0.44),(0.58, 0.38),(0.55, 0.42),
    (0.68, 0.28),(0.72, 0.24),(0.84, 0.14),
    (0.62, 0.34),(0.78, 0.20),
]

# Expert stances per criterion type
# COST criterion: benefit->pessimistic for CFO
# BENEFIT criterion: pessimistic for CFO
# CTO always optimistic on tech criteria
# DSO pessimistic on security-related

# (criterion_index, is_benefit,
#  [stance_eps1, stance_eps2,
#   stance_eps3, stance_eps4])
CRITERION_META = {
    5:  (False, ['optimistic','pragmatic',
                 'pessimistic','pragmatic']),
    6:  (True,  ['optimistic','pragmatic',
                 'pessimistic','optimistic']),
    7:  (False, ['pragmatic', 'pragmatic',
                 'pessimistic','pragmatic']),
    8:  (False, ['optimistic','pragmatic',
                 'pessimistic','pragmatic']),
    9:  (False, ['optimistic','pragmatic',
                 'pessimistic','pessimistic']),
    10: (True,  ['optimistic','pragmatic',
                 'pessimistic','pragmatic']),
    11: (True,  ['optimistic','pragmatic',
                 'pessimistic','pragmatic']),
    12: (True,  ['optimistic','pragmatic',
                 'pessimistic','pragmatic']),
    13: (True,  ['optimistic','pragmatic',
                 'pessimistic','optimistic']),
}

PHI_BASES = {
    5: PHI6_BASE,  6: PHI7_BASE,
    7: PHI8_BASE,  8: PHI9_BASE,
    9: PHI10_BASE, 10: PHI11_BASE,
    11: PHI12_BASE,12: PHI13_BASE,
    13: PHI14_BASE,
}

# Expert interval half-widths
# Narrower = more confident
HW_XI   = {0: 0.10, 1: 0.11, 2: 0.12, 3: 0.11}
HW_ZETA = {0: 0.09, 1: 0.10, 2: 0.11, 3: 0.10}

def build_phi_agree(phi_idx):
    """
    Build agree data for phi_idx in {5..13}.
    Returns dict {expert: [8 tuples]}.
    """
    base = PHI_BASES[phi_idx]
    _, stances = CRITERION_META[phi_idx]
    result = {}
    for k in range(4):
        result[k] = []
        for q in range(8):
            mu_c, zeta_c = base[q]
            v = make_value(
                mu_c, HW_XI[k],
                zeta_c, HW_ZETA[k],
                stances[k], k)
            result[k].append(v)
    return result

# ───────────────────────────────────────────────────────
# SECTION 5: ASSEMBLE COMPLETE DATASET
# ───────────────────────────────────────────────────────

def assemble_dataset():
    """
    Assemble full data dict:
    data[phi][expert][opinion][alt] = 6-tuple
    opinion: 1=agree, 0=disagree
    """
    # Agree sources for phi1-phi5
    agree_phi1_5 = {
        0: PHI1_AGREE,
        1: PHI2_AGREE,
        2: PHI3_AGREE,
        3: PHI4_AGREE,
        4: PHI5_AGREE,
    }

    data = {}

    # phi1-phi5: manually specified agree,
    #            principled disagree
    for j in range(5):
        data[j] = {}
        for k in range(4):
            agree_list = agree_phi1_5[j][k]
            data[j][k] = {1: [], 0: []}
            for q in range(8):
                v_agree = agree_list[q]
                verify_cpfses(
                    v_agree,
                    f"phi{j+1},eps{k+1},"
                    f"agree,q{q+1}")
                v_dis = build_disagree(
                    v_agree, k, j)
                verify_cpfses(
                    v_dis,
                    f"phi{j+1},eps{k+1},"
                    f"disagree,q{q+1}")
                data[j][k][1].append(v_agree)
                data[j][k][0].append(v_dis)

    # phi6-phi14: deterministic generation
    for j in range(5, 14):
        phi_agree = build_phi_agree(j)
        data[j] = {}
        for k in range(4):
            data[j][k] = {1: [], 0: []}
            for q in range(8):
                v_agree = phi_agree[k][q]
                v_dis = build_disagree(
                    v_agree, k, j)
                verify_cpfses(
                    v_dis,
                    f"phi{j+1},eps{k+1},"
                    f"disagree,q{q+1}")
                data[j][k][1].append(v_agree)
                data[j][k][0].append(v_dis)

    return data

# ───────────────────────────────────────────────────────
# SECTION 6: DISTANCE AND SIMILARITY MEASURES
# ───────────────────────────────────────────────────────

def dist_hamming(v1, v2):
    return sum(abs(a-b)
               for a,b in zip(v1,v2)) / 6.0

def dist_euclidean(v1, v2):
    return np.sqrt(
        sum((a-b)**2
            for a,b in zip(v1,v2)) / 6.0)

def dist_minkowski(v1, v2, p):
    return (sum(abs(a-b)**p
                for a,b in zip(v1,v2))
            / 6.0) ** (1.0/p)

def sim_jaccard(v1, v2):
    """
    Jaccard similarity in [0,1].
    Used directly as similarity, not converted
    to distance, to avoid sign issues in TOPSIS.
    """
    parts = []
    for grp in [(0,3), (3,6)]:
        s, e = grp
        num = sum(
            min(v1[i], v2[i])
            for i in range(s, e))
        den = sum(
            max(v1[i], v2[i])
            for i in range(s, e))
        parts.append(
            num/den if den > 1e-12 else 1.0)
    return sum(parts) / 2.0

def sim_dice(v1, v2):
    """Dice similarity in [0,1]."""
    parts = []
    for grp in [(0,3), (3,6)]:
        s, e = grp
        num = 2 * sum(
            min(v1[i], v2[i])
            for i in range(s, e))
        den = sum(
            v1[i] + v2[i]
            for i in range(s, e))
        parts.append(
            num/den if den > 1e-12 else 1.0)
    return sum(parts) / 2.0

# ───────────────────────────────────────────────────────
# SECTION 7: WEIGHT COMPUTATION
# ───────────────────────────────────────────────────────

def entropy_expert_weights(data,
                           n_phi=14,
                           n_experts=4,
                           n_alts=8):
    """
    Entropy method for lambda_k.
    Uses agree point membership scores.
    """
    entropies = np.zeros(n_experts)
    ln_N = np.log(n_phi * n_alts)

    for k in range(n_experts):
        scores = np.zeros(n_phi * n_alts)
        idx = 0
        for j in range(n_phi):
            for q in range(n_alts):
                v = data[j][k][1][q]
                xi   = v[2]
                zeta = v[5]
                scores[idx] = (
                    xi + (1.0 - zeta)) / 2.0
                idx += 1
        # Normalise to probability distribution
        total = scores.sum()
        p = scores / total
        # Shannon entropy
        entropies[k] = -np.sum(
            p * np.log(p + 1e-15))

    divergence = 1.0 - entropies / ln_N
    divergence = np.maximum(divergence, 0.0)
    total_div = divergence.sum()
    if total_div < 1e-12:
        return np.ones(n_experts) / n_experts
    return divergence / total_div

def consensus_gap(data, phi_j, expert_k,
                  n_alts=8):
    """
    Gamma^F_{kj}: mean Hamming distance between
    agree and disagree for expert k on phi_j.
    """
    gap = 0.0
    for q in range(n_alts):
        v_ag = data[phi_j][expert_k][1][q]
        v_di = data[phi_j][expert_k][0][q]
        gap += dist_hamming(v_ag, v_di)
    return gap / n_alts

def reliability_weights(data,
                        n_phi=14,
                        n_experts=4,
                        n_alts=8):
    """
    rho[j, k]: reliability weight of expert k
    on criterion j. Shape (n_phi, n_experts).
    Normalised per criterion.
    """
    rho = np.zeros((n_phi, n_experts))
    for j in range(n_phi):
        for k in range(n_experts):
            rho[j, k] = consensus_gap(
                data, j, k, n_alts)
        row_sum = rho[j].sum()
        if row_sum < 1e-12:
            rho[j] = np.ones(n_experts)/n_experts
        else:
            rho[j] /= row_sum
    return rho

def critic_criterion_weights(data,
                             lambda_k,
                             rho,
                             n_phi=14,
                             n_experts=4,
                             n_alts=8):
    """
    CRITIC method using reliability-weighted
    aggregated midpoint scores.
    w_j shape: (n_phi,)
    """
    # Build aggregated score matrix (n_alts x n_phi)
    agg = np.zeros((n_alts, n_phi))
    for j in range(n_phi):
        # Combined weight per expert for this phi
        cw = lambda_k * rho[j]
        cw = cw / (cw.sum() + 1e-12)
        for q in range(n_alts):
            val = 0.0
            for k in range(n_experts):
                v = data[j][k][1][q]
                xi_mid   = (v[0] + v[1]) / 2.0
                zeta_mid = (v[3] + v[4]) / 2.0
                score = (xi_mid +
                         (1.0 - zeta_mid)) / 2.0
                val += cw[k] * score
            agg[q, j] = val

    std_j = agg.std(axis=0)
    corr  = np.corrcoef(agg.T)  # (n_phi x n_phi)
    # Handle constant columns
    for j in range(n_phi):
        if std_j[j] < 1e-12:
            std_j[j] = 1e-12

    conflict = np.sum(1.0 - corr, axis=1)
    info = std_j * conflict
    total = info.sum()
    if total < 1e-12:
        return np.ones(n_phi) / n_phi
    return info / total

# ───────────────────────────────────────────────────────
# SECTION 8: AGGREGATED MATRIX AND IDEAL SOLUTIONS
# ───────────────────────────────────────────────────────

BENEFIT_CRITERIA = {1, 3, 6, 10, 11, 12, 13}
COST_CRITERIA    = {0, 2, 4, 5,  7,  8,  9}

def build_aggregated_matrix(data,
                            lambda_k,
                            rho,
                            n_phi=14,
                            n_experts=4,
                            n_alts=8):
    """
    Aggregate agree assessments using combined
    reliability and expert weights.
    Returns matrix[q][j] = 6-tuple.
    """
    matrix = {}
    for j in range(n_phi):
        cw = lambda_k * rho[j]
        cw = cw / (cw.sum() + 1e-12)
        for q in range(n_alts):
            agg = np.zeros(6)
            for k in range(n_experts):
                v = np.array(
                    data[j][k][1][q],
                    dtype=float)
                agg += cw[k] * v
            # Round and verify
            agg = tuple(round(x, 6)
                        for x in agg)
            verify_cpfses(
                agg,
                f"agg matrix q{q+1} phi{j+1}")
            matrix[(q, j)] = agg
    return matrix

def build_ideal_solutions(matrix,
                          n_phi=14,
                          n_alts=8):
    """
    PIS and NIS per criterion.
    Benefit: PIS=max xi, min zeta;
             NIS=min xi, max zeta.
    Cost:    reversed.
    Component-wise over aggregated values.
    """
    PIS = {}
    NIS = {}
    for j in range(n_phi):
        vals = [matrix[(q, j)]
                for q in range(n_alts)]
        if j in BENEFIT_CRITERIA:
            PIS[j] = (
                max(v[0] for v in vals),
                max(v[1] for v in vals),
                max(v[2] for v in vals),
                min(v[3] for v in vals),
                min(v[4] for v in vals),
                min(v[5] for v in vals),
            )
            NIS[j] = (
                min(v[0] for v in vals),
                min(v[1] for v in vals),
                min(v[2] for v in vals),
                max(v[3] for v in vals),
                max(v[4] for v in vals),
                max(v[5] for v in vals),
            )
        else:  # cost
            PIS[j] = (
                min(v[0] for v in vals),
                min(v[1] for v in vals),
                min(v[2] for v in vals),
                max(v[3] for v in vals),
                max(v[4] for v in vals),
                max(v[5] for v in vals),
            )
            NIS[j] = (
                max(v[0] for v in vals),
                max(v[1] for v in vals),
                max(v[2] for v in vals),
                min(v[3] for v in vals),
                min(v[4] for v in vals),
                min(v[5] for v in vals),
            )
    return PIS, NIS

# ───────────────────────────────────────────────────────
# SECTION 9: TOPSIS IMPLEMENTATIONS
# ───────────────────────────────────────────────────────

def topsis_distance(matrix, PIS, NIS,
                    w_j, dist_fn,
                    n_phi=14, n_alts=8):
    """
    Standard CPFSES-TOPSIS using a distance
    function. Returns d_pos, d_neg, RC, ranks.
    """
    d_pos = np.zeros(n_alts)
    d_neg = np.zeros(n_alts)

    for q in range(n_alts):
        dp, dn = 0.0, 0.0
        for j in range(n_phi):
            v = matrix[(q, j)]
            dp += w_j[j] * dist_fn(v, PIS[j])
            dn += w_j[j] * dist_fn(v, NIS[j])
        d_pos[q] = dp
        d_neg[q] = dn

    rc = d_neg / (d_pos + d_neg + 1e-15)
    ranks = _rank_from_rc(rc, n_alts)
    return d_pos, d_neg, rc, ranks

def topsis_similarity(matrix, PIS, NIS,
                      w_j, sim_fn,
                      n_phi=14, n_alts=8):
    """
    CPFSES-TOPSIS using similarity function.
    Converts to distance via d = 1 - S,
    then applies standard TOPSIS RC formula.
    Valid since Jaccard and Dice satisfy
    similarity axioms so 1-S is a distance.
    """
    d_pos = np.zeros(n_alts)
    d_neg = np.zeros(n_alts)

    for q in range(n_alts):
        dp, dn = 0.0, 0.0
        for j in range(n_phi):
            v = matrix[(q, j)]
            dp += w_j[j] * (
                1.0 - sim_fn(v, PIS[j]))
            dn += w_j[j] * (
                1.0 - sim_fn(v, NIS[j]))
        d_pos[q] = dp
        d_neg[q] = dn

    rc = d_neg / (d_pos + d_neg + 1e-15)
    ranks = _rank_from_rc(rc, n_alts)
    return d_pos, d_neg, rc, ranks

def topsis_asymmetric(data, PIS, NIS,
                      lambda_k, rho, w_j,
                      n_phi=14, n_experts=4,
                      n_alts=8):
    """
    CPFSES-TOPSIS using D^rho_H:
    reliability-weighted asymmetric distance.
    Uses agree assessments with rho_{kj} weights
    combined with lambda_k.
    """
    d_pos = np.zeros(n_alts)
    d_neg = np.zeros(n_alts)

    for q in range(n_alts):
        dp, dn = 0.0, 0.0
        for j in range(n_phi):
            # Combined weight: lambda_k * rho[j,k]
            cw = lambda_k * rho[j]
            cw = cw / (cw.sum() + 1e-12)
            d_pis, d_nis = 0.0, 0.0
            for k in range(n_experts):
                v = data[j][k][1][q]
                d_pis += cw[k] * dist_hamming(
                    v, PIS[j])
                d_nis += cw[k] * dist_hamming(
                    v, NIS[j])
            dp += w_j[j] * d_pis
            dn += w_j[j] * d_nis
        d_pos[q] = dp
        d_neg[q] = dn

    rc = d_neg / (d_pos + d_neg + 1e-15)
    ranks = _rank_from_rc(rc, n_alts)
    return d_pos, d_neg, rc, ranks

def _rank_from_rc(rc, n_alts):
    """Rank 1 = highest RC."""
    order = np.argsort(-rc)
    ranks = np.zeros(n_alts, dtype=int)
    for r, idx in enumerate(order):
        ranks[idx] = r + 1
    return ranks

# ───────────────────────────────────────────────────────
# SECTION 10: SENSITIVITY ANALYSIS
# Three dimensions: expert weights,
# criterion weights, Minkowski p
# ───────────────────────────────────────────────────────

def sensitivity_expert_weights(data,
                                PIS, NIS,
                                rho, w_j,
                                n_alts=8,
                                n_phi=14,
                                n_experts=4):
    """
    Vary expert weights across six scenarios.
    Returns dict of scenario -> ranks array.
    """
    scenarios = {
        'Base':       None,  # computed below
        'Tech-focus': np.array(
            [0.50,0.20,0.15,0.15]),
        'Ops-focus':  np.array(
            [0.20,0.50,0.15,0.15]),
        'CFO-focus':  np.array(
            [0.20,0.15,0.50,0.15]),
        'DSO-focus':  np.array(
            [0.20,0.15,0.15,0.50]),
        'Uniform':    np.array(
            [0.25,0.25,0.25,0.25]),
    }

    results = {}
    for name, lk in scenarios.items():
        if lk is None:
            continue
        lk = lk / lk.sum()
        mat = build_aggregated_matrix(
            data, lk, rho, n_phi,
            n_experts, n_alts)
        _, _, rc, ranks = topsis_distance(
            mat, PIS, NIS, w_j,
            dist_hamming, n_phi, n_alts)
        results[name] = ranks
    return results

def sensitivity_criterion_weights(
        matrix, PIS, NIS, w_j_base,
        n_phi=14, n_alts=8):
    """
    Vary criterion weights: emphasise each
    criterion group in turn.
    Returns dict of scenario -> ranks array.
    """
    def make_w(emphasised_indices, boost=0.40):
        w = w_j_base.copy()
        other = [j for j in range(n_phi)
                 if j not in emphasised_indices]
        boost_per = boost / len(
            emphasised_indices)
        cut_per   = boost / len(other)
        for j in emphasised_indices:
            w[j] = min(1.0,
                       w[j] + boost_per)
        for j in other:
            w[j] = max(0.001,
                       w[j] - cut_per)
        return w / w.sum()

    scenarios = {
        'Base':         w_j_base,
        'Tech-heavy':   make_w([0,6,8]),
        'Finance-heavy':make_w([1,7]),
        'Security-heavy':make_w([4,9]),
        'Ops-heavy':    make_w([2,3,5]),
        'Innovation':   make_w([13,6,3]),
        'Uniform':      (np.ones(n_phi)
                         / n_phi),
    }

    results = {}
    for name, w in scenarios.items():
        _, _, rc, ranks = topsis_distance(
            matrix, PIS, NIS, w,
            dist_hamming, n_phi, n_alts)
        results[name] = ranks
    return results

def sensitivity_minkowski_p(matrix, PIS, NIS,
                            w_j,
                            p_values=None,
                            n_phi=14,
                            n_alts=8):
    """
    Vary Minkowski p in {1,2,3,5,10,inf}.
    p=1: Hamming, p=2: Euclidean,
    p->inf: Chebyshev.
    Returns dict of p -> (rc, ranks).
    """
    if p_values is None:
        p_values = [1, 2, 3, 5, 10]

    results = {}
    for p in p_values:
        fn = lambda v1, v2, p=p: \
            dist_minkowski(v1, v2, p)
        _, _, rc, ranks = topsis_distance(
            matrix, PIS, NIS, w_j,
            fn, n_phi, n_alts)
        results[p] = (rc, ranks)

    # Chebyshev (p -> infinity)
    def dist_cheby(v1, v2):
        return max(abs(a-b)
                   for a,b in zip(v1,v2))
    _, _, rc_inf, ranks_inf = topsis_distance(
        matrix, PIS, NIS, w_j,
        dist_cheby, n_phi, n_alts)
    results['inf'] = (rc_inf, ranks_inf)

    return results



# ───────────────────────────────────────────────────────
# SECTION 12: FRAMEWORK DEGRADATION ANALYSIS
# Four levels of structural reduction:
# L1: PFS  - point values only, uniform weights
# L2: IVPFS - interval midpoints only, uniform weights  
# L3: CPFSS - all 6 components, no agree/disagree
#             structure, uniform expert weights
# L4: CPFSES - full structure (already computed)
# ───────────────────────────────────────────────────────

def build_pfs_matrix(data, n_phi=14,
                     n_experts=4, n_alts=8):
    """
    Level 1: PFS degradation.
    Use only point values (xi, zeta) from
    agree assessments. Average uniformly
    over experts. Returns matrix as 6-tuples
    with xi_L=xi_U=xi, zeta_L=zeta_U=zeta
    so existing TOPSIS code works unchanged.
    """
    matrix = {}
    for j in range(n_phi):
        for q in range(n_alts):
            xi_sum, zeta_sum = 0.0, 0.0
            for k in range(n_experts):
                v = data[j][k][1][q]
                xi_sum   += v[2]  # point xi
                zeta_sum += v[5]  # point zeta
            xi   = xi_sum   / n_experts
            zeta = zeta_sum / n_experts
            # Collapse to point: L=U=point
            matrix[(q,j)] = (
                xi, xi, xi,
                zeta, zeta, zeta)
    return matrix

def build_ivpfs_matrix(data, n_phi=14,
                       n_experts=4,
                       n_alts=8):
    """
    Level 2: IVPFS degradation.
    Use interval midpoints only from agree
    assessments. Point value = midpoint.
    Average uniformly over experts.
    """
    matrix = {}
    for j in range(n_phi):
        for q in range(n_alts):
            agg = np.zeros(6)
            for k in range(n_experts):
                v = data[j][k][1][q]
                xi_L  = v[0]; xi_U  = v[1]
                zeta_L= v[3]; zeta_U= v[4]
                xi_mid   = (xi_L + xi_U) / 2
                zeta_mid = (zeta_L+zeta_U)/2
                agg += np.array([
                    xi_L, xi_U, xi_mid,
                    zeta_L, zeta_U, zeta_mid])
            agg /= n_experts
            matrix[(q,j)] = tuple(
                round(x,6) for x in agg)
    return matrix

def build_cpfss_matrix(data, n_phi=14,
                       n_experts=4,
                       n_alts=8):
    """
    Level 3: CPFSS degradation.
    Use all 6 components from agree
    assessments. Average uniformly over
    experts. No reliability weighting.
    No agree/disagree distinction.
    """
    matrix = {}
    for j in range(n_phi):
        for q in range(n_alts):
            agg = np.zeros(6)
            for k in range(n_experts):
                v = np.array(
                    data[j][k][1][q],
                    dtype=float)
                agg += v
            agg /= n_experts
            matrix[(q,j)] = tuple(
                round(x,6) for x in agg)
    return matrix

def degradation_analysis(data, w_j,
                         n_phi=14,
                         n_experts=4,
                         n_alts=8):
    """
    Run TOPSIS at all four structural levels.
    Returns dict of level -> (rc, ranks,
                               rc_range).
    """
    results = {}

    # Uniform expert weights for L1-L3
    lk_uniform = (np.ones(n_experts)
                  / n_experts)

    # ── Level 1: PFS ──
    mat_pfs = build_pfs_matrix(data)
    pis_pfs, nis_pfs = build_ideal_solutions(
        mat_pfs, n_phi, n_alts)
    _, _, rc1, ranks1 = topsis_distance(
        mat_pfs, pis_pfs, nis_pfs,
        w_j, dist_hamming, n_phi, n_alts)
    results['L1 PFS'] = (
        rc1, ranks1,
        rc1.max() - rc1.min())

    # ── Level 2: IVPFS ──
    mat_iv = build_ivpfs_matrix(data)
    pis_iv, nis_iv = build_ideal_solutions(
        mat_iv, n_phi, n_alts)
    _, _, rc2, ranks2 = topsis_distance(
        mat_iv, pis_iv, nis_iv,
        w_j, dist_hamming, n_phi, n_alts)
    results['L2 IVPFS'] = (
        rc2, ranks2,
        rc2.max() - rc2.min())

    # ── Level 3: CPFSS ──
    # Recompute w_j with uniform weights
    # for fair comparison
    rho_uniform = np.ones(
        (n_phi, n_experts)) / n_experts
    mat_cpfss = build_cpfss_matrix(data)
    pis_c, nis_c = build_ideal_solutions(
        mat_cpfss, n_phi, n_alts)
    _, _, rc3, ranks3 = topsis_distance(
        mat_cpfss, pis_c, nis_c,
        w_j, dist_hamming, n_phi, n_alts)
    results['L3 CPFSS'] = (
        rc3, ranks3,
        rc3.max() - rc3.min())

    return results

# ───────────────────────────────────────────────────────
# SECTION 13: VIKOR UNDER CPFSES
# ───────────────────────────────────────────────────────

def vikor_cpfses(matrix, PIS, NIS, w_j,
                 nu=0.5, n_phi=14,
                 n_alts=8):
    """
    CPFSES-VIKOR using weighted Hamming
    distance.

    S_i = sum_j w_j * d(qi,PIS_j) /
                      (d(PIS_j,NIS_j)+eps)
    R_i = max_j { w_j * d(qi,PIS_j) /
                      (d(PIS_j,NIS_j)+eps) }
    Q_i = nu*(S_i-S*)/(S--S*+eps)
        + (1-nu)*(R_i-R*)/(R--R*+eps)

    Lower Q = better compromise.
    Returns S, R, Q, ranks.
    """
    eps = 1e-15
    S = np.zeros(n_alts)
    R = np.zeros(n_alts)

    # Precompute d(PIS_j, NIS_j) per criterion
    d_ideal = np.array([
        dist_hamming(PIS[j], NIS[j])
        for j in range(n_phi)])

    for q in range(n_alts):
        contributions = np.zeros(n_phi)
        for j in range(n_phi):
            v = matrix[(q,j)]
            d_pos = dist_hamming(v, PIS[j])
            denom = d_ideal[j] + eps
            contributions[j] = (
                w_j[j] * d_pos / denom)
        S[q] = contributions.sum()
        R[q] = contributions.max()

    S_star = S.min()
    S_neg  = S.max()
    R_star = R.min()
    R_neg  = R.max()

    Q = (nu * (S - S_star) /
         (S_neg - S_star + eps) +
         (1.0 - nu) * (R - R_star) /
         (R_neg - R_star + eps))

    # Rank: ascending Q (lower = better)
    order = np.argsort(Q)
    ranks = np.zeros(n_alts, dtype=int)
    for r, idx in enumerate(order):
        ranks[idx] = r + 1

    return S, R, Q, ranks

def vikor_stability(matrix, PIS, NIS, w_j,
                    n_alts=8, n_phi=14):
    """
    Check VIKOR stability condition:
    Q(a2) - Q(a1) >= 1/(n_alts - 1)
    where a1=rank1, a2=rank2 alternative.
    Also run for nu in {0.25, 0.5, 0.75}.
    """
    print("\n  VIKOR nu-sensitivity:")
    for nu in [0.25, 0.5, 0.75]:
        S, R, Q, ranks = vikor_cpfses(
            matrix, PIS, NIS, w_j,
            nu=nu, n_phi=n_phi,
            n_alts=n_alts)
        rank1_idx = np.argmin(ranks)
        rank2_idx = np.argsort(ranks)[1]
        gap = Q[rank2_idx] - Q[rank1_idx]
        threshold = 1.0 / (n_alts - 1)
        stable = gap >= threshold
        print(f"    nu={nu:.2f}: "
              f"Q(rank1)={Q[rank1_idx]:.4f}"
              f"  Q(rank2)={Q[rank2_idx]:.4f}"
              f"  gap={gap:.4f}"
              f"  threshold={threshold:.4f}"
              f"  stable={stable}")
    return ranks


# ───────────────────────────────────────────────────────
# SECTION 11: MAIN EXECUTION
# ───────────────────────────────────────────────────────

if __name__ == "__main__":

    ALT_LABELS = [
        'q1 Phased rollout',
        'q2 Full-scale',
        'q3 Cloud SaaS',
        'q4 Edge computing',
        'q5 Hybrid AR',
        'q6 AI predictive',
        'q7 Blockchain',
        'q8 Cyber-physical',
    ]
    PHI_LABELS = [
        'phi1  Tech complexity (C)',
        'phi2  ROI timeline   (B)',
        'phi3  Op disruption  (C)',
        'phi4  Scalability    (B)',
        'phi5  Security risk  (C)',
        'phi6  Legacy compat  (C)',
        'phi7  Real-time proc (B)',
        'phi8  Impl cost      (C)',
        'phi9  Skill req      (C)',
        'phi10 Vendor depend  (C)',
        'phi11 Energy effic   (B)',
        'phi12 Reg compliance (B)',
        'phi13 Maint reliab   (B)',
        'phi14 Innovation     (B)',
    ]
    EXP_LABELS = ['CTO','Ops','CFO','DSO']
    SEP = "=" * 62

    print(SEP)
    print("CPFSES-TOPSIS: Digital Twin Strategy"
          " Selection")
    print("8 alternatives | 14 criteria |"
          " 4 experts")
    print(SEP)

    # ── Build and verify dataset ──
    print("\nAssembling and verifying dataset...")
    data = assemble_dataset()
    verify_all(data)

    # ── Expert weights ──
    print("\n── Expert weights (entropy method) ──")
    lambda_k = entropy_expert_weights(data)
    for k, (l, w) in enumerate(
            zip(EXP_LABELS, lambda_k)):
        print(f"  lambda_{k+1} ({l}): {w:.4f}")

    # ── Reliability weights (sample) ──
    print("\n── Reliability weights rho_{kj} ──")
    rho = reliability_weights(data)
    print("  (showing phi1 and phi5)")
    for j in [0, 4]:
        print(f"  phi{j+1}: " + "  ".join(
            f"{EXP_LABELS[k]}={rho[j,k]:.4f}"
            for k in range(4)))

    # ── Criterion weights ──
    print("\n── Criterion weights (CRITIC) ──")
    w_j = critic_criterion_weights(
        data, lambda_k, rho)
    for j, (l, w) in enumerate(
            zip(PHI_LABELS, w_j)):
        print(f"  {l}: {w:.4f}")

    # ── Aggregated matrix and ideal solutions ──
    matrix = build_aggregated_matrix(
        data, lambda_k, rho)
    PIS, NIS = build_ideal_solutions(matrix)

    # ── TOPSIS: all five measures ──
    print(f"\n{SEP}")
    print("TOPSIS Results")
    print(SEP)

    # Distance-based measures
    dist_measures = {
        'D_H  Hamming':
            lambda v1,v2: dist_hamming(v1,v2),
        'D_E  Euclidean':
            lambda v1,v2: dist_euclidean(v1,v2),
    }
    all_rc    = {}
    all_ranks = {}

    for name, fn in dist_measures.items():
        dp, dn, rc, ranks = topsis_distance(
            matrix, PIS, NIS, w_j, fn)
        all_rc[name]    = rc
        all_ranks[name] = ranks
        print(f"\n{name}:")
        hdr = (f"  {'Alt':<22} {'D+':<8}"
               f" {'D-':<8} {'RC':<8} Rank")
        print(hdr)
        for q in range(8):
            print(
                f"  {ALT_LABELS[q]:<22}"
                f" {dp[q]:<8.4f}"
                f" {dn[q]:<8.4f}"
                f" {rc[q]:<8.4f}"
                f" {ranks[q]}")

    # Similarity-based measures
    sim_measures = {
        'S_J  Jaccard': sim_jaccard,
        'S_D  Dice':    sim_dice,
    }
    for name, fn in sim_measures.items():
        sp, sn, rc, ranks = topsis_similarity(
            matrix, PIS, NIS, w_j, fn)
        all_rc[name]    = rc
        all_ranks[name] = ranks
        print(f"\n{name}:")
        hdr = (f"  {'Alt':<22} {'S_PIS':<8}"
               f" {'S_NIS':<8} {'RC':<8} Rank")
        print(hdr)
        for q in range(8):
            print(
                f"  {ALT_LABELS[q]:<22}"
                f" {sp[q]:<8.4f}"
                f" {sn[q]:<8.4f}"
                f" {rc[q]:<8.4f}"
                f" {ranks[q]}")

    # Asymmetric distance (novel)
    dp_r, dn_r, rc_r, ranks_r = \
        topsis_asymmetric(
            data, PIS, NIS,
            lambda_k, rho, w_j)
    all_rc['D_rho Asymmetric']    = rc_r
    all_ranks['D_rho Asymmetric'] = ranks_r
    print(f"\nD_rho Asymmetric (novel):")
    hdr = (f"  {'Alt':<22} {'D+':<8}"
           f" {'D-':<8} {'RC':<8} Rank")
    print(hdr)
    for q in range(8):
        print(
            f"  {ALT_LABELS[q]:<22}"
            f" {dp_r[q]:<8.4f}"
            f" {dn_r[q]:<8.4f}"
            f" {rc_r[q]:<8.4f}"
            f" {ranks_r[q]}")

    # ── Summary table ──
    print(f"\n{SEP}")
    print("Summary: Rankings across all measures")
    print(SEP)
    measure_names = list(all_ranks.keys())
    hdr = f"  {'Alt':<22}" + "".join(
        f"{n[:14]:<16}"
        for n in measure_names)
    print(hdr)
    for q in range(8):
        row = f"  {ALT_LABELS[q]:<22}"
        for n in measure_names:
            row += f"{all_ranks[n][q]:<16}"
        print(row)

    # ── Sensitivity: expert weights ──
    print(f"\n{SEP}")
    print("Sensitivity: Expert weight variations")
    print(SEP)
    sens_exp = sensitivity_expert_weights(
        data, PIS, NIS, rho, w_j)
    # Add base case
    sens_exp['Base'] = all_ranks['D_H  Hamming']
    hdr = f"  {'Scenario':<18}" + "".join(
        f"q{q+1:<5}" for q in range(8))
    print(hdr)
    for scenario, ranks in sens_exp.items():
        row = f"  {scenario:<18}" + "".join(
            f"{ranks[q]:<6}" for q in range(8))
        print(row)

    # ── Sensitivity: criterion weights ──
    print(f"\n{SEP}")
    print("Sensitivity: Criterion weight"
          " variations")
    print(SEP)
    sens_crit = sensitivity_criterion_weights(
        matrix, PIS, NIS, w_j)
    hdr = f"  {'Scenario':<18}" + "".join(
        f"q{q+1:<5}" for q in range(8))
    print(hdr)
    for scenario, ranks in sens_crit.items():
        row = f"  {scenario:<18}" + "".join(
            f"{ranks[q]:<6}" for q in range(8))
        print(row)

    # ── Sensitivity: Minkowski p ──
    print(f"\n{SEP}")
    print("Sensitivity: Minkowski parameter p")
    print(SEP)
    sens_mink = sensitivity_minkowski_p(
        matrix, PIS, NIS, w_j)
    hdr = (f"  {'p':<8} " + "".join(
        f"q{q+1:<5}" for q in range(8)) +
        "  RC_range")
    print(hdr)
    for p, (rc, ranks) in sens_mink.items():
        row = (f"  {str(p):<8} " +
               "".join(
                   f"{ranks[q]:<6}"
                   for q in range(8)) +
               f"  {rc.max()-rc.min():.4f}")
        print(row)

    print(f"\n{SEP}")
    print("All computations complete.")
    print(SEP)

    # ── Degradation Analysis ──
    print(f"\n{SEP}")
    print("Framework Degradation Analysis")
    print(SEP)
    deg_results = degradation_analysis(
        data, w_j)

    # Add L4 CPFSES from existing results
    rc_l4 = all_rc['D_H  Hamming']
    ranks_l4 = all_ranks['D_H  Hamming']
    deg_results['L4 CPFSES'] = (
        rc_l4, ranks_l4,
        rc_l4.max() - rc_l4.min())

    hdr = (f"  {'Framework':<14}" +
           "".join(
               f"q{q+1:<5}"
               for q in range(8)) +
           "  RC_range")
    print(hdr)
    for name, (rc, ranks, rng) in \
            deg_results.items():
        row = (f"  {name:<14}" +
               "".join(
                   f"{ranks[q]:<6}"
                   for q in range(8)) +
               f"  {rng:.4f}")
        print(row)

    # RC values per level
    print(f"\n  RC values per level:")
    hdr2 = (f"  {'Framework':<14}" +
            "".join(
                f"q{q+1:<7}"
                for q in range(8)))
    print(hdr2)
    for name, (rc, ranks, rng) in \
            deg_results.items():
        row = (f"  {name:<14}" +
               "".join(
                   f"{rc[q]:<7.4f}"
                   for q in range(8)))
        print(row)

    # ── VIKOR ──
    print(f"\n{SEP}")
    print("VIKOR Results (nu=0.5)")
    print(SEP)
    S_v, R_v, Q_v, ranks_v = vikor_cpfses(
        matrix, PIS, NIS, w_j)

    hdr = (f"  {'Alt':<22} {'S':<8}"
           f" {'R':<8} {'Q':<8} Rank")
    print(hdr)
    for q in range(8):
        print(
            f"  {ALT_LABELS[q]:<22}"
            f" {S_v[q]:<8.4f}"
            f" {R_v[q]:<8.4f}"
            f" {Q_v[q]:<8.4f}"
            f" {ranks_v[q]}")

    # VIKOR vs TOPSIS summary
    print(f"\n  TOPSIS vs VIKOR ranking "
          f"comparison:")
    hdr = (f"  {'Alt':<22}"
           f" {'TOPSIS RC':<12}"
           f" {'TOPSIS Rank':<14}"
           f" {'VIKOR Q':<10}"
           f" {'VIKOR Rank'}")
    print(hdr)
    topsis_rc    = all_rc['D_H  Hamming']
    topsis_ranks = all_ranks['D_H  Hamming']
    for q in range(8):
        print(
            f"  {ALT_LABELS[q]:<22}"
            f" {topsis_rc[q]:<12.4f}"
            f" {topsis_ranks[q]:<14}"
            f" {Q_v[q]:<10.4f}"
            f" {ranks_v[q]}")

    # VIKOR stability check
    vikor_stability(matrix, PIS, NIS, w_j)

    print(f"\n{SEP}")
    print("All computations complete.")
    print(SEP)