# src/scoring/tbd_viterbi.py
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class TBDViterbiParams:
    # Neighborhood limits per frame (in bins)
    r_max_bins: int = 2
    d_max_bins: int = 1
    # Transition penalties
    lambda_v: float = 0.15  # range velocity penalty |Δr|
    lambda_d: float = 0.05  # doppler velocity penalty |Δd|
    lambda_a: float = 0.05  # range acceleration penalty |Δr - Δr_prev|
    # Pruning
    top_p_per_frame: int = 512
    # Multi-path extraction
    max_paths: int = 1
    tube_radius: int = 2  # radius in both (d,r) for masking; 0 => path cells only
    # Robustness
    trim_quantile: float = (
        0.05  # fraction of worst frames to drop in presence normalization (legacy)
    )
    # Start behavior (allow birth at any time step)
    allow_start: bool = True
    start_bonus: float = 0.0  # additive bonus (log-space) for starting a new path at t
    # Numerics
    epsilon: float = 1e-12  # floor for probabilities before log
    # Fallback aggregator (top-K mean) if TBD fails
    fallback_topk_frac: float = 0.75
    # Reduction over multi-path presence scores: "max" or "mean"
    reduce: str = "max"

    # -------- New presence controls (improves Pd) --------
    # Presence is computed on the ACTIVE segment only (birth_t..T-1).
    # "topk_mean_active": mean of top-k fraction of centered log-likelihood over active frames (recommended)
    # "trimmed_mean":     mean after dropping worst q fraction (legacy)
    presence_mode: str = "topk_mean_active"
    presence_topk_frac_active: float = (
        0.35  # fraction of active frames to average (0<frac<=1)
    )
    presence_trim_q: float = (
        0.05  # for "trimmed_mean": drop worst q fraction (0<=q<0.5)
    )


@dataclass
class PathResult:
    d_idx: np.ndarray  # (T,) doppler indices
    r_idx: np.ndarray  # (T,) range indices
    dr: np.ndarray  # (T,) Δr per step (0 at t=0)
    dd: np.ndarray  # (T,) Δd per step (0 at t=0)
    node_log: np.ndarray  # (T,) log p*D*R along path
    trans_cost: np.ndarray  # (T-1,) transition cost per step
    total_node_log: float
    total_trans_cost: float
    total_score: float  # DP objective = total_node_log - total_trans_cost
    presence_score: float  # populated by caller
    meta: Dict[str, float]


def _top_p_indices_per_frame(
    node_log: np.ndarray, P: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    T, D, R = node_log.shape
    P = int(max(1, min(P, D * R)))
    idx_d = np.zeros((T, P), dtype=np.int32)
    idx_r = np.zeros((T, P), dtype=np.int32)
    vals = np.full((T, P), -np.inf, dtype=np.float32)
    for t in range(T):
        flat = node_log[t].reshape(-1)
        if P < flat.size:
            kk = np.argpartition(flat, -P)[-P:]
        else:
            kk = np.arange(flat.size, dtype=np.int64)
        order = np.argsort(flat[kk], kind="mergesort")[::-1]
        kk = kk[order]
        v = flat[kk].astype(np.float32, copy=False)
        d = (kk // R).astype(np.int32, copy=False)
        r = (kk % R).astype(np.int32, copy=False)
        n = kk.size
        idx_d[t, :n] = d
        idx_r[t, :n] = r
        vals[t, :n] = v
        if n < P:
            idx_d[t, n:] = -1
            idx_r[t, n:] = -1
            vals[t, n:] = -np.inf
    return idx_d, idx_r, vals


def _fallback_topk_mean(p: np.ndarray, topk_frac: float) -> float:
    T = p.shape[0]
    max_spatial = p.max(axis=(1, 2))  # (T,)
    frac = float(max(min(topk_frac, 1.0), 1.0 / max(T, 1)))
    k = max(1, int(round(frac * T)))
    topk = np.partition(max_spatial, -k)[-k:]
    return float(topk.mean())


def viterbi_paths(
    p_in: np.ndarray,
    params: TBDViterbiParams,
    return_all_meta: bool = False,
) -> Tuple[List[PathResult], Dict[str, float]]:
    t0_total = time.perf_counter()

    if p_in.ndim != 3:
        raise ValueError(f"p_in must be (T,D,R), got {p_in.shape}")
    T, D, R = map(int, p_in.shape)
    if T <= 0 or D <= 0 or R <= 0:
        return [], {"status": "empty"}

    eps = float(max(params.epsilon, 1e-16))
    p = np.maximum(np.asarray(p_in, dtype=np.float64), eps)
    baseline = math.log(1.0 / float(D * R))
    node_log_full = (np.log(p) - baseline).astype(np.float32, copy=False)  # (T,D,R)

    r_max = int(max(0, params.r_max_bins))
    d_max = int(max(0, params.d_max_bins))
    dr_vals = np.arange(-r_max, r_max + 1, dtype=np.int32)
    dd_vals = np.arange(-d_max, d_max + 1, dtype=np.int32)
    Kr = int(dr_vals.size)
    Kd = int(dd_vals.size)

    lam_a = float(max(params.lambda_a, 0.0))
    dr_prev_col = dr_vals.reshape(Kr, 1).astype(np.int32)
    dr_new_row = dr_vals.reshape(1, Kr).astype(np.int32)
    accel_penalty = lam_a * np.abs(dr_new_row - dr_prev_col).astype(np.float32)

    lam_v = float(max(params.lambda_v, 0.0))
    lam_d = float(max(params.lambda_d, 0.0))
    vel_penalty = lam_v * np.abs(dr_vals).reshape(1, Kr, 1).astype(
        np.float32
    ) + lam_d * np.abs(dd_vals).reshape(1, 1, Kd).astype(np.float32)

    extracted: List[PathResult] = []
    node_log_work = node_log_full.copy()

    max_paths = int(max(1, params.max_paths))
    for path_idx in range(max_paths):
        t_pass = time.perf_counter()

        d_beam, r_beam, v_beam = _top_p_indices_per_frame(
            node_log_work, params.top_p_per_frame
        )  # (T,P)
        P = d_beam.shape[1]
        if P == 0 or np.all(v_beam <= -1e30):
            break

        prev_index_maps: List[np.ndarray] = []
        for t in range(T):
            prev_map = np.full((D, R), -1, dtype=np.int32)
            for j in range(P):
                dj = int(d_beam[t, j])
                rj = int(r_beam[t, j])
                if dj >= 0 and rj >= 0:
                    prev_map[dj, rj] = j
            prev_index_maps.append(prev_map)

        bp_state_list: List[np.ndarray] = []
        bp_drprev_list: List[np.ndarray] = []
        bp_ddprev_list: List[np.ndarray] = []
        V_prev: Optional[np.ndarray] = None

        base0 = v_beam[0].astype(np.float32, copy=False)
        V_prev = (
            (base0[:, None, None] + float(params.start_bonus))
            .repeat(Kr, axis=1)
            .repeat(Kd, axis=2)
        )
        bp_state_list.append(np.full((P, Kr, Kd), -1, dtype=np.int32))
        bp_drprev_list.append(np.zeros((P, Kr, Kd), dtype=np.int16))
        bp_ddprev_list.append(np.zeros((P, Kr, Kd), dtype=np.int16))

        for t in range(1, T):
            d_curr = d_beam[t].astype(np.int32, copy=False)  # (P,)
            r_curr = r_beam[t].astype(np.int32, copy=False)  # (P,)
            s_node = v_beam[t].astype(np.float32, copy=False)  # (P,)

            if params.allow_start:
                V_cur = (
                    (s_node[:, None, None] + float(params.start_bonus))
                    .repeat(Kr, axis=1)
                    .repeat(Kd, axis=2)
                )
                bp_s_arr = np.full((P, Kr, Kd), -1, dtype=np.int32)
                bp_rp_arr = np.zeros((P, Kr, Kd), dtype=np.int16)
                bp_dp_arr = np.zeros((P, Kr, Kd), dtype=np.int16)
            else:
                V_cur = np.full((P, Kr, Kd), -np.inf, dtype=np.float32)
                bp_s_arr = np.full((P, Kr, Kd), -1, dtype=np.int32)
                bp_rp_arr = np.zeros((P, Kr, Kd), dtype=np.int16)
                bp_dp_arr = np.zeros((P, Kr, Kd), dtype=np.int16)

            prev_index = prev_index_maps[t - 1]

            M = V_prev.max(axis=2)  # (P,Kr)
            arg_dd = V_prev.argmax(axis=2).astype(np.int16, copy=False)  # (P,Kr)

            temp = M[:, :, None] - accel_penalty[None, :, :]  # (P,Kr_prev,Kr_new)
            T_acc = temp.max(axis=1)  # (P,Kr_new)
            arg_rprev = temp.argmax(axis=1).astype(np.int16, copy=False)

            dj = d_curr[:, None] - dd_vals[None, :]  # (P,Kd)
            rj = r_curr[:, None] - dr_vals[None, :]  # (P,Kr)
            valid_d = (dj >= 0) & (dj < D)
            valid_r = (rj >= 0) & (rj < R)
            valid = valid_r[:, :, None] & valid_d[:, None, :]

            dj_exp = np.broadcast_to(dj[:, None, :], (P, Kr, Kd))
            rj_exp = np.broadcast_to(rj[:, :, None], (P, Kr, Kd))
            dj_clamped = np.clip(dj_exp, 0, D - 1)
            rj_clamped = np.clip(rj_exp, 0, R - 1)

            j_idx = prev_index[dj_clamped, rj_clamped]
            j_idx = np.where(valid, j_idx, -1)

            j_idx_clamped = np.maximum(j_idx, 0)
            ir_grid = np.broadcast_to(
                np.arange(Kr, dtype=np.int32)[None, :, None], (P, Kr, Kd)
            )
            base_map = T_acc[j_idx_clamped, ir_grid]  # (P,Kr,Kd)

            s_b = s_node[:, None, None]
            val_map = s_b + base_map - vel_penalty  # (P,Kr,Kd)
            j_valid = valid & (j_idx >= 0)
            val_map = np.where(j_valid, val_map, -np.inf)

            mask_improve = val_map > V_cur
            if mask_improve.any():
                V_cur = np.where(mask_improve, val_map, V_cur)
                rprev_idx = arg_rprev[j_idx_clamped, ir_grid]
                ddprev_idx = arg_dd[j_idx_clamped, rprev_idx]
                bp_s_arr = np.where(mask_improve, j_idx, bp_s_arr)
                bp_rp_arr = np.where(
                    mask_improve, rprev_idx.astype(np.int16), bp_rp_arr
                )
                bp_dp_arr = np.where(
                    mask_improve, ddprev_idx.astype(np.int16), bp_dp_arr
                )

            V_prev = V_cur
            bp_state_list.append(bp_s_arr)
            bp_drprev_list.append(bp_rp_arr)
            bp_ddprev_list.append(bp_dp_arr)

        idx_flat = int(np.argmax(V_prev))
        i_last, ir_last, idd_last = np.unravel_index(idx_flat, V_prev.shape)
        best_val = float(V_prev[i_last, ir_last, idd_last])
        if not math.isfinite(best_val):
            break

        d_path = np.zeros((T,), dtype=np.int32)
        r_path = np.zeros((T,), dtype=np.int32)
        dr_path = np.zeros((T,), dtype=np.int16)
        dd_path = np.zeros((T,), dtype=np.int16)
        trans_cost = np.zeros((max(T - 1, 0),), dtype=np.float32)
        node_log_path = np.zeros((T,), dtype=np.float32)

        i_cur = int(i_last)
        ir_cur = int(ir_last)
        idd_cur = int(idd_last)
        birth_t_local = 0

        for t in range(T - 1, -1, -1):
            d_i = int(d_beam[t, i_cur])
            r_i = int(r_beam[t, i_cur])
            d_path[t] = d_i
            r_path[t] = r_i
            node_log_path[t] = float(v_beam[t, i_cur])

            if t == 0:
                birth_t_local = 0
                break

            bp_s_t = bp_state_list[t]
            bp_rp_t = bp_drprev_list[t]
            bp_dp_t = bp_ddprev_list[t]

            j_prev = int(bp_s_t[i_cur, ir_cur, idd_cur])
            ir_prev = int(bp_rp_t[i_cur, ir_cur, idd_cur])
            idd_prev = int(bp_dp_t[i_cur, ir_cur, idd_cur])

            dr_step = int(dr_vals[ir_cur])
            dd_step = int(dd_vals[idd_cur])
            dr_path[t] = dr_step
            dd_path[t] = dd_step

            tr = lam_v * abs(dr_step) + lam_d * abs(dd_step)
            if j_prev >= 0:
                dr_prev_val = int(dr_vals[ir_prev])
                tr += lam_a * abs(dr_step - dr_prev_val)
            trans_cost[t - 1] = float(tr)

            if j_prev < 0:
                birth_t_local = t
                # Fill pre-birth with the birth state (constant),
                # so diagnostics (span/in-window) are meaningful
                for k in range(t - 1, -1, -1):
                    d_path[k] = d_i
                    r_path[k] = r_i
                break

            i_cur, ir_cur, idd_cur = j_prev, ir_prev, idd_prev

        total_node_log = float(node_log_path.sum(dtype=np.float64))
        total_trans_cost = float(trans_cost.sum(dtype=np.float64))
        total_score = total_node_log - total_trans_cost

        # (presence_score will be filled by caller using chosen presence mode)
        res = PathResult(
            d_idx=d_path.copy(),
            r_idx=r_path.copy(),
            dr=dr_path.copy(),
            dd=dd_path.copy(),
            node_log=node_log_path.copy(),
            trans_cost=trans_cost.copy(),
            total_node_log=total_node_log,
            total_trans_cost=total_trans_cost,
            total_score=total_score,
            presence_score=0.0,
            meta={
                "P": float(P),
                "Kr": float(Kr),
                "Kd": float(Kd),
                "t_dp_ms": float((time.perf_counter() - t_pass) * 1e3),
                "max_abs_dr_bins": float(
                    np.max(np.abs(dr_path[1:])) if T >= 2 else 0.0
                ),
                "max_abs_acc_bins2": (
                    float(
                        np.max(np.abs((dr_path[2:] - dr_path[1:-1]).astype(np.int32)))
                    )
                    if T >= 3
                    else 0.0
                ),
                "birth_t": float(birth_t_local),
                "active_len": float(max(0, T - int(birth_t_local))),
                "active_frac": float(max(0, T - int(birth_t_local)) / max(T, 1)),
            },
        )

        # NEW: default presence for direct viterbi_paths() callers:
        # presence ≈ geometric mean of per-frame probabilities along the path,
        # which equals exp(mean(node_log)) because node_log = log(p * D * R).
        if res.node_log.size > 0:
            res.presence_score = float(np.exp(np.mean(res.node_log)))
        else:
            res.presence_score = 0.0

        extracted.append(res)

        rad = int(max(0, params.tube_radius))
        if rad > 0:
            for t in range(T):
                d0 = max(0, int(res.d_idx[t]) - rad)
                d1 = min(D - 1, int(res.d_idx[t]) + rad)
                r0 = max(0, int(res.r_idx[t]) - rad)
                r1 = min(R - 1, int(res.r_idx[t]) + rad)
                node_log_work[t, d0 : d1 + 1, r0 : r1 + 1] = math.log(eps) - baseline
        else:
            for t in range(T):
                node_log_work[t, int(res.d_idx[t]), int(res.r_idx[t])] = (
                    math.log(eps) - baseline
                )

    meta = {
        "status": ("ok" if extracted else "no_paths"),
        "paths_found": int(len(extracted)),
        "t_total_ms": float((time.perf_counter() - t0_total) * 1e3),
    }
    return extracted, meta


def tbd_viterbi_score(
    p_in: np.ndarray,
    params: TBDViterbiParams,
    *,
    check_and_softmax: bool = True,
    beta_if_unnormalized: float = 10.0,
    norm_atol: float = 1e-3,
    norm_rtol: float = 1e-3,
) -> Tuple[float, List[PathResult], Dict[str, float]]:
    """
    Robust wrapper:
      - Ensures per-frame normalization over (D,R). If input looks like a heatmap/DT or sums differ from 1, applies per-frame softmax(-beta*x).
      - Runs Viterbi DP to get best path(s).
      - Presence on the ACTIVE segment (birth_t..T-1):
          * 'topk_mean_active'  -> top-K mean of PROBABILITY along the path's active segment.
          * 'trimmed_mean'      -> mean of centered node_log over active segment, after dropping worst q fraction.
        Reduce over multiple paths by 'max' or 'mean'.
      - If DP yields no path, fall back to per-frame Top-K mean in probability space.

    Returns:
      score: float presence (larger is better).
      paths, meta: best path(s) and useful flags.
    """
    meta: Dict[str, float | int | bool | str] = {}
    x = np.asarray(p_in, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"tbd_viterbi_score: expected (T,D,R), got {x.shape}")

    T, D, R = x.shape
    sums = x.sum(axis=(1, 2)) if x.size > 0 else np.array([0.0])
    max_val = float(np.max(x)) if x.size > 0 else 0.0
    normalized = np.allclose(sums, 1.0, rtol=norm_rtol, atol=norm_atol)

    did_softmax = False
    did_renorm = False

    if check_and_softmax and (not normalized or max_val > 0.5):
        beta = float(beta_if_unnormalized)
        x2 = x.reshape(T, D * R)
        x2 = x2 - x2.min(axis=1, keepdims=True)
        logits = -beta * x2
        logits = logits - logits.max(axis=1, keepdims=True)
        np.exp(logits, out=logits)
        sums2 = logits.sum(axis=1, keepdims=True)
        logits /= np.maximum(sums2, 1e-12)
        x = logits.reshape(T, D, R)
        did_softmax = True
        sums = x.sum(axis=(1, 2))
        max_val = float(np.max(x))

    if not np.allclose(sums, 1.0, rtol=norm_rtol, atol=norm_atol):
        x = x / np.maximum(sums.reshape(T, 1, 1), 1e-12)
        did_renorm = True

    meta["input_max_val"] = float(max_val)
    meta["input_sum_min"] = float(sums.min() if sums.size > 0 else 0.0)
    meta["input_sum_max"] = float(sums.max() if sums.size > 0 else 0.0)
    meta["softmax_applied"] = bool(did_softmax)
    meta["renorm_applied"] = bool(did_renorm)
    meta["beta_if_unnormalized"] = float(beta_if_unnormalized)
    meta["check_and_softmax"] = bool(check_and_softmax)

    # Run DP on probabilities
    paths, meta_dp = viterbi_paths(x.astype(np.float32, copy=False), params)
    meta.update(meta_dp)

    # Fallback: no paths -> per-frame top-K mean on probability
    if not paths:
        fallback = _fallback_topk_mean(x, params.fallback_topk_frac)
        meta["fallback"] = True
        meta["presence_mode"] = "fallback_topk_frames"
        return float(fallback), [], meta

    # ----- Presence on active segment -----
    def _birth_t_of(pr: PathResult) -> int:
        t0 = pr.meta.get("birth_t", 0.0)
        try:
            t0 = int(round(float(t0)))
        except Exception:
            t0 = 0
        return max(0, min(T - 1, t0))

    # Probability-domain top-K mean along the path's active segment
    def presence_topk_mean_active_prob(pr: PathResult) -> float:
        t0 = _birth_t_of(pr)
        if t0 >= T:
            return 0.0
        t_idx = np.arange(t0, T, dtype=np.int64)
        p_along = x[
            t_idx,
            pr.d_idx[t0:].astype(np.int64, copy=False),
            pr.r_idx[t0:].astype(np.int64, copy=False),
        ]
        n = p_along.size
        if n == 0:
            return 0.0
        frac = float(
            np.clip(
                getattr(params, "presence_topk_frac_active", 0.35), 1.0 / max(n, 1), 1.0
            )
        )
        k = max(1, int(round(frac * n)))
        vals = np.partition(p_along, -k)[-k:]
        return float(np.mean(vals))

    # Legacy: log-centered trimmed mean on active segment
    def presence_trimmed_log_centered(pr: PathResult) -> float:
        t0 = _birth_t_of(pr)
        node_log_active = pr.node_log[t0:].astype(np.float64, copy=False)
        if node_log_active.size == 0:
            return -np.inf
        q = float(
            np.clip(getattr(params, "presence_trim_q", params.trim_quantile), 0.0, 0.49)
        )
        K = int(round(q * node_log_active.size))
        if K > 0:
            keep = np.sort(node_log_active)[K:]
            return (
                float(np.mean(keep))
                if keep.size > 0
                else float(np.mean(node_log_active))
            )
        else:
            return float(np.mean(node_log_active))

    if getattr(params, "presence_mode", "topk_mean_active") == "topk_mean_active":
        pres_list = [presence_topk_mean_active_prob(pr) for pr in paths]
        meta["presence_mode"] = "path_topk_mean_active_segment"
    else:
        pres_list = [presence_trimmed_log_centered(pr) for pr in paths]
        meta["presence_mode"] = "path_trimmed_mean_active_log"

    # store path presence scores for telemetry
    for pr, s in zip(paths, pres_list):
        pr.presence_score = float(s)

    score = (
        float(np.mean(pres_list))
        if params.reduce == "mean"
        else float(np.max(pres_list))
    )
    meta["fallback"] = False
    meta["suspicious_score_gt_0"] = bool(score > 0.0)
    return score, paths, meta
