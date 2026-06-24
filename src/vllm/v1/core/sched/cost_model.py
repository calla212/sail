import heapq
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


class CostModel:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self, inf_token_budget, chunked_prefill_size=None):
        if getattr(self, "_initialized", False):
            return

        self.inf_const = float(os.getenv("SCHED_COST_MODEL_INF_CONST", "0.016"))
        self.inf_per_token = float(
            os.getenv("SCHED_COST_MODEL_INF_PER_TOKEN", "0.000026"))
        self.inf_small_const = float(
            os.getenv("SCHED_COST_MODEL_INF_SMALL_CONST", "0.008"))
        self.inf_small_per_token = float(
            os.getenv("SCHED_COST_MODEL_INF_SMALL_PER_TOKEN", "0.000097"))
        self.rec_const = float(os.getenv("SCHED_COST_MODEL_REC_CONST", "0.027"))
        self.rec_per_token = float(
            os.getenv("SCHED_COST_MODEL_REC_PER_TOKEN", "0.0000061"))

        self.inf_token_budget = (
            inf_token_budget if inf_token_budget is not None else 8192)
        self.chunked_prefill_size = max(
            chunked_prefill_size if chunked_prefill_size is not None else 512,
            512)
        print(
            "[Init CostModel] "
            f"inf_token_budget: {self.inf_token_budget}, "
            f"chunked_prefill_size: {self.chunked_prefill_size}")

        self.inf_time = 0.0
        self.inf_token = 0
        self.rec_time = 0.0
        self.recomp_token = 0
        self.t_max = 0.4

        self.enable_calibration = (
            os.getenv("ENABLE_ONLINE_COST", "False") == "True")
        self.enable_monitoring = True
        self.prediction_errors = []
        self.iteration_count = 0

        self._calib_warmup = 2
        self._calib_inf_count = 0
        self._calib_inf_small_count = 0
        self._calib_inf_large_count = 0
        self._calib_rec_count = 0
        self._calib_token_center = 2048.0
        self._calib_token_scale = 4096.0
        self._calib_small_token_threshold = 128
        self._calib_small_token_min_interval = 2
        self._calib_rec_min_time_s = 0.005
        self._calib_max_abs_err = 0.05
        self._calib_max_rel_err = 0.80
        self._calib_lam_small = 0.998
        self._calib_lam_large = 0.990

        self._calib_rec_const_bounds = (0.015, 0.050)
        self._calib_rec_per_token_bounds = (0.000002, 0.000012)
        self._calib_inf_const_bounds = (0.006, 0.030)
        self._calib_inf_per_token_bounds = (0.000015, 0.000060)
        self._calib_inf_small_const_bounds = (0.004, 0.014)
        self._calib_inf_small_per_token_bounds = (0.000040, 0.000150)

        self._calib_inf_small_theta = self._make_linear_theta(
            self.inf_small_const, self.inf_small_per_token)
        self._calib_inf_large_theta = self._make_linear_theta(
            self.inf_const, self.inf_per_token)
        self._calib_inf_theta = self._calib_inf_large_theta
        self._calib_rec_theta = self._make_linear_theta(
            self.rec_const, self.rec_per_token)
        self._calib_inf_small_P = np.eye(2, dtype=np.float64)
        self._calib_inf_large_P = np.eye(2, dtype=np.float64)
        self._calib_inf_P = np.eye(2, dtype=np.float64)
        self._calib_rec_P = np.eye(2, dtype=np.float64)

        self._calib_rec_small_token_skip = 0
        self._calib_inf_small_token_skip = 0

        self.last_inf_token = None
        self.last_recomp_token = None

        self.ttft_limit = float(os.getenv("TTFT_LIMIT", "1.0"))
        self.tbt_limit = float(os.getenv("TBT_LIMIT", "1.0"))
        assert self.tbt_limit <= self.ttft_limit, (
            "TBT_LIMIT should be less than or equal to TTFT_LIMIT")

        self._initialized = True

    def get_inf_cost(self, token_num):
        if token_num is None or token_num <= 0:
            return 0.0
        if token_num < self._calib_small_token_threshold:
            return self.inf_small_const + self.inf_small_per_token * token_num
        return self.inf_const + self.inf_per_token * token_num

    def get_recomp_cost(self, token_num):
        if token_num is None or token_num <= 0:
            return 0.0
        return self.rec_const + self.rec_per_token * token_num

    def reset_budget(self, decode_used=0):
        self.inf_time = self.get_inf_cost(decode_used)
        self.inf_token = decode_used
        self.rec_time = 0.0
        self.recomp_token = 0

    def get_total_time(self) -> float:
        return (self.get_recomp_cost(self.recomp_token) +
                self.get_inf_cost(self.inf_token))

    def _build_token_feature(self, tokens: int) -> np.ndarray:
        return np.array([
            1.0,
            (float(tokens) - self._calib_token_center) /
            self._calib_token_scale,
        ],
                        dtype=np.float64)

    def _make_linear_theta(self, const: float, per_token: float) -> np.ndarray:
        return np.array([
            float(const) + float(per_token) * self._calib_token_center,
            float(per_token) * self._calib_token_scale,
        ],
                        dtype=np.float64)

    def _recover_linear_params(self,
                               theta: np.ndarray) -> tuple[float, float]:
        const = float(theta[0] - theta[1] * self._calib_token_center /
                      self._calib_token_scale)
        per_token = float(theta[1] / self._calib_token_scale)
        return const, per_token

    def _clamp_linear_params(
        self,
        const: float,
        per_token: float,
        const_bounds: tuple[float, float],
        per_token_bounds: tuple[float, float],
    ) -> tuple[float, float, bool]:
        clamped_const = min(max(float(const), const_bounds[0]),
                            const_bounds[1])
        clamped_per_token = min(max(float(per_token), per_token_bounds[0]),
                                per_token_bounds[1])
        changed = (clamped_const != float(const) or
                   clamped_per_token != float(per_token))
        return clamped_const, clamped_per_token, changed

    def _bounded_rls_update(
        self,
        theta: np.ndarray,
        p_matrix: np.ndarray,
        x: np.ndarray,
        y: float,
        lam: float,
        const_bounds: tuple[float, float],
        per_token_bounds: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray, float, float, bool]:
        next_theta, next_p = self._rls_update(theta, p_matrix, x, y, lam)
        const, per_token = self._recover_linear_params(next_theta)
        const, per_token, clamped = self._clamp_linear_params(
            const, per_token, const_bounds, per_token_bounds)
        if clamped:
            next_theta = self._make_linear_theta(const, per_token)
            next_p = p_matrix
        return next_theta, next_p, const, per_token, clamped

    def _should_accept_rls_sample(self, theta: np.ndarray, x: np.ndarray,
                                  y: float) -> bool:
        y_hat = float(x @ theta)
        abs_err = abs(y - y_hat)
        rel_err = abs_err / max(abs(y), 1e-9)
        return not (abs_err > self._calib_max_abs_err and
                    rel_err > self._calib_max_rel_err)

    def _should_skip_small_token_update(self, tokens: int, kind: str) -> bool:
        if tokens >= self._calib_small_token_threshold:
            return False

        if kind == "rec":
            self._calib_rec_small_token_skip += 1
            if self._calib_rec_small_token_skip < int(
                    self._calib_small_token_min_interval):
                return True
            self._calib_rec_small_token_skip = 0
            return False

        if kind == "inf":
            self._calib_inf_small_token_skip += 1
            if self._calib_inf_small_token_skip < int(
                    self._calib_small_token_min_interval):
                return True
            self._calib_inf_small_token_skip = 0

        return False

    def _token_based_lambda(self, tokens: int) -> float:
        z = ((float(tokens) - self._calib_token_center) /
             max(self._calib_token_scale, 1.0))
        s_val = np.tanh(z)
        lam = self._calib_lam_small - (
            self._calib_lam_small - self._calib_lam_large) * (
                s_val + 1.0) / 2.0
        return float(
            min(self._calib_lam_small, max(self._calib_lam_large, lam)))

    def _log_execution_comparison(self, recomp_time_s: Optional[float],
                                  inf_time_s: Optional[float]):
        predicted_time = self.get_total_time()
        recomp_time_s = 0.0 if recomp_time_s is None else recomp_time_s
        inf_time_s = 0.0 if inf_time_s is None else inf_time_s
        actual_time = recomp_time_s + inf_time_s
        error = actual_time - predicted_time
        error_pct = 100 * error / predicted_time if predicted_time > 0 else 0

        print(f"[SchedMonitor] Predicted time: {predicted_time:.4f}s")
        print(f"[SchedMonitor] Actual time:    {actual_time:.4f}s")
        print(f"[SchedMonitor] Error: {error:+.4f}s ({error_pct:+.1f}%)")

        if recomp_time_s > 0 and self.last_recomp_token is not None:
            predicted_rec = self.get_recomp_cost(self.last_recomp_token)
            print(
                "[SchedMonitor]   Recompute: "
                f"predicted={predicted_rec:.4f}s, "
                f"actual={recomp_time_s:.4f}s, "
                f"error={recomp_time_s - predicted_rec:+.4f}s")

        if inf_time_s > 0 and self.last_inf_token is not None:
            predicted_inf = self.get_inf_cost(self.last_inf_token)
            print(
                "[SchedMonitor]   Inference: "
                f"predicted={predicted_inf:.4f}s, "
                f"actual={inf_time_s:.4f}s, "
                f"error={inf_time_s - predicted_inf:+.4f}s")

        self.prediction_errors.append({
            "iteration": self.iteration_count,
            "predicted": predicted_time,
            "actual": actual_time,
            "error": error,
            "error_pct": error_pct,
        })

        if len(self.prediction_errors) >= 5:
            recent_errors = self.prediction_errors[-5:]
            avg_error = np.mean([e["error"] for e in recent_errors])
            avg_error_pct = np.mean([e["error_pct"] for e in recent_errors])
            print("[SchedMonitor] Recent avg error (last 5): "
                  f"{avg_error:+.4f}s ({avg_error_pct:+.1f}%)")

    @staticmethod
    def _rls_update(theta: np.ndarray, p_matrix: np.ndarray, x: np.ndarray,
                    y: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
        if not (0.0 < lam <= 1.0):
            raise ValueError(f"lam must be in (0, 1], got {lam}")

        px = p_matrix @ x
        denom = lam + float(x @ px)
        if denom <= 1e-12:
            return theta, p_matrix

        gain = px / denom
        error = float(y) - float(x @ theta)
        theta = theta + gain * error
        p_matrix = (p_matrix - np.outer(gain, px)) / lam
        p_matrix = 0.5 * (p_matrix + p_matrix.T)
        return theta, p_matrix

    def update_after_execution(self, recomp_time_s: Optional[float],
                               inf_time_s: Optional[float]):
        if not self.enable_calibration:
            return

        if self.enable_monitoring:
            print("[CostModel Execution] "
                  f"recomp_time_s: {recomp_time_s}, inf_time_s: {inf_time_s}")
            self._log_execution_comparison(recomp_time_s, inf_time_s)

        rec_tokens = self.last_recomp_token
        if (recomp_time_s is not None and rec_tokens is not None
                and rec_tokens > 0 and recomp_time_s > 0):
            print("[CostModel Before Update] "
                  f"rec_time_s: {recomp_time_s:.4f} | "
                  f"rec_const: {self.rec_const:.6f} | "
                  f"rec_per_token: {self.rec_per_token:.8f}")

            if recomp_time_s < self._calib_rec_min_time_s:
                print("[CostModel Skip] "
                      f"rec_token: {rec_tokens} | "
                      f"rec_time_s: {recomp_time_s:.6f} below min")
            else:
                self._calib_rec_count += 1
                if (self._calib_rec_count > self._calib_warmup
                        and not self._should_skip_small_token_update(
                            rec_tokens, kind="rec")):
                    x = self._build_token_feature(rec_tokens)
                    y = float(recomp_time_s)
                    if self._should_accept_rls_sample(self._calib_rec_theta, x,
                                                      y):
                        lam = self._token_based_lambda(rec_tokens)
                        theta, p_matrix, rec_const, rec_per_token, clamped = (
                            self._bounded_rls_update(
                                self._calib_rec_theta,
                                self._calib_rec_P,
                                x,
                                y,
                                lam,
                                self._calib_rec_const_bounds,
                                self._calib_rec_per_token_bounds,
                            ))
                        self._calib_rec_theta = theta
                        self._calib_rec_P = p_matrix
                        self.rec_const = rec_const
                        self.rec_per_token = rec_per_token
                        clamp_msg = " | clamped=True" if clamped else ""
                        print("[CostModel Update] "
                              f"rec_token: {rec_tokens} | "
                              f"rec_time_s: {recomp_time_s:.4f} | "
                              f"rec_const: {self.rec_const:.6f} | "
                              f"rec_per_token: {self.rec_per_token:.8f}"
                              f"{clamp_msg}")
                    else:
                        print("[CostModel Skip] "
                              f"rec_token: {rec_tokens} | "
                              f"rec_time_s: {recomp_time_s:.4f} rejected")

        inf_tokens = self.last_inf_token
        if (inf_time_s is not None and inf_tokens is not None
                and inf_tokens > 0 and inf_time_s > 0):
            inf_kind = ("small" if inf_tokens <
                        self._calib_small_token_threshold else "large")
            inf_const = (self.inf_small_const
                         if inf_kind == "small" else self.inf_const)
            inf_per_token = (self.inf_small_per_token
                             if inf_kind == "small" else self.inf_per_token)
            print("[CostModel Before Update] "
                  f"inf_time_s: {inf_time_s:.4f} | "
                  f"inf_const: {inf_const:.6f} | "
                  f"inf_per_token: {inf_per_token:.8f} | "
                  f"inf_kind: {inf_kind}")

            self._calib_inf_count += 1
            if inf_kind == "small":
                self._calib_inf_small_count += 1
                inf_count = self._calib_inf_small_count
                theta_attr = "_calib_inf_small_theta"
                p_attr = "_calib_inf_small_P"
                const_bounds = self._calib_inf_small_const_bounds
                per_token_bounds = self._calib_inf_small_per_token_bounds
            else:
                self._calib_inf_large_count += 1
                inf_count = self._calib_inf_large_count
                theta_attr = "_calib_inf_large_theta"
                p_attr = "_calib_inf_large_P"
                const_bounds = self._calib_inf_const_bounds
                per_token_bounds = self._calib_inf_per_token_bounds

            if (inf_count > self._calib_warmup
                    and not self._should_skip_small_token_update(
                        inf_tokens, kind="inf")):
                x = self._build_token_feature(inf_tokens)
                y = float(inf_time_s)
                theta = getattr(self, theta_attr)
                p_matrix = getattr(self, p_attr)
                if self._should_accept_rls_sample(theta, x, y):
                    lam = self._token_based_lambda(inf_tokens)
                    theta, p_matrix, inf_const, inf_per_token, clamped = (
                        self._bounded_rls_update(
                            theta,
                            p_matrix,
                            x,
                            y,
                            lam,
                            const_bounds,
                            per_token_bounds,
                        ))
                    setattr(self, theta_attr, theta)
                    setattr(self, p_attr, p_matrix)
                    if inf_kind == "small":
                        self.inf_small_const = inf_const
                        self.inf_small_per_token = inf_per_token
                    else:
                        self._calib_inf_theta = theta
                        self._calib_inf_P = p_matrix
                        self.inf_const = inf_const
                        self.inf_per_token = inf_per_token

                    clamp_msg = " | clamped=True" if clamped else ""
                    print("[CostModel Update] "
                          f"inf_token: {inf_tokens} | "
                          f"inf_time_s: {inf_time_s:.4f} | "
                          f"inf_const: {inf_const:.6f} | "
                          f"inf_per_token: {inf_per_token:.8f} | "
                          f"inf_kind: {inf_kind}"
                          f"{clamp_msg}")
                else:
                    print("[CostModel Skip] "
                          f"inf_kind: {inf_kind} | "
                          f"inf_token: {inf_tokens} | "
                          f"inf_time_s: {inf_time_s:.4f} rejected")

    def set_running_token_num(self, recomp_token=None, inf_token=None):
        self.last_recomp_token = recomp_token
        self.last_inf_token = inf_token
        print(f"[Set Scheduled Token] : {recomp_token} {inf_token}")

    def recomp2inf_token(self, recomp_token_num: int) -> int:
        if recomp_token_num <= 0:
            return 0
        return int(recomp_token_num * self.rec_per_token / self.inf_per_token)


@dataclass
class MMKPInfo:
    num_external_computed_tokens: int
    selected_tokens: int
    total_token_num: int
    num_new_local_computed_tokens: int
    new_computed_blocks: Any
    remain_prefill_token: int
    num_computed_tokens: int
    pending_time: float = 0.0
    ddl_ts: float = 0.0
    token_cands: list[int] = None


class CLPHelperFutureProb:

    def __init__(self):
        self.prob_table = [1]
        self.attain_cnt = [0] * 10
        self.total_cnt = [0] * 10
        for _ in range(10):
            self.prob_table.append(self.prob_table[-1] / 2)

    def get(self, num_future_chunks):
        if num_future_chunks <= 0:
            return 1.0
        if num_future_chunks > 9 or self.total_cnt[num_future_chunks] == 0:
            return 1 / (2**num_future_chunks)

        ret = 1.0
        for idx in range(1, num_future_chunks):
            ret = min(ret, self.attain_cnt[idx] / (self.total_cnt[idx] + 1))
        return ret

    def update_tot(self, num_future_chunks):
        if num_future_chunks < 10:
            self.total_cnt[num_future_chunks] += 1

    def update_attain(self, num_future_chunks):
        if num_future_chunks < 10:
            self.attain_cnt[num_future_chunks] += 1


@dataclass
class LPOptionPoint:
    req_id: int
    inf_chunk: int
    delta_t: float
    delta_k: int
    delta_b: int
    gain: float
    s_cost: float
    selected_tokens: int
    is_dummy: bool


@dataclass
class LPUpgradeSegment:
    req_id: int
    from_level: int
    to_level: int
    ds: float
    dv: float
    rho: float


class CLPCostModel(CostModel):

    def __init__(self,
                 token_budget=None,
                 chunked_prefill_size=None,
                 vllm_block_size=16):
        super().__init__(token_budget, chunked_prefill_size)

        self.block_size = vllm_block_size
        self.request_info: list[MMKPInfo] = []
        self.mmkp_max_len = 4 * self.chunked_prefill_size

        self.lambda_t = 1.0
        self.lambda_k = 1.0
        self.e_t_hat = 0.0
        self.e_k_hat = 0.0
        self.alpha_t = 0.03
        self.alpha_k = 0.03
        self.beta = 0.90
        self.gamma_t = 0.03
        self.gamma_k = 0.03
        self.rho_t = 0.80
        self.rho_k = 0.80

        self.future_prob = CLPHelperFutureProb()

    def reset(self, req_num: int, decode_used: int, kv_budget: int = 0):
        self.reset_budget(decode_used)
        self.request_info = []
        self.kv_budget = kv_budget

    def cal_kv_block_num(self, tokens: int) -> int:
        if tokens <= 0:
            return 0
        return (tokens + self.block_size - 1) // self.block_size

    def cal_kv_block_delta(self, old_token_num: int,
                           new_token_num: int) -> int:
        old_blocks = self.cal_kv_block_num(old_token_num)
        new_blocks = self.cal_kv_block_num(new_token_num)
        return new_blocks - old_blocks

    def add_request_info(self, request):
        request.mmkp_info.selected_tokens = 0
        self.request_info.append(request.mmkp_info)

    def init_request_info(self, request, num_new_local_computed_tokens,
                          num_external_computed_tokens, num_computed_tokens,
                          new_computed_blocks):
        remain_prefill_token = (
            request.num_tokens - num_new_local_computed_tokens -
            num_external_computed_tokens)
        req_info = MMKPInfo(
            ddl_ts=request.enqueue_ts + self.ttft_limit,
            remain_prefill_token=remain_prefill_token,
            num_external_computed_tokens=num_external_computed_tokens,
            selected_tokens=0,
            total_token_num=request.num_tokens,
            num_new_local_computed_tokens=num_new_local_computed_tokens,
            new_computed_blocks=new_computed_blocks,
            token_cands=None,
            num_computed_tokens=num_computed_tokens,
        )
        self.request_info.append(req_info)
        return req_info

    def init_token_cands(self, req_info):
        max_chunk = min(
            req_info.remain_prefill_token,
            self.mmkp_max_len,
            max(0, self.inf_token_budget - self.inf_token),
        )
        if max_chunk < self.chunked_prefill_size and max_chunk > 1:
            req_info.token_cands = list(set([max(max_chunk, 1), 1]))
        else:
            req_info.token_cands = [max(max_chunk, 1)]

    def update_lambda(self, remaining_time, remaining_kv):
        used_time = self.t_max - remaining_time
        used_kv = self.kv_budget - remaining_kv

        t_cap = max(self.t_max, 1e-9)
        k_cap = max(self.kv_budget, 1e-9)
        util_t = used_time / t_cap
        util_k = used_kv / k_cap

        excess_t = max(0.0, util_t - self.rho_t)
        excess_k = max(0.0, util_k - self.rho_k)
        self.e_t_hat = self.beta * self.e_t_hat + (1 - self.beta) * excess_t
        self.e_k_hat = self.beta * self.e_k_hat + (1 - self.beta) * excess_k

        self.lambda_t = max(
            0.0, (1 - self.gamma_t) * self.lambda_t +
            self.alpha_t * self.e_t_hat)
        self.lambda_k = max(
            0.0, (1 - self.gamma_k) * self.lambda_k +
            self.alpha_k * self.e_k_hat)

    def _estimate_ttft_gain(self, req_info, time_budget, inf_chunk):
        if self.cur_ts + self.inf_time + time_budget >= req_info.ddl_ts:
            return 0.0

        remain_after = max(0, req_info.remain_prefill_token - inf_chunk)
        if remain_after <= 0:
            return 1.0

        num_future_chunks = math.ceil(remain_after / self.chunked_prefill_size)
        return self.future_prob.get(num_future_chunks)

    def _build_lp_points_for_request(self, req_id, req_info, time_budget,
                                     kv_budget, mu_t, mu_k):
        eps = 1e-9
        t0 = max(time_budget, eps)
        k0 = max(kv_budget, eps)
        points = [
            LPOptionPoint(
                req_id=req_id,
                inf_chunk=0,
                delta_t=0.0,
                delta_k=0,
                delta_b=0,
                gain=0.0,
                s_cost=0.0,
                selected_tokens=0,
                is_dummy=True,
            )
        ]

        for inf_chunk in req_info.token_cands or []:
            delta_t = (req_info.num_external_computed_tokens *
                       self.rec_per_token + inf_chunk * self.inf_per_token)
            delta_k = self.cal_kv_block_delta(
                req_info.num_new_local_computed_tokens,
                req_info.num_external_computed_tokens + inf_chunk,
            )
            gain = self._estimate_ttft_gain(req_info, time_budget, inf_chunk)
            s_cost = mu_t * (delta_t / t0) + mu_k * (delta_k / k0)
            points.append(
                LPOptionPoint(
                    req_id=req_id,
                    inf_chunk=inf_chunk,
                    delta_t=delta_t,
                    delta_k=delta_k,
                    delta_b=inf_chunk,
                    gain=gain,
                    s_cost=s_cost,
                    selected_tokens=(req_info.num_external_computed_tokens +
                                     inf_chunk),
                    is_dummy=False,
                ))
        return points

    @staticmethod
    def _slope(old_point, new_point):
        eps = 1e-9
        ds = new_point.s_cost - old_point.s_cost
        dv = new_point.gain - old_point.gain
        if ds <= eps:
            return 1e30 if dv > 0 else -1e30
        return dv / ds

    def _upper_concave_hull(self, points):
        eps = 1e-9
        dummy = next(point for point in points if point.is_dummy)
        best_by_cost = {}
        for point in points:
            if point.is_dummy:
                continue
            prev = best_by_cost.get(point.s_cost)
            if (prev is None or point.gain > prev.gain or
                (abs(point.gain - prev.gain) <= eps
                 and point.inf_chunk > prev.inf_chunk)):
                best_by_cost[point.s_cost] = point

        sorted_points = [dummy] + sorted(
            best_by_cost.values(),
            key=lambda point: (point.s_cost, -point.gain, -point.inf_chunk),
        )

        non_dominated = [dummy]
        best_gain = dummy.gain
        for point in sorted_points[1:]:
            if point.gain <= best_gain + eps:
                continue
            non_dominated.append(point)
            best_gain = point.gain

        if len(non_dominated) <= 2:
            return non_dominated

        hull = []
        for point in non_dominated:
            while len(hull) >= 2:
                if self._slope(hull[-2], hull[-1]) < self._slope(
                        hull[-1], point) - eps:
                    hull.pop()
                else:
                    break
            hull.append(point)
        return hull

    @staticmethod
    def _make_upgrade(req_id, chain, from_level):
        eps = 1e-9
        to_level = from_level + 1
        if to_level >= len(chain):
            return None

        old = chain[from_level]
        new = chain[to_level]
        ds = new.s_cost - old.s_cost
        dv = new.gain - old.gain
        if dv <= eps:
            return None
        rho = 1e30 if ds <= eps else dv / ds
        return LPUpgradeSegment(
            req_id=req_id,
            from_level=from_level,
            to_level=to_level,
            ds=ds,
            dv=dv,
            rho=rho,
        )

    def _lp_solver_for_budget(self, time_budget):
        eps = 1e-9
        kv_budget = self.kv_budget
        if not self.request_info or time_budget <= eps:
            return 0.0, {}, 0.0, 0

        mu_t = 1.0
        mu_k = max(self.lambda_k, 0.0)
        scalar_budget = mu_t + mu_k

        chains = {}
        selected = {}
        best_singleton = None
        best_singleton_gain = -1.0

        for req_id, req_info in enumerate(self.request_info):
            raw_points = self._build_lp_points_for_request(
                req_id, req_info, time_budget, kv_budget, mu_t, mu_k)
            points = []
            for point in raw_points:
                if point.is_dummy:
                    points.append(point)
                    continue
                if (point.delta_t <= time_budget + eps
                        and point.delta_k <= kv_budget
                        and self.inf_token + point.delta_b <=
                        self.inf_token_budget):
                    points.append(point)
                    if (point.s_cost <= scalar_budget + eps
                            and point.gain > best_singleton_gain):
                        best_singleton = point
                        best_singleton_gain = point.gain

            chain = self._upper_concave_hull(points)
            chains[req_id] = chain
            selected[req_id] = chain[0]

        heap = []
        level = {req_id: 0 for req_id in chains}
        push_id = 0
        for req_id, chain in chains.items():
            upgrade = self._make_upgrade(req_id, chain, 0)
            if upgrade is not None:
                heapq.heappush(heap, (-upgrade.rho, push_id, upgrade))
                push_id += 1

        scalar_used = 0.0
        value_used = 0.0
        remaining_time = time_budget
        remaining_kv = kv_budget
        remaining_inf_budget = self.inf_token_budget - self.inf_token

        while heap:
            _, _, upgrade = heapq.heappop(heap)
            req_id = upgrade.req_id
            if level[req_id] != upgrade.from_level:
                continue
            if scalar_used + upgrade.ds > scalar_budget + eps:
                break

            chain = chains[req_id]
            old = selected[req_id]
            new = chain[upgrade.to_level]
            inc_time = new.delta_t - old.delta_t
            inc_kv = new.delta_k - old.delta_k
            inc_inf = new.delta_b - old.delta_b

            if (inc_time > remaining_time + eps or inc_kv > remaining_kv
                    or inc_inf > remaining_inf_budget):
                continue

            selected[req_id] = new
            level[req_id] = upgrade.to_level
            scalar_used += upgrade.ds
            value_used += upgrade.dv
            remaining_time -= inc_time
            remaining_kv -= inc_kv
            remaining_inf_budget -= inc_inf

            next_upgrade = self._make_upgrade(req_id, chain, upgrade.to_level)
            if next_upgrade is not None:
                heapq.heappush(heap, (-next_upgrade.rho, push_id,
                                      next_upgrade))
                push_id += 1

        time_used = time_budget - remaining_time
        kv_used = kv_budget - remaining_kv
        if best_singleton is not None and best_singleton.gain > value_used + eps:
            selected = {req_id: chain[0] for req_id, chain in chains.items()}
            selected[best_singleton.req_id] = best_singleton
            value_used = best_singleton.gain
            time_used = best_singleton.delta_t
            kv_used = best_singleton.delta_k

        return value_used, selected, time_used, kv_used

    def _progress_fallback(self, time_budget):
        time_budget = max(time_budget, 0.0)
        kv_budget = self.kv_budget
        for head_req_id, head_req in enumerate(self.request_info):
            for inf_chunk in sorted(head_req.token_cands or [], reverse=True):
                delta_t = (head_req.num_external_computed_tokens *
                           self.rec_per_token + inf_chunk *
                           self.inf_per_token)
                delta_k = self.cal_kv_block_delta(
                    head_req.num_new_local_computed_tokens,
                    head_req.num_external_computed_tokens + inf_chunk,
                )
                if (delta_k <= kv_budget
                        and self.inf_token + inf_chunk <=
                        self.inf_token_budget):
                    time_budget -= delta_t
                    kv_budget -= delta_k
                    self.request_info[head_req_id].selected_tokens = (
                        head_req.num_external_computed_tokens + inf_chunk)
                    self.inf_token += inf_chunk
                    self.recomp_token += head_req.num_external_computed_tokens
                    return time_budget, kv_budget
        return time_budget, kv_budget

    def lp_solver(self, base_time):
        max_expected_ttft = -1.0
        best_selected = {}
        best_time_used = 0.0
        best_kv_used = 0
        best_time_budget = 0.0

        for time_budget in self.time_budgets:
            self.t_max = time_budget + base_time
            expected_ttft, selected, time_used, kv_used = (
                self._lp_solver_for_budget(time_budget))
            if expected_ttft > max_expected_ttft:
                max_expected_ttft = expected_ttft
                best_selected = selected
                best_time_used = time_used
                best_kv_used = kv_used
                best_time_budget = time_budget

        if max_expected_ttft > 0:
            self.t_max = best_time_budget + base_time
            base_inf_token = self.inf_token
            base_recomp_token = self.recomp_token
            final_inf_added = 0
            final_recomp_added = 0
            for req_id, req_info in enumerate(self.request_info):
                option = best_selected.get(req_id)
                if option is None or option.is_dummy:
                    req_info.selected_tokens = 0
                    continue
                req_info.selected_tokens = option.selected_tokens
                final_inf_added += option.delta_b
                final_recomp_added += req_info.num_external_computed_tokens
            self.inf_token = base_inf_token + final_inf_added
            self.recomp_token = base_recomp_token + final_recomp_added
            return best_time_budget - best_time_used, self.kv_budget - best_kv_used

        if self.request_info:
            fallback_budget = max(self.time_budgets) if self.time_budgets else 0.0
            self.t_max = fallback_budget + base_time
            return self._progress_fallback(fallback_budget)

        self.t_max = base_time
        return 0.0, self.kv_budget

    def run_scheduling(self, lookup_time):
        self.inf_time = self.get_inf_cost(self.inf_token) + self.rec_const
        self.cur_ts = time.perf_counter()
        non_empty_cands = 0
        for req_info in self.request_info:
            self.init_token_cands(req_info)
            if req_info.token_cands:
                non_empty_cands += 1

        self.time_budgets = [
            (self.tbt_limit - lookup_time - self.inf_time) * 0.4
        ]
        print(
            "[LP Scheduling] Starting scheduling with "
            f"{len(self.request_info)} requests, "
            f"non-empty cands = {non_empty_cands}, "
            f"time budgets = {self.time_budgets}, "
            f"lookup time {lookup_time:.4f} s, "
            f"inf time {self.inf_time:.4f} s")
        remaining_time, remaining_kv = self.lp_solver(lookup_time +
                                                       self.inf_time)
        self.update_lambda(remaining_time, remaining_kv)
        self.next_info_id = -1
        print(
            "[LP Scheduling] "
            f"recomp_token = {self.recomp_token} | "
            f"inf_token = {self.inf_token} | "
            f"remaining_time = {remaining_time:.4f} | "
            f"remaining_kv = {remaining_kv}")

    def get_next_info(self):
        self.next_info_id += 1
        assert self.next_info_id < len(
            self.request_info), "No more request info available"
        return self.request_info[self.next_info_id]

    def update_req_running(self, req_info):
        remain_token = max(0, req_info.total_token_num -
                           req_info.selected_tokens)
        num_future_chunks = math.ceil(remain_token / self.chunked_prefill_size)
        self.future_prob.update_tot(num_future_chunks)
        return num_future_chunks

    def update_req_first_token(self, num_future_chunks):
        self.future_prob.update_attain(num_future_chunks)
