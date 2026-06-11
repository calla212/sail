import heapq
import math
import os
import time
import threading
import numpy as np
from dataclasses import dataclass
from typing import Any, Optional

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
        # self.inf_const = float(os.getenv("SCHED_COST_MODEL_INF_CONST", "0.05355"))
        # self.inf_per_token = float(os.getenv("SCHED_COST_MODEL_INF_PER_TOKEN", "0.00007089"))
        # self.rec_const = float(os.getenv("SCHED_COST_MODEL_REC_CONST", "0.07463"))
        # self.rec_per_token = float(os.getenv("SCHED_COST_MODEL_REC_PER_TOKEN", "0.0000125053"))

        self.inf_const = float(os.getenv("SCHED_COST_MODEL_INF_CONST", "0.016"))
        self.inf_per_token = float(os.getenv("SCHED_COST_MODEL_INF_PER_TOKEN", "0.000026"))
        self.inf_small_const = float(os.getenv("SCHED_COST_MODEL_INF_SMALL_CONST", "0.008"))
        self.inf_small_per_token = float(os.getenv("SCHED_COST_MODEL_INF_SMALL_PER_TOKEN", "0.000097"))
        self.rec_const = float(os.getenv("SCHED_COST_MODEL_REC_CONST", "0.027"))
        self.rec_per_token = float(os.getenv("SCHED_COST_MODEL_REC_PER_TOKEN", "0.0000061"))

        # self.inf_const = float(os.getenv("SCHED_COST_MODEL_INF_CONST", "0.06"))
        # self.inf_per_token = float(os.getenv("SCHED_COST_MODEL_INF_PER_TOKEN", "0.00008"))
        # self.rec_const = float(os.getenv("SCHED_COST_MODEL_REC_CONST", "0.08"))
        # self.rec_per_token = float(os.getenv("SCHED_COST_MODEL_REC_PER_TOKEN", "0.00002"))

        self.inf_token_budget = inf_token_budget if inf_token_budget is not None else 8192
        self.chunked_prefill_size = max(chunked_prefill_size if chunked_prefill_size is not None else 512, 512)
        print(f"[Init CostModel] inf_token_budget: {self.inf_token_budget}, chunked_prefill_size: {self.chunked_prefill_size}")

        # Initialize runtime counters early so monitoring paths can safely run
        # before the first explicit reset_budget() call.
        self.inf_time = 0.0
        self.inf_token = 0
        self.rec_time = 0.0
        self.recomp_token = 0

        self.t_max = 0.4
        self.lookup_ratio = 0.25

        # Online calibration via RLS (Recursive Least Squares)
        self.enable_calibration = bool(os.getenv("ENABLE_ONLINE_COST", "False") == "True")
        self._calib_warmup = 2
        # Separate RLS models:
        #   inference:   t_inf  ~= inf_const + inf_per_token * inf_tokens
        #   recomputing: t_rec  ~= rec_const + rec_per_token * rec_tokens
        self._calib_inf_count = 0
        self._calib_inf_small_count = 0
        self._calib_inf_large_count = 0
        self._calib_rec_count = 0
        self._calib_token_center = 2048.0
        self._calib_token_scale = 4096.0
        self._calib_inf_small_theta = self._make_linear_theta(
            self.inf_small_const, self.inf_small_per_token)
        self._calib_inf_large_theta = self._make_linear_theta(
            self.inf_const, self.inf_per_token)
        self._calib_inf_theta = self._calib_inf_large_theta
        self._calib_rec_theta = self._make_linear_theta(
            self.rec_const, self.rec_per_token)
        self._calib_inf_small_P = np.eye(2, dtype=np.float64) * 1.0
        self._calib_inf_large_P = np.eye(2, dtype=np.float64) * 1.0
        self._calib_inf_P = np.eye(2, dtype=np.float64) * 1.0
        self._calib_rec_P = np.eye(2, dtype=np.float64) * 1.0

        self._calib_max_abs_err = 0.05
        self._calib_max_rel_err = 0.80

        self._calib_small_token_threshold = 128
        self._calib_small_token_min_interval = 2
        self._calib_rec_min_time_s = 0.005
        self._calib_rec_const_bounds = (0.015, 0.050)
        self._calib_rec_per_token_bounds = (0.000002, 0.000012)
        self._calib_inf_const_bounds = (0.006, 0.030)
        self._calib_inf_per_token_bounds = (0.000015, 0.000060)
        self._calib_inf_small_const_bounds = (0.004, 0.014)
        self._calib_inf_small_per_token_bounds = (0.000040, 0.000150)

        self._calib_rec_small_token_skip = 0
        self._calib_inf_small_token_skip = 0

        self._calib_lam_small = 0.998
        self._calib_lam_large = 0.990
        # Snapshot of scheduled tokens for calibration feedback
        self.last_inf_token = None
        self.last_recomp_token = None

        # Monitoring for prediction accuracy
        self.prediction_errors = []
        self.enable_monitoring = True  # Will be set by subclasses
        self.iteration_count = 0

        
        self.ttft_limit = float(os.getenv("TTFT_LIMIT", "1.0"))
        self.tbt_limit = float(os.getenv("TBT_LIMIT", "1.0"))
        assert self.tbt_limit <= self.ttft_limit, "TBT_LIMIT should be less than or equal to TTFT_LIMIT"

        self._initialized = True

    def get_inf_cost(self, token_num):
        if token_num <= 0:
            return 0
        if token_num < self._calib_small_token_threshold:
            return self.inf_small_const + self.inf_small_per_token * token_num
        return self.inf_const + self.inf_per_token * token_num
    
    def get_recomp_cost(self, token_num):
        if token_num <= 0:
            return 0
        return self.rec_const + self.rec_per_token * token_num
    
    def reset_budget(self, decode_used = 0):
        self.inf_time = self.get_inf_cost(decode_used)
        self.inf_token = decode_used
        self.rec_time = 0
        self.recomp_token = 0
    
    def can_schedule_inference(self, token_num):
        cost = self.get_inf_cost(self.inf_token + token_num)
        if (self.rec_time + cost) <= self.t_max:
            self.inf_time = cost
            self.inf_token += token_num
            return True
        return False
    
    def can_schedule_recompute(self, token_num):
        cost = self.get_recomp_cost(self.recomp_token + token_num)
        if (self.inf_time + cost) <= self.t_max:
            self.rec_time = cost
            self.recomp_token += token_num
            return True
        return False
    
    def get_inference_budget(self):
        remaining_token = int((self.t_max - self.rec_time - self.inf_const) / self.inf_per_token) - self.inf_token
        if remaining_token <= 0:
            return 0
        return int(remaining_token)
    
    def get_total_time(self) -> float:
        return self.get_recomp_cost(self.recomp_token) + self.get_inf_cost(self.inf_token)

    def _build_token_feature(self, tokens: int) -> np.ndarray:
        return np.array([1.0, (float(tokens) - self._calib_token_center) / self._calib_token_scale], dtype=np.float64)

    def _make_linear_theta(self, const: float, per_token: float) -> np.ndarray:
        return np.array([
            float(const) + float(per_token) * self._calib_token_center,
            float(per_token) * self._calib_token_scale,
        ], dtype=np.float64)

    def _recover_linear_params(self, theta: np.ndarray) -> tuple[float, float]:
        const = float(theta[0] - theta[1] * self._calib_token_center / self._calib_token_scale)
        per_token = float(theta[1] / self._calib_token_scale)
        return const, per_token

    def _clamp_linear_params(
        self,
        const: float,
        per_token: float,
        const_bounds: tuple[float, float],
        per_token_bounds: tuple[float, float],
    ) -> tuple[float, float, bool]:
        clamped_const = min(max(float(const), const_bounds[0]), const_bounds[1])
        clamped_per_token = min(
            max(float(per_token), per_token_bounds[0]),
            per_token_bounds[1])
        changed = (
            clamped_const != float(const)
            or clamped_per_token != float(per_token)
        )
        return clamped_const, clamped_per_token, changed

    def _bounded_rls_update(
        self,
        theta: np.ndarray,
        P: np.ndarray,
        x: np.ndarray,
        y: float,
        lam: float,
        const_bounds: tuple[float, float],
        per_token_bounds: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray, float, float, bool]:
        next_theta, next_P = self._rls_update(theta, P, x, y, lam)
        const, per_token = self._recover_linear_params(next_theta)
        const, per_token, clamped = self._clamp_linear_params(
            const, per_token, const_bounds, per_token_bounds)
        if clamped:
            next_theta = self._make_linear_theta(const, per_token)
            next_P = P
        return next_theta, next_P, const, per_token, clamped

    def _should_accept_rls_sample(self, theta: np.ndarray, x: np.ndarray, y: float) -> bool:
        y_hat = float(x @ theta)
        err = y - y_hat
        abs_err = abs(err)
        rel_err = abs_err / max(abs(y), 1e-9)

        return not (
            abs_err > float(self._calib_max_abs_err)
            and rel_err > float(self._calib_max_rel_err)
        )

    def _should_skip_small_token_update(self, tokens: int, kind: str) -> bool:
        if tokens >= self._calib_small_token_threshold:
            return False

        if kind == "rec":
            self._calib_rec_small_token_skip += 1
            if self._calib_rec_small_token_skip < int(self._calib_small_token_min_interval):
                return True
            self._calib_rec_small_token_skip = 0
            return False

        if kind == "inf":
            self._calib_inf_small_token_skip += 1
            if self._calib_inf_small_token_skip < int(self._calib_small_token_min_interval):
                return True
            self._calib_inf_small_token_skip = 0
            return False

        return False

    def _token_based_lambda(self, tokens: int) -> float:
        z = (float(tokens) - self._calib_token_center) / max(self._calib_token_scale, 1.0)
        s = np.tanh(z)
        lam = self._calib_lam_small - (self._calib_lam_small - self._calib_lam_large) * (s + 1.0) / 2.0
        lam = min(self._calib_lam_small, max(self._calib_lam_large, lam))
        return float(lam)

    def _log_execution_comparison(self, recomp_time_s: Optional[float], inf_time_s: Optional[float]):
        """Compare predicted vs actual execution times."""
        predicted_time = self.get_total_time()
        actual_time = 0.0

        if recomp_time_s is None:
            recomp_time_s = 0.0
        if inf_time_s is None:
            inf_time_s = 0.0

        if recomp_time_s is not None or inf_time_s is not None:
            actual_time = recomp_time_s + inf_time_s
            error = actual_time - predicted_time
            error_pct = 100 * error / predicted_time if predicted_time > 0 else 0

            print(f"[SchedMonitor] Predicted time: {predicted_time:.4f}s")
            print(f"[SchedMonitor] Actual time:    {actual_time:.4f}s")
            print(f"[SchedMonitor] Error: {error:+.4f}s ({error_pct:+.1f}%)")

            if recomp_time_s > 0:
                predicted_rec = self.get_recomp_cost(self.last_recomp_token)
                print(f"[SchedMonitor]   Recompute: predicted={predicted_rec:.4f}s, "
                      f"actual={recomp_time_s:.4f}s, "
                      f"error={recomp_time_s-predicted_rec:+.4f}s")

            if inf_time_s > 0:
                predicted_inf = self.get_inf_cost(self.last_inf_token)
                print(f"[SchedMonitor]   Inference: predicted={predicted_inf:.4f}s, "
                      f"actual={inf_time_s:.4f}s, "
                      f"error={inf_time_s-predicted_inf:+.4f}s")

            # Track prediction errors
            self.prediction_errors.append({
                'iteration': self.iteration_count,
                'predicted': predicted_time,
                'actual': actual_time,
                'error': error,
                'error_pct': error_pct
            })

            # Show recent error statistics
            if len(self.prediction_errors) >= 5:
                recent_errors = self.prediction_errors[-5:]
                avg_error = np.mean([e['error'] for e in recent_errors])
                avg_error_pct = np.mean([e['error_pct'] for e in recent_errors])
                print(f"[SchedMonitor] Recent avg error (last 5): "
                      f"{avg_error:+.4f}s ({avg_error_pct:+.1f}%)")


    @staticmethod
    def _rls_update(theta: np.ndarray,
                    P: np.ndarray,
                    x: np.ndarray,
                    y: float,
                    lam: float) -> tuple[np.ndarray, np.ndarray]:
        if not (0.0 < lam <= 1.0):
            raise ValueError(f"lam must be in (0, 1], got {lam}")

        Px = P @ x
        denom = lam + float(x @ Px)
        if denom <= 1e-12:
            return theta, P

        k = Px / denom
        e = float(y) - float(x @ theta)

        theta = theta + k * e
        P = (P - np.outer(k, Px)) / lam
        P = 0.5 * (P + P.T)

        return theta, P
    
    def update_after_execution(self, recomp_time_s: Optional[float], inf_time_s: Optional[float]):
        if not self.enable_calibration:
            return

        # Store actual execution times for monitoring
        if self.enable_monitoring:
            print(f"[CostModel Execution] recomp_time_s: {recomp_time_s}, inf_time_s: {inf_time_s}")
            self._log_execution_comparison(recomp_time_s, inf_time_s)

        rec_tokens = self.last_recomp_token
        if (not ((recomp_time_s is None) or (rec_tokens is None))) and rec_tokens > 0 and recomp_time_s > 0:
            print(
                f"[CostModel Before Update] "
                f"rec_time_s: {recomp_time_s:.4f} | "
                f"rec_const: {self.rec_const:.6f} | rec_per_token: {self.rec_per_token:.8f}"
            )

            if recomp_time_s < self._calib_rec_min_time_s:
                print(f"[CostModel Skip] rec_token: {rec_tokens} | "
                      f"rec_time_s: {recomp_time_s:.6f} below min")
            else:
                self._calib_rec_count += 1
                if self._calib_rec_count > self._calib_warmup:
                    if not self._should_skip_small_token_update(rec_tokens, kind="rec"):
                        x = self._build_token_feature(rec_tokens)
                        y = float(recomp_time_s)

                        if self._should_accept_rls_sample(self._calib_rec_theta, x, y):
                            lam = self._token_based_lambda(rec_tokens)
                            theta, P, rec_const, rec_per_token, clamped = (
                                self._bounded_rls_update(
                                    self._calib_rec_theta, self._calib_rec_P,
                                    x, y, lam,
                                    self._calib_rec_const_bounds,
                                    self._calib_rec_per_token_bounds))

                            self._calib_rec_theta = theta
                            self._calib_rec_P = P
                            self.rec_const = rec_const
                            self.rec_per_token = rec_per_token

                            clamp_msg = " | clamped=True" if clamped else ""
                            print(f"[CostModel Update] "
                                  f"rec_token: {rec_tokens} | rec_time_s: {recomp_time_s:.4f} | "
                                  f"rec_const: {self.rec_const:.6f} | rec_per_token: {self.rec_per_token:.8f}"
                                  f"{clamp_msg}")
                        else:
                            print(f"[CostModel Skip] rec_token: {rec_tokens} | "
                                  f"rec_time_s: {recomp_time_s:.4f} rejected")

        inf_tokens = self.last_inf_token
        if (not ((inf_time_s is None) or (inf_tokens is None))) and inf_tokens > 0 and inf_time_s > 0:
            inf_kind = (
                "small" if inf_tokens < self._calib_small_token_threshold
                else "large"
            )
            inf_const = (
                self.inf_small_const if inf_kind == "small"
                else self.inf_const
            )
            inf_per_token = (
                self.inf_small_per_token if inf_kind == "small"
                else self.inf_per_token
            )
            print(
                f"[CostModel Before Update] "
                f"inf_time_s: {inf_time_s:.4f} | "
                f"inf_const: {inf_const:.6f} | inf_per_token: {inf_per_token:.8f} | "
                f"inf_kind: {inf_kind}"
            )

            self._calib_inf_count += 1
            if inf_kind == "small":
                self._calib_inf_small_count += 1
                inf_count = self._calib_inf_small_count
                theta_attr = "_calib_inf_small_theta"
                P_attr = "_calib_inf_small_P"
                const_bounds = self._calib_inf_small_const_bounds
                per_token_bounds = self._calib_inf_small_per_token_bounds
            else:
                self._calib_inf_large_count += 1
                inf_count = self._calib_inf_large_count
                theta_attr = "_calib_inf_large_theta"
                P_attr = "_calib_inf_large_P"
                const_bounds = self._calib_inf_const_bounds
                per_token_bounds = self._calib_inf_per_token_bounds

            if inf_count > self._calib_warmup:
                if not self._should_skip_small_token_update(inf_tokens, kind="inf"):
                    x = self._build_token_feature(inf_tokens)
                    y = float(inf_time_s)
                    calib_inf_theta = getattr(self, theta_attr)
                    calib_inf_P = getattr(self, P_attr)

                    if self._should_accept_rls_sample(calib_inf_theta, x, y):
                        lam = self._token_based_lambda(inf_tokens)
                        theta, P, inf_const, inf_per_token, clamped = (
                            self._bounded_rls_update(
                                calib_inf_theta, calib_inf_P, x, y, lam,
                                const_bounds, per_token_bounds))

                        setattr(self, theta_attr, theta)
                        setattr(self, P_attr, P)
                        if inf_kind == "small":
                            self.inf_small_const = inf_const
                            self.inf_small_per_token = inf_per_token
                        else:
                            self._calib_inf_theta = theta
                            self._calib_inf_P = P
                            self.inf_const = inf_const
                            self.inf_per_token = inf_per_token

                        clamp_msg = " | clamped=True" if clamped else ""
                        print(f"[CostModel Update] "
                              f"inf_token: {inf_tokens} | inf_time_s: {inf_time_s:.4f} | "
                              f"inf_const: {inf_const:.6f} | inf_per_token: {inf_per_token:.8f} | "
                              f"inf_kind: {inf_kind}"
                              f"{clamp_msg}")
                    else:
                        print(f"[CostModel Skip] inf_kind: {inf_kind} | "
                              f"inf_token: {inf_tokens} | "
                              f"inf_time_s: {inf_time_s:.4f} rejected")

    def set_running_token_num(self, recomp_token=None, inf_token=None):
        self.last_recomp_token = recomp_token
        self.last_inf_token = inf_token
        print(f"[Set Scheduled Token] : {recomp_token} {inf_token}")

    def recomp2inf_token(self, recomp_token_num: int) -> int:
        if recomp_token_num <= 0:
            return 0
        equivalent_inf_token = int(recomp_token_num * self.rec_per_token / self.inf_per_token)
        return equivalent_inf_token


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

    token_cands: list[int] = None  # Candidate token numbers for scheduling

class MMKPCostModel(CostModel):
    def __init__(self, token_budget=None, chunked_prefill_size=None, vllm_block_size=16):
        super().__init__(token_budget, chunked_prefill_size)
        
        self.block_size = vllm_block_size
        self.request_info: list[MMKPInfo] = []
        
        self.mmkp_max_len = 4 * self.chunked_prefill_size

        self.lambda_t = 0.0
        self.lambda_k = 0.0
        self.e_t_hat = 0.0
        self.e_k_hat = 0.0

        self.tau = 0.10

        self.alpha_t = 0.03
        self.alpha_k = 0.03
        self.beta = 0.90

        self.gamma_t = 0.03
        self.gamma_k = 0.03

        self.rho_t = 0.80
        self.rho_k = 0.80

        self.tbt_rate = float(os.getenv("MMKP_TBT_RATE", "0.4"))

    def reset(self, req_num: int, decode_used: int, kv_budget: int = 0):
        self.reset_budget(decode_used)
        self.request_info = []
        self.kv_budget = kv_budget
        self.cur_time = time.perf_counter()
        self.edf_inf_token_num = 0
        self.edf_recomp_token_num = 0
        self.edf_kv_cost = 0

    def cal_kv_block_num(self, tokens: int) -> int:
        if tokens <= 0:
            return 0
        return (tokens + self.block_size - 1) // self.block_size
    
    def cal_kv_block_delta(self, old_token_num: int, new_token_num: int) -> int:
        old_blocks = self.cal_kv_block_num(old_token_num)
        new_blocks = self.cal_kv_block_num(new_token_num)
        return new_blocks - old_blocks

    def add_request_info(self, request):
        request.mmkp_info.pending_time = self.cur_time - request.enqueue_ts
        request.mmkp_info.selected_tokens = 0
        self.request_info.append(request.mmkp_info)

    def init_request_info(self, request,
                        num_new_local_computed_tokens,
                        num_external_computed_tokens,
                        num_computed_tokens, new_computed_blocks):

        remain_prefill_token = request.num_tokens - num_new_local_computed_tokens - num_external_computed_tokens

        max_chunk = min(
            remain_prefill_token, self.mmkp_max_len,
            max(0, self.inf_token_budget - self.inf_token),
        )
        # token_cands = {
        #     1,
        #     min(self.chunked_prefill_size, max_chunk),
        #     min(2 * self.chunked_prefill_size, max_chunk),
        #     max_chunk,
        # }
        token_cands = {max(1, max_chunk)}
        token_cands = list(sorted(c for c in token_cands if c > 0))

        req_info = MMKPInfo(
            pending_time=self.cur_time - request.enqueue_ts,
            remain_prefill_token=remain_prefill_token,
            num_external_computed_tokens=num_external_computed_tokens,
            selected_tokens=0,
            total_token_num=request.num_tokens,
            num_new_local_computed_tokens=num_new_local_computed_tokens,
            new_computed_blocks=new_computed_blocks,
            token_cands=token_cands,
            num_computed_tokens=num_computed_tokens,
        )
        self.request_info.append(req_info)
        return req_info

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

        self.lambda_t = max(0.0, (1 - self.gamma_t) * self.lambda_t + self.alpha_t * self.e_t_hat)
        self.lambda_k = max(0.0, (1 - self.gamma_k) * self.lambda_k + self.alpha_k * self.e_k_hat)
        
    def _sigmoid_attain(self, ttft_est: float) -> float:
        slack = self.ttft_limit - ttft_est
        exp_arg = max(-700.0, min(700.0, -slack / self.tau))
        return 1.0 / (1.0 + math.exp(exp_arg))

    def _estimate_ttft_gain(
        self,
        req_info,
        inf_chunk: int
    ) -> float:
        assert req_info.remain_prefill_token >= 0
        remain_after = max(0, req_info.remain_prefill_token - inf_chunk)

        if remain_after == 0:
            return 1

        future_chunk = max(self.chunked_prefill_size, 1)
        future_iters = math.ceil(remain_after / future_chunk)
        ttft_est = (
            req_info.pending_time + self.t_max
            + future_iters * self.tbt_limit * self.tbt_rate
        )
        # print(f"[EST Gain] {future_iters}, {ttft_est}, {self._sigmoid_attain(ttft_est)}")
        return self._sigmoid_attain(ttft_est)

    def mmkp_solver(self):
        candidates = []
        base_time_used = self.rec_const + self.get_inf_cost(self.inf_token)
        time_budget=self.t_max - base_time_used
        kv_budget=self.kv_budget

        t0 = max(time_budget, 1e-9)
        k0 = max(kv_budget, 1e-9)
        for req_id, req_info in enumerate(self.request_info):
            chunk_cands = req_info.token_cands
            for inf_chunk in chunk_cands:
                delta_t = req_info.num_external_computed_tokens * self.rec_per_token + inf_chunk * self.inf_per_token
                delta_k = self.cal_kv_block_delta(req_info.num_new_local_computed_tokens, req_info.num_external_computed_tokens + inf_chunk)
                delta_b = inf_chunk
                
                gain = self._estimate_ttft_gain(req_info, inf_chunk)
                w_cost = (delta_t / t0) + self.lambda_k * (delta_k / k0)
                score = gain / (0.05 + w_cost)

                candidates.append([
                    req_id,      # 0
                    inf_chunk,   # 1
                    delta_t,     # 2
                    delta_k,     # 3
                    delta_b,     # 4
                    gain,        # 5
                    w_cost,      # 6
                    score])      # 7

        candidates.sort(key=lambda x: (-x[7], x[2], x[3], -x[1]))
        chosen = {}
        for _id, item in enumerate(candidates):
            req_id, inf_chunk, delta_t, delta_k, delta_b, gain, w_cost, score = item
            req_info = self.request_info[req_id]            
            if req_id not in chosen:
                if delta_t > time_budget or delta_k > kv_budget or self.inf_token + delta_b > self.inf_token_budget:
                    continue        
                time_budget -= delta_t
                kv_budget -= delta_k
                req_info.selected_tokens = req_info.num_external_computed_tokens + inf_chunk
                self.inf_token += delta_b
                self.recomp_token += req_info.num_external_computed_tokens
                chosen[req_id] = _id
            else:
                _, prev_inf_chunk, prev_delta_t, prev_delta_k, prev_delta_b, prev_gain, prev_w_cost, prev_score = candidates[chosen[req_id]]
                if inf_chunk > prev_inf_chunk:
                    inc_t = delta_t - prev_delta_t
                    inc_k = delta_k - prev_delta_k
                    inc_b = delta_b - prev_delta_b
                    if inc_t > time_budget or inc_k > kv_budget or self.inf_token + inc_b > self.inf_token_budget:
                        continue
                    time_budget -= inc_t
                    kv_budget -= inc_k
                    req_info.selected_tokens = req_info.num_external_computed_tokens + inf_chunk
                    self.inf_token += inc_b
                    chosen[req_id] = _id

        # Fallback: if no request is selected but there is at least one feasible
        # candidate in this round, schedule the queue-head request conservatively.
        if not chosen and self.request_info:
            head_req = self.request_info[0]
            for inf_chunk in sorted(head_req.token_cands, reverse=True):
                delta_k = self.cal_kv_block_delta(
                    head_req.num_new_local_computed_tokens,
                    head_req.num_external_computed_tokens + inf_chunk,
                )
                if delta_k <= kv_budget and (self.inf_token + inf_chunk) <= self.inf_token_budget:
                    time_budget -= head_req.num_external_computed_tokens * self.rec_per_token + inf_chunk * self.inf_per_token
                    kv_budget -= delta_k
                    head_req.selected_tokens = head_req.num_external_computed_tokens + inf_chunk
                    self.inf_token += inf_chunk
                    self.recomp_token += head_req.num_external_computed_tokens
                    break

        # for req_info in self.request_info:
        #     if req_info.selected_tokens > 0:
        #         print(f"[MMKP Selected] {req_info.total_token_num}, {req_info.selected_tokens}, {req_info.num_external_computed_tokens}, {req_info.selected_tokens - req_info.num_external_computed_tokens}, {req_info.token_cands}")
        return time_budget, kv_budget

    def run_scheduling(self, lookup_time_s):
        # all_recomp_token = 0
        # all_inf_token = 0
        # for req_info in self.request_info:
        #     all_recomp_token += req_info.num_external_computed_tokens
        #     all_inf_token += req_info.remain_prefill_token
        # all_time_cost = self.get_recomp_cost(all_recomp_token) + self.get_inf_cost(all_inf_token)
        # if all_time_cost + lookup_time_s <= self.tbt_limit * 0.9 or all_time_cost >= self.ttft_limit * 1.8:
        #     self.greedy_2_solver(lookup_time_s)
        #     return


        inf_time = self.get_inf_cost(self.inf_token)
        self.t_max = (self.tbt_limit - lookup_time_s) * self.tbt_rate

        # slack_max = -1
        # for req_info in self.request_info:
        #     e_comp_time = req_info.num_external_computed_tokens * self.rec_per_token + req_info.remain_prefill_token * self.inf_per_token
        #     if req_info.pending_time + (inf_time + e_comp_time) * 1.1 <= self.ttft_limit:
        #         if slack_max < 0:
        #             slack_max = e_comp_time * 1.05
        #         else:
        #             slack_max = min(slack_max, e_comp_time * 1.05)
        # if slack_max > 0:
        #     self.t_max = min((self.tbt_limit - lookup_time_s - inf_time) * 0.95, slack_max)
        #     # self.time_budgets = [slack_max * 0.2, slack_max * 0.4, slack_max * 0.75, slack_max]
        # else:
        #     self.t_max = (self.tbt_limit - lookup_time_s - inf_time) * self.tbt_rate

        # slacks = []
        # for req_info in self.request_info:
        #     e_comp_time = req_info.num_external_computed_tokens * self.rec_per_token + req_info.remain_prefill_token * self.inf_per_token
        #     if req_info.pending_time + (inf_time + e_comp_time) * 1.1 <= self.ttft_limit:
        #         slacks.append(e_comp_time * 1.05)
        # if len(slacks) > 0:
        #     # slack_agg = float(np.median(slacks))
        #     slack_agg = float(np.mean(slacks))
        #     self.t_max = min((self.tbt_limit - lookup_time_s - inf_time) * 0.95, slack_agg)
        #     print(f"[MMKP Scheduling] Calculated t_max based on slack aggregation: {self.t_max:.4f}s (agg_slack={slack_agg:.4f}s)")
        # else:
            # self.t_max = (self.tbt_limit - lookup_time_s - inf_time) * self.tbt_rate

        print(f"[MMKP Scheduling] Starting scheduling with {len(self.request_info)} requests, t_max set to {self.t_max:.4f}s based on lookup time {lookup_time_s:.4f}s")
        remaining_time, remaining_kv = self.mmkp_solver()
        self.update_lambda(remaining_time, remaining_kv)
        self.next_info_id = -1
        print(f"[MMKP Scheduling] recomp_token = {self.recomp_token} | inf_token = {self.inf_token} | remaining_time = {remaining_time:.4f} | remaining_kv = {remaining_kv}")
        return

    def get_next_info(self):
        self.next_info_id += 1
        assert self.next_info_id < len(self.request_info), "No more request info available"
        return self.request_info[self.next_info_id]





class AMMKPCostModel(CostModel):
    def __init__(self, token_budget=None, chunked_prefill_size=None, vllm_block_size=16):
        super().__init__(token_budget, chunked_prefill_size)
        
        self.block_size = vllm_block_size
        self.request_info: list[MMKPInfo] = []
        
        self.mmkp_max_len = 4 * self.chunked_prefill_size

        self.lambda_t = 0.0
        self.lambda_k = 0.0
        self.e_t_hat = 0.0
        self.e_k_hat = 0.0

        self.tau = 0.10

        self.alpha_t = 0.03
        self.alpha_k = 0.03
        self.beta = 0.90

        self.gamma_t = 0.03
        self.gamma_k = 0.03

        self.rho_t = 0.80
        self.rho_k = 0.80

        self.tbt_rate = float(os.getenv("MMKP_TBT_RATE", "0.4"))

    def reset(self, req_num: int, decode_used: int, kv_budget: int = 0):
        self.reset_budget(decode_used)
        self.request_info = []
        self.kv_budget = kv_budget
        self.cur_time = time.perf_counter()
        self.edf_inf_token_num = 0
        self.edf_recomp_token_num = 0
        self.edf_kv_cost = 0

    def cal_kv_block_num(self, tokens: int) -> int:
        if tokens <= 0:
            return 0
        return (tokens + self.block_size - 1) // self.block_size
    
    def cal_kv_block_delta(self, old_token_num: int, new_token_num: int) -> int:
        old_blocks = self.cal_kv_block_num(old_token_num)
        new_blocks = self.cal_kv_block_num(new_token_num)
        return new_blocks - old_blocks

    def add_request_info(self, request):
        request.mmkp_info.pending_time = self.cur_time - request.enqueue_ts
        request.mmkp_info.selected_tokens = 0
        self.request_info.append(request.mmkp_info)

    def init_request_info(self, request,
                        num_new_local_computed_tokens,
                        num_external_computed_tokens,
                        num_computed_tokens, new_computed_blocks):

        remain_prefill_token = request.num_tokens - num_new_local_computed_tokens - num_external_computed_tokens
        max_chunk = min(
            remain_prefill_token, self.mmkp_max_len,
            max(0, self.inf_token_budget - self.inf_token),
        )
        token_cands = {
            1,
            min(self.chunked_prefill_size, max_chunk),
            min(2 * self.chunked_prefill_size, max_chunk),
            max_chunk,
        }
        token_cands = list(sorted(c for c in token_cands if c > 0))

        req_info = MMKPInfo(
            pending_time=self.cur_time - request.enqueue_ts,
            remain_prefill_token=remain_prefill_token,
            num_external_computed_tokens=num_external_computed_tokens,
            selected_tokens=0,
            total_token_num=request.num_tokens,
            num_new_local_computed_tokens=num_new_local_computed_tokens,
            new_computed_blocks=new_computed_blocks,
            token_cands=token_cands,
            num_computed_tokens=num_computed_tokens,
        )
        self.request_info.append(req_info)

        return req_info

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

        self.lambda_t = max(0.0, (1 - self.gamma_t) * self.lambda_t + self.alpha_t * self.e_t_hat)
        self.lambda_k = max(0.0, (1 - self.gamma_k) * self.lambda_k + self.alpha_k * self.e_k_hat)
        
    def _sigmoid_attain(self, ttft_est: float) -> float:
        slack = self.ttft_limit - ttft_est
        exp_arg = max(-700.0, min(700.0, -slack / self.tau))
        return 1.0 / (1.0 + math.exp(exp_arg))

    def _estimate_ttft_gain(
        self,
        req_info,
        inf_chunk: int
    ) -> float:
        remain_after = max(0, req_info.remain_prefill_token - inf_chunk)
        future_chunk = max(self.chunked_prefill_size, 1)
        future_iters = math.ceil(remain_after / future_chunk)
        ttft_est = (
            req_info.pending_time + self.t_max
            + future_iters * self.tbt_limit
        )
        return self._sigmoid_attain(ttft_est)
    
    def _estimation_ttft_after_scheduling(self, req_info, selected_token) -> float:
        if selected_token >= req_info.total_token_num:
            if req_info.pending_time + self.t_max <= self.ttft_limit:
                return 1.0
            else:
                return 0.0
        else:
            remain_after = max(0, req_info.remain_prefill_token - (selected_token - req_info.num_external_computed_tokens))
            future_chunk = max(self.chunked_prefill_size, 1)
            future_iters = math.ceil(remain_after / future_chunk)
            ttft_est = (
                req_info.pending_time + self.t_max
                + future_iters * self.tbt_limit
            )
            return self._sigmoid_attain(ttft_est)

    def ammkp_solver(self, base_time):
        max_expected_ttft = -1

        for time_budget in self.time_budgets:
            self.t_max = time_budget + base_time

            candidates = []
            kv_budget=self.kv_budget
            t0 = max(time_budget, 1e-9)
            k0 = max(kv_budget, 1e-9)
            for req_id, req_info in enumerate(self.request_info):
                chunk_cands = req_info.token_cands
                for inf_chunk in chunk_cands:
                    delta_t = req_info.num_external_computed_tokens * self.rec_per_token + inf_chunk * self.inf_per_token
                    delta_k = self.cal_kv_block_delta(req_info.num_new_local_computed_tokens, req_info.num_external_computed_tokens + inf_chunk)
                    delta_b = inf_chunk
                    
                    gain = self._estimate_ttft_gain(req_info, inf_chunk)
                    w_cost = (delta_t / t0) + self.lambda_k * (delta_k / k0)
                    score = gain / (0.05 + w_cost)

                    candidates.append([
                        req_id,      # 0
                        inf_chunk,   # 1
                        delta_t,     # 2
                        delta_k,     # 3
                        delta_b,     # 4
                        gain,        # 5
                        w_cost,      # 6
                        score])      # 7

            candidates.sort(key=lambda x: (-x[7], x[2], x[3], -x[1]))
            chosen = {}
            inf_token = self.inf_token
            recomp_token = self.recomp_token
            current_selected = [0] * len(self.request_info)
            expected_ttft = 0
            for _id, item in enumerate(candidates):
                req_id, inf_chunk, delta_t, delta_k, delta_b, gain, w_cost, score = item
                req_info = self.request_info[req_id]            
                if req_id not in chosen:
                    if delta_t > time_budget or delta_k > kv_budget or inf_token + delta_b > self.inf_token_budget:
                        continue        
                    time_budget -= delta_t
                    kv_budget -= delta_k
                    # req_info.selected_tokens = req_info.num_external_computed_tokens + inf_chunk
                    current_selected[req_id] = req_info.num_external_computed_tokens + inf_chunk
                    inf_token += delta_b
                    recomp_token += req_info.num_external_computed_tokens
                    chosen[req_id] = _id
                    expected_ttft += gain
                else:
                    _, prev_inf_chunk, prev_delta_t, prev_delta_k, prev_delta_b, prev_gain, prev_w_cost, prev_score = candidates[chosen[req_id]]
                    if inf_chunk > prev_inf_chunk:
                        inc_t = delta_t - prev_delta_t
                        inc_k = delta_k - prev_delta_k
                        inc_b = delta_b - prev_delta_b
                        if inc_t > time_budget or inc_k > kv_budget or inf_token + inc_b > self.inf_token_budget:
                            continue
                        time_budget -= inc_t
                        kv_budget -= inc_k
                        # req_info.selected_tokens = req_info.num_external_computed_tokens + inf_chunk
                        current_selected[req_id] = req_info.num_external_computed_tokens + inf_chunk
                        inf_token += inc_b
                        chosen[req_id] = _id
                        expected_ttft += (gain - prev_gain)
            
            # _iter_t = self.get_recomp_cost(recomp_token) + self.get_inf_cost(inf_token)
            # self.t_max = _iter_t + base_time
            # expected_ttft = 0
            # for req_id, req_info in enumerate(self.request_info):
            #     expected_ttft += self._estimation_ttft_after_scheduling(req_info, current_selected[req_id])
            
            if expected_ttft > max_expected_ttft:
                max_expected_ttft = expected_ttft
                final_inf_token = inf_token
                final_recomp_token = recomp_token
                # Snapshot only the selections made in this trial.
                final_selected = list(current_selected)

        if max_expected_ttft > 0:
            self.inf_token = final_inf_token
            self.recomp_token = final_recomp_token
            for req_info, selected in zip(self.request_info, final_selected):
                req_info.selected_tokens = selected
        elif self.request_info:
            head_req = self.request_info[0]
            for inf_chunk in sorted(head_req.token_cands, reverse=True):
                delta_k = self.cal_kv_block_delta(
                    head_req.num_new_local_computed_tokens,
                    head_req.num_external_computed_tokens + inf_chunk,
                )
                if delta_k <= kv_budget and (self.inf_token + inf_chunk) <= self.inf_token_budget:
                    time_budget -= head_req.num_external_computed_tokens * self.rec_per_token + inf_chunk * self.inf_per_token
                    kv_budget -= delta_k
                    head_req.selected_tokens = head_req.num_external_computed_tokens + inf_chunk
                    self.inf_token += inf_chunk
                    self.recomp_token += head_req.num_external_computed_tokens
                    break

        return time_budget, kv_budget

    def run_scheduling(self, lookup_time_s):
        
        base_time_used = self.rec_const + self.get_inf_cost(self.inf_token)
        self.t_max = max(0.0, (self.tbt_limit - lookup_time_s - base_time_used))

        self.time_budgets = [0.4 * self.t_max, 0.65 * self.t_max, 0.9 * self.t_max]
        
        # for req_info in self.request_info:
        #     req_time_budget = self.ttft_limit - req_info.pending_time
        #     if req_time_budget > 0 and req_time_budget < self.t_max:
        #         self.time_budgets.append(req_time_budget)
        
        # if len(self.time_budgets) == 0:
        #     self.time_budgets.append(self.t_max)

        print(f"[AMMKP Scheduling] Starting scheduling with {len(self.request_info)} requests, t_max set to {self.t_max:.4f}s based on lookup time {lookup_time_s:.4f}s")
        remaining_time, remaining_kv = self.ammkp_solver()
        self.update_lambda(remaining_time, remaining_kv)
        self.next_info_id = -1
        print(f"[AMMKP Scheduling] recomp_token = {self.recomp_token} | inf_token = {self.inf_token} | remaining_time = {remaining_time:.4f} | remaining_kv = {remaining_kv}")
        return

    def get_next_info(self):
        self.next_info_id += 1
        assert self.next_info_id < len(self.request_info), "No more request info available"
        return self.request_info[self.next_info_id]





class BMMKPCostModel(CostModel):
    def __init__(self, token_budget=None, chunked_prefill_size=None, vllm_block_size=16):
        super().__init__(token_budget, chunked_prefill_size)
        
        self.block_size = vllm_block_size
        self.request_info: list[MMKPInfo] = []
        
        self.mmkp_max_len = 4 * self.chunked_prefill_size

        self.lambda_t = 0.0
        self.lambda_k = 0.0
        self.e_t_hat = 0.0
        self.e_k_hat = 0.0

        self.tau = 0.10

        self.alpha_t = 0.03
        self.alpha_k = 0.03
        self.beta = 0.90

        self.gamma_t = 0.03
        self.gamma_k = 0.03

        self.rho_t = 0.80
        self.rho_k = 0.80

        self.tbt_rate = float(os.getenv("MMKP_TBT_RATE", "0.4"))

        self._ewma_alpha = 0.25
        self._ewma_mean = None
        self._ewma_var = None

    def reset(self, req_num: int, decode_used: int, kv_budget: int = 0):
        self.reset_budget(decode_used)
        self.request_info = []
        self.kv_budget = kv_budget
        self.cur_time = time.perf_counter()
        self.edf_inf_token_num = 0
        self.edf_recomp_token_num = 0
        self.edf_kv_cost = 0

    def cal_kv_block_num(self, tokens: int) -> int:
        if tokens <= 0:
            return 0
        return (tokens + self.block_size - 1) // self.block_size
    
    def cal_kv_block_delta(self, old_token_num: int, new_token_num: int) -> int:
        old_blocks = self.cal_kv_block_num(old_token_num)
        new_blocks = self.cal_kv_block_num(new_token_num)
        return new_blocks - old_blocks

    def add_request_info(self, request):
        request.mmkp_info.selected_tokens = 0
        self.request_info.append(request.mmkp_info)

    def init_request_info(self, request,
                        num_new_local_computed_tokens,
                        num_external_computed_tokens,
                        num_computed_tokens, new_computed_blocks):

        remain_prefill_token = request.num_tokens - num_new_local_computed_tokens - num_external_computed_tokens

        max_chunk = min(
            remain_prefill_token, self.mmkp_max_len,
            max(0, self.inf_token_budget - self.inf_token),
        )
        token_cands = {
            1,
            min(self.chunked_prefill_size, max_chunk),
            min(2 * self.chunked_prefill_size, max_chunk),
            max_chunk,
        }
        token_cands = list(sorted(c for c in token_cands if c > 0))

        req_info = MMKPInfo(
            ddl_ts = request.enqueue_ts + self.ttft_limit,
            remain_prefill_token=remain_prefill_token,
            num_external_computed_tokens=num_external_computed_tokens,
            selected_tokens=0,
            total_token_num=request.num_tokens,
            num_new_local_computed_tokens=num_new_local_computed_tokens,
            new_computed_blocks=new_computed_blocks,
            token_cands=token_cands,
            num_computed_tokens=num_computed_tokens,
        )
        self.request_info.append(req_info)
        return req_info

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

        self.lambda_t = max(0.0, (1 - self.gamma_t) * self.lambda_t + self.alpha_t * self.e_t_hat)
        self.lambda_k = max(0.0, (1 - self.gamma_k) * self.lambda_k + self.alpha_k * self.e_k_hat)

    def _estimate_ttft_gain(self, req_info, inf_chunk):
        remain_after = max(0, req_info.remain_prefill_token - inf_chunk)
        if remain_after <= 0:
            return 1.0

        budget_s = req_info.ddl_ts - self.cur_ts - self.t_max
        if budget_s <= 0: 
            return 0.0

        future_chunk = max(self.chunked_prefill_size, 1)
        N = math.ceil(remain_after / future_chunk)

        if N == 0:
            return 1.0
        
        if self._ewma_mean is None: 
            return 1.0

        sum_mu = N * self._ewma_mean
        sum_sigma = math.sqrt(N * self._ewma_var)
        z = (budget_s - sum_mu) / max(sum_sigma, 1e-6)
        return 0.5 * (1 + math.erf(z / math.sqrt(2.0)))

    def bmmkp_solver(self, base_time):
        max_expected_ttft = -1

        for time_budget in self.time_budgets:
            self.t_max = time_budget + base_time

            candidates = []
            kv_budget=self.kv_budget
            t0 = max(time_budget, 1e-9)
            k0 = max(kv_budget, 1e-9)
            for req_id, req_info in enumerate(self.request_info):
                chunk_cands = req_info.token_cands
                for inf_chunk in chunk_cands:
                    delta_t = req_info.num_external_computed_tokens * self.rec_per_token + inf_chunk * self.inf_per_token
                    delta_k = self.cal_kv_block_delta(req_info.num_new_local_computed_tokens, req_info.num_external_computed_tokens + inf_chunk)
                    delta_b = inf_chunk
                    
                    gain = self._estimate_ttft_gain(req_info, inf_chunk)
                    w_cost = (delta_t / t0) + self.lambda_k * (delta_k / k0)
                    score = gain / (0.05 + w_cost)

                    candidates.append([
                        req_id,      # 0
                        inf_chunk,   # 1
                        delta_t,     # 2
                        delta_k,     # 3
                        delta_b,     # 4
                        gain,        # 5
                        w_cost,      # 6
                        score])      # 7

            candidates.sort(key=lambda x: (-x[7], x[2], x[3], -x[1]))
            chosen = {}
            inf_token = self.inf_token
            recomp_token = self.recomp_token
            current_selected = [0] * len(self.request_info)
            expected_ttft = 0
            for _id, item in enumerate(candidates):
                req_id, inf_chunk, delta_t, delta_k, delta_b, gain, w_cost, score = item
                req_info = self.request_info[req_id]
                if req_id not in chosen:
                    if delta_t > time_budget or delta_k > kv_budget or inf_token + delta_b > self.inf_token_budget:
                        continue        
                    time_budget -= delta_t
                    kv_budget -= delta_k
                    # req_info.selected_tokens = req_info.num_external_computed_tokens + inf_chunk
                    current_selected[req_id] = req_info.num_external_computed_tokens + inf_chunk
                    inf_token += delta_b
                    recomp_token += req_info.num_external_computed_tokens
                    chosen[req_id] = _id
                    expected_ttft += gain
            
            # _iter_t = self.get_recomp_cost(recomp_token) + self.get_inf_cost(inf_token)
            # self.t_max = _iter_t + base_time
            # expected_ttft = 0
            # for req_id, req_info in enumerate(self.request_info):
            #     expected_ttft += self._estimation_ttft_after_scheduling(req_info, current_selected[req_id])
            
            if expected_ttft > max_expected_ttft:
                max_expected_ttft = expected_ttft
                final_inf_token = inf_token
                final_recomp_token = recomp_token
                # Snapshot only the selections made in this trial.
                final_selected = list(current_selected)

        if max_expected_ttft > 0:
            self.inf_token = final_inf_token
            self.recomp_token = final_recomp_token
            for req_info, selected in zip(self.request_info, final_selected):
                req_info.selected_tokens = selected
        elif self.request_info:
            head_req = self.request_info[0]
            for inf_chunk in sorted(head_req.token_cands, reverse=True):
                delta_k = self.cal_kv_block_delta(
                    head_req.num_new_local_computed_tokens,
                    head_req.num_external_computed_tokens + inf_chunk,
                )
                if delta_k <= kv_budget and (self.inf_token + inf_chunk) <= self.inf_token_budget:
                    time_budget -= head_req.num_external_computed_tokens * self.rec_per_token + inf_chunk * self.inf_per_token
                    kv_budget -= delta_k
                    head_req.selected_tokens = head_req.num_external_computed_tokens + inf_chunk
                    self.inf_token += inf_chunk
                    self.recomp_token += head_req.num_external_computed_tokens
                    break

        return time_budget, kv_budget
    
    def run_scheduling(self, lookup_time):
        inf_time = self.get_inf_cost(self.inf_token) + self.rec_const
        self.cur_ts = time.perf_counter()

        slack_max = -1
        for req_info in self.request_info:
            e_comp_time = req_info.num_external_computed_tokens * self.rec_per_token + req_info.remain_prefill_token * self.inf_per_token
            if self.cur_ts + inf_time + e_comp_time * 1.05 <= req_info.ddl_ts:
                slack_max = max(slack_max, e_comp_time * 1.03)
        if slack_max > 0:
            slack_max = min((self.tbt_limit - lookup_time - inf_time) * 0.95, slack_max)
            self.time_budgets = [slack_max * 0.2, slack_max * 0.4, slack_max * 0.75, slack_max]
        else:
            self.time_budgets = [(self.tbt_limit - lookup_time - inf_time) * 0.95]

        print(f"[MMKP Scheduling] Starting scheduling with {len(self.request_info)} requests, based on lookup time {lookup_time:.4f}s")
        remaining_time, remaining_kv = self.bmmkp_solver(lookup_time + inf_time)
        self.update_lambda(remaining_time, remaining_kv)
        self.next_info_id = -1
        print(f"[MMKP Scheduling] recomp_token = {self.recomp_token} | inf_token = {self.inf_token} | remaining_time = {remaining_time:.4f} | remaining_kv = {remaining_kv}")
        return

    def get_next_info(self):
        self.next_info_id += 1
        assert self.next_info_id < len(self.request_info), "No more request info available"
        return self.request_info[self.next_info_id]
    
    def update_iter_observation(self, t_iter_s: float):
        if t_iter_s <= 0:
            return
        
        if self._ewma_mean is None:
            self._ewma_mean = t_iter_s
            self._ewma_var = (0.3 * t_iter_s) ** 2  # 保守的初始方差
            return
        
        delta = t_iter_s - self._ewma_mean
        self._ewma_mean += self._ewma_alpha * delta
        self._ewma_var = (1 - self._ewma_alpha) * (self._ewma_var + self._ewma_alpha * delta * delta)





class CMMKPHelperFutureProb:
    def __init__(self):
        self.prob_table = [1]
        self.attain_cnt = [0] * 10
        self.total_cnt = [0] * 10
        for i in range(10):
            self.prob_table.append(self.prob_table[-1] / 2)
    
    def get(self, N):
        if N <= 0:
            return 1.0
        if N > 9 or self.total_cnt[N] == 0:
            return 1 / (2 ** N)
        else:
            _ret = 1.0
            for i in range(1, N):
                _ret = min(_ret, self.attain_cnt[i] / (self.total_cnt[i] + 1))
            return _ret
    
    def update_tot(self, N):
        if N < 10:
            self.total_cnt[N] += 1
    
    def update_attain(self, N):
        if N < 10:
            self.attain_cnt[N] += 1

class CMMKPCostModel(CostModel):
    def __init__(self, token_budget=None, chunked_prefill_size=None, vllm_block_size=16):
        super().__init__(token_budget, chunked_prefill_size)
        
        self.block_size = vllm_block_size
        self.request_info: list[MMKPInfo] = []
        
        self.mmkp_max_len = 4 * self.chunked_prefill_size

        self.lambda_t = 0.0
        self.lambda_k = 0.0
        self.e_t_hat = 0.0
        self.e_k_hat = 0.0

        self.tau = 0.10

        self.alpha_t = 0.03
        self.alpha_k = 0.03
        self.beta = 0.90

        self.gamma_t = 0.03
        self.gamma_k = 0.03

        self.rho_t = 0.80
        self.rho_k = 0.80

        self.tbt_rate = float(os.getenv("MMKP_TBT_RATE", "0.4"))

        self.future_prob = CMMKPHelperFutureProb()

    def reset(self, req_num: int, decode_used: int, kv_budget: int = 0):
        self.reset_budget(decode_used)
        self.request_info = []
        self.kv_budget = kv_budget
        self.cur_time = time.perf_counter()
        self.edf_inf_token_num = 0
        self.edf_recomp_token_num = 0
        self.edf_kv_cost = 0

    def cal_kv_block_num(self, tokens: int) -> int:
        if tokens <= 0:
            return 0
        return (tokens + self.block_size - 1) // self.block_size
    
    def cal_kv_block_delta(self, old_token_num: int, new_token_num: int) -> int:
        old_blocks = self.cal_kv_block_num(old_token_num)
        new_blocks = self.cal_kv_block_num(new_token_num)
        return new_blocks - old_blocks

    def add_request_info(self, request):
        request.mmkp_info.selected_tokens = 0
        self.request_info.append(request.mmkp_info)

    def init_request_info(self, request,
                        num_new_local_computed_tokens,
                        num_external_computed_tokens,
                        num_computed_tokens, new_computed_blocks):

        remain_prefill_token = request.num_tokens - num_new_local_computed_tokens - num_external_computed_tokens

        # max_chunk = min(
        #     remain_prefill_token, self.mmkp_max_len,
        #     max(0, self.inf_token_budget - self.inf_token),
        # )

        # token_cands = {
        #     1,
        #     min(self.chunked_prefill_size, max_chunk),
        #     min(2 * self.chunked_prefill_size, max_chunk),
        #     max_chunk,
        # }
        # token_cands = {1, max_chunk}
        # token_cands = {max(1, max_chunk)}
        # if max_chunk < self.chunked_prefill_size and max_chunk > 1:
        #     token_cands = [1, max_chunk]
        # else:
        #     token_cands = [max_chunk]
        # token_cands = list(sorted(c for c in token_cands if c > 0))
        
        req_info = MMKPInfo(
            ddl_ts = request.enqueue_ts + self.ttft_limit,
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

        self.lambda_t = max(0.0, (1 - self.gamma_t) * self.lambda_t + self.alpha_t * self.e_t_hat)
        self.lambda_k = max(0.0, (1 - self.gamma_k) * self.lambda_k + self.alpha_k * self.e_k_hat)

    def _estimate_ttft_gain(self, req_info, time_budget, inf_chunk):
        if self.cur_ts + self.inf_time + time_budget >= req_info.ddl_ts:
            return 0.0

        remain_after = max(0, req_info.remain_prefill_token - inf_chunk)
        if remain_after <= 0:
            return 1.0

        assert self.chunked_prefill_size is not None and self.chunked_prefill_size > 0, "Chunked prefill size must be greater than 0"
        N = math.ceil(remain_after / self.chunked_prefill_size)
        # print(f"[EST Gain] {N}, {remain_after}, {self.future_prob.get(N)}")
        return self.future_prob.get(N)

    def bmmkp_solver(self, base_time):
        max_expected_ttft = -1

        for time_budget in self.time_budgets:
            self.t_max = time_budget + base_time

            candidates = []
            kv_budget=self.kv_budget
            t0 = max(time_budget, 1e-9)
            k0 = max(kv_budget, 1e-9)
            for req_id, req_info in enumerate(self.request_info):
                chunk_cands = req_info.token_cands
                for inf_chunk in chunk_cands:
                    delta_t = req_info.num_external_computed_tokens * self.rec_per_token + inf_chunk * self.inf_per_token
                    delta_k = self.cal_kv_block_delta(req_info.num_new_local_computed_tokens, req_info.num_external_computed_tokens + inf_chunk)
                    delta_b = inf_chunk
                    
                    gain = self._estimate_ttft_gain(req_info, time_budget, inf_chunk)
                    w_cost = (delta_t / t0) + self.lambda_k * (delta_k / k0)
                    score = gain / (0.05 + w_cost)

                    candidates.append([
                        req_id,      # 0
                        inf_chunk,   # 1
                        delta_t,     # 2
                        delta_k,     # 3
                        delta_b,     # 4
                        gain,        # 5
                        w_cost,      # 6
                        score])      # 7

            candidates.sort(key=lambda x: (-x[7], x[2], x[3], -x[1]))
            chosen = {}
            inf_token = self.inf_token
            recomp_token = self.recomp_token
            current_selected = [0] * len(self.request_info)
            expected_ttft = 0
            for _id, item in enumerate(candidates):
                req_id, inf_chunk, delta_t, delta_k, delta_b, gain, w_cost, score = item
                req_info = self.request_info[req_id]
                if req_id not in chosen:
                    if delta_t > time_budget or delta_k > kv_budget or inf_token + delta_b > self.inf_token_budget:
                        continue        
                    time_budget -= delta_t
                    kv_budget -= delta_k
                    # req_info.selected_tokens = req_info.num_external_computed_tokens + inf_chunk
                    current_selected[req_id] = req_info.num_external_computed_tokens + inf_chunk
                    inf_token += delta_b
                    recomp_token += req_info.num_external_computed_tokens
                    chosen[req_id] = _id
                    expected_ttft += gain
            
            # _iter_t = self.get_recomp_cost(recomp_token) + self.get_inf_cost(inf_token)
            # self.t_max = _iter_t + base_time
            # expected_ttft = 0
            # for req_id, req_info in enumerate(self.request_info):
            #     expected_ttft += self._estimation_ttft_after_scheduling(req_info, current_selected[req_id])
            
            if expected_ttft > max_expected_ttft:
                max_expected_ttft = expected_ttft
                final_inf_token = inf_token
                final_recomp_token = recomp_token
                # Snapshot only the selections made in this trial.
                final_selected = list(current_selected)

        if max_expected_ttft > 0:
            self.inf_token = final_inf_token
            self.recomp_token = final_recomp_token
            # _selected_cnt = 0
            for req_info, selected in zip(self.request_info, final_selected):
                req_info.selected_tokens = selected
                # if selected > 0:
                    # _selected_cnt += 1
            # print(f"===>> Select {_selected_cnt} reqs")
            return time_budget, kv_budget

        time_budget = self.time_budgets[-1]
        kv_budget = self.kv_budget
        if self.request_info:
            # head_req = self.request_info[0]
            # print("===>> ADD ONE")
            for head_req_id, head_req in enumerate(self.request_info):
                for inf_chunk in sorted(head_req.token_cands, reverse=True):
                    delta_k = self.cal_kv_block_delta(
                        head_req.num_new_local_computed_tokens,
                        head_req.num_external_computed_tokens + inf_chunk,
                    )
                    if delta_k <= kv_budget and (self.inf_token + inf_chunk) <= self.inf_token_budget:
                        time_budget -= head_req.num_external_computed_tokens * self.rec_per_token + inf_chunk * self.inf_per_token
                        kv_budget -= delta_k
                        self.request_info[head_req_id].selected_tokens = head_req.num_external_computed_tokens + inf_chunk
                        self.inf_token += inf_chunk
                        self.recomp_token += head_req.num_external_computed_tokens
                        break
        
        return time_budget, kv_budget
    
    def run_scheduling(self, lookup_time):
        self.inf_time = self.get_inf_cost(self.inf_token) + self.rec_const
        self.cur_ts = time.perf_counter()

        for req_info_id, req_info in enumerate(self.request_info):
            max_chunk = min(
                req_info.remain_prefill_token, self.mmkp_max_len,
                max(0, self.inf_token_budget - self.inf_token),
            )


            # token_cands = {
            #     1,
            #     min(self.chunked_prefill_size, max_chunk),
            #     min(2 * self.chunked_prefill_size, max_chunk),
            #     max_chunk,
            # }
            # self.request_info[req_info_id].token_cands = list(sorted(c for c in token_cands if c > 0))

            if max_chunk < self.chunked_prefill_size and max_chunk > 1:
                self.request_info[req_info_id].token_cands = list(set([max(max_chunk, 1), 1]))
            else:
                self.request_info[req_info_id].token_cands = [max(max_chunk, 1)]
            

        # slack_max = -1
        # for req_info in self.request_info:
        #     e_comp_time = req_info.num_external_computed_tokens * self.rec_per_token + req_info.remain_prefill_token * self.inf_per_token
        #     if self.cur_ts + self.inf_time + e_comp_time * 1.05 <= req_info.ddl_ts:
        #         slack_max = max(slack_max, e_comp_time * 1.03)
        # if slack_max > 0:
        #     slack_max = min((self.tbt_limit - lookup_time - self.inf_time) * 0.95, slack_max)
        #     self.time_budgets = [slack_max * 0.2, slack_max * 0.4, slack_max * 0.75, slack_max]
        # else:
        #     self.time_budgets = [(self.tbt_limit - lookup_time - self.inf_time) * 0.95]

        self.time_budgets = [(self.tbt_limit - lookup_time - self.inf_time) * 0.4]

        print(f"[CMMKP Scheduling] Starting scheduling with {len(self.request_info)} requests, time budgets = {self.time_budgets}, lookup time {lookup_time:.4f} s, inf time {self.inf_time:.4f} s")
        remaining_time, remaining_kv = self.bmmkp_solver(lookup_time + self.inf_time)
        self.update_lambda(remaining_time, remaining_kv)
        self.next_info_id = -1
        print(f"[CMMKP Scheduling] recomp_token = {self.recomp_token} | inf_token = {self.inf_token} | remaining_time = {remaining_time:.4f} | remaining_kv = {remaining_kv}")
        return

    def get_next_info(self):
        self.next_info_id += 1
        assert self.next_info_id < len(self.request_info), "No more request info available"
        return self.request_info[self.next_info_id]
    
    def update_req_running(self, req_info):
        remain_token = max(0, req_info.total_token_num - req_info.selected_tokens)
        N = math.ceil(remain_token / self.chunked_prefill_size)
        self.future_prob.update_tot(N)
        return N

    def update_req_first_token(self, N):
        self.future_prob.update_attain(N)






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


class LPCostModel(CostModel):
    def __init__(self, token_budget=None, chunked_prefill_size=None, vllm_block_size=16):
        super().__init__(token_budget, chunked_prefill_size)
        
        self.block_size = vllm_block_size
        self.request_info: list[MMKPInfo] = []
        
        self.mmkp_max_len = 4 * self.chunked_prefill_size

        self.lambda_t = 1.0
        self.lambda_k = 1.0
        self.price_floor = 1e-6
        self.e_t_hat = 0.0
        self.e_k_hat = 0.0

        self.tau = 0.10

        self.alpha_t = 0.03
        self.alpha_k = 0.03
        self.beta = 0.90

        self.gamma_t = 0.03
        self.gamma_k = 0.03

        self.rho_t = 0.80
        self.rho_k = 0.80

        self.tbt_rate = float(os.getenv("MMKP_TBT_RATE", "0.4"))

        self.future_prob = CMMKPHelperFutureProb()

    def reset(self, req_num: int, decode_used: int, kv_budget: int = 0):
        self.reset_budget(decode_used)
        self.request_info = []
        self.kv_budget = kv_budget
        self.cur_time = time.perf_counter()
        self.edf_inf_token_num = 0
        self.edf_recomp_token_num = 0
        self.edf_kv_cost = 0

    def cal_kv_block_num(self, tokens: int) -> int:
        if tokens <= 0:
            return 0
        return (tokens + self.block_size - 1) // self.block_size
    
    def cal_kv_block_delta(self, old_token_num: int, new_token_num: int) -> int:
        old_blocks = self.cal_kv_block_num(old_token_num)
        new_blocks = self.cal_kv_block_num(new_token_num)
        return new_blocks - old_blocks

    def add_request_info(self, request):
        request.mmkp_info.selected_tokens = 0
        self.request_info.append(request.mmkp_info)

    def init_request_info(self, request,
                        num_new_local_computed_tokens,
                        num_external_computed_tokens,
                        num_computed_tokens, new_computed_blocks):

        remain_prefill_token = request.num_tokens - num_new_local_computed_tokens - num_external_computed_tokens

        req_info = MMKPInfo(
            ddl_ts = request.enqueue_ts + self.ttft_limit,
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
            req_info.remain_prefill_token, self.mmkp_max_len,
            max(0, self.inf_token_budget - self.inf_token),
        )
        token_cands = {
            1,
            min(self.chunked_prefill_size, max_chunk),
            min(2 * self.chunked_prefill_size, max_chunk),
            max_chunk,
        }
        req_info.token_cands = list(sorted(c for c in token_cands if 0 < c <= max_chunk))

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

        self.lambda_t = max(self.price_floor, (1 - self.gamma_t) * self.lambda_t + self.alpha_t * self.e_t_hat)
        self.lambda_k = max(self.price_floor, (1 - self.gamma_k) * self.lambda_k + self.alpha_k * self.e_k_hat)

    def _estimate_ttft_gain(self, req_info, time_budget, inf_chunk):
        if self.cur_ts + self.inf_time + time_budget >= req_info.ddl_ts:
            return 0.0

        remain_after = max(0, req_info.remain_prefill_token - inf_chunk)
        if remain_after <= 0:
            return 1.0

        assert self.chunked_prefill_size is not None and self.chunked_prefill_size > 0, "Chunked prefill size must be greater than 0"
        N = math.ceil(remain_after / self.chunked_prefill_size)
        return self.future_prob.get(N)

    def _build_lp_points_for_request(self, req_id, req_info, time_budget, kv_budget, mu_t, mu_k):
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
            delta_t = (
                req_info.num_external_computed_tokens * self.rec_per_token
                + inf_chunk * self.inf_per_token
            )
            delta_k = self.cal_kv_block_delta(
                req_info.num_new_local_computed_tokens,
                req_info.num_external_computed_tokens + inf_chunk,
            )
            delta_b = inf_chunk
            gain = self._estimate_ttft_gain(req_info, time_budget, inf_chunk)
            s_cost = mu_t * (delta_t / t0) + mu_k * (delta_k / k0)
            points.append(
                LPOptionPoint(
                    req_id=req_id,
                    inf_chunk=inf_chunk,
                    delta_t=delta_t,
                    delta_k=delta_k,
                    delta_b=delta_b,
                    gain=gain,
                    s_cost=s_cost,
                    selected_tokens=req_info.num_external_computed_tokens + inf_chunk,
                    is_dummy=False,
                )
            )
        return points

    def _slope(self, old_point, new_point):
        eps = 1e-9
        ds = new_point.s_cost - old_point.s_cost
        dv = new_point.gain - old_point.gain
        if ds <= eps:
            if dv > 0:
                return 1e30
            return -1e30
        return dv / ds

    def _upper_concave_hull(self, points):
        eps = 1e-9
        dummy = next(point for point in points if point.is_dummy)
        best_by_cost = {}
        for point in points:
            if point.is_dummy:
                continue
            prev = best_by_cost.get(point.s_cost)
            if (
                prev is None
                or point.gain > prev.gain
                or (abs(point.gain - prev.gain) <= eps and point.inf_chunk > prev.inf_chunk)
            ):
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
                a = hull[-2]
                b = hull[-1]
                if self._slope(a, b) < self._slope(b, point) - eps:
                    hull.pop()
                else:
                    break
            hull.append(point)
        return hull

    def _make_upgrade(self, req_id, chain, from_level):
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
        if ds <= eps:
            rho = 1e30
        else:
            rho = dv / ds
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

        mu_t = max(self.lambda_t, self.price_floor)
        mu_k = max(self.lambda_k, self.price_floor)
        B = mu_t + mu_k

        chains = {}
        selected = {}
        best_singleton = None
        best_singleton_gain = -1.0

        for req_id, req_info in enumerate(self.request_info):
            points = self._build_lp_points_for_request(
                req_id, req_info, time_budget, kv_budget, mu_t, mu_k
            )
            for point in points:
                if point.is_dummy:
                    continue
                if (
                    point.s_cost <= B + eps
                    and point.delta_t <= time_budget + eps
                    and point.delta_k <= kv_budget
                    and self.inf_token + point.delta_b <= self.inf_token_budget
                    and point.gain > best_singleton_gain
                ):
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
            if upgrade is None:
                continue
            heapq.heappush(heap, (-upgrade.rho, push_id, upgrade))
            push_id += 1

        scalar_used = 0.0
        value_used = 0.0
        time_used = 0.0
        kv_used = 0
        inf_added = 0

        while heap:
            _, _, upgrade = heapq.heappop(heap)
            req_id = upgrade.req_id
            if level[req_id] != upgrade.from_level:
                continue
            if scalar_used + upgrade.ds > B + eps:
                break

            chain = chains[req_id]
            old = selected[req_id]
            new = chain[upgrade.to_level]
            new_time_used = time_used - old.delta_t + new.delta_t
            new_kv_used = kv_used - old.delta_k + new.delta_k
            new_inf_added = inf_added - old.delta_b + new.delta_b

            # The approximation bound applies to the scalar grouped core.
            # These original time/KV/token checks are deployment safeguards:
            # they guarantee scheduler feasibility, but the scalar bound does
            # not automatically extend to the full two-dimensional scheduler.
            if (
                new_time_used > time_budget + eps
                or new_kv_used > kv_budget
                or self.inf_token + new_inf_added > self.inf_token_budget
            ):
                continue

            selected[req_id] = new
            level[req_id] = upgrade.to_level
            scalar_used += upgrade.ds
            value_used += upgrade.dv
            time_used = new_time_used
            kv_used = new_kv_used
            inf_added = new_inf_added

            next_upgrade = self._make_upgrade(req_id, chain, upgrade.to_level)
            if next_upgrade is not None:
                heapq.heappush(heap, (-next_upgrade.rho, push_id, next_upgrade))
                push_id += 1

        # This solver implements a group-aware marginal-density greedy core.
        # The scalar grouped core corresponds to the LP-relaxation view of
        # grouped knapsack and supports the 1/2 bound with best singleton.
        if best_singleton is not None and best_singleton.gain > value_used + eps:
            selected = {req_id: chain[0] for req_id, chain in chains.items()}
            selected[best_singleton.req_id] = best_singleton
            value_used = best_singleton.gain
            time_used = best_singleton.delta_t
            kv_used = best_singleton.delta_k

        return value_used, selected, time_used, kv_used

    def _progress_fallback(self, time_budget):
        eps = 1e-9
        time_budget = max(time_budget, 0.0)
        kv_budget = self.kv_budget
        for head_req_id, head_req in enumerate(self.request_info):
            for inf_chunk in sorted(head_req.token_cands or [], reverse=True):
                delta_t = (
                    head_req.num_external_computed_tokens * self.rec_per_token
                    + inf_chunk * self.inf_per_token
                )
                delta_k = self.cal_kv_block_delta(
                    head_req.num_new_local_computed_tokens,
                    head_req.num_external_computed_tokens + inf_chunk,
                )
                if (
                    delta_t <= time_budget + eps
                    and delta_k <= kv_budget
                    and self.inf_token + inf_chunk <= self.inf_token_budget
                ):
                    time_budget -= delta_t
                    kv_budget -= delta_k
                    self.request_info[head_req_id].selected_tokens = (
                        head_req.num_external_computed_tokens + inf_chunk
                    )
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
            expected_ttft, selected, time_used, kv_used = self._lp_solver_for_budget(time_budget)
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

        self.time_budgets = [(self.tbt_limit - lookup_time - self.inf_time) * 0.4]

        print(f"[LP Scheduling] Starting scheduling with {len(self.request_info)} requests, non-empty cands = {non_empty_cands}, time budgets = {self.time_budgets}, lookup time {lookup_time:.4f} s, inf time {self.inf_time:.4f} s")
        remaining_time, remaining_kv = self.lp_solver(lookup_time + self.inf_time)
        self.update_lambda(remaining_time, remaining_kv)
        self.next_info_id = -1
        print(f"[LP Scheduling] recomp_token = {self.recomp_token} | inf_token = {self.inf_token} | remaining_time = {remaining_time:.4f} | remaining_kv = {remaining_kv}")
        return

    def get_next_info(self):
        self.next_info_id += 1
        assert self.next_info_id < len(self.request_info), "No more request info available"
        return self.request_info[self.next_info_id]
    
    def update_req_running(self, req_info):
        remain_token = max(0, req_info.total_token_num - req_info.selected_tokens)
        N = math.ceil(remain_token / self.chunked_prefill_size)
        self.future_prob.update_tot(N)
        return N

    def update_req_first_token(self, N):
        self.future_prob.update_attain(N)


class CLPCostModel(LPCostModel):

    def init_token_cands(self, req_info):
        max_chunk = min(
            req_info.remain_prefill_token, self.mmkp_max_len,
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

        self.lambda_t = max(0.0, (1 - self.gamma_t) * self.lambda_t + self.alpha_t * self.e_t_hat)
        self.lambda_k = max(0.0, (1 - self.gamma_k) * self.lambda_k + self.alpha_k * self.e_k_hat)

    def _lp_solver_for_budget(self, time_budget):
        eps = 1e-9
        kv_budget = self.kv_budget
        if not self.request_info or time_budget <= eps:
            return 0.0, {}, 0.0, 0

        mu_t = 1.0
        mu_k = max(self.lambda_k, 0.0)
        B = mu_t + mu_k

        chains = {}
        selected = {}
        best_singleton = None
        best_singleton_gain = -1.0

        for req_id, req_info in enumerate(self.request_info):
            raw_points = self._build_lp_points_for_request(
                req_id, req_info, time_budget, kv_budget, mu_t, mu_k
            )
            points = []
            for point in raw_points:
                if point.is_dummy:
                    points.append(point)
                    continue
                if (
                    point.delta_t <= time_budget + eps
                    and point.delta_k <= kv_budget
                    and self.inf_token + point.delta_b <= self.inf_token_budget
                ):
                    points.append(point)
                    if point.s_cost <= B + eps and point.gain > best_singleton_gain:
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
            if upgrade is None:
                continue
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
            if scalar_used + upgrade.ds > B + eps:
                break

            chain = chains[req_id]
            old = selected[req_id]
            new = chain[upgrade.to_level]
            inc_time = new.delta_t - old.delta_t
            inc_kv = new.delta_k - old.delta_k
            inc_inf = new.delta_b - old.delta_b

            if (
                inc_time > remaining_time + eps
                or inc_kv > remaining_kv
                or inc_inf > remaining_inf_budget
            ):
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
                heapq.heappush(heap, (-next_upgrade.rho, push_id, next_upgrade))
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
                delta_t = (
                    head_req.num_external_computed_tokens * self.rec_per_token
                    + inf_chunk * self.inf_per_token
                )
                delta_k = self.cal_kv_block_delta(
                    head_req.num_new_local_computed_tokens,
                    head_req.num_external_computed_tokens + inf_chunk,
                )
                if delta_k <= kv_budget and self.inf_token + inf_chunk <= self.inf_token_budget:
                    time_budget -= delta_t
                    kv_budget -= delta_k
                    self.request_info[head_req_id].selected_tokens = (
                        head_req.num_external_computed_tokens + inf_chunk
                    )
                    self.inf_token += inf_chunk
                    self.recomp_token += head_req.num_external_computed_tokens
                    return time_budget, kv_budget
        return time_budget, kv_budget


class CPPLPCostModel(CLPCostModel):
    def _make_cpp_upgrade(self, req_id, chain, from_level):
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
        if ds <= eps:
            rho = 1e30
        else:
            rho = dv / ds
        return (-rho, req_id, to_level, ds, dv)

    def _lp_solver_for_budget(self, time_budget):
        eps = 1e-9
        kv_budget = self.kv_budget
        if not self.request_info or time_budget <= eps:
            return 0.0, {}, 0.0, 0

        mu_t = max(self.lambda_t, 0.0)
        mu_k = max(self.lambda_k, 0.0)
        B = mu_t + mu_k

        chains = []
        selected = []
        best_singleton = None
        best_singleton_gain = -1.0

        for req_id, req_info in enumerate(self.request_info):
            raw_points = self._build_lp_points_for_request(
                req_id, req_info, time_budget, kv_budget, mu_t, mu_k
            )
            points = []
            for point in raw_points:
                if point.is_dummy:
                    points.append(point)
                    continue
                if (
                    point.delta_t <= time_budget + eps
                    and point.delta_k <= kv_budget
                    and self.inf_token + point.delta_b <= self.inf_token_budget
                ):
                    points.append(point)
                    if point.s_cost <= B + eps and point.gain > best_singleton_gain:
                        best_singleton = point
                        best_singleton_gain = point.gain

            chain = self._upper_concave_hull(points)
            chains.append(chain)
            selected.append(chain[0])

        heap = []
        for req_id, chain in enumerate(chains):
            upgrade = self._make_cpp_upgrade(req_id, chain, 0)
            if upgrade is None:
                continue
            heapq.heappush(heap, upgrade)

        scalar_used = 0.0
        value_used = 0.0
        remaining_time = time_budget
        remaining_kv = kv_budget
        remaining_inf_budget = self.inf_token_budget - self.inf_token

        while heap:
            _, req_id, to_level, ds, dv = heapq.heappop(heap)
            if scalar_used + ds > B + eps:
                break

            chain = chains[req_id]
            old = selected[req_id]
            new = chain[to_level]
            inc_time = new.delta_t - old.delta_t
            inc_kv = new.delta_k - old.delta_k
            inc_inf = new.delta_b - old.delta_b

            if (
                inc_time > remaining_time + eps
                or inc_kv > remaining_kv
                or inc_inf > remaining_inf_budget
            ):
                continue

            selected[req_id] = new
            scalar_used += ds
            value_used += dv
            remaining_time -= inc_time
            remaining_kv -= inc_kv
            remaining_inf_budget -= inc_inf

            next_upgrade = self._make_cpp_upgrade(req_id, chain, to_level)
            if next_upgrade is not None:
                heapq.heappush(heap, next_upgrade)

        time_used = time_budget - remaining_time
        kv_used = kv_budget - remaining_kv

        if best_singleton is not None and best_singleton.gain > value_used + eps:
            selected = [chain[0] for chain in chains]
            selected[best_singleton.req_id] = best_singleton
            value_used = best_singleton.gain
            time_used = best_singleton.delta_t
            kv_used = best_singleton.delta_k

        return value_used, {
            req_id: option for req_id, option in enumerate(selected)
        }, time_used, kv_used

class TestMethodCostModel(CLPCostModel):
    """CLP variant for the current remote experiment.

    The baseline CLP path keeps the CMMKP-style sparse candidate set. This
    variant only expands per-request chunk candidates so the LP core can trade
    one large admission for several smaller admissions under tight time/KV
    budgets.
    """

    def init_token_cands(self, req_info):
        max_chunk = min(
            req_info.remain_prefill_token, self.mmkp_max_len,
            max(0, self.inf_token_budget - self.inf_token),
        )
        if max_chunk <= 0:
            req_info.token_cands = []
            return

        candidates = {
            1,
            min(max_chunk, max(1, self.chunked_prefill_size // 4)),
            min(max_chunk, max(1, self.chunked_prefill_size // 2)),
            min(max_chunk, self.chunked_prefill_size),
            min(max_chunk, 2 * self.chunked_prefill_size),
            max_chunk,
        }
        req_info.token_cands = sorted(c for c in candidates if 0 < c <= max_chunk)
