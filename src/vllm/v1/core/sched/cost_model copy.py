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

        self.inf_const = float(os.getenv("SCHED_COST_MODEL_INF_CONST", "0.054"))
        self.inf_per_token = float(os.getenv("SCHED_COST_MODEL_INF_PER_TOKEN", "0.000075"))
        self.rec_const = float(os.getenv("SCHED_COST_MODEL_REC_CONST", "0.075"))
        self.rec_per_token = float(os.getenv("SCHED_COST_MODEL_REC_PER_TOKEN", "0.000015"))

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
        self._calib_forgetting = 0.995
        self._calib_warmup = 5
        # Separate RLS models:
        #   inference:   t_inf  ~= inf_const + inf_per_token * inf_tokens
        #   recomputing: t_rec  ~= rec_const + rec_per_token * rec_tokens
        self._calib_inf_count = 0
        self._calib_rec_count = 0
        self._calib_inf_theta = np.array([self.inf_const, self.inf_per_token],
                         dtype=np.float64)
        self._calib_rec_theta = np.array([self.rec_const, self.rec_per_token],
                         dtype=np.float64)
        self._calib_inf_P = np.eye(2, dtype=np.float64) * 1.0
        self._calib_rec_P = np.eye(2, dtype=np.float64) * 1.0

        self._calib_token_center = 512.0
        self._calib_token_scale = 512.0

        self._calib_max_abs_err = 0.02
        self._calib_max_rel_err = 0.50

        self._calib_small_token_threshold = 128
        self._calib_small_token_min_interval = 4

        self._calib_rec_small_token_skip = 0
        self._calib_inf_small_token_skip = 0

        self._calib_lam_small = 0.999
        self._calib_lam_large = 0.992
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

    def _recover_linear_params(self, theta: np.ndarray) -> tuple[float, float]:
        const = float(theta[0] - theta[1] * self._calib_token_center / self._calib_token_scale)
        per_token = float(theta[1] / self._calib_token_scale)
        return const, per_token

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

        print(f"\n[SchedMonitor] ========== EXECUTION COMPARISON ==========")
        print(f"[SchedMonitor] Iteration {self.iteration_count}")

        if recomp_time_s is not None and inf_time_s is not None:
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

        print(f"[SchedMonitor] =============================================\n")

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
            self._log_execution_comparison(recomp_time_s, inf_time_s)

        rec_tokens = self.last_recomp_token
        if (not ((recomp_time_s is None) or (rec_tokens is None))) and rec_tokens > 0 and recomp_time_s > 0:
            print(
                f"[CostModel Before Update] "
                f"rec_time_s: {recomp_time_s:.4f} | "
                f"rec_const: {self.rec_const:.6f} | rec_per_token: {self.rec_per_token:.8f}"
            )
            
            self._calib_rec_count += 1
            if self._calib_rec_count > self._calib_warmup:
                if not self._should_skip_small_token_update(rec_tokens, kind="rec"):
                    x = self._build_token_feature(rec_tokens)
                    y = float(recomp_time_s)

                    if (rec_tokens >= self._calib_small_token_threshold) or self._should_accept_rls_sample(self._calib_rec_theta, x, y):
                        lam = self._token_based_lambda(rec_tokens)

                        theta, P = self._rls_update(
                            self._calib_rec_theta, self._calib_rec_P,
                            x, y, lam)

                        theta[0] = max(theta[0], 1e-9)
                        theta[1] = max(theta[1], 1e-9)

                        self._calib_rec_theta = theta
                        self._calib_rec_P = P

                        rec_const, rec_per_token = self._recover_linear_params(theta)
                        self.rec_const = rec_const
                        self.rec_per_token = rec_per_token

                        print(f"[CostModel Update] "
                              f"rec_token: {rec_tokens} | rec_time_s: {recomp_time_s:.4f} | "
                              f"rec_const: {self.rec_const:.6f} | rec_per_token: {self.rec_per_token:.8f}")

        inf_tokens = self.last_inf_token
        if (not ((inf_time_s is None) or (inf_tokens is None))) and inf_tokens > 0 and inf_time_s > 0:
            print(
                f"[CostModel Before Update] "
                f"inf_time_s: {inf_time_s:.4f} | "
                f"inf_const: {self.inf_const:.6f} | inf_per_token: {self.inf_per_token:.8f}"
            )

            self._calib_inf_count += 1
            if self._calib_inf_count > self._calib_warmup:
                if not self._should_skip_small_token_update(inf_tokens, kind="inf"):
                    x = self._build_token_feature(inf_tokens)
                    y = float(inf_time_s)

                    if (inf_tokens >= self._calib_small_token_threshold) or self._should_accept_rls_sample(self._calib_inf_theta, x, y):
                        lam = self._token_based_lambda(inf_tokens)

                        theta, P = self._rls_update(
                            self._calib_inf_theta, self._calib_inf_P,
                            x, y, lam)

                        theta[0] = max(theta[0], 1e-9)
                        theta[1] = max(theta[1], 1e-9)

                        self._calib_inf_theta = theta
                        self._calib_inf_P = P

                        inf_const, inf_per_token = self._recover_linear_params(theta)
                        self.inf_const = inf_const
                        self.inf_per_token = inf_per_token

                        print(f"[CostModel Update] "
                              f"inf_token: {inf_tokens} | inf_time_s: {inf_time_s:.4f} | "
                              f"inf_const: {self.inf_const:.6f} | inf_per_token: {self.inf_per_token:.8f}")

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
class LagrangeInfo:
    request: Any  # Reference to the Request object
    pending_time: float
    recomp_token_num: int
    token_cands: list[int]
    selected_tokens: int
    total_token_num: int
    num_exist_tokens: int
    # Request Info
    num_computed_tokens: int
    num_new_local_computed_tokens: int
    new_computed_blocks: Any
    num_external_computed_tokens: int

class LagrangeCostModel(CostModel):
    def __init__(self, token_budget=None, vllm_block_size=16):
        super().__init__(token_budget)
        # self.eta_min = float(os.getenv("LAGRANGE_ETA_MIN", "0.1"))
        # self.eta_max = float(os.getenv("LAGRANGE_ETA_MAX", "10.0"))
        self.iter_num = int(os.getenv("LAGRANGE_ITERS", "5"))
        self.alpha = float(os.getenv("LAGRANGE_ALPHA", "0.01"))
        self.cand_max_size = int(os.getenv("LAGRANGE_CAND_NUM", "5"))
        self.block_size = vllm_block_size
        self.request_lginfo: list[LagrangeInfo] = []
        self.lambda_t = 0.0
        self.lambda_k = 0.0
    
    def reset_lagrange(self, req_num: int, decode_used: int, kv_budget: int = 0):
        if req_num < 5 and decode_used < 10 and kv_budget > 21000:
            self.lambda_t = 0.0
            self.lambda_k = 0.0
        self.reset_budget(decode_used)
        self.request_lginfo = []
        # self.eta = req_num
        self.kv_budget = kv_budget
        # self.eta = max(self.eta_min, min(self.eta_max, req_num * 0.1))

    def cal_kv_block_num(self, tokens: int) -> int:
        if tokens <= 0:
            return 0
        return (tokens + self.block_size - 1) // self.block_size
        
    def cal_score(self, req_info: LagrangeInfo) -> int:
        best_score = 0
        best_token_num = 0
        recomp_cost = req_info.recomp_token_num * self.rec_per_token

        for t in req_info.token_cands:
            t_cost = recomp_cost + max(0, t - req_info.recomp_token_num) * self.inf_per_token
            kv_delta = self.cal_kv_block_delta(req_info.num_exist_tokens, req_info.num_exist_tokens + t)
            benefit = req_info.pending_time * (req_info.num_exist_tokens + t) / req_info.total_token_num
            # benefit = req_info.pending_time * (req_info.num_exist_tokens + t) / req_info.total_token_num
            score = benefit - self.lambda_t * t_cost - self.lambda_k * kv_delta
            if score > best_score:
                best_score = score
                best_token_num = t

        return best_token_num
        
    def add_request_lginfo(self, request, num_computed_tokens, num_new_tokens,
                          num_new_local_computed_tokens, new_computed_blocks,
                          num_external_computed_tokens):
        token_cands = set()

        if num_external_computed_tokens > 0:
            token_cands.add(num_external_computed_tokens + 1)

        if self.cand_max_size * self.block_size > num_new_tokens:
            step_size = max(1, int(num_new_tokens // self.cand_max_size))
        else:
            step_size = self.block_size
            
        for i in range(self.cand_max_size - 1):
            token_cand = num_external_computed_tokens + (i + 1) * step_size
            if token_cand > num_external_computed_tokens + num_new_tokens:
                break
            token_cands.add(token_cand)
        token_cands.add(num_external_computed_tokens + num_new_tokens)
        token_cands = list(token_cands)
        pending_time = time.perf_counter() - request.pending_ts
        
        lg_info = LagrangeInfo(
            request=request,
            pending_time=pending_time,
            recomp_token_num=num_external_computed_tokens,
            token_cands=token_cands,
            selected_tokens=0,
            total_token_num=request.num_tokens,
            num_computed_tokens=num_computed_tokens,
            num_new_local_computed_tokens=num_new_local_computed_tokens,
            new_computed_blocks=new_computed_blocks,
            num_external_computed_tokens=num_external_computed_tokens,
            num_exist_tokens=num_computed_tokens - num_external_computed_tokens,
        )
        self.request_lginfo.append(lg_info)

    def cal_inf_tok_density(self, req_info: LagrangeInfo) -> float:
        if req_info.recomp_token_num > 0 and req_info.selected_tokens <= req_info.recomp_token_num + 1:
            return float("inf")
        return req_info.pending_time / req_info.total_token_num
    
    def cal_recomp_tok_density(self, req_info: LagrangeInfo) -> float:
        if req_info.selected_tokens < req_info.recomp_token_num:
            return float("inf")
        benefit = req_info.pending_time * (req_info.num_exist_tokens + req_info.recomp_token_num) / req_info.total_token_num
        cost = (self.lambda_t) * req_info.recomp_token_num * self.rec_per_token + self.lambda_k * self.cal_kv_block_num(req_info.recomp_token_num)
        return benefit / cost if cost > 0 else float('inf')

    def try_reduce_inf_tok(self, req_info: LagrangeInfo, total_time: float, delta_kv: int) -> tuple[LagrangeInfo, float, int]:
        if req_info.selected_tokens <= req_info.recomp_token_num:
            return req_info, total_time, delta_kv
        time_token_num = 0
        if total_time > self.t_max:
            time_token_num = int((total_time - self.t_max) / self.inf_per_token)
        kv_token_num = 0
        if delta_kv > self.kv_budget:
            kv_token_num = (delta_kv - self.kv_budget) * self.block_size
        reduced_token_num = min(max(time_token_num, kv_token_num), req_info.selected_tokens - req_info.recomp_token_num - 1)

        delta_kv -= self.cal_kv_block_num(req_info.num_exist_tokens + req_info.selected_tokens)
        delta_kv += self.cal_kv_block_num(req_info.num_exist_tokens + req_info.selected_tokens - reduced_token_num)
        req_info.selected_tokens -= reduced_token_num
        self.inf_token -= reduced_token_num
        total_time = self.get_total_time()
        return req_info, total_time, delta_kv
    
    def try_reduce_recomp_tok(self, req_info: LagrangeInfo, total_time: float, delta_kv: int) -> tuple[LagrangeInfo, float, int]:
        assert req_info.selected_tokens > req_info.recomp_token_num
        self.inf_token -= (req_info.selected_tokens - req_info.recomp_token_num)
        self.recomp_token -= req_info.recomp_token_num

        total_time = self.get_total_time()
        delta_kv -= self.cal_kv_block_num(req_info.num_exist_tokens + req_info.selected_tokens)
        req_info.selected_tokens = 0
        return req_info, total_time, delta_kv
    
    def cal_kv_block_delta(self, old_token_num: int, new_token_num: int) -> int:
        old_blocks = self.cal_kv_block_num(old_token_num)
        new_blocks = self.cal_kv_block_num(new_token_num)
        return new_blocks - old_blocks
    
    def run_lagrange(self) -> int:
        delta_kv = 0
        if self.request_lginfo:
            for _ in range(self.iter_num):
                recomp_token = 0
                inf_token = self.inf_token
                req_inf_token = 0
                
                for req_info in self.request_lginfo:
                    best_token_num = self.cal_score(req_info)
                    req_info.selected_tokens = best_token_num
                    if best_token_num > 0:
                        assert best_token_num >= req_info.recomp_token_num
                        recomp_token += req_info.recomp_token_num
                        inf_token += best_token_num - req_info.recomp_token_num
                        delta_kv += self.cal_kv_block_delta(req_info.num_computed_tokens, req_info.num_computed_tokens + best_token_num)

                total_time = self.get_recomp_cost(recomp_token) + self.get_inf_cost(inf_token)
                self.lambda_t = max(0.0, self.lambda_t + self.alpha * (total_time - self.t_max))
                self.lambda_k = max(0.0, self.lambda_k + self.alpha * (delta_kv - self.kv_budget))

            self.inf_token = inf_token
            self.recomp_token = recomp_token

            if total_time > self.t_max or delta_kv > self.kv_budget:
                for req_info in self.request_lginfo:
                    req_info.inf_tok_density = self.cal_inf_tok_density(req_info)
                sorted_reqs = sorted(self.request_lginfo, key=lambda x: x.inf_tok_density)
                for req_info in sorted_reqs:
                    if req_info.inf_tok_density == float("inf"):
                        break
                    req_info, total_time, delta_kv = self.try_reduce_inf_tok(req_info, total_time, delta_kv)
                    if total_time <= self.t_max and delta_kv <= self.kv_budget:
                        break

            if total_time > self.t_max or delta_kv > self.kv_budget:
                for req_info in self.request_lginfo:
                    req_info.recomp_tok_density = self.cal_recomp_tok_density(req_info)
                sorted_reqs = sorted(self.request_lginfo, key=lambda x: x.recomp_tok_density)
                for req_info in sorted_reqs:
                    if req_info.recomp_tok_density == float("inf"):
                        break
                    req_info, total_time, delta_kv = self.try_reduce_recomp_tok(req_info, total_time, delta_kv)
                    if total_time <= self.t_max and delta_kv <= self.kv_budget:
                        break

            assert inf_token >= self.inf_token and recomp_token >= 0
            self.inf_token = inf_token
            self.recomp_token = recomp_token
        self.next_lginfo_id = -1
        return

    def get_next_lginfo(self):
        self.next_lginfo_id += 1
        return self.request_lginfo[self.next_lginfo_id]


@dataclass
class KnapsackInfo:
    request: Any  # Reference to the Request object
    recomp_token_num: int
    selected_tokens: int
    total_token_num: int
    num_exist_tokens: int
    edf_flag: bool
    pending_time: float
    # Request Info
    num_computed_tokens: int
    num_new_local_computed_tokens: int
    new_computed_blocks: Any
    num_external_computed_tokens: int

class KnapsackCostModel(CostModel):
    def __init__(self, token_budget=None, chunked_prefill_size=None, vllm_block_size=16):
        super().__init__(token_budget, chunked_prefill_size)
        
        self.block_size = vllm_block_size
        self.request_info: list[KnapsackInfo] = []
        
        self.lambda_t = 0.0
        self.lambda_k = 0.0
        self.e_t_hat = 0.0
        self.e_k_hat = 0.0

        self.tau = 0.025

        self.alpha_t = 0.05
        self.alpha_k = 0.10
        self.beta = 0.90

        self.gamma_t = 0.01
        self.gamma_k = 0.01

        self.rho_t = 0.80
        self.rho_k = 0.75

        self.enable_edf = (os.getenv("ENABLE_EDF", "False") == "True")
        self.knapsack_version = int(os.getenv("KNAPSACK_VERSION", "2"))
        print(f"[Knapsack Init] enable_edf: {self.enable_edf}, knapsack_version: {self.knapsack_version}")

        # Monitoring and logging
        self.enable_monitoring = True
        self.scheduling_history = []  # Track scheduling decisions
        self.prediction_errors = []   # Track prediction accuracy
        self.iteration_count = 0
    
    def reset(self, req_num: int, decode_used: int, kv_budget: int = 0):
        self.reset_budget(decode_used)
        self.request_info = []
        self.kv_budget = kv_budget
        self.cur_time = time.perf_counter()
        self.edf_inf_token_num = 0
        self.edf_recomp_token_num = 0
        self.edf_kv_cost = 0

        if self.enable_monitoring:
            self.iteration_count += 1
            self._log_iteration_start(req_num, decode_used, kv_budget)
    
    def early_stop(self, _sche_begin):
        return time.perf_counter() - _sche_begin >= self.t_max * self.lookup_ratio

    def _log_iteration_start(self, req_num: int, decode_used: int, kv_budget: int):
        """Log iteration start information."""
        print(f"\n{'='*80}")
        print(f"[SchedMonitor] Iteration {self.iteration_count}")
        print(f"[SchedMonitor] Input: req_num={req_num}, decode_used={decode_used}, kv_budget={kv_budget}")
        print(f"[SchedMonitor] Initial State: lambda_t={self.lambda_t:.6f}, lambda_k={self.lambda_k:.6f}")
        print(f"[SchedMonitor] Budgets: t_max={self.t_max:.4f}s, inf_token_budget={self.inf_token_budget}")

    def cal_kv_block_num(self, tokens: int) -> int:
        if tokens <= 0:
            return 0
        return (tokens + self.block_size - 1) // self.block_size
    
    def cal_kv_block_delta(self, old_token_num: int, new_token_num: int) -> int:
        old_blocks = self.cal_kv_block_num(old_token_num)
        new_blocks = self.cal_kv_block_num(new_token_num)
        return new_blocks - old_blocks

    def add_request_info(self, request, num_computed_tokens, num_new_tokens,
                        num_new_local_computed_tokens, new_computed_blocks,
                        num_external_computed_tokens):
        # expected_time = num_external_computed_tokens * self.rec_per_token + max(0, request.num_tokens - num_computed_tokens) * self.inf_per_token

        edf_flag = self.enable_edf and bool(self.cur_time <= request.enqueue_ts + self.ttft_limit and request.enqueue_ts + self.ttft_limit <= self.cur_time + self.t_max)

        if edf_flag:
            self.edf_inf_token_num += max(0, request.num_tokens - num_computed_tokens)
            self.edf_recomp_token_num += num_external_computed_tokens
            self.edf_kv_cost += self.cal_kv_block_delta(num_computed_tokens - num_external_computed_tokens, request.num_tokens)

        req_info = KnapsackInfo(
            request=request,
            edf_flag=edf_flag,
            pending_time=self.cur_time - request.enqueue_ts,
            recomp_token_num=num_external_computed_tokens,
            selected_tokens=0,
            total_token_num=request.num_tokens,
            num_computed_tokens=num_computed_tokens,
            num_new_local_computed_tokens=num_new_local_computed_tokens,
            new_computed_blocks=new_computed_blocks,
            num_external_computed_tokens=num_external_computed_tokens,
            num_exist_tokens=num_computed_tokens - num_external_computed_tokens,
        )
        self.request_info.append(req_info)

        if self.enable_monitoring:
            self._log_request_added(req_info)

    def _log_request_added(self, req_info: KnapsackInfo):
        """Log when a request is added to the scheduler."""
        if req_info.edf_flag:
            deadline = req_info.pending_time + self.ttft_limit
            urgency = "URGENT" if req_info.pending_time > self.ttft_limit else "NORMAL"
            print(f"[SchedMonitor] Request {req_info.request.request_id[:8]}: "
                  f"EDF={req_info.edf_flag} ({urgency}), "
                  f"pending={req_info.pending_time:.3f}s, "
                  f"deadline={deadline:.3f}s, "
                  f"recomp={req_info.recomp_token_num}, "
                  f"total={req_info.total_token_num}, "
                  f"computed={req_info.num_computed_tokens}")

    def _log_edf_summary(self):
        """Log EDF request summary before scheduling."""
        if not self.enable_monitoring or not self.request_info:
            return

        edf_count = sum(1 for r in self.request_info if r.edf_flag)
        total_count = len(self.request_info)
        edf_recomp = sum(r.recomp_token_num for r in self.request_info if r.edf_flag)
        edf_inf = sum(r.total_token_num - r.num_computed_tokens for r in self.request_info if r.edf_flag)

        print(f"\n[SchedMonitor] EDF Summary:")
        print(f"[SchedMonitor]   EDF requests: {edf_count}/{total_count} "
              f"({100*edf_count/max(total_count,1):.1f}%)")
        print(f"[SchedMonitor]   EDF recomp tokens: {edf_recomp}, inf tokens: {edf_inf}")
        print(f"[SchedMonitor]   EDF time cost: {self.get_recomp_cost(edf_recomp) + self.get_inf_cost(edf_inf):.4f}s")
        print(f"[SchedMonitor]   EDF kv cost: {self.edf_kv_cost} blocks")

        if edf_count > 0:
            deadline_misses = sum(1 for r in self.request_info if r.edf_flag and r.pending_time > self.ttft_limit)
            print(f"[SchedMonitor]   Deadline misses: {deadline_misses}/{edf_count}")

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
        
        if self.enable_monitoring:
            self._log_lambda_update(excess_t, excess_k, remaining_time, remaining_kv)

    # def update_lambda(self, remaining_time, remaining_kv):
    #     if self.knapsack_version == 1:
    #         e_t = (-remaining_time) / self.t_max if self.t_max > 1e-9 else 0.0
    #         e_k = (-remaining_kv) / self.kv_budget if self.kv_budget > 1e-9 else 0.0
    #     else:
    #         used_time = self.t_max - remaining_time
    #         used_kv = self.kv_budget - remaining_kv
    #         t_cap = max(self.t_max, 1e-9)
    #         k_cap = max(self.kv_budget, 1e-9)
    #         e_t = (used_time - self.rho_t * t_cap) / t_cap
    #         e_k = (used_kv - self.rho_k * k_cap) / k_cap

    #     self.e_t_hat = self.beta * self.e_t_hat + (1 - self.beta) * e_t
    #     self.e_k_hat = self.beta * self.e_k_hat + (1 - self.beta) * e_k
    #     self.lambda_t = max(0.0, self.lambda_t + self.alpha * self.e_t_hat)
    #     self.lambda_k = max(0.0, self.lambda_k + self.alpha * self.e_k_hat)

    #     if self.enable_monitoring:
    #         self._log_lambda_update(e_t, e_k, remaining_time, remaining_kv)

    def _log_lambda_update(self, e_t: float, e_k: float, remaining_time: float, remaining_kv: int):
        """Log lambda multiplier updates."""
        print(f"\n[SchedMonitor] Lambda Update:")
        print(f"[SchedMonitor]   Errors: e_t={e_t:.6f}, e_k={e_k:.6f}")
        print(f"[SchedMonitor]   Smoothed: e_t_hat={self.e_t_hat:.6f}, e_k_hat={self.e_k_hat:.6f}")
        print(f"[SchedMonitor]   New lambdas: lambda_t={self.lambda_t:.6f}, lambda_k={self.lambda_k:.6f}")
        print(f"[SchedMonitor]   Remaining: time={remaining_time:.4f}s, kv={remaining_kv} blocks")
        print(f"[SchedMonitor]   Utilization: "
              f"time={100*(self.t_max-remaining_time)/self.t_max:.1f}%, "
              f"kv={100*(self.kv_budget-remaining_kv)/max(self.kv_budget,1):.1f}%")

    def knapsack_solver(self, edf_flag, time_budget, kv_budget):
        cost = []

        if self.knapsack_version == 1:
            for req_id, req_info in enumerate(self.request_info):
                if req_info.edf_flag == edf_flag:
                    time_cost = req_info.recomp_token_num * self.rec_per_token + (req_info.total_token_num - req_info.num_computed_tokens) * self.inf_per_token
                    kv_cost = self.cal_kv_block_delta(req_info.num_exist_tokens, req_info.total_token_num)
                    w_cost = self.lambda_t * (time_cost) + self.lambda_k * (kv_cost)
                    cost.append([req_id, time_cost, kv_cost, w_cost])
            cost = sorted(cost, key=lambda x: x[-1])

            for item in cost:
                req_info = self.request_info[item[0]]
                _cur_inf_token = req_info.total_token_num - req_info.num_computed_tokens
                if time_budget >= item[1] and kv_budget >= item[2] and self.inf_token + _cur_inf_token <= self.inf_token_budget:
                    time_budget -= item[1]
                    kv_budget -= item[2]
                    req_info.selected_tokens = req_info.recomp_token_num + _cur_inf_token
                    self.inf_token += _cur_inf_token
                    self.recomp_token += req_info.recomp_token_num
        else:
            t0 = max(time_budget, 1e-9)
            k0 = max(kv_budget, 1e-9)

            if edf_flag:
                for req_id, req_info in enumerate(self.request_info):
                    if req_info.edf_flag:
                        time_cost = req_info.recomp_token_num * self.rec_per_token + (req_info.total_token_num - req_info.num_computed_tokens) * self.inf_per_token
                        kv_cost = self.cal_kv_block_delta(req_info.num_exist_tokens, req_info.total_token_num)
                        w_cost = self.lambda_t * (time_cost / t0) + self.lambda_k * (kv_cost / k0)
                        cost.append([req_id, time_cost, kv_cost, w_cost])
                cost = sorted(cost, key=lambda x: x[-1])
            else:
                for req_id, req_info in enumerate(self.request_info):
                    if req_info.selected_tokens == 0:
                        time_cost = req_info.recomp_token_num * self.rec_per_token + (req_info.total_token_num - req_info.num_computed_tokens) * self.inf_per_token
                        kv_cost = self.cal_kv_block_delta(req_info.num_exist_tokens, req_info.total_token_num)
                        w_cost = self.lambda_t * (time_cost / t0) + self.lambda_k * (kv_cost / k0)
                        slack = self.ttft_limit - (req_info.pending_time + time_cost)
                        exp_arg = max(-700, min(700, -slack / self.tau))  # Clamp to avoid overflow
                        v_i = 1.0 / (1.0 + math.exp(exp_arg))
                        score = v_i - w_cost
                        cost.append([req_id, time_cost, kv_cost, w_cost, score])
                cost = sorted(cost, key=lambda x: (-x[-1], x[-2]))

            for item in cost:
                req_info = self.request_info[item[0]]
                _cur_inf_token = req_info.total_token_num - req_info.num_computed_tokens
                if time_budget >= item[1] and kv_budget >= item[2] and self.inf_token + _cur_inf_token <= self.inf_token_budget:
                    time_budget -= item[1]
                    kv_budget -= item[2]
                    req_info.selected_tokens = req_info.recomp_token_num + _cur_inf_token
                    self.inf_token += _cur_inf_token
                    self.recomp_token += req_info.recomp_token_num
        return time_budget, kv_budget

    def run_scheduling(self) -> int:
        print(f"[Knapsack Scheduling] Starting scheduling with {len(self.request_info)} requests")
        if self.enable_monitoring:
            self._log_edf_summary()

        edf_time_cost = self.get_recomp_cost(self.edf_recomp_token_num) + self.get_inf_cost(self.edf_inf_token_num + self.inf_token)

        if self.enable_monitoring:
            can_fit_edf = (edf_time_cost <= self.t_max and
                          self.edf_kv_cost <= self.kv_budget and
                          (self.edf_inf_token_num + self.inf_token) <= self.inf_token_budget)
            print(f"\n[SchedMonitor] EDF Scheduling Decision:")
            print(f"[SchedMonitor]   Total EDF cost: {edf_time_cost:.4f}s (budget: {self.t_max:.4f}s)")
            print(f"[SchedMonitor]   Can fit EDF: {can_fit_edf}")

        if edf_time_cost > self.t_max or self.edf_kv_cost > self.kv_budget or (self.edf_inf_token_num + self.inf_token) > self.inf_token_budget:
            remaining_time, remaining_kv = self.knapsack_solver(
                edf_flag=True,
                time_budget=self.t_max - self.rec_const - self.get_inf_cost(self.inf_token),
                kv_budget=self.kv_budget
            )
        else:
            for req_info in self.request_info:
                if req_info.edf_flag:
                    req_info.selected_tokens = req_info.total_token_num - req_info.num_exist_tokens
                    self.inf_token += req_info.total_token_num - req_info.num_computed_tokens
                    self.recomp_token += req_info.recomp_token_num
            remaining_time = self.t_max - edf_time_cost
            remaining_kv = self.kv_budget - self.edf_kv_cost
        remaining_time, remaining_kv = self.knapsack_solver(
            edf_flag=False,
            time_budget=remaining_time,
            kv_budget=remaining_kv
        )
        self.update_lambda(remaining_time, remaining_kv)
        self.next_info_id = -1

        if self.enable_monitoring:
            self._log_scheduling_summary(remaining_time, remaining_kv)

        print(f"[Knapsack Scheduling] recomp_token = {self.recomp_token} | inf_token = {self.inf_token} | remaining_time = {remaining_time:.4f} | remaining_kv = {remaining_kv}")
        return

    def _log_scheduling_summary(self, remaining_time: float, remaining_kv: int):
        """Log comprehensive scheduling summary."""
        scheduled = [r for r in self.request_info if r.selected_tokens > 0]
        rejected = [r for r in self.request_info if r.selected_tokens == 0]

        print(f"\n[SchedMonitor] ==================== SCHEDULING SUMMARY ====================")
        print(f"[SchedMonitor] Total requests: {len(self.request_info)}")
        print(f"[SchedMonitor] Scheduled: {len(scheduled)}, Rejected: {len(rejected)}")

        if scheduled:
            total_recomp = sum(r.recomp_token_num for r in scheduled)
            total_inf = sum(r.selected_tokens - r.recomp_token_num for r in scheduled)
            avg_tokens = sum(r.selected_tokens for r in scheduled) / len(scheduled)

            print(f"[SchedMonitor] Scheduled tokens: recomp={total_recomp}, inf={total_inf}")
            print(f"[SchedMonitor] Avg tokens per request: {avg_tokens:.1f}")

            # Cache hit analysis
            cache_hits = sum(1 for r in scheduled if r.recomp_token_num > 0)
            if len(scheduled) > 0:
                hit_rate = 100 * cache_hits / len(scheduled)
                print(f"[SchedMonitor] Cache hit rate: {hit_rate:.1f}% ({cache_hits}/{len(scheduled)})")

        # Budget utilization
        time_util = 100 * (self.t_max - remaining_time) / self.t_max if self.t_max > 0 else 0
        kv_util = 100 * (self.kv_budget - remaining_kv) / self.kv_budget if self.kv_budget > 0 else 0

        print(f"[SchedMonitor] Budget utilization: time={time_util:.1f}%, kv={kv_util:.1f}%")
        print(f"[SchedMonitor] Remaining: time={remaining_time:.4f}s, kv={remaining_kv} blocks")

        if rejected:
            print(f"[SchedMonitor] Rejected request IDs: "
                  f"{', '.join([r.request.request_id[:8] for r in rejected[:5]])}"
                  f"{'...' if len(rejected) > 5 else ''}")

        # EDF specific stats
        edf_scheduled = [r for r in scheduled if r.edf_flag]
        edf_rejected = [r for r in rejected if r.edf_flag]
        if edf_scheduled or edf_rejected:
            print(f"[SchedMonitor] EDF: scheduled={len(edf_scheduled)}, rejected={len(edf_rejected)}")

        print(f"[SchedMonitor] ==========================================================\n")
    
    def chunked_knapsack_solver(self, edf_flag, time_budget, kv_budget):
        cost = []
        assert self.knapsack_version == 2 and edf_flag == False, "Chunked knapsack solver is only applied to non-EDF requests in version 2"
    
        t0 = max(time_budget, 1e-9)
        k0 = max(kv_budget, 1e-9)

        for req_id, req_info in enumerate(self.request_info):
            if req_info.selected_tokens == 0:
                _cur_inf_token = min(req_info.total_token_num - req_info.num_computed_tokens, self.chunked_prefill_size)
                time_cost = req_info.recomp_token_num * self.rec_per_token + _cur_inf_token * self.inf_per_token
                kv_cost = self.cal_kv_block_delta(req_info.num_exist_tokens, req_info.num_computed_tokens + _cur_inf_token)
                w_cost = self.lambda_t * (time_cost / t0) + self.lambda_k * (kv_cost / k0)
                slack = self.ttft_limit - (req_info.pending_time + time_cost)
                exp_arg = max(-700, min(700, -slack / self.tau))  # Clamp to avoid overflow
                v_i = 1.0 / (1.0 + math.exp(exp_arg))
                score = v_i - w_cost
                cost.append([req_id, time_cost, kv_cost, w_cost, score])
        cost = sorted(cost, key=lambda x: (-x[-1], x[-2]))

        for item in cost:
            req_info = self.request_info[item[0]]
            _cur_inf_token = min(req_info.total_token_num - req_info.num_computed_tokens, self.chunked_prefill_size)
            if time_budget >= item[1] and kv_budget >= item[2] and self.inf_token + _cur_inf_token <= self.inf_token_budget:
                time_budget -= item[1]
                kv_budget -= item[2]
                req_info.selected_tokens = req_info.recomp_token_num + _cur_inf_token
                self.inf_token += _cur_inf_token
                self.recomp_token += req_info.recomp_token_num
        return time_budget, kv_budget

    def run_scheduling_chunked(self) -> int:
        print(f"[Knapsack Scheduling Chunked] Starting scheduling with {len(self.request_info)} requests")
        if self.enable_monitoring:
            self._log_edf_summary()

        edf_time_cost = self.get_recomp_cost(self.edf_recomp_token_num) + self.get_inf_cost(self.edf_inf_token_num + self.inf_token)

        if self.enable_monitoring:
            can_fit_edf = (edf_time_cost <= self.t_max and
                          self.edf_kv_cost <= self.kv_budget and
                          (self.edf_inf_token_num + self.inf_token) <= self.inf_token_budget)
            print(f"\n[SchedMonitor] EDF Scheduling Decision (Chunked):")
            print(f"[SchedMonitor]   Total EDF cost: {edf_time_cost:.4f}s (budget: {self.t_max:.4f}s)")
            print(f"[SchedMonitor]   Can fit EDF: {can_fit_edf}")

        if edf_time_cost > self.t_max or self.edf_kv_cost > self.kv_budget or (self.edf_inf_token_num + self.inf_token) > self.inf_token_budget:
            remaining_time, remaining_kv = self.knapsack_solver(
                edf_flag=True,
                time_budget=self.t_max - self.rec_const - self.get_inf_cost(self.inf_token),
                kv_budget=self.kv_budget
            )
        else:
            for req_info in self.request_info:
                if req_info.edf_flag:
                    req_info.selected_tokens = req_info.total_token_num - req_info.num_exist_tokens
                    self.inf_token += req_info.total_token_num - req_info.num_computed_tokens
                    self.recomp_token += req_info.recomp_token_num
            remaining_time = self.t_max - edf_time_cost
            remaining_kv = self.kv_budget - self.edf_kv_cost
        remaining_time, remaining_kv = self.chunked_knapsack_solver(
            edf_flag=False,
            time_budget=remaining_time,
            kv_budget=remaining_kv
        )
        self.update_lambda(remaining_time, remaining_kv)
        self.next_info_id = -1

        if self.enable_monitoring:
            self._log_scheduling_summary(remaining_time, remaining_kv)

        print(f"[Knapsack Scheduling Chunked] recomp_token = {self.recomp_token} | inf_token = {self.inf_token} | remaining_time = {remaining_time:.4f} | remaining_kv = {remaining_kv}")
        return

    def greedy_knapsack_solver(self, edf_flag, time_budget, kv_budget):
        cost = []
        assert self.knapsack_version == 2, "Greedy knapsack solver is only applied in version 2"
        
        t0 = max(time_budget, 1e-9)
        k0 = max(kv_budget, 1e-9)

        if edf_flag:
            for req_id, req_info in enumerate(self.request_info):
                if req_info.edf_flag:
                    time_cost = req_info.recomp_token_num * self.rec_per_token + (req_info.total_token_num - req_info.num_computed_tokens) * self.inf_per_token
                    kv_cost = self.cal_kv_block_delta(req_info.num_exist_tokens, req_info.total_token_num)
                    w_cost = self.lambda_t * (time_cost / t0) + self.lambda_k * (kv_cost / k0)
                    cost.append([req_id, time_cost, kv_cost, w_cost])
            cost = sorted(cost, key=lambda x: x[-1])
        else:
            for req_id, req_info in enumerate(self.request_info):
                if req_info.selected_tokens == 0:
                    time_cost = req_info.recomp_token_num * self.rec_per_token + (req_info.total_token_num - req_info.num_computed_tokens) * self.inf_per_token
                    kv_cost = self.cal_kv_block_delta(req_info.num_exist_tokens, req_info.total_token_num)
                    w_cost = self.lambda_t * (time_cost / t0) + self.lambda_k * (kv_cost / k0)
                    slack = self.ttft_limit - (req_info.pending_time + time_cost)
                    exp_arg = max(-700, min(700, -slack / self.tau))  # Clamp to avoid overflow
                    v_i = 1.0 / (1.0 + math.exp(exp_arg))
                    score = v_i - w_cost
                    cost.append([req_id, time_cost, kv_cost, w_cost, score])
            cost = sorted(cost, key=lambda x: (-x[-1], x[-2]))

        for item in cost:
            req_info = self.request_info[item[0]]
            _cur_inf_token = req_info.total_token_num - req_info.num_computed_tokens
            if kv_budget > item[2]:
                if time_budget >= item[1] and self.inf_token + _cur_inf_token <= self.inf_token_budget:
                    time_budget -= item[1]
                    kv_budget -= item[2]
                    req_info.selected_tokens = req_info.recomp_token_num + _cur_inf_token
                    self.inf_token += _cur_inf_token
                    self.recomp_token += req_info.recomp_token_num
                else:
                    recomp_cost = req_info.recomp_token_num * self.rec_per_token
                    if time_budget >= recomp_cost:
                        time_limited_token = int(max(0, (time_budget - recomp_cost)) / self.inf_per_token)
                        budget_limited_token = self.inf_token_budget - self.inf_token
                        _cur_inf_token = min(_cur_inf_token, time_limited_token, budget_limited_token)
                        if _cur_inf_token > 0:
                            time_budget -= recomp_cost + _cur_inf_token * self.inf_per_token
                            kv_budget -= self.cal_kv_block_delta(req_info.num_exist_tokens, req_info.num_computed_tokens + _cur_inf_token)
                            req_info.selected_tokens = req_info.recomp_token_num + _cur_inf_token
                            self.inf_token += _cur_inf_token
                            self.recomp_token += req_info.recomp_token_num
                            break
        return time_budget, kv_budget

    def run_scheduling_greedy(self) -> int:
        print(f"[Knapsack Scheduling Greedy] Starting scheduling with {len(self.request_info)} requests")
        if self.enable_monitoring:
            self._log_edf_summary()

        edf_time_cost = self.get_recomp_cost(self.edf_recomp_token_num) + self.get_inf_cost(self.edf_inf_token_num + self.inf_token)

        if self.enable_monitoring:
            can_fit_edf = (edf_time_cost <= self.t_max and
                          self.edf_kv_cost <= self.kv_budget and
                          (self.edf_inf_token_num + self.inf_token) <= self.inf_token_budget)
            print(f"\n[SchedMonitor] EDF Scheduling Decision (Greedy):")
            print(f"[SchedMonitor]   Total EDF cost: {edf_time_cost:.4f}s (budget: {self.t_max:.4f}s)")
            print(f"[SchedMonitor]   Can fit EDF: {can_fit_edf}")

        if edf_time_cost > self.t_max or self.edf_kv_cost > self.kv_budget or (self.edf_inf_token_num + self.inf_token) > self.inf_token_budget:
            remaining_time, remaining_kv = self.greedy_knapsack_solver(
                edf_flag=True,
                time_budget=self.t_max - self.rec_const - self.get_inf_cost(self.inf_token),
                kv_budget=self.kv_budget
            )
        else:
            for req_info in self.request_info:
                if req_info.edf_flag:
                    req_info.selected_tokens = req_info.total_token_num - req_info.num_exist_tokens
                    self.inf_token += req_info.total_token_num - req_info.num_computed_tokens
                    self.recomp_token += req_info.recomp_token_num
            remaining_time = self.t_max - edf_time_cost
            remaining_kv = self.kv_budget - self.edf_kv_cost
        remaining_time, remaining_kv = self.greedy_knapsack_solver(
            edf_flag=False,
            time_budget=remaining_time,
            kv_budget=remaining_kv
        )
        self.update_lambda(remaining_time, remaining_kv)
        self.next_info_id = -1

        if self.enable_monitoring:
            self._log_scheduling_summary(remaining_time, remaining_kv)

        print(f"[Knapsack Scheduling Greedy] recomp_token = {self.recomp_token} | inf_token = {self.inf_token} | remaining_time = {remaining_time:.4f} | remaining_kv = {remaining_kv}")
        return

    def get_next_info(self):
        self.next_info_id += 1
        return self.request_info[self.next_info_id]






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
        future_iters = math.ceil(remain_after / future_chunk) + 1
        ttft_est = (
            req_info.pending_time
            + future_iters * self.tbt_limit
        )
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
        self.total_cnt[N] += 1
    
    def update_attain(self, N):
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

    def _estimate_ttft_gain(self, req_info, time_budget, inf_chunk):
        if self.cur_ts + self.inf_time + time_budget >= req_info.ddl_ts:
            return 0.0

        remain_after = max(0, req_info.remain_prefill_token - inf_chunk)
        if remain_after <= 0:
            return 1.0

        assert self.chunked_prefill_size is not None and self.chunked_prefill_size > 0, "Chunked prefill size must be greater than 0"
        N = math.ceil(remain_after / self.chunked_prefill_size)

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
        self.inf_time = self.get_inf_cost(self.inf_token) + self.rec_const
        self.cur_ts = time.perf_counter()

        slack_max = -1
        for req_info in self.request_info:
            e_comp_time = req_info.num_external_computed_tokens * self.rec_per_token + req_info.remain_prefill_token * self.inf_per_token
            if self.cur_ts + self.inf_time + e_comp_time * 1.05 <= req_info.ddl_ts:
                slack_max = max(slack_max, e_comp_time * 1.03)
        if slack_max > 0:
            slack_max = min((self.tbt_limit - lookup_time - self.inf_time) * 0.95, slack_max)
            self.time_budgets = [slack_max * 0.2, slack_max * 0.4, slack_max * 0.75, slack_max]
        else:
            self.time_budgets = [(self.tbt_limit - lookup_time - self.inf_time) * 0.95]

        print(f"[CMMKP Scheduling] Starting scheduling with {len(self.request_info)} requests, lookup time {lookup_time:.4f} s, inf time {self.inf_time:.4f} s")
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
