# Copyright 2024-2025 LMCache Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Standard
from typing import TYPE_CHECKING, Optional
import threading

# Third Party
from vllm.utils import make_zmq_socket
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
import vllm.envs as envs
import zmq

# First Party
from lmcache.logging import init_logger

if TYPE_CHECKING:
    # Third Party
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    # First Party
    from lmcache.v1.cache_engine import LMCacheEngine

logger = init_logger(__name__)


def get_zmq_ctrl_path_lmcache() -> str:
    base_url = envs.VLLM_RPC_BASE_PATH
    ctrl_port = 0 # lmcache 端口
    return f"ipc://{base_url}/lmcache_ctrl_port_{ctrl_port}"


class LMCacheControlClient:
    """ZMQ-based control client for LMCache control-plane RPCs."""

    def __init__(self):
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        socket_path = get_zmq_ctrl_path_lmcache()
        self.socket = make_zmq_socket(
            self.ctx,
            socket_path,
            zmq.REQ,  # type: ignore[attr-defined]
            bind=False,
        )

    def set_hashed_prompts(self, hashed_prompts: list[list[int]]) -> None:
        """Send hashed prompts directly as Python object (using pickle)."""
        # Frame 0: opcode
        # Frame 1: pickled Python object
        opcode = b"set_hashed_prompts"
        
        # Use send_pyobj to send Python object directly (uses pickle internally)
        self.socket.send(opcode, zmq.SNDMORE)  # type: ignore[attr-defined]
        self.socket.send_pyobj(hashed_prompts)
        
        # Expect a simple OK
        _ = self.socket.recv()

    def close(self):
        self.socket.close(linger=0)


class LMCacheControlServer:
    """ZMQ-based control server handling control-plane RPCs."""

    def __init__(self, lmcache_engine: "LMCacheEngine",):
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        socket_path = get_zmq_ctrl_path_lmcache()
        self.socket = make_zmq_socket(
            self.ctx,
            socket_path,
            zmq.REP,  # type: ignore[attr-defined]
            bind=True,
        )

        self.lmcache_engine = lmcache_engine
        self.running = True

        def process_request():
            while self.running:
                try:
                    # Receive opcode
                    opcode = self.socket.recv()
                    
                    if opcode == b"set_hashed_prompts":
                        # Receive the Python object (pickled)
                        prompts = self.socket.recv_pyobj()
                        
                        try:
                            self.lmcache_engine.set_hashed_prompts(prompts)
                            self.socket.send(b"OK")
                        except Exception as e:
                            logger.error("set_hashed_prompts error: %s", e)
                            self.socket.send(b"ERR")
                    else:
                        self.socket.send(b"ERR_UNKNOWN")
                except Exception as e:
                    logger.error("Error in control server: %s", e)
                    try:
                        self.socket.send(b"ERR")
                    except:
                        pass

        self.thread = threading.Thread(target=process_request, daemon=True)
        self.thread.start()

    def close(self):
        self.socket.close(linger=0)
        # Note: daemon thread will exit on process shutdown
