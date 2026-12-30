"""Exercise the scheduler shipped in the Windows wheel without loading CUDA modules."""
import socket
import sys
import unittest
import zipfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from current_release import load_current


@dataclass(frozen=True)
class EngineConfig:
    tp_info: object
    distributed_addr = 'tcp://127.0.0.1:2333'


def scheduler_config():
    engine = ModuleType('freetoken.engine')
    engine.EngineConfig = EngineConfig
    module = ModuleType('wheel_scheduler_config')
    modules = {'freetoken.engine': engine, module.__name__: module}
    wheels = ROOT / load_current()['materials'] / 'wheels'
    with zipfile.ZipFile(next(wheels.glob('*.whl'))) as wheel, patch.dict(sys.modules, modules):
        path = 'freetoken/scheduler/config.py'
        exec(compile(wheel.read(path), path, 'exec'), module.__dict__)
    return module.SchedulerConfig


class OfflineRendezvous(unittest.TestCase):
    def test_independent_offline_engines_can_listen_together(self):
        config = scheduler_config()
        with ExitStack() as stack:
            ports = set()
            for _ in range(2):
                address = urlsplit(config(SimpleNamespace(size=1), offline_mode=True).distributed_addr)
                self.assertEqual((address.scheme, address.hostname, address.port), ('tcp', '127.0.0.1', 0))
                listener = stack.enter_context(socket.socket())
                listener.bind((address.hostname, address.port))
                listener.listen()
                ports.add(listener.getsockname()[1])
            self.assertEqual(len(ports), 2)

    def test_online_and_multi_rank_inherit_the_group_address(self):
        config = scheduler_config()
        for offline, size in ((False, 1), (False, 2), (True, 2)):
            for rank in range(size):
                info = SimpleNamespace(size=size, rank=rank)
                self.assertEqual(config(info, offline_mode=offline).distributed_addr,
                                 EngineConfig(info).distributed_addr)
