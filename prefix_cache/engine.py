
from collections import defaultdict
from kv_cache import KVCache
from utils import SYSTEM_PROMPTS, Request, Config

class Engine:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.system_hashes = defaultdict(KVCache)
        self.history_hashes = defaultdict(KVCache)







