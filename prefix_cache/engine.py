
from collections import defaultdict
from common import SYSTEM_PROMPTS, Request, KVCache, Config

class Engine:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.system_hashes = defaultdict(KVCache)
        self.history_hashes = defaultdict(KVCache)

    def process_query(self):
        pass

    def get_input(self):
        pass

    def clean_input(self):
        pass

    def generate_tokens(self):
        pass

    def check_cache(self):
        pass

    def update_cache(self):
        pass

    def evict_from_cache(self):
        pass

    def map_text_to_tokens(self):
        pass

    def map_tokens_to_text(self):
        pass

    def return_text(self):
        pass








