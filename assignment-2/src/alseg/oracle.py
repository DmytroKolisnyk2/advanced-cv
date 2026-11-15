import time


class OracleError(RuntimeError):
    pass


class Oracle:
    def __init__(self, masks, ids=None):
        self._masks = masks
        self.ids = list(ids) if ids is not None else None
        self.labeled = []
        self._labeled_set = set()
        self.log = []
        self._round = 0

    def __len__(self):
        return len(self._masks)

    def set_round(self, r):
        self._round = r

    def query(self, indices):
        indices = [int(i) for i in indices]
        if len(set(indices)) != len(indices):
            raise OracleError(f"duplicate indices in one query: {indices}")
        for i in indices:
            if not 0 <= i < len(self._masks):
                raise OracleError(f"index {i} is not in the pool")
            if i in self._labeled_set:
                raise OracleError(f"index {i} is already labelled")
        now = time.time()
        for i in indices:
            self._labeled_set.add(i)
            self.labeled.append(i)
            self.log.append({"round": self._round, "index": i, "id": self.ids[i] if self.ids else None, "t": now})
        return self._masks[indices]

    def labels_of_labeled(self):
        return self._masks[self.labeled]
