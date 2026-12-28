"""Few-shot retrieval: a small in-memory memory of what you look like.

The samples are fixed. They come only from "Learn me" in the tray menu, and nothing seen during normal use
is ever added: learning by itself (identity_legacy.py) took a jacket for you twice.

Nothing here is written to disk. It decides one thing: whether something motionless is you or an object.
"""


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))  # embeddings arrive with length 1


def similarity(embedding, samples):
    """Mean similarity to the 3 closest samples, or None with fewer than 3."""
    if len(samples) < 3:
        return None
    return sum(sorted((cosine(embedding, x) for x in samples), reverse=True)[:3]) / 3


def varied(embeddings):
    """The same pictures without near-copies."""
    kept = []
    for e in embeddings:
        if all(cosine(e, x) < 0.97 for x in kept):
            kept.append(e)
    return kept


class FixedGallery:
    NEEDED = 5          # different-looking samples; someone who hardly moves gives about 3
    DISTRUST_AFTER = 2  # times in a row you were clearly there but unlike the samples

    def __init__(self, settings):
        self.size, self.different = settings.gallery_size, settings.looks_different
        self.clear()

    def __len__(self):
        return len(self.samples)

    def clear(self):
        self.samples, self.mismatches = [], 0

    def learn(self, embeddings):
        """Replace all samples. Returns False, and keeps the old ones, if these are too much alike."""
        new = varied(embeddings)
        if len(new) < self.NEEDED:
            return False
        step = max(1.0, len(new) / self.size)  # too many: spread the choice over the whole period
        self.samples = [new[int(i * step)] for i in range(min(self.size, len(new)))]
        self.mismatches = 0
        return True

    def score(self, embedding):
        """How much this looks like you, or None without samples."""
        return similarity(embedding, self.samples)

    @property
    def trusted(self):
        """False without samples, or when they no longer look like you, for example in other clothes."""
        return bool(self.samples) and self.mismatches < self.DISTRUST_AFTER

    def came_back(self, embeddings):
        """These pictures are certainly you. Checks that the samples still fit, but never changes them."""
        if not embeddings or not self.samples:
            return None
        before = self.trusted
        mean = sum(self.score(e) for e in embeddings) / len(embeddings)
        self.mismatches = self.mismatches + 1 if mean < self.different else 0
        if self.trusted != before:
            return {"event": "samples_fit" if self.trusted else "samples_do_not_fit", "likeness": round(mean, 2)}

    def new_session(self):
        pass  # only the self-learning gallery uses this

    def saw_moving(self, embedding, now):
        pass  # the same


def new_gallery(settings):
    if settings.samples == "fixed":
        return FixedGallery(settings)
    if settings.samples == "self-learning":
        from identity_legacy import SelfLearningGallery
        return SelfLearningGallery(settings)
    raise ValueError(f'samples must be "fixed" or "self-learning", not {settings.samples!r}')
