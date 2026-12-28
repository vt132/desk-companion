"""LEGACY, off by default: samples that the app collects by itself while you use the laptop.

Switch it on with  samples = "self-learning"  in config.toml. identity.py (fixed samples) is the default.
Kept because it needs no "Learn me" and follows changes of clothes; to be improved later.

Known mistakes, all on 2026-12-27, each one a jacket learned as you:
- Four pictures taken while a jacket was being hung up raised its likeness from 0.36 to 0.50. So pictures that
  don't resemble you are kept apart, and only believed when they keep coming back.
- Someone bumped the chair. "Moving" looks back 3 seconds, so that one bump gave 9 moving looks and the jacket was
  taken for you in new clothes (0.46 to 0.98). So now the movement has to go on, not just the looks.
Still open: the first examples after a start are trusted unchecked.
"""
from collections import deque

from identity import cosine, similarity


def add_varied(examples, embeddings):
    """Add examples, skipping near-copies so the collection stays varied. Returns how many were added."""
    added = 0
    for e in embeddings:
        if all(cosine(e, x) < 0.97 for x in examples):
            examples.append(e)
            added += 1
    return added


class SelfLearningGallery:
    NEW_LOOK_AFTER = 3    # this many times in a row unlike the examples: you look different now
    DOUBTFUL_NEEDED = 4   # separate movements before an unfamiliar person in your seat counts
    SEPARATE = 3.0        # seconds between them: "moving" looks back this far, so closer ones can be the same bump
    trusted = True

    def __init__(self, settings):
        self.looks_like_you = settings.looks_like_you
        size = settings.gallery_size
        self.examples = deque(maxlen=size)  # confirmed by your input, and resembling each other
        self.pending = deque(maxlen=size)   # confirmed by your input, but unlike the examples
        self.rejected = 0
        self.session = deque(maxlen=size)   # moving in your seat since your last input
        self.doubtful = deque(maxlen=size)  # the same, but unlike you
        self.movements = 0                  # separate movements while unlike you
        self.last_movement = None

    def __len__(self):
        return len(self.examples)

    def clear(self):
        self.examples.clear()
        self.pending.clear()
        self.rejected = 0
        self.new_session()

    def new_session(self):
        self.session.clear()
        self.doubtful.clear()
        self.movements, self.last_movement = 0, None

    def score(self, embedding):
        """How much this looks like you, or None with nothing to compare."""
        scores = [similarity(embedding, [*self.examples, *self.session])]
        if self.rejected >= 2:  # once can be a coincidence, such as hanging up a jacket
            scores.append(similarity(embedding, self.pending))
        if self.movements >= self.DOUBTFUL_NEEDED:
            scores.append(similarity(embedding, self.doubtful))
        return max((s for s in scores if s is not None), default=None)

    def saw_moving(self, embedding, now):
        """The person taken to be you is moving right now."""
        known = similarity(embedding, [*self.examples, *self.session])
        if known is None or known >= self.looks_like_you:
            add_varied(self.session, [embedding])
        else:
            self.doubtful.append(embedding)
            if self.last_movement is None or now - self.last_movement >= self.SEPARATE:
                self.movements, self.last_movement = self.movements + 1, now

    def came_back(self, embeddings):
        """Your input came back right after these looks. Returns an event to log, or None."""
        added, aside = self.confirm(embeddings)
        if added or aside:
            return {"event": "self_learned", "added": added, "unlike_you": aside, "gallery": len(self)}

    def confirm(self, embeddings):
        """Returns (added, set aside)."""
        if not embeddings:
            return 0, 0
        if len(self.examples) < 3:
            return add_varied(self.examples, embeddings), 0
        good = [e for e in embeddings if similarity(e, self.examples) >= self.looks_like_you]
        if good:
            self.pending.clear()
            self.rejected = 0
            return add_varied(self.examples, good), len(embeddings) - len(good)
        self.rejected += 1
        add_varied(self.pending, embeddings)
        if self.rejected < self.NEW_LOOK_AFTER:
            return 0, len(embeddings)
        self.examples.clear()
        self.examples.extend(self.pending)
        self.pending.clear()
        self.rejected = 0
        return len(self.examples), 0
