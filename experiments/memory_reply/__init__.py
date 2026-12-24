"""Do better quoted memories make the real model's reply better?  Three arms, a fixed question set, at most 234 replies.

``PREREG.md`` and ``questions.yaml`` are fixed before the first real reply.  Preparing, rehearsing (dummy model) and scoring
need no GPU; only ``run --real`` loads the model.
"""
