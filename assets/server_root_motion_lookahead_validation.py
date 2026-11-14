"""Validate the bounded four-frame lookahead pilot with no postprocessing."""

from __future__ import annotations

import server_root_motion_lookahead_pilot as train
import server_root_motion_validation as validation


validation.EXPERIMENT = train.EXPERIMENT
validation.CACHE_NAME = train.base.CACHE_NAME
validation.TRAIN_WRAPPER = train.base
validation.PREFIX_FRAMES = 20
validation.COMMIT_FRAMES = 10
validation.LOOKAHEAD_FRAMES = 4


if __name__ == "__main__":
    validation.main()
