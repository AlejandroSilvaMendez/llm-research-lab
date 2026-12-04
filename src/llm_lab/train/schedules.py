"""Learning rate schedules indexed by completed optimizer updates."""

import math


def warmup_cosine(schedule, step, peak):
    progress = min(
        1.0, (step - schedule.warmup_steps) / (schedule.total_steps - schedule.warmup_steps)
    )
    return schedule.min_lr + 0.5 * (peak - schedule.min_lr) * (1 + math.cos(math.pi * progress))


def warmup_stable_decay(schedule, step, peak):
    progress = min(
        1.0,
        max(0, step - (schedule.total_steps - schedule.decay_steps)) / schedule.decay_steps,
    )
    return peak + (schedule.min_lr - peak) * progress


def learning_rate(schedule, step, peak):
    step = max(0, step - schedule.stage_start)
    if schedule.kind == "constant":
        return peak
    if schedule.stage_start and step < schedule.warmup_steps:
        return schedule.start_lr + (peak - schedule.start_lr) * step / schedule.warmup_steps
    if step < schedule.warmup_steps:
        return peak * (step + 1) / schedule.warmup_steps
    if schedule.kind == "wsd":
        return warmup_stable_decay(schedule, step, peak)
    return warmup_cosine(schedule, step, peak)
