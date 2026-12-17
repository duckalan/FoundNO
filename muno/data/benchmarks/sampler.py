import random
import math

from torch.utils.data import Sampler
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class MultiPhysicsRequest:
    """
    Request for one synchronized multiphysics sample.

    indices:
        Task index -> sample index.

    resolutions:
        Task index -> target spatial resolution.
        None means use the original resolution.

    Example:
    .. code-block:: python
        MultiPhysicsRequest(
            indices={
                0: 42,
                1: 317,
                2: 105,
            },
            resolutions={
                0: 16,
                1: 128,
                2: 64,
            }
        )
    """

    indices: Dict[int, int]
    resolutions: Dict[int, Optional[int]]


class MultiPhysicsSampler:
    def __init__(
        self,
        dataset_lengths,
        mode="train",
        seed=0,
        epoch=0,
        *,
        sampling="without_replacement",
        task_ids=None,
    ):
        if not isinstance(dataset_lengths, list):
            raise TypeError("dataset_lengths must be a list")
        if not dataset_lengths:
            raise ValueError("Cannot sample from an empty dataset list")
        if any(type(length) is not int for length in dataset_lengths):
            raise TypeError("dataset_lengths must contain integers")
        if any(length < 1 for length in dataset_lengths):
            raise ValueError("Dataset lengths must be positive")
        if mode not in {"train", "eval"}:
            raise ValueError("mode must be train or eval")
        if type(seed) is not int:
            raise TypeError("seed must be an integer")
        if sampling not in {"without_replacement", "with_replacement"}:
            raise ValueError("Unknown sampling policy")

        if task_ids is None:
            task_ids = list(range(len(dataset_lengths)))
        else:
            if (
                not isinstance(task_ids, (list, tuple))
                or len(task_ids) != len(dataset_lengths)
                or any(not isinstance(name, str) or not name for name in task_ids)
            ):
                raise ValueError("task_ids must contain one non-empty name per task")
            if len(set(task_ids)) != len(task_ids):
                raise ValueError("task_ids must be unique")

        self.dataset_lengths = dataset_lengths.copy()
        self.dataset_max_len = max(dataset_lengths)
        self.mode = mode
        self.seed = seed
        self.sampling = sampling
        self.task_ids = tuple(task_ids)
        self.set_epoch(epoch)

    def set_epoch(self, epoch):
        if type(epoch) is not int:
            raise TypeError("epoch must be an integer")
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = epoch

    def _iter_indices_without_replacement(
        self, dataset_length, num_samples, random_generator
    ):
        if dataset_length < 1:
            raise IndexError("Cannot sample from an empty dataset")
        indices = list(range(dataset_length))
        for sample_idx in range(num_samples):
            if sample_idx % dataset_length == 0:
                random_generator.shuffle(indices)
            yield indices[sample_idx % dataset_length]

    def _iter_indices_with_replacement(
        self, dataset_length, num_samples, random_generator
    ):
        if dataset_length < 1:
            raise IndexError("Cannot sample from an empty dataset")
        indices = list(range(dataset_length))
        random_generator.shuffle(indices)

        # Visit every example once; sample additional examples with replacement.
        for sample_idx in range(num_samples):
            if sample_idx < dataset_length:
                yield indices[sample_idx]
            else:
                yield random_generator.randrange(dataset_length)

    def __iter__(self):
        if self.mode == "eval":
            for index in range(self.dataset_max_len):
                yield {
                    task_idx: index
                    for task_idx, length in enumerate(self.dataset_lengths)
                    if index < length
                }
            return

        build_indices = (
            self._iter_indices_without_replacement
            if self.sampling == "without_replacement"
            else self._iter_indices_with_replacement
        )
        generators = {}
        for task_idx, length in enumerate(self.dataset_lengths):
            rng = random.Random(
                f"{self.seed}:{self.epoch}:{self.task_ids[task_idx]}"
            )
            generators[task_idx] = build_indices(
                length, self.dataset_max_len, rng
            )

        for _ in range(self.dataset_max_len):
            yield {
                task_idx: next(generator)
                for task_idx, generator in generators.items()
            }

    def __len__(self):
        return self.dataset_max_len


class MultiPhysicsMultiResolutionBatchSampler(Sampler):
    def __init__(
        self,
        dataset_lengths,
        task_resolution_proportions,
        batch_size,
        seed=0,
        task_ids=None,
        sampling="without_replacement",
        drop_last=True,
    ):

        self.dataset_lengths = list(dataset_lengths)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)

        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")

        n_tasks = len(self.dataset_lengths)

        if task_ids is None:
            task_ids = [
                f"task_{i}" for i in range(n_tasks)
            ]

        self.task_ids = list(task_ids)

        if len(self.task_ids) != n_tasks:
            raise ValueError("task_ids length mismatch")

        if len(set(self.task_ids)) != n_tasks:
            raise ValueError("task_ids must be unique")

        # Validate and normalize resolution policies.
        self.proportions = {}

        for task_idx in range(n_tasks):

            policy = task_resolution_proportions.get(
                task_idx
            )

            if policy is None:
                self.proportions[task_idx] = None
                continue

            policy = {
                int(res): float(prob)
                for res, prob in policy.items()
            }

            if not policy:
                raise ValueError(
                    f"Empty resolution policy for task {task_idx}"
                )

            if any(
                resolution < 1 or not math.isfinite(prob)
                or prob < 0
                for resolution, prob in policy.items()
            ):
                raise ValueError(
                    f"Invalid resolution policy for task {task_idx}"
                )

            total = sum(policy.values())

            if total <= 0:
                raise ValueError(
                    f"Invalid proportions for task {task_idx}"
                )

            self.proportions[task_idx] = {
                resolution: probability / total
                for resolution, probability in policy.items()
            }

        # Reuse the existing independent-index sampler.
        self.index_sampler = MultiPhysicsSampler(
            dataset_lengths=self.dataset_lengths,
            mode="train",
            seed=self.seed,
            sampling=sampling,
            task_ids=self.task_ids,
        )

        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self.index_sampler.set_epoch(self.epoch)

    def __len__(self):

        n_samples = len(self.index_sampler)

        if self.drop_last:
            return n_samples // self.batch_size

        return math.ceil(n_samples / self.batch_size)

    @staticmethod
    def _allocate_counts(proportions, n_batches):
        """
        Largest-remainder allocation.

        Produces integer batch counts that sum exactly
        to n_batches.
        """

        resolutions = list(proportions.keys())

        exact = [
            proportions[r] * n_batches
            for r in resolutions
        ]

        counts = [
            math.floor(value)
            for value in exact
        ]

        remainder = n_batches - sum(counts)

        fractions = [
            value - math.floor(value)
            for value in exact
        ]

        order = sorted(
            range(len(resolutions)),
            key=lambda i: fractions[i],
            reverse=True,
        )

        for i in order[:remainder]:
            counts[i] += 1

        return dict(zip(resolutions, counts))

    def _make_resolution_schedule(
        self,
        task_idx,
        n_batches,
    ):

        policy = self.proportions[task_idx]

        if policy is None:
            return [None] * n_batches

        counts = self._allocate_counts(
            policy,
            n_batches,
        )

        schedule = []

        for resolution, count in counts.items():
            schedule.extend([resolution] * count)

        # Independent, reproducible randomization per task.
        rng = random.Random(
            f"{self.seed}:{self.epoch}:"
            f"{self.task_ids[task_idx]}:resolution"
        )

        rng.shuffle(schedule)

        return schedule

    def __iter__(self):

        n_samples = len(self.index_sampler)

        n_batches = len(self)

        if n_batches == 0:
            return

        n_used = (
            n_batches * self.batch_size
        )

        # Independent task-specific sample indices.
        index_rows = list(iter(self.index_sampler))
        index_rows = index_rows[:n_used]

        # Independent resolution schedules.
        schedules = {
            task_idx: self._make_resolution_schedule(
                task_idx,
                n_batches,
            )
            for task_idx in range(len(self.task_ids))
        }

        batches = []

        cursor = 0

        for batch_idx in range(n_batches):

            batch_end = min(
                cursor + self.batch_size,
                n_used,
            )

            # One fixed resolution per task within this batch.
            batch_resolutions = {
                task_idx: schedules[task_idx][batch_idx]
                for task_idx in range(len(self.task_ids))
            }

            batch = []

            for row in index_rows[cursor:batch_end]:

                batch.append(
                    MultiPhysicsRequest(
                        indices=dict(row),
                        resolutions=dict(batch_resolutions),
                    )
                )

            batches.append(batch)

            cursor = batch_end

        # Randomize the order of homogeneous batches.
        rng = random.Random(
            f"{self.seed}:{self.epoch}:batch_order"
        )

        rng.shuffle(batches)

        yield from batches
