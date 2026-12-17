import random
import torch
import torch.nn.functional as F

from typing import List, Dict
from torch.utils.data import Dataset
from muno.data.benchmarks.sampler import MultiPhysicsRequest


def resolve_oversampled_index(item, dataset_length, random_generator):
    if dataset_length < 1:
        raise IndexError("Cannot sample from an empty dataset")
    if item >= dataset_length:
        return random_generator.randint(0, dataset_length - 1)
    return item


class LazyCanonicalDataset(Dataset):
    def __init__(self, source, adapter, start=0, end=None, seed=None):
        self.source = source
        self.adapter = adapter
        self.start = start
        self.end = len(self.source) if end is None else end
        self.rng = random.Random(seed)

    def __len__(self):
        return self.end - self.start

    def __getitem__(self, item):
        item = resolve_oversampled_index(item, self.__len__(), self.rng)

        idx = self.start + item
        raw_sample = self.source.get_sample(idx)
        canonical_sample = self.adapter.canonize(raw_sample)
        return canonical_sample


class SlidingWindowCanonicalDataset(Dataset):
    def __init__(self, source, adapter, window_start_indices, start=0, end=None, seed=None):
        self.source = source
        self.adapter = adapter
        self.window_start_indices = list(window_start_indices)
        self.start = start
        self.end = len(self.source) if end is None else end
        self.rng = random.Random(seed)

        if not self.window_start_indices:
            raise ValueError("window_start_indices must contain at least one value")

    def __len__(self):
        return (self.end - self.start) * len(self.window_start_indices)

    def __getitem__(self, item):
        item = resolve_oversampled_index(item, self.__len__(), self.rng)

        trajectory_offset = item // len(self.window_start_indices)
        window_offset = item % len(self.window_start_indices)

        source_idx = self.start + trajectory_offset
        window_start = self.window_start_indices[window_offset]

        raw_sample = self.source.get_sample(source_idx)
        canonical_sample = self.adapter.canonize(
            raw_sample,
            window_start=window_start,
        )
        return canonical_sample


class IndexedCanonicalDataset(Dataset):
    def __init__(self, source, adapter, indices, seed=None):
        self.source = source
        self.adapter = adapter
        self.indices = list(indices)
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        item_old = item
        item = resolve_oversampled_index(item, self.__len__(), self.rng)

        try:
            source_idx = self.indices[item]
        except IndexError:
            print(
                f'Error in getting an item from IndexedCanonicalDataset '
                f'with len {self.__len__()} at idx {item} (from {item_old}).'
            )
            raise (IndexError("list index out of range"))
        raw_sample = self.source.get_sample(source_idx)
        canonical_sample = self.adapter.canonize(raw_sample)
        return canonical_sample


class IndexedSlidingWindowCanonicalDataset(Dataset):
    def __init__(self, source, adapter, indices, window_start_indices, seed=None):
        self.source = source
        self.adapter = adapter
        self.indices = list(indices)
        self.window_start_indices = list(window_start_indices)
        self.rng = random.Random(seed)

        if not self.window_start_indices:
            raise ValueError("window_start_indices must contain at least one value")

    def __len__(self):
        return len(self.indices) * len(self.window_start_indices)

    def __getitem__(self, item):
        item = resolve_oversampled_index(item, self.__len__(), self.rng)

        trajectory_offset = item // len(self.window_start_indices)
        window_offset = item % len(self.window_start_indices)

        source_idx = self.indices[trajectory_offset]
        window_start = self.window_start_indices[window_offset]

        raw_sample = self.source.get_sample(source_idx)
        canonical_sample = self.adapter.canonize(
            raw_sample,
            window_start=window_start,
        )
        return canonical_sample


class MultiPhysicsDataset(Dataset):
    '''
    Multiphysics dataset, introduced to sample from multiple datasets simultaneously and in a balanced way.
    '''

    def __init__(self, subdatasets: List[Dataset]) -> None:
        assert isinstance(subdatasets, list), \
            f'subdatasets must be sent as a LIST of datasets, instead got {type(subdatasets)}'
        assert all([isinstance(ds, Dataset) for ds in subdatasets]), \
            f'subdatasets must be sent as a list of DATASETS, instead got {[type(ds) for ds in subdatasets]}'

        self._datasets = subdatasets

    # def balance(self, balancing_method: Callable):
    #     lens = self._data_lens()
    #     for idx in range(len):
    #         self._datasets[idx] = balancing_method(self._datasets[idx], lens)

    @property
    def _data_lens(self) -> List[int]:
        return [len(ds) for ds in self._datasets]

    def __len__(self) -> int:
        return max(self._data_lens)

    def __getitem__(self, index) -> Dict[int, Dict[str, torch.Tensor]]:
        '''
        Returns syncronized samples from multiple datasets with specific physics.
        The results are presented as a dict with keys - problem_ids, values - dicts of X, Y and processors.
        '''
        # idxs = [index % dl for dl in self._data_lens]
        sample = dict()
        for ds_idx, ds in enumerate(self._datasets):
            sample[ds_idx] = ds[index]  # self._datasets[ds_idx][elem]

        return sample


class MultiResolutionMultiPhysicsDataset(MultiPhysicsDataset):
    """
    Multi-resolution extension of MultiPhysicsDataset.

    Each task can have an independent:
        - sample index
        - target spatial resolution
        - downsampling strategy

    The base MultiPhysicsDataset is not modified.
    """

    def __init__(
        self,
        subdatasets: List[Dataset],
        task_strategies: Dict[int, str] = None,
    ):
        super().__init__(subdatasets)

        self.task_strategies = (
            {} if task_strategies is None
            else dict(task_strategies)
        )

    @staticmethod
    def _downsample_tensor(
        tensor: torch.Tensor,
        resolution: int,
        strategy: str,
    ) -> torch.Tensor:
        """
        Downsample the last two dimensions.

        Supports:
            [C, H, W]
            [C, T, H, W]
            [..., H, W]

        All leading dimensions are preserved.
        """

        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"Expected Tensor, got {type(tensor)}"
            )

        if tensor.ndim < 3:
            raise ValueError(
                f"Expected spatial tensor with at least "
                f"3 dimensions, got {tensor.shape}"
            )

        resolution = int(resolution)

        h, w = tensor.shape[-2:]

        target_h = target_w = resolution

        if target_h > h or target_w > w:
            raise ValueError(
                f"Cannot downsample {h}x{w} "
                f"to {target_h}x{target_w}"
            )

        if (h, w) == (target_h, target_w):
            return tensor

        if strategy == "strided_downsampling":

            if h % target_h != 0 or w % target_w != 0:
                raise ValueError(
                    f"Strided downsampling requires divisible "
                    f"dimensions: {h}x{w} -> "
                    f"{target_h}x{target_w}"
                )

            stride_h = h // target_h
            stride_w = w // target_w

            result = tensor[..., ::stride_h, ::stride_w]

            if result.shape[-2:] != (target_h, target_w):
                raise RuntimeError(
                    f"Unexpected result shape: {result.shape}"
                )

            return result.contiguous()

        # Flatten leading dimensions into independent channels.
        leading_shape = tensor.shape[:-2]
        original_dtype = tensor.dtype

        flat = tensor.reshape(-1, 1, h, w).float()

        if strategy == "area":

            flat = F.interpolate(
                flat,
                size=(target_h, target_w),
                mode="area",
            )

        elif strategy == "bilinear":

            flat = F.interpolate(
                flat,
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )

        else:
            raise ValueError(
                f"Unknown downsampling strategy: {strategy}"
            )

        result = flat.reshape(
            *leading_shape,
            target_h,
            target_w,
        )

        return result.to(original_dtype)

    def _resample_sample(
        self,
        sample: Dict,
        task_idx: int,
        resolution: int,
    ) -> Dict:
        """
        Resample one already-canonicalized physics sample.
        """

        sample = dict(sample)

        strategy = self.task_strategies.get(
            task_idx,
            "strided_downsampling",
        )

        # Only spatial input and target tensors are transformed.
        for key in ("x", "y"):

            if key not in sample:
                continue

            sample[key] = self._downsample_tensor(
                sample[key],
                resolution,
                strategy,
            )

        return sample

    def __getitem__(self, request):

        # Preserve original MultiPhysicsDataset behavior
        # for ordinary integer indexing.
        if not isinstance(request, MultiPhysicsRequest):
            return super().__getitem__(request)

        sample = {}

        expected_tasks = set(range(len(self._datasets)))

        if set(request.indices) != expected_tasks:
            raise ValueError(
                f"Expected indices for tasks {expected_tasks}, "
                f"received {set(request.indices)}"
            )

        # Dispatch independently to each physics dataset.
        for task_idx, ds in enumerate(self._datasets):

            sample_idx = request.indices[task_idx]

            task_sample = dict(ds[sample_idx])

            resolution = request.resolutions.get(task_idx)

            # Apply task-specific resampling
            if resolution is not None:
                task_sample = self._resample_sample(
                    task_sample,
                    task_idx,
                    resolution,
                )

            sample[task_idx] = task_sample

        return sample
