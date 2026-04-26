"""Randomised Binarised Quantisation (RaBitQ) for fast approximate nearest-neighbour search.

Packs high-dimensional float vectors into compact binary codes via random rotation
and sign thresholding.  Distance estimation relies on packed popcount and
pre-computed norm / auxiliary statistics.
"""
from __future__ import annotations

import math

import torch


class RaBitQQuantizer:
    """RaBitQ quantiser with rotation, binarisation, and popcount distance."""

    def quantize_vectors(self, vectors: torch.Tensor) -> dict:
        """Quantise a batch of vectors into compact binary codes.

        Steps
        -----
        1. Compute centroid and centre the data.
        2. Generate a random orthonormal rotation matrix via QR decomposition.
        3. Rotate the centred vectors.
        4. Binarise by sign threshold (``> 0``).
        5. Pack binary bits into ``torch.uint8`` bytes.
        6. Record per-vector L2 norms of the centred vectors.
        7. Compute auxiliary compensation statistics (mean absolute deviation).

        Parameters
        ----------
        vectors:
            Float tensor of shape ``[N, D]``.

        Returns
        -------
        dict
            Dictionary with keys:
            - ``codes``    – packed binary codes ``[N, D_padded//8]`` (uint8).
            - ``rotation`` – orthonormal matrix ``[D, D]`` (float).
            - ``centroid`` – data centroid ``[D]`` (float).
            - ``norms``    – centred L2 norms ``[N]`` (float).
            - ``aux``      – scalar compensation parameter (float).
        """
        n, d = vectors.shape

        # 1. Centroid & centering.
        centroid = vectors.mean(dim=0)          # [D]
        X = vectors - centroid                  # [N, D]

        # 2. Random orthonormal rotation.
        random_matrix = torch.randn(d, d, device=vectors.device, dtype=vectors.dtype)
        q, _ = torch.linalg.qr(random_matrix)
        rotation = q  # [D, D]

        # 3. Rotate.
        X_rot = X @ rotation  # [N, D]

        # 4. Binarise.
        binary = (X_rot > 0).to(torch.uint8)  # [N, D] with values 0 or 1.

        # 5. Pack bits into bytes.
        pad = (8 - (d % 8)) % 8
        if pad:
            padding = torch.zeros(n, pad, device=vectors.device, dtype=torch.uint8)
            binary = torch.cat([binary, padding], dim=1)
        d_padded = d + pad
        num_bytes = d_padded // 8
        # Reshape to [N, num_bytes, 8] and sum with bit shifts.
        binary_3d = binary.reshape(n, num_bytes, 8)
        shifts = torch.arange(8, device=vectors.device, dtype=torch.uint8)
        codes = (binary_3d * (1 << shifts).view(1, 1, 8)).sum(dim=-1).to(torch.uint8)

        # 6. Norms of centred vectors.
        norms = torch.norm(X, dim=1)  # [N]

        # 7. Auxiliary compensation: mean absolute deviation of rotated coords.
        aux = X_rot.abs().mean().item()

        return {
            "codes": codes,
            "rotation": rotation,
            "centroid": centroid,
            "norms": norms,
            "aux": aux,
            "dim": d,
            "dim_padded": d_padded,
        }

    def estimate_distance(
        self,
        q_binary: torch.Tensor,
        quantized_db: dict,
    ) -> torch.Tensor:
        r"""Estimate Euclidean distances using packed popcount and precomputed stats.

        Formula (per vector in the DB):

        .. math::
            \text{dist} \approx \text{norms}_{db}
            \cdot \sqrt{\max(0,\; 1 - \frac{2}{D}(2h - D) + \text{aux})}

        where :math:`h` is the Hamming distance between the query and the DB code.

        Parameters
        ----------
        q_binary:
            Packed binary query code ``[D_padded//8]`` (uint8).
        quantized_db:
            Output dictionary from :meth:`quantize_vectors`.

        Returns
        -------
        torch.Tensor
            Estimated distances ``[N]`` (float).
        """
        codes_db = quantized_db["codes"]          # [N, B]
        norms_db = quantized_db["norms"]          # [N]
        aux = quantized_db["aux"]                 # scalar
        d = quantized_db["dim"]                  # int

        # Broadcast query to batch dimension for vectorised popcount.
        q_expanded = q_binary.unsqueeze(0)        # [1, B]
        # Hamming distance per vector.
        hamming = self.batch_popcount(q_expanded, codes_db)  # [N]

        # Core similarity term.
        term = 1.0 - (2.0 / d) * (2.0 * hamming - d) + aux
        term = term.clamp(min=0.0)
        distances = norms_db * torch.sqrt(term)
        return distances

    def batch_popcount(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Compute Hamming distance between packed uint8 binary tensors.

        Uses ``torch.bitwise_xor`` followed by a lookup-table popcount for each
        byte (0-255).  The table is lazily registered as a buffer on the first
        call so it moves with the module's device.

        Parameters
        ----------
        a:
            Packed codes, shape ``[..., B]`` (uint8).
        b:
            Packed codes, shape ``[..., B]`` (uint8).  Broadcast-compatible with ``a``.

        Returns
        -------
        torch.Tensor
            Hamming distances with shape ``[...]``.
        """
        xor = torch.bitwise_xor(a, b)  # same shape as broadcast result.
        # Build popcount lookup table if not already cached.
        if not hasattr(self, "_popcount_lut"):
            lut = torch.zeros(256, dtype=torch.int64)
            for i in range(256):
                lut[i] = bin(i).count("1")
            self._popcount_lut = lut
        # Index LUT and sum across byte dimension.
        counts = self._popcount_lut[xor.long()].sum(dim=-1).float()
        return counts
