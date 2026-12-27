"""Mappings: other problem classes re-encoded as an Ising `Problem`, and Ising problems
rewritten to need less: no fields, or few coupling levels. Exact unless stated otherwise."""

from isinglib.mappings import auxiliary, maxcut, quantization, qubo

__all__ = ("auxiliary", "maxcut", "quantization", "qubo")
