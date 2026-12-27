"""Mappings: other problem classes re-encoded as an Ising `Problem`, and Ising problems
rewritten: without fields, relative to a reference state, or with few coupling levels. Exact unless stated otherwise."""

from isinglib.mappings import auxiliary, gauge, maxcut, quantization, qubo

__all__ = ("auxiliary", "gauge", "maxcut", "quantization", "qubo")
