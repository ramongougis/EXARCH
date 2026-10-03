# Copyright 2025-2026 Ramon Gougis
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# EXARCH
# core/__init__.py — the library behind model.py

"""EXARCH core library. Import modules explicitly (`from core.merge import ...`); nothing is re-exported.

    merge     syntactic objects, 128-bit Merkle identity, Hopf coproducts Δ^d / Δ^c,
              External and Internal Merge, workspaces, hash-consed DAG, UD → Merge (README §3.A–B, §4)
    corpus    CoNLL-U reader, frozen lexicon rank table, realization lookup (README §3.A, §3.E, §4.7)
    phi       lexical wavelets and the Rényi-2 thermodynamic-semiring Merge combiner φ (README §3.F)
    actions   action vocabulary, tensor masks, fragment inventory, transition system,
              linearize / replay / collate (README §3.B, §3.E)

Dependency order: merge ← corpus; merge ← phi ← actions; the root model.py builds model E
on actions + phi, and the root smoke_test.py checks every module on CPU.
"""
