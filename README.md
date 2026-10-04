<p align="center">
  <img src="assets/exarch-header.svg" alt="EXARCH" width="90%"/>
</p>

<h3 align="center"><b>EXact Algebraic Retrieval and Composition over Hopf algebras</b></h3>

<br>

Here is the complete, uninterrupted architectural blueprint for the pure **Chomsky–Marcolli–Berwick algebraic-neurobiological engine**. The entire derivation is modeled as a Hopf algebra Markov chain operating over a workspace of continuous wave packets in a deformed semiring.

---

# Complete Architectural Blueprint

```
                      [ Exact Storage Tier (Layers A–D) ]
                        - zstd seekable raw text record
                        - 128-bit Merkle inverted index
                                     │
                 (Seeds Lexical Items / Numeration)
                                     ▼
                        [ algebra/wavelets.py ]
                        - WaveformGrid (N=1024, L²)
                        - LexicalWaveletBank (SO₀ → ψ)
                        - RenyiSemiringCombiner (⊕_{Ry2, β})
                                     │
                           (Initializes Forest)
                                     ▼
                        [ algebra/workspace.py ]
                        - SyntacticObject (Merkle DAG + ψ)
                        - Workspace W = { T₁, T₂, ..., T_k }
                        - MinimalSearchNavigator (d_tree)
                                     │
                     ┌───────────────┴───────────────┐
                     ▼                               ▼
       (Mode A: Fixed Forest)              (Mode B: Dynamic SMT)
       Closed sentence Markov chain        Open workspace selection
                     └───────────────┬───────────────┘
                                     │
                                     ▼
                        [ engine/hopf_markov.py ]
                        - HopfTransitionKernel
                        - Cost Functional H(W → W')
                          * Minimal Search penalty
                          * Phase resonance ⟨ψ_X, ψ_Y⟩
                          * Rényi entropy ΔS₂
                        - Agree / Feature Filter (Toggleable)
                        - Gibbs Kernel: P(W → W') ∝ exp(-β·H)
                                     │
                         (Derives Root Tree T)
                                     ▼
                       [ interface/externalize.py ]
                        - PhaseExternalizer (Δθ → Order Bits)
                        - Surface Yield Generation
                        - core/residue.py Integration
                                     ▼
                       [ engine/orchestrator.py ]
                        - AlgebraicDerivationEngine
```

---

## Module 1: `algebra/wavelets.py` — The Function Space & Semiring Combiner

Implements the continuous Hilbert space $L^2(\mathbb{R})$, the cross-frequency oscillatory grounding, and the non-associative deformed semiring from Marcolli & Berwick (2025).

```python
class WaveformGrid:
    """
    Manages the discretization of L^2(R) over N=1024 float samples.
    Represents continuous wave packets for lexical items and composite structures.
    """
    def __init__(self, resolution: int = 1024, sample_rate: float = 1000.0):
        # resolution: N=1024 discrete samples in the time domain
        # sample_rate: 1000 Hz, mapping real time to neural oscillatory bands:
        #   - Theta band (4–8 Hz): syntactic phrase scale
        #   - Gamma band (30–80 Hz): lexical / atomic feature scale
        ...

    def inner_product(self, psi_1: np.ndarray, psi_2: np.ndarray) -> float:
        """
        Computes the standard L^2 inner product <psi_1, psi_2> = \int psi_1(t) psi_2(t) dt.
        Measures spectral overlap, semantic affinity, and selectional compatibility.
        """
        ...

    def phase_lag(self, psi_1: np.ndarray, psi_2: np.ndarray) -> float:
        """
        Computes the relative phase angle Delta theta in [-pi, pi] between the dominant 
        carrier modes using cross-spectral Fourier density.
        Used by the externalizer to determine temporal precedence (planar order).
        """
        ...

    def cross_frequency_couple(self, carrier_theta: np.ndarray, modulator_gamma: np.ndarray) -> np.ndarray:
        """
        Implements phase-amplitude coupling (PAC): nests the high-frequency gamma 
        wave packet inside the phase envelope of the slower theta wave packet.
        """
        ...


class LexicalWaveletBank:
    """
    Maps atomic lexical items SO_0 (lemmas + UD feature atoms) to localized wave packets.
    """
    def __init__(self, grid: WaveformGrid, n_lemmas: int, n_features: int):
        # Generates deterministic, mutually distinguishable localized wave packets 
        # (e.g., continuous Morlet / Meyer wavelets at scale j and translation k).
        ...

    def get_lexical_waveform(self, lemma_id: int, feature_bundle_id: int) -> np.ndarray:
        """
        Retrieves the base packet for the lemma and couples it with feature harmonic 
        overtones via cross-frequency phase synchronization.
        """
        ...


class RenyiSemiringCombiner:
    """
    Implements the non-associative, commutative semiring (oplus_{Ry2, beta}) 
    from Marcolli & Berwick (2025).
    Preserves syntactic bracketings in continuous space via the second Rényi entropy.
    """
    def __init__(self, grid: WaveformGrid, beta: float = 1.0):
        # beta: inverse temperature parameter controlling the deformation strength.
        ...

    def renyi_entropy(self, psi: np.ndarray) -> float:
        """
        Computes the second Rényi entropy S_2(P) = -ln \int |psi(t)|^4 dt.
        Measures the informational concentration / dispersion of the wave packet.
        """
        ...

    def combine(self, psi_1: np.ndarray, psi_2: np.ndarray) -> np.ndarray:
        """
        Evaluates the deformed semiring sum:
            psi_{X, Y} = (1 / beta) * log_{oplus}( exp(beta * psi_1) + exp(beta * psi_2) )
        Produces an operadic circuit output where the second-order interference term 
        (~ beta * Delta^2) distinguishes [[A, B], C] from [A, [B, C]] without 
        symbolic brackets or sequence tags.
        """
        ...
```

---

## Module 2: `algebra/workspace.py` — Syntactic Objects & Forest Dynamics

Replaces linear sequences and pushdown stacks with the free commutative monoid over trees (the Workspace $W$).

```python
class SyntacticObject:
    """
    A binary rooted tree / multidominance DAG node representing a syntactic object SO.
    """
    def __init__(self, 
                 left: Optional['SyntacticObject'] = None, 
                 right: Optional['SyntacticObject'] = None,
                 waveform: Optional[np.ndarray] = None,
                 lemma_id: Optional[int] = None,
                 feature_id: Optional[int] = None,
                 is_copy: bool = False):
        self.left = left
        self.right = right
        self.waveform = waveform      # Discrete 1024-sample continuous state psi in L^2
        self.lemma_id = lemma_id      # Present only if leaf (SO_0)
        self.feature_id = feature_id
        self.is_copy = is_copy        # True if created via Internal Merge (Move)
        
        # Exact identity via 128-bit Merkle content hashing:
        # hash({a, b}) = H(sort(hash(a), hash(b))) -> guarantees commutativity
        self.hash: int = self._compute_merkle_hash()
        
        # Hopf algebra grading degree (number of internal nodes + leaves)
        self.degree: int = 1 if self.is_leaf() else (left.degree + right.degree + 1)
        self.depth: int = 0 if self.is_leaf() else (max(left.depth, right.depth) + 1)

    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


class MinimalSearchNavigator:
    """
    Implements Chomsky's Minimal Search and path metrics over workspaces.
    """
    @staticmethod
    def accessible_terms(so: SyntacticObject) -> List[Tuple[SyntacticObject, int]]:
        """
        Extracts all accessible sub-constituents T_v along with their structural 
        distance d_tree (path length from root). 
        Corresponds to the Connes-Kreimer tree coproduct Delta(T) = \sum T_v \otimes T/T_v.
        """
        ...

    @staticmethod
    def structural_distance(root: SyntacticObject, target: SyntacticObject) -> int:
        """
        Computes shortest structural path / c-command distance between root and target.
        """
        ...


class Workspace:
    """
    Represents the derivation workspace W = { T_1, T_2, ..., T_k }.
    An element of the free commutative monoid of binary rooted forests.
    """
    def __init__(self, trees: Optional[List[SyntacticObject]] = None):
        self.trees: List[SyntacticObject] = trees or []

    @property
    def total_grading(self) -> int:
        """Total degree of the workspace: n = \sum deg(T_i)."""
        return sum(t.degree for t in self.trees)

    def apply_external_merge(self, idx_1: int, idx_2: int, combiner: RenyiSemiringCombiner) -> 'Workspace':
        """
        W' = (W \ {T_i, T_j}) U {{T_i, T_j}}
        Reduces forest cardinality by 1.
        """
        ...

    def apply_internal_merge(self, tree_idx: int, target: SyntacticObject, combiner: RenyiSemiringCombiner) -> 'Workspace':
        """
        W' = (W \ {T_i}) U {{T_i, target_{copy}}}
        Maintains forest cardinality while introducing re-entrancy / movement.
        """
        ...

    def apply_lexical_selection(self, item: SyntacticObject) -> 'Workspace':
        """
        W' = W U {item}
        Increases forest cardinality by 1 (used only in Dynamic Mode B).
        """
        ...
```

---

## Module 3: `engine/hopf_markov.py` — The Transition Engine

Replaces the 12-block Transformer with the **Hopf algebra Markov chain** (Marcolli & Skigin 2025). Computes transition probabilities via Minimal Search, phase resonance, and entropy dissipation.

```python
@dataclass
class DerivationConfig:
    # Toggle 1: Numeration vs. Dynamic Workspace
    #   - "fixed_numeration": Closed trajectory starting from initial leaf forest F_0
    #   - "dynamic_smt": Open workspace starting from W_0, subject to Resource Restriction
    numeration_mode: str = "fixed_numeration"  # or "dynamic_smt"
    
    # Toggle 2: Internal Merge Filter
    #   - "thermodynamic_ergodic": Pure energy functional (search cost + phase resonance)
    #   - "agree_filtered": Colored operad filter (requires probe-goal feature checking)
    im_filter_mode: str = "agree_filtered"     # or "thermodynamic_ergodic"
    
    # Thermodynamic weights in the Hamiltonian
    c_search: float = 1.0       # Minimal Search penalty weight
    c_resonance: float = 2.0    # Phase resonance attraction weight
    c_entropy: float = 0.5      # Rényi-2 entropy production weight
    temperature: float = 0.8    # Gibbs sampling temperature (1 / beta_markov)
    max_workspace_size: int = 8 # SMT Resource Restriction bound


@dataclass
class TransitionCandidate:
    action_type: str                   # 'EM' (External), 'IM' (Internal), 'SELECT'
    tree_idx_1: int
    tree_idx_2: Optional[int] = None
    subconstituent: Optional[SyntacticObject] = None
    new_waveform: Optional[np.ndarray] = None


class HopfTransitionKernel:
    """
    Computes transition probabilities K(W, W') over the state space of workspaces.
    """
    def __init__(self, 
                 config: DerivationConfig, 
                 combiner: RenyiSemiringCombiner,
                 grid: WaveformGrid,
                 lexicon_bank: LexicalWaveletBank):
        self.cfg = config
        self.combiner = combiner
        self.grid = grid
        self.lexicon = lexicon_bank

    def enumerate_candidates(self, W: Workspace, available_lexicon: Optional[List[SyntacticObject]] = None) -> List[TransitionCandidate]:
        """
        Generates all algebraically permissible transitions from the current workspace W.
        Applies either the Agree feature filter or pure topological cuts depending on config.
        """
        candidates = []
        
        # 1. External Merge (between any two distinct trees in W)
        for i in range(len(W.trees)):
            for j in range(i + 1, len(W.trees)):
                candidates.append(TransitionCandidate('EM', i, j))
                
        # 2. Internal Merge (between a tree root and one of its accessible terms)
        for i, t in enumerate(W.trees):
            accessible = MinimalSearchNavigator.accessible_terms(t)
            for sub, dist in accessible:
                if sub is t:
                    continue
                # Apply Agree/Feature Filter if enabled
                if self.cfg.im_filter_mode == "agree_filtered":
                    if not self._check_agree_compatibility(t, sub):
                        continue
                candidates.append(TransitionCandidate('IM', i, subconstituent=sub))
                
        # 3. Dynamic Selection (Mode B only, subject to Resource Restriction)
        if self.cfg.numeration_mode == "dynamic_smt" and len(W.trees) < self.cfg.max_workspace_size:
            if available_lexicon:
                for item in available_lexicon:
                    candidates.append(TransitionCandidate('SELECT', -1, subconstituent=item))
                    
        return candidates

    def hamiltonian(self, W: Workspace, cand: TransitionCandidate) -> float:
        """
        Computes the cost functional H(W -> W'):
            H = c_search * Cost_search - c_resonance * <psi_X, psi_Y> + c_entropy * Delta S_2
        """
        if cand.action_type == 'EM':
            t1, t2 = W.trees[cand.tree_idx_1], W.trees[cand.tree_idx_2]
            # Search cost is minimal for roots in the workspace
            search_cost = 1.0
            resonance = self.grid.inner_product(t1.waveform, t2.waveform)
            combined_psi = self.combiner.combine(t1.waveform, t2.waveform)
            cand.new_waveform = combined_psi
            delta_s2 = self.combiner.renyi_entropy(combined_psi) - 0.5 * (
                self.combiner.renyi_entropy(t1.waveform) + self.combiner.renyi_entropy(t2.waveform)
            )

        elif cand.action_type == 'IM':
            t1 = W.trees[cand.tree_idx_1]
            sub = cand.subconstituent
            # Minimal Search: deep displacement is heavily penalized
            search_cost = float(MinimalSearchNavigator.structural_distance(t1, sub))
            resonance = self.grid.inner_product(t1.waveform, sub.waveform)
            combined_psi = self.combiner.combine(t1.waveform, sub.waveform)
            cand.new_waveform = combined_psi
            delta_s2 = self.combiner.renyi_entropy(combined_psi) - self.combiner.renyi_entropy(t1.waveform)

        elif cand.action_type == 'SELECT':
            search_cost = 2.0
            resonance = 0.0
            delta_s2 = 1.0

        return (self.cfg.c_search * search_cost) - (self.cfg.c_resonance * resonance) + (self.cfg.c_entropy * delta_s2)

    def transition_distribution(self, W: Workspace, candidates: List[TransitionCandidate]) -> np.ndarray:
        """
        Computes the canonical Gibbs/Boltzmann distribution over transitions:
            P(W -> W') = (1 / Z) * exp(-H(W -> W') / T)
        """
        energies = np.array([self.hamiltonian(W, c) for c in candidates])
        logits = -energies / self.cfg.temperature
        logits -= np.max(logits)  # Numerical stability
        probs = np.exp(logits)
        return probs / np.sum(probs)

    def step(self, W: Workspace, available_lexicon: Optional[List[SyntacticObject]] = None) -> Tuple[Workspace, TransitionCandidate]:
        """
        Executes one discrete step of the Hopf algebra Markov chain.
        """
        candidates = self.enumerate_candidates(W, available_lexicon)
        if not candidates:
            raise RuntimeError("Derivation deadlocked: no legal transitions in workspace.")
            
        probs = self.transition_distribution(W, candidates)
        chosen_idx = np.random.choice(len(candidates), p=probs)
        chosen = candidates[chosen_idx]
        
        # Apply transition
        if chosen.action_type == 'EM':
            W_next = W.apply_external_merge(chosen.tree_idx_1, chosen.tree_idx_2, self.combiner)
        elif chosen.action_type == 'IM':
            W_next = W.apply_internal_merge(chosen.tree_idx_1, chosen.subconstituent, self.combiner)
        elif chosen.action_type == 'SELECT':
            W_next = W.apply_lexical_selection(chosen.subconstituent)
        else:
            raise ValueError(f"Unknown action type: {chosen.action_type}")
            
        return W_next, chosen

    def _check_agree_compatibility(self, probe: SyntacticObject, goal: SyntacticObject) -> bool:
        """
        Implements the colored operad / Agree filter (Chomsky Minimalist Agree).
        Verifies that an unvalued feature atom on the probe (root/phase head) matches 
        an active, interpretable feature bundle on the goal (subconstituent).
        Returns True if the movement/agreement is syntactically licit.
        """
        if probe.feature_id is None or goal.feature_id is None:
            return True
        # In a full UD setting, this checks category-feature compatibility 
        # (e.g. [wh] feature on C matching [wh] on DP, or case/phi-feature valuation).
        return (probe.feature_id & goal.feature_id) != 0
```

---

## Module 4: `interface/externalize.py` — Planar Readout & Residue

Grounds linearization and word order in **continuous phase dynamics** rather than learned attention parameters or 1D positional embeddings. Resolves copy deletion for Internal Merge (Move) and connects directly to the exact-recall storage layer.

```python
class PhaseExternalizer:
    """
    Implements planar embedding of unordered Merge trees (MCB §1.12–1.13).
    Word order is an externalization artifact determined by oscillatory phase lag, 
    not narrow syntax.
    """
    def __init__(self, grid: WaveformGrid):
        self.grid = grid

    def determine_order_bit(self, left: SyntacticObject, right: SyntacticObject) -> int:
        """
        Computes the relative phase lag Delta theta = phase_lag(psi_left, psi_right).
        - If Delta theta > 0: left oscillator phase leads -> left precedes right (bit = 0).
        - If Delta theta <= 0: right oscillator phase leads -> right precedes left (bit = 1).
        Replaces the learned ext_head (Linear 768 -> 2) with pure oscillatory dynamics.
        """
        delta_theta = self.grid.phase_lag(left.waveform, right.waveform)
        return 0 if delta_theta > 0 else 1

    def tree_to_yield(self, root: SyntacticObject) -> List[Tuple[int, int]]:
        """
        Recursively flattens the Merge tree into an ordered sequence of (lemma_id, feature_id) tuples.
        
        Enforces Minimalist copy suppression for Internal Merge:
        - When an item has undergone Internal Merge, it exists in multiple positions in the tree.
        - For English (WikiText / TinyStories), only the highest copy (c-commanding landing site)
          is phonetically overt; lower copies (thematic base positions) are deleted/silenced.
        """
        seen_hashes: Set[int] = set()
        leaves: List[Tuple[int, int]] = []

        def traverse(node: SyntacticObject) -> None:
            if node.is_leaf():
                # If this leaf is a lower copy whose landing site was already pronounced, suppress it
                if node.is_copy and node.hash in seen_hashes:
                    return
                seen_hashes.add(node.hash)
                leaves.append((node.lemma_id, node.feature_id))
                return

            # Read the planar orientation from relative phase dynamics
            order_bit = self.determine_order_bit(node.left, node.right)
            
            if order_bit == 0:
                # Left branch realized before Right branch
                traverse(node.left)
                traverse(node.right)
            else:
                # Right branch realized before Left branch
                traverse(node.right)
                traverse(node.left)

        traverse(root)
        return leaves


class ResidueBridge:
    """
    Bridges the generative algebraic core to the lossless exact-recall storage layer (Phase 0).
    """
    def __init__(self, lexicon, realization_table, residue_coder):
        self.lexicon = lexicon
        self.realization = realization_table
        self.coder = residue_coder

    def realize_to_text(self, leaf_yield: List[Tuple[int, int]], receipts: Optional[dict] = None) -> str:
        """
        1. Maps (lemma_id, feature_id) -> surface word forms via RealizationTable.
        2. Applies spacing, capitalization, and punctuation receipts from core/residue.py.
        3. Returns the byte-for-byte exact surface string.
        """
        ...
```

---

## Module 5: `engine/orchestrator.py` — The Algebraic Engine Pipeline

Ties the entire architecture together into a cohesive runtime pipeline: **Exact Inverted Index $\to$ Numeration/Workspace $\to$ Hopf Markov Chain $\to$ Planar Externalization $\to$ Exact Recall.**

```python
class AlgebraicDerivationEngine:
    """
    Top-level orchestrator executing the Chomsky–Marcolli–Berwick generative loop.
    Contains ZERO attention heads, ZERO feed-forward MLPs, and ZERO positional embeddings.
    """
    def __init__(self, 
                 config: DerivationConfig,
                 grid: WaveformGrid,
                 lexicon_bank: LexicalWaveletBank,
                 combiner: RenyiSemiringCombiner,
                 externalizer: PhaseExternalizer,
                 residue_bridge: ResidueBridge):
        self.cfg = config
        self.grid = grid
        self.lexicon_bank = lexicon_bank
        self.combiner = combiner
        self.externalizer = externalizer
        self.residue = residue_bridge
        self.kernel = HopfTransitionKernel(config, combiner, grid, lexicon_bank)

    def initialize_workspace_from_numeration(self, items: List[Tuple[int, int]]) -> Workspace:
        """
        Mode A: Closed trajectory.
        Converts a list of (lemma_id, feature_id) pairs into a disjoint forest of leaves W_0.
        """
        leaves = []
        for l_id, f_id in items:
            psi = self.lexicon_bank.get_lexical_waveform(l_id, f_id)
            leaf = SyntacticObject(waveform=psi, lemma_id=l_id, feature_id=f_id)
            leaves.append(leaf)
        return Workspace(trees=leaves)

    def derive_statement(self, initial_items: List[Tuple[int, int]], max_steps: int = 128) -> Tuple[SyntacticObject, List[TransitionCandidate]]:
        """
        Executes the Hopf Markov chain derivation until the workspace collapses 
        into a single root tree (or reaches max_steps).
        """
        W = self.initialize_workspace_from_numeration(initial_items)
        history: List[TransitionCandidate] = []
        
        for step in range(max_steps):
            # Derivation halts successfully when all forest components are merged into one root
            if len(W.trees) == 1 and (self.cfg.numeration_mode == "fixed_numeration" or step > 0):
                break
                
            W, transition = self.kernel.step(W)
            history.append(transition)

        if len(W.trees) != 1:
            raise RuntimeError(f"Derivation did not converge to a single root; workspace retains {len(W.trees)} trees.")

        return W.trees[0], history

    def generate_surface_string(self, initial_items: List[Tuple[int, int]]) -> str:
        """
        End-to-end execution:
        Input items -> Hopf Derivation -> Phase Linearization -> Realized Text
        """
        root_tree, derivation_history = self.derive_statement(initial_items)
        leaf_yield = self.externalizer.tree_to_yield(root_tree)
        surface_prose = self.residue.realize_to_text(leaf_yield)
        return surface_prose
```

---

## Summary of the Full-Theory Paradigm Shift

| Feature | Old NanoGPT-Based Model E | New Chomsky–Marcolli–Berwick Engine |
| :--- | :--- | :--- |
| **Computational Substrate** | 12 causal self-attention Transformer blocks | Hilbert space $L^2(\mathbb{R})$ with multi-frequency wavelets |
| **Syntactic Composition** | Soft projection matrix (`phi_proj` $2048 \to 768$) | Non-associative semiring combiner $\oplus_{Ry2, \beta}$ (Rényi-2) |
| **State Tracking** | 1D pushdown stack + linear token positions (`wpe`) | Commutative Workspace monoid $W = \{T_1, \dots, T_k\}$ |
| **Derivation Dynamics** | Masked autoregressive categorical logits | Hopf algebra Markov chain with Gibbs-Boltzmann kernel |
| **Search / Selection** | Dense matrix multiplications ($Q K^T / \sqrt{d}$) | Minimal Search path cost $d_{\text{tree}}$ + Phase resonance $\langle \psi_X, \psi_Y \rangle$ |
| **Word Order (Externalization)**| Learned linear classifier (`ext_head` with bias) | Planar readout from oscillatory phase lag $\Delta \theta$ |
| **Parameter Count** | $\approx 85\text{M}$ neural parameters | **$0$ neural parameters** (governed by $\beta, c_{\text{search}}, c_{\text{res}}, c_{\text{ent}}$) |
| **World Knowledge Storage** | Leaked into Transformer weights | Cleanly segregated in the Exact `zstd` Inverted Index |