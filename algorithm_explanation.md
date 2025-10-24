# Algorithm Explanation — Jumbled Frames Reconstruction


**Goal**: Given a 5-second single-shot video whose frames have been randomly shuffled, reconstruct the original temporal order.


**Approach (overview)**
1. Extract all frames from the jumbled video.
2. Use a pretrained convolutional neural network (ResNet50) to compute a compact feature vector
for each frame. These features capture both texture and semantic content and are robust
to slight changes in lighting.
3. Compute pairwise cosine similarities between feature vectors. High similarity indicates
two frames are likely to be temporally adjacent.
4. Recover a sequence by solving an approximate maximum-weight Hamiltonian path problem via
a greedy chaining heuristic: start from the most similar pair and iteratively attach the
best-matching unused frame to either end.


**Why this method?**
- Deep features (from ImageNet-pretrained models) are highly discriminative and generalize
well for natural video frames without requiring training on the target video.
- The chaining heuristic is computationally efficient (O(n^2) memory/time for similarity
computation, and O(n^2) worst-case for ordering) and works well for single-shot continuous
scenes where adjacent frames share high visual continuity.
t
**Design considerations**
- **Accuracy**: Using ResNet50 features increases robustness versus simple color histograms.
- **Speed**: Feature extraction is the expensive step; it benefits from GPU/MPS. The similarity
step is matrix multiplication (fast in NumPy).
- **Parallelism**: Feature extraction is batched and benefits from device parallelism. The rest
of the pipeline is vectorized.


**Limitations and extensions**
- For repeating textures or long static intervals, similarity alone can confuse order. A remedy
is to incorporate optical flow, timestamps (if available), or learn a temporal ordering model.
- For stronger guarantees, the ordering may be refined using global optimization (TSP solvers)
or by combining similarity with motion cues.