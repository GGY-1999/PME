"""
Module: mesh_utils / 网格工具
Description: Utility functions for mesh processing including hole filling, vertex filtering,
             triangle analysis, edge collapse, non-manifold removal, smoothing, and normal orientation.
             网格处理工具函数，包括孔洞填充、顶点过滤、三角形分析、边坍缩、非流形移除、平滑和法线定向。
"""
import numpy as np
import open3d as o3d
from scipy.spatial import KDTree
import numba


# ==================== Hole Filling / 孔洞填充 ====================


@numba.njit
def _extract_boundary_loops(boundary_edges, num_vertices):
    """Numba-accelerated extraction of boundary loops from boundary edges.

    Builds a CSR adjacency list over the boundary edges and traverses each
    connected component. On a manifold mesh every boundary vertex has degree 2,
    so each component is either a closed loop or a dangling chain.
    基于 CSR 邻接表加速提取边界环：流形网格上每个边界顶点度为 2，因此每个连通分量
    要么是闭合环，要么是悬垂链。
    """
    n_e = boundary_edges.shape[0]

    degree = np.zeros(num_vertices, dtype=np.int32)
    for i in range(n_e):
        u = boundary_edges[i, 0]
        v = boundary_edges[i, 1]
        degree[u] += 1
        degree[v] += 1

    offset = np.empty(num_vertices + 1, dtype=np.int32)
    offset[0] = 0
    for i in range(num_vertices):
        offset[i + 1] = offset[i] + degree[i]

    adj = np.empty(offset[num_vertices], dtype=np.int32)
    cursor = np.zeros(num_vertices, dtype=np.int32)
    for i in range(n_e):
        u = boundary_edges[i, 0]
        v = boundary_edges[i, 1]
        adj[offset[u] + cursor[u]] = v
        cursor[u] += 1
        adj[offset[v] + cursor[v]] = u
        cursor[v] += 1

    visited = np.zeros(num_vertices, dtype=np.bool_)
    # 每个边界顶点最多出现一次，总顶点数不超过 2 * n_e / each boundary vertex appears
    # at most once, total vertex count never exceeds 2 * n_e.
    loops_flat = np.empty(2 * n_e, dtype=np.int32)
    loop_lengths = np.empty(n_e, dtype=np.int32)
    loop_closed = np.empty(n_e, dtype=np.bool_)
    n_loops = 0
    pos = 0

    for s in range(num_vertices):
        if degree[s] == 0 or visited[s]:
            continue
        cur = s
        prev = -1
        loop_len = 0
        closed = False
        while True:
            visited[cur] = True
            loops_flat[pos] = cur
            pos += 1
            loop_len += 1
            nxt = -1
            for j in range(offset[cur], offset[cur + 1]):
                nb = adj[j]
                if nb != prev:
                    nxt = nb
                    break
            if nxt == -1:
                break
            if visited[nxt]:
                if nxt == s:
                    closed = True
                break
            prev = cur
            cur = nxt
        loop_lengths[n_loops] = loop_len
        loop_closed[n_loops] = closed
        n_loops += 1

    return loops_flat, loop_lengths, loop_closed, n_loops


@numba.njit
def _triangulate_loop_dp(loop, vertices):
    """Optimal triangulation of a closed boundary loop via DP.

    Minimizes the total 3D length of added diagonals. Sub-polygon (i..j) is split
    at k, adding the weight of the two new edges (i,k) and (k,j); edges that are
    already boundary edges of the full loop contribute zero weight.
    通过动态规划对闭合边界环做最优三角剖分，最小化新增对角线的 3D 总长度。
    """
    L = loop.shape[0]
    tris = np.empty((L - 2, 3), dtype=np.int32)
    if L == 3:
        tris[0, 0] = loop[0]
        tris[0, 1] = loop[1]
        tris[0, 2] = loop[2]
        return tris

    dist = np.zeros((L, L), dtype=np.float64)
    for i in range(L):
        vi = loop[i]
        xi = vertices[vi, 0]
        yi = vertices[vi, 1]
        zi = vertices[vi, 2]
        for j in range(i + 1, L):
            vj = loop[j]
            dx = vertices[vj, 0] - xi
            dy = vertices[vj, 1] - yi
            dz = vertices[vj, 2] - zi
            d = np.sqrt(dx * dx + dy * dy + dz * dz)
            dist[i, j] = d
            dist[j, i] = d

    INF = 1e300
    dp = np.zeros((L, L), dtype=np.float64)
    split = np.full((L, L), -1, dtype=np.int32)

    for length in range(3, L + 1):
        for i in range(0, L - length + 1):
            j = i + length - 1
            best = INF
            best_k = -1
            for k in range(i + 1, j):
                wik = 0.0 if k == i + 1 else dist[i, k]
                wkj = 0.0 if k == j - 1 else dist[k, j]
                cost = dp[i, k] + dp[k, j] + wik + wkj
                if cost < best:
                    best = cost
                    best_k = k
            dp[i, j] = best
            split[i, j] = best_k

    # 迭代重建三角剖分 / Iterative reconstruction of the triangulation
    cnt = 0
    stack_i = np.empty(2 * L, dtype=np.int32)
    stack_j = np.empty(2 * L, dtype=np.int32)
    top = 0
    stack_i[top] = 0
    stack_j[top] = L - 1
    top += 1
    while top > 0:
        top -= 1
        i = stack_i[top]
        j = stack_j[top]
        if j <= i + 1:
            continue
        k = split[i, j]
        tris[cnt, 0] = loop[i]
        tris[cnt, 1] = loop[k]
        tris[cnt, 2] = loop[j]
        cnt += 1
        stack_i[top] = i
        stack_j[top] = k
        top += 1
        stack_i[top] = k
        stack_j[top] = j
        top += 1

    return tris


def fill_mesh_holes(mesh, max_hole_edges=10):
    """
    Fill small holes in a mesh by detecting boundary loops and triangulating them
    with DP optimal triangulation (minimizing total diagonal 3D length) /
    通过检测边界环并用 DP 最优三角剖分（最小化对角线 3D 总长）来填充小孔洞.

    All closed boundary loops are filled regardless of shape; only non-closed
    loops or loops with fewer than 3 vertices are skipped.
    所有闭合边界环无论形状都会被填充；仅跳过非闭合或顶点数不足 3 的无效环。

    Args / 参数:
        mesh: Open3D TriangleMesh object / Open3D 三角网格对象
        max_hole_edges: Maximum number of edges in a hole to fill (default 10) / 要填充的孔洞最大边数（默认 10）

    Returns / 返回值:
        triangles: Updated triangle array (M, 3) / 更新后的三角形数组 (M, 3)
    """
    triangles = np.asarray(mesh.triangles, dtype=np.int64)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    num_vertices = vertices.shape[0]

    # 验证三角形索引有效性 / Validate triangle index validity
    if len(triangles) > 0:
        tri_min = triangles.min()
        tri_max = triangles.max()
        if tri_min < 0 or tri_max >= num_vertices:
            print(f"[mesh_utils] fill_holes: WARNING - invalid triangle indices "
                  f"(min={tri_min}, max={tri_max}, num_vertices={num_vertices}), "
                  f"clamping to valid range")
            triangles = triangles.copy()
            triangles = np.clip(triangles, 0, num_vertices - 1)

    # 向量化收集所有边，一次分配避免中间数组
    # Vectorized edge collection, single allocation to avoid intermediate arrays
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    n = len(triangles)
    edges = np.empty((n * 3, 2), dtype=np.int64)
    edges[0:n] = np.column_stack([np.minimum(a, b), np.maximum(a, b)])
    edges[n:2*n] = np.column_stack([np.minimum(b, c), np.maximum(b, c)])
    edges[2*n:] = np.column_stack([np.minimum(c, a), np.maximum(c, a)])

    # 计数每条边出现的次数，只出现一次的是边界边
    # Count edge occurrences; edges appearing once are boundary edges
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary_edges = unique_edges[counts == 1]

    if len(boundary_edges) == 0:
        return triangles.astype(np.int32)

    # Numba CSR 邻接表提取边界环 / Extract boundary loops via Numba CSR adjacency
    loops_flat, loop_lengths, loop_closed, n_loops = _extract_boundary_loops(
        boundary_edges, num_vertices)

    # 第一遍：收集有效环并预分配结果数组
    # First pass: collect valid loops and pre-allocate the result array
    valid_loops = []
    total_new = 0
    pos = 0
    for li in range(n_loops):
        L = loop_lengths[li]
        if loop_closed[li] and L >= 3 and L <= max_hole_edges:
            valid_loops.append((pos, L))
            total_new += L - 2
        pos += L

    new_tri = np.empty((n + total_new, 3), dtype=np.int32)
    new_tri[:n] = triangles.astype(np.int32)
    idx = n
    filled = 0
    skipped = 0
    skipped_invalid = 0
    skipped_overlap = 0

    # 构建已有边集合，用于补洞前检查新对角线是否与已有边重叠
    # 用 int64 打包 (min<<32 | max) 代替 tuple，避免百万级 Python 对象分配
    # Build existing edge set to check for overlap before filling holes
    # Use int64 packing (min<<32 | max) instead of tuple to avoid millions of Python object allocations
    existing_edge_set = {int(e[0]) << 32 | int(e[1]) for e in unique_edges}

    for (pos, L) in valid_loops:
        loop = loops_flat[pos:pos + L]
        loop_tris = _triangulate_loop_dp(loop, vertices)

        # 边界环自身的边是补洞时被新面使用的，不参与重叠检查
        # Boundary loop edges are used by new faces during filling, excluded from overlap check
        boundary_loop_set = set()
        for k in range(L):
            u = int(loop[k])
            v = int(loop[(k + 1) % L])
            boundary_loop_set.add((min(u, v) << 32) | max(u, v))

        # 先检查全部新对角线是否与已有边重叠，全通过才填，避免半填洞
        # Check all new diagonals for overlap first; only fill if all pass, avoiding partial fills
        overlap = False
        for t in range(loop_tris.shape[0]):
            x = int(loop_tris[t, 0])
            y = int(loop_tris[t, 1])
            z = int(loop_tris[t, 2])
            for u, v in ((x, y), (y, z), (z, x)):
                key = (min(u, v) << 32) | max(u, v)
                if key not in boundary_loop_set and key in existing_edge_set:
                    overlap = True
                    break
            if overlap:
                break
        if overlap:
            skipped_overlap += 1
            continue

        for t in range(loop_tris.shape[0]):
            x = int(loop_tris[t, 0])
            y = int(loop_tris[t, 1])
            z = int(loop_tris[t, 2])
            new_tri[idx] = [x, y, z]
            idx += 1
            for u, v in ((x, y), (y, z), (z, x)):
                existing_edge_set.add((min(u, v) << 32) | max(u, v))
        filled += 1

    # 统计被跳过的环：非闭合/顶点数不足 vs 环过大
    # Tally skipped loops: non-closed/too few vertices vs too large
    pos = 0
    for li in range(n_loops):
        L = loop_lengths[li]
        if not loop_closed[li] or L < 3:
            skipped_invalid += 1
        elif L > max_hole_edges:
            skipped += 1
        pos += L

    print(f"[mesh_utils] fill_holes: filled {filled} holes, skipped {skipped} large holes, "
          f"skipped {skipped_invalid} invalid loops (non-closed/too few vertices), "
          f"skipped {skipped_overlap} holes (edge overlap) (threshold={max_hole_edges})")
    return new_tri[:idx]


# ==================== Vertex Filtering / 顶点过滤 ====================


def filter_nan_vertices(xyz_np, triangles_np, features_np=None, sigma_np=None):
    """
    Filter out invalid (NaN/inf) vertices produced by Laplacian smoothing on isolated vertices / 过滤掉由孤立顶点拉普拉斯平滑产生的无效（NaN/inf）顶点.
    
    Args / 参数:
        xyz_np: Vertex positions (N, 3) / 顶点位置 (N, 3)
        triangles_np: Triangle indices (M, 3) / 三角形索引 (M, 3)
        features_np: Optional vertex features / 可选的顶点特征
        sigma_np: Optional vertex opacity values / 可选的顶点不透明度值
    
    Returns / 返回值:
        Filtered (xyz_np, triangles_np, features_np, sigma_np) / 过滤后的 (xyz_np, triangles_np, features_np, sigma_np)
    """
    invalid_mask = ~np.isfinite(xyz_np).any(axis=1)
    if not invalid_mask.any():
        return xyz_np, triangles_np, features_np, sigma_np

    n_invalid = invalid_mask.sum()
    print(f"[mesh_utils] {n_invalid} invalid vertices (NaN/inf) from Laplacian smoothing "
          f"(isolated vertices), removing...")

    valid_mask = ~invalid_mask
    old_to_new = np.full(len(xyz_np), -1, dtype=np.int32)
    old_to_new[valid_mask] = np.arange(valid_mask.sum(), dtype=np.int32)

    xyz_np = xyz_np[valid_mask]
    if features_np is not None:
        features_np = features_np[valid_mask]
    if sigma_np is not None:
        sigma_np = sigma_np[valid_mask]

    new_tri = old_to_new[triangles_np]
    valid_tri = (new_tri >= 0).all(axis=1)
    triangles_np = new_tri[valid_tri].astype(np.int32)

    print(f"[mesh_utils] after invalid removal: {len(xyz_np)} vertices, "
          f"{len(triangles_np)} triangles")
    return xyz_np, triangles_np, features_np, sigma_np


# ==================== Triangle Analysis / 三角形分析 ====================


def find_slender_triangles(vertices, triangles, angle_threshold_deg=15.0):
    """
    Find slender triangles with minimum angle below the threshold / 找出最小角低于阈值的狭长三角形.
    
    Args / 参数:
        vertices: (N, 3) numpy array of vertex positions / 顶点位置数组 (N, 3)
        triangles: (M, 3) numpy array of triangle indices / 三角形索引数组 (M, 3)
        angle_threshold_deg: Minimum angle threshold in degrees / 最小角度阈值（度）
    
    Returns / 返回值:
        mask: (M,) boolean array, True for slender triangles / 布尔数组，True 表示狭长三角形
    """
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    ab_len = np.sqrt(np.sum((v1 - v0) ** 2, axis=1))
    bc_len = np.sqrt(np.sum((v2 - v1) ** 2, axis=1))
    ca_len = np.sqrt(np.sum((v0 - v2) ** 2, axis=1))
    edges = np.stack([ab_len, bc_len, ca_len], axis=1)
    edges_sorted = np.sort(edges, axis=1)
    a, b, c = edges_sorted[:, 0], edges_sorted[:, 1], edges_sorted[:, 2]
    cos_threshold = np.cos(np.radians(angle_threshold_deg))
    cos_min_angle = (b**2 + c**2 - a**2) / (2 * b * c + 1e-8)
    return cos_min_angle > cos_threshold


# ==================== Edge Collapse / 边坍缩 ====================


@numba.njit
def _aggregate_vertices(inverse, vertices, features, sigma, n_new):
    """
    Single-pass aggregation: compute new vertex positions, features, sigma by averaging / 单次遍历聚合：通过平均计算新顶点位置、特征和不透明度.
    
    Replaces multiple np.bincount calls with one Numba kernel.
    用单个 Numba 内核替代多次 np.bincount 调用。
    """
    n_old = len(inverse)
    n_feat = features.shape[1] if features.size > 0 else 0
    has_sigma = sigma.size > 0

    new_vertices = np.zeros((n_new, 3), dtype=np.float32)
    counts = np.zeros(n_new, dtype=np.int32)
    if n_feat > 0:
        new_features = np.zeros((n_new, n_feat), dtype=np.float64)
    else:
        new_features = np.empty((0, 0), dtype=np.float64)
    if has_sigma:
        new_sigma = np.zeros(n_new, dtype=np.float64)
    else:
        new_sigma = np.empty(0, dtype=np.float64)

    for i in range(n_old):
        g = inverse[i]
        counts[g] += 1
        new_vertices[g, 0] += vertices[i, 0]
        new_vertices[g, 1] += vertices[i, 1]
        new_vertices[g, 2] += vertices[i, 2]
        for f in range(n_feat):
            new_features[g, f] += features[i, f]
        if has_sigma:
            new_sigma[g] += sigma[i]

    for g in range(n_new):
        c = max(counts[g], 1)
        inv = 1.0 / c
        new_vertices[g, 0] *= inv
        new_vertices[g, 1] *= inv
        new_vertices[g, 2] *= inv
        for f in range(n_feat):
            new_features[g, f] *= inv
        if has_sigma:
            new_sigma[g] *= inv

    return new_vertices, new_features.astype(np.float32), new_sigma.astype(np.float32), counts.astype(np.int32)


@numba.njit
def _union_find_collapse(a, b, n_verts):
    """
    Numba-accelerated union-find with path halving and full compression / Numba 加速的并查集，使用路径减半和完全压缩.
    
    Merges vertex pairs (a[i], b[i]) and returns the parent array
    where each element points to its component root.
    合并顶点对 (a[i], b[i]) 并返回父数组，其中每个元素指向其组件根。
    """
    parent = np.arange(n_verts, dtype=np.int32)

    # Union step with path halving / 使用路径减半的合并步骤
    for i in range(len(a)):
        x = a[i]
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        y = b[i]
        while parent[y] != y:
            parent[y] = parent[parent[y]]
            y = parent[y]
        if x == y:
            continue
        if x > y:
            x, y = y, x
        parent[y] = x

    # Full path compression to root / 完全路径压缩到根
    for i in range(n_verts):
        x = i
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        parent[i] = x

    return parent


def collapse_triangles(vertices, triangles, collapse_mask, features=None, sigma=None):
    """
    Collapse the shortest edge of each triangle marked True in collapse_mask / 坍缩 collapse_mask 中标记为 True 的每个三角形的最短边.
    
    Uses union-find to handle shared vertices correctly.
    使用并查集正确处理共享顶点。
    
    Args / 参数:
        vertices: (N, 3) vertex positions / 顶点位置 (N, 3)
        triangles: (M, 3) triangle indices / 三角形索引 (M, 3)
        collapse_mask: (M,) boolean mask / 布尔掩码 (M,)
        features: Optional vertex features / 可选的顶点特征
        sigma: Optional vertex opacity values / 可选的顶点不透明度值
    
    Returns / 返回值:
        (vertices, triangles, features, sigma) as numpy arrays / numpy 数组形式的 (vertices, triangles, features, sigma)
    """
    vertices = np.asarray(vertices, dtype=np.float32)
    triangles = np.asarray(triangles, dtype=np.int32)
    collapse_mask = np.asarray(collapse_mask, dtype=bool)

    if len(triangles) == 0:
        if features is not None:
            features = np.asarray(features)
        if sigma is not None:
            sigma = np.asarray(sigma)
        return vertices, triangles, features, sigma

    n_verts = len(vertices)

    n_collapse = collapse_mask.sum()
    if n_collapse == 0:
        if features is not None:
            features = np.asarray(features)
        if sigma is not None:
            sigma = np.asarray(sigma)
        return vertices, triangles, features, sigma

    # 向量化：一次找出所有待坍缩三角面的最短边
    # Vectorized: find shortest edge for all triangles to collapse in one pass
    collapse_tris = triangles[collapse_mask]
    cv0, cv1, cv2 = collapse_tris[:, 0], collapse_tris[:, 1], collapse_tris[:, 2]
    d01 = np.sum((vertices[cv0] - vertices[cv1]) ** 2, axis=1)
    d12 = np.sum((vertices[cv1] - vertices[cv2]) ** 2, axis=1)
    d20 = np.sum((vertices[cv2] - vertices[cv0]) ** 2, axis=1)
    edges = np.column_stack([d01, d12, d20])
    min_edge = np.argmin(edges, axis=1)

    a = np.where(min_edge == 0, cv0, np.where(min_edge == 1, cv1, cv2))
    b = np.where(min_edge == 0, cv1, np.where(min_edge == 1, cv2, cv0))

    # Numba-accelerated union-find / Numba 加速的并查集
    parent = _union_find_collapse(a, b, n_verts)

    unique_roots, inverse = np.unique(parent, return_inverse=True)
    n_new = len(unique_roots)
    old_to_new = inverse.astype(np.int32)

    # 更新三角形索引 / Update triangle indices
    new_triangles = old_to_new[triangles]

    # 准备 features/sigma 数组（默认空数组供 Numba kernel 使用）
    # Prepare features/sigma arrays (default empty arrays for Numba kernel)
    if features is not None:
        features = np.asarray(features, dtype=np.float32)
        assert features.ndim == 2, f"features must be 2D, got shape={features.shape}"
        assert len(features) == n_verts, \
            f"features length ({len(features)}) != n_verts ({n_verts})"
    else:
        features = np.empty((0, 0), dtype=np.float32)

    if sigma is not None:
        sigma = np.asarray(sigma, dtype=np.float32)
        assert sigma.ndim == 1, f"sigma must be 1D, got shape={sigma.shape}"
        assert len(sigma) == n_verts, \
            f"sigma length ({len(sigma)}) != n_verts ({n_verts})"
    else:
        sigma = np.empty(0, dtype=np.float32)

    # 单次 Numba 遍历完成所有聚合（替代多次 bincount）
    # Single Numba pass for all aggregation (replaces multiple bincount calls)
    new_vertices, new_features, new_sigma, _ = _aggregate_vertices(
        inverse, vertices, features, sigma, n_new)

    if features.shape[1] == 0:
        new_features = None
    if len(sigma) == 0:
        new_sigma = None

    # 删除退化三角形 / Remove degenerate triangles
    valid = (new_triangles[:, 0] != new_triangles[:, 1]) & \
            (new_triangles[:, 1] != new_triangles[:, 2]) & \
            (new_triangles[:, 0] != new_triangles[:, 2])
    new_triangles = new_triangles[valid]

    # 删除孤立顶点（不再被任何三角面引用，避免后续 Laplacian 平滑产生 NaN）
    # 使用 boolean mask 而非 np.unique，避免 O(n log n) 排序（对百万级三角面尤其重要）
    # Remove isolated vertices (no longer referenced by any triangle, avoiding NaN from Laplacian smoothing)
    # Use boolean mask instead of np.unique to avoid O(n log n) sorting (especially important for millions of triangles)
    used_mask = np.zeros(len(new_vertices), dtype=bool)
    used_mask[new_triangles.ravel()] = True
    if not used_mask.all():
        used = np.where(used_mask)[0]
        reindex = np.full(len(new_vertices), -1, dtype=np.int32)
        reindex[used] = np.arange(len(used), dtype=np.int32)
        new_vertices = new_vertices[used]
        new_triangles = reindex[new_triangles]
        if new_features is not None:
            new_features = new_features[used]
        if new_sigma is not None:
            new_sigma = new_sigma[used]

    return new_vertices, new_triangles, new_features, new_sigma


# ==================== Non-manifold Removal / 非流形移除 ====================


@numba.njit
def _remove_non_manifold_faces(vertices, triangles):
    """
    Numba-accelerated: find non-manifold edges (shared by >2 faces) and
    mark all but the 2 largest-area faces for removal.
    Returns a boolean keep_mask.
    
    Numba 加速：查找非流形边（被超过 2 个面共享）并标记除面积最大的 2 个面之外的所有面用于移除。
    返回布尔保留掩码。
    """
    n_tris = triangles.shape[0]

    edge_keys = np.empty(n_tris * 3, dtype=np.int64)
    face_indices = np.empty(n_tris * 3, dtype=np.int32)

    for i in range(n_tris):
        v0, v1, v2 = triangles[i, 0], triangles[i, 1], triangles[i, 2]
        e01 = np.int64(min(v0, v1)) << 32 | np.int64(max(v0, v1))
        e12 = np.int64(min(v1, v2)) << 32 | np.int64(max(v1, v2))
        e20 = np.int64(min(v2, v0)) << 32 | np.int64(max(v2, v0))
        edge_keys[i * 3] = e01
        edge_keys[i * 3 + 1] = e12
        edge_keys[i * 3 + 2] = e20
        face_indices[i * 3] = i
        face_indices[i * 3 + 1] = i
        face_indices[i * 3 + 2] = i

    sort_idx = np.argsort(edge_keys)
    edge_keys_sorted = edge_keys[sort_idx]
    face_indices_sorted = face_indices[sort_idx]

    areas = np.empty(n_tris, dtype=np.float64)
    for i in range(n_tris):
        v0, v1, v2 = triangles[i, 0], triangles[i, 1], triangles[i, 2]
        ab0 = vertices[v1, 0] - vertices[v0, 0]
        ab1 = vertices[v1, 1] - vertices[v0, 1]
        ab2 = vertices[v1, 2] - vertices[v0, 2]
        ac0 = vertices[v2, 0] - vertices[v0, 0]
        ac1 = vertices[v2, 1] - vertices[v0, 1]
        ac2 = vertices[v2, 2] - vertices[v0, 2]
        cx = ab1 * ac2 - ab2 * ac1
        cy = ab2 * ac0 - ab0 * ac2
        cz = ab0 * ac1 - ab1 * ac0
        areas[i] = 0.5 * np.sqrt(cx * cx + cy * cy + cz * cz)

    remove_mask = np.zeros(n_tris, dtype=np.bool_)

    i = 0
    total = len(edge_keys_sorted)
    while i < total:
        j = i + 1
        while j < total and edge_keys_sorted[j] == edge_keys_sorted[i]:
            j += 1
        count = j - i
        if count > 2:
            best1_idx = -1
            best2_idx = -1
            best1_area = -1.0
            best2_area = -1.0
            for k in range(i, j):
                fid = face_indices_sorted[k]
                a = areas[fid]
                if a > best1_area:
                    best2_area = best1_area
                    best2_idx = best1_idx
                    best1_area = a
                    best1_idx = k
                elif a > best2_area:
                    best2_area = a
                    best2_idx = k
            for k in range(i, j):
                if k != best1_idx and k != best2_idx:
                    remove_mask[face_indices_sorted[k]] = True
        i = j

    return ~remove_mask


def remove_non_manifold_faces(vertices, triangles):
    """
    Remove non-manifold faces: for each edge shared by >2 faces,
    keep only the 2 faces with largest area / 移除非流形面：对于被超过 2 个面共享的每条边，仅保留面积最大的 2 个面.
    
    Args / 参数:
        vertices: (N, 3) numpy array of float32 / 顶点数组 (N, 3)
        triangles: (M, 3) numpy array of int32 / 三角形数组 (M, 3)
    
    Returns / 返回值:
        triangles: filtered triangles array / 过滤后的三角形数组
    """
    vertices = np.asarray(vertices, dtype=np.float32)
    triangles = np.asarray(triangles, dtype=np.int32)

    if len(triangles) == 0:
        return triangles

    keep_mask = _remove_non_manifold_faces(vertices, triangles)
    n_removed = (~keep_mask).sum()

    if n_removed > 0:
        triangles = triangles[keep_mask]
        print(f"[mesh_utils] remove_non_manifold: {n_removed} faces removed "
              f"(non-manifold edges), remaining: {triangles.shape[0]} triangles")

    return triangles


# ==================== Non-manifold Vertex Splitting / 非流形顶点分裂 ====================


@numba.njit
def _split_non_manifold_vertices_kernel(triangles, n_verts):
    """Numba-accelerated core of split_non_manifold_vertices.

    Detects fan components per vertex via edge-union-find, then remaps every
    extra fan component to a duplicated vertex. Returns the remapped triangles
    and the source vertex of each duplicate (in split order).
    Numba 加速的非流形顶点分裂核心：通过边并查集检测每个顶点的扇区组件，并把每个
    额外扇区重映射到一个复制出来的顶点。返回重映射后的三角形和每个副本的来源顶点
    （按分裂顺序排列）。
    """
    n_tris = triangles.shape[0]

    # 构建 CSR 邻接表：顶点 -> 相邻三角面索引
    # ---- Build CSR adjacency: vertex -> incident triangle indices ----
    degree = np.zeros(n_verts, dtype=np.int32)
    for i in range(n_tris):
        degree[triangles[i, 0]] += 1
        degree[triangles[i, 1]] += 1
        degree[triangles[i, 2]] += 1

    offset = np.empty(n_verts + 1, dtype=np.int32)
    offset[0] = 0
    for i in range(n_verts):
        offset[i + 1] = offset[i] + degree[i]

    vert_to_tris = np.empty(offset[n_verts], dtype=np.int32)
    cursor = np.zeros(n_verts, dtype=np.int32)
    for ti in range(n_tris):
        v0 = triangles[ti, 0]
        v1 = triangles[ti, 1]
        v2 = triangles[ti, 2]
        vert_to_tris[offset[v0] + cursor[v0]] = ti
        cursor[v0] += 1
        vert_to_tris[offset[v1] + cursor[v1]] = ti
        cursor[v1] += 1
        vert_to_tris[offset[v2] + cursor[v2]] = ti
        cursor[v2] += 1

    # 临时工作数组按最大度数分配一次 / Allocate temp buffers once by max degree
    max_deg = 0
    for i in range(n_verts):
        if degree[i] > max_deg:
            max_deg = degree[i]

    # face_comp: 每个 (顶点 -> 入射面) 槽位所属的扇区组件 id
    face_comp = np.zeros(offset[n_verts], dtype=np.int32)
    n_extra = np.zeros(n_verts, dtype=np.int32)

    parent = np.empty(max_deg, dtype=np.int32)
    edge_key = np.empty(max_deg * 2, dtype=np.int64)
    edge_face = np.empty(max_deg * 2, dtype=np.int32)
    order = np.empty(max_deg * 2, dtype=np.int64)
    root_of = np.empty(max_deg, dtype=np.int32)
    comp_id = np.empty(max_deg, dtype=np.int32)

    for v in range(n_verts):
        deg = degree[v]
        if deg < 2:
            continue
        start = offset[v]

        for k in range(deg):
            parent[k] = k

        # 构建经过 v 的边（每个面最多两条），编码为 int64 key。
        # 跳过自环边 (v, v)，与纯 Python 实现中 `if ov != v` 语义一致，
        # 避免退化三角形（重复顶点索引）造成两个无关扇区被错误合并。
        # Build edges through v (at most two per face), encoded as int64 key.
        # Skip self-loop edges (v, v) to match `if ov != v` in the Python version,
        # preventing degenerate triangles (duplicate vertex indices) from wrongly
        # merging two unrelated fan components.
        ne = 0
        for k in range(deg):
            tri = vert_to_tris[start + k]
            v0 = triangles[tri, 0]
            v1 = triangles[tri, 1]
            v2 = triangles[tri, 2]
            if v0 == v:
                a = v1
                b = v2
            elif v1 == v:
                a = v0
                b = v2
            else:
                a = v0
                b = v1

            if a != v:
                lo = a if a < v else v
                hi = a if a > v else v
                edge_key[ne] = (np.int64(lo) << 32) | np.int64(hi)
                edge_face[ne] = k
                ne += 1

            if b != v:
                lo = b if b < v else v
                hi = b if b > v else v
                edge_key[ne] = (np.int64(lo) << 32) | np.int64(hi)
                edge_face[ne] = k
                ne += 1

        order[:ne] = np.argsort(edge_key[:ne])

        # 共享同一条边的面做 union / union faces sharing the same edge
        i = 0
        while i < ne:
            j = i + 1
            while j < ne and edge_key[order[j]] == edge_key[order[i]]:
                j += 1
            first = edge_face[order[i]]
            for t in range(i + 1, j):
                x = first
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                y = edge_face[order[t]]
                while parent[y] != y:
                    parent[y] = parent[parent[y]]
                    y = parent[y]
                if x != y:
                    parent[x] = y
            i = j

        # 计算每个 local face 的根与组件 id（组件按最小 local 索引排序）
        for k in range(deg):
            x = k
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            root_of[k] = x

        for r in range(deg):
            comp_id[r] = -1
        n_comp = 0
        for k in range(deg):
            r = root_of[k]
            if comp_id[r] == -1:
                comp_id[r] = n_comp
                n_comp += 1

        for k in range(deg):
            face_comp[start + k] = comp_id[root_of[k]]

        if n_comp > 1:
            n_extra[v] = n_comp - 1

    # ---- 计算新顶点起始 id 与副本来源 / compute duplicate start id and sources ----
    total_copies = 0
    for v in range(n_verts):
        total_copies += n_extra[v]

    new_v_start = np.empty(n_verts, dtype=np.int32)
    acc = n_verts
    for v in range(n_verts):
        new_v_start[v] = acc
        acc += n_extra[v]

    copy_src = np.empty(total_copies, dtype=np.int32)
    cc = 0
    for v in range(n_verts):
        for t in range(n_extra[v]):
            copy_src[cc] = v
            cc += 1

    # ---- remap：把额外扇区内的面重新指向副本顶点 / remap faces in extra fans ----
    new_triangles = triangles.copy()
    for v in range(n_verts):
        deg = degree[v]
        if deg < 2 or n_extra[v] == 0:
            continue
        start = offset[v]
        for k in range(deg):
            c = face_comp[start + k]
            if c > 0:
                new_v = new_v_start[v] + (c - 1)
                tri = vert_to_tris[start + k]
                for j in range(3):
                    if new_triangles[tri, j] == v:
                        new_triangles[tri, j] = new_v
                        break

    return new_triangles, copy_src


def split_non_manifold_vertices(vertices, triangles, features=None, sigma=None):
    """
    Split non-manifold vertices by duplicating them per fan component.
    按扇区分裂非流形顶点，每个扇区组件获得一个独立副本。

    A vertex is non-manifold if its incident faces form ≥2 disconnected fan
    components (two faces belong to the same fan iff they share an edge through
    the vertex). Each extra fan component gets a copy of the vertex at the same
    position, with the same features and sigma. No faces are added or removed.
    若一个顶点的入射面形成 ≥2 个不连通的扇区组件（两个面属于同一扇区当且仅当它们
    共享一条过该顶点的边），则为每个额外扇区复制一份该顶点，位置、特征、sigma 均
    不变。不增删任何面。

    Args / 参数:
        vertices: (N, 3) vertex positions / 顶点位置 (N, 3)
        triangles: (M, 3) triangle indices / 三角形索引 (M, 3)
        features: Optional (N, C) vertex features / 可选的顶点特征
        sigma: Optional (N,) vertex opacity / 可选的顶点不透明度

    Returns / 返回值:
        (new_vertices, new_triangles, new_features, new_sigma)
    """
    vertices = np.asarray(vertices, dtype=np.float32)
    triangles = np.asarray(triangles, dtype=np.int32)
    n_verts = len(vertices)
    n_tris = len(triangles)

    if n_tris == 0:
        if features is not None:
            features = np.asarray(features)
        if sigma is not None:
            sigma = np.asarray(sigma)
        return vertices, triangles, features, sigma

    new_triangles, copy_src = _split_non_manifold_vertices_kernel(triangles, n_verts)

    n_copies = len(copy_src)
    if n_copies == 0:
        if features is not None:
            features = np.asarray(features)
        if sigma is not None:
            sigma = np.asarray(sigma)
        return vertices, triangles, features, sigma

    # 创建副本并重映射三角面索引
    # ---- Create copies and remap triangles ----
    n_new = n_verts + n_copies

    new_vertices = np.empty((n_new, 3), dtype=np.float32)
    new_vertices[:n_verts] = vertices

    if features is not None:
        features = np.asarray(features, dtype=np.float32)
        new_features = np.empty((n_new, features.shape[1]), dtype=np.float32)
        new_features[:n_verts] = features
    else:
        new_features = None

    if sigma is not None:
        sigma = np.asarray(sigma, dtype=np.float32)
        new_sigma = np.empty(n_new, dtype=np.float32)
        new_sigma[:n_verts] = sigma
    else:
        new_sigma = None

    for copy_idx in range(n_copies):
        new_v = n_verts + copy_idx
        src_v = copy_src[copy_idx]
        new_vertices[new_v] = vertices[src_v]
        if new_features is not None:
            new_features[new_v] = features[src_v]
        if new_sigma is not None:
            new_sigma[new_v] = sigma[src_v]

    if n_copies > 0:
        print(f"[mesh_utils] split_non_manifold: {n_copies} vertices split "
              f"({n_copies} non-manifold vertices), "
              f"vertices: {n_verts} -> {n_new}")

    return new_vertices, new_triangles, new_features, new_sigma


# ==================== Smoothing / 平滑 ====================


def mesh_smooth(mesh, iterations=2, lambda_filter=0.3):
    """
    Apply Taubin smoothing to a mesh / 对网格应用 Taubin 平滑.
    
    Args / 参数:
        mesh: Open3D TriangleMesh / Open3D 三角网格
        iterations: Number of smoothing iterations / 平滑迭代次数
        lambda_filter: Filter strength / 滤波强度
    
    Returns / 返回值:
        Smoothed mesh / 平滑后的网格
    """
    mesh = mesh.filter_smooth_taubin(
        number_of_iterations=iterations,
        lambda_filter=lambda_filter,
        mu=-lambda_filter,
    )
    return mesh


def point_cloud_smooth_knn(xyz_np, k=15, k_normal=50, iterations=3, batch_size=100000,
                           disp_scale=1.0, clip_scale=1.0):
    """
    Bilateral KNN point cloud smoothing: project along normal direction to denoise / 双边 KNN 点云平滑：沿法线方向投影以去噪.
    
    Args / 参数:
        xyz_np: Point positions (N, 3) / 点位置 (N, 3)
        k: Number of neighbors for spatial weighting / 空间权重的邻居数
        k_normal: Number of neighbors for normal estimation / 法线估计的邻居数
        iterations: Number of smoothing iterations / 平滑迭代次数
        batch_size: Batch size for processing / 处理批次大小
        disp_scale: Displacement multiplier, increase to strengthen smoothing / 位移乘数，增大以增强平滑
        clip_scale: Max displacement multiplier / 最大位移乘数
    
    Returns / 返回值:
        Smoothed point positions / 平滑后的点位置
    """
    for _ in range(iterations):
        tree = KDTree(xyz_np)
        n = len(xyz_np)
        result = np.zeros_like(xyz_np, dtype=np.float64)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = xyz_np[start:end]

            _, indices_normal = tree.query(batch, k=k_normal)
            neighbors_normal = xyz_np[indices_normal]
            centered_normal = neighbors_normal - batch[:, None, :]
            cov = np.einsum('bki,bkj->bij', centered_normal, centered_normal)
            _, eigvecs = np.linalg.eigh(cov)
            normal = eigvecs[:, :, 0]

            _, indices = tree.query(batch, k=k)
            neighbors = xyz_np[indices]
            centered = neighbors - batch[:, None, :]

            dist_sq = np.sum(centered**2, axis=2)
            sigma_s = np.median(np.sqrt(dist_sq), axis=1, keepdims=True)
            w_s = np.exp(-dist_sq / (2 * sigma_s**2))

            proj = np.einsum('bki,bi->bk', centered, normal)
            sigma_n = 1.4826 * np.median(np.abs(proj), axis=1, keepdims=True) + 1e-12
            sigma_n = np.maximum(sigma_n, sigma_s * 0.3)
            w_n = np.exp(-proj**2 / (2 * sigma_n**2))
            w = w_s * w_n
            w_sum = w.sum(axis=1, keepdims=True)
            disp = (w * proj).sum(axis=1, keepdims=True) / w_sum
            disp = np.clip(disp, -clip_scale * sigma_s, clip_scale * sigma_s)

            result[start:end] = batch + disp_scale * disp * normal
        xyz_np = result.astype(np.float32)
    return xyz_np


# ==================== Normal Orientation / 法线定向 ====================


def orient_normals_by_cameras(xyz, normals, cam_centers):
    """
    Orient normals using camera positions: global direction + local consistency / 使用相机位置定向法线：全局方向 + 局部一致性.
    
    Args / 参数:
        xyz: Point positions (N, 3) / 点位置 (N, 3)
        normals: Normal vectors (N, 3) / 法线向量 (N, 3)
        cam_centers: Camera center positions (C, 3) / 相机中心位置 (C, 3)
    
    Returns / 返回值:
        Oriented normals (N, 3) / 定向后的法线 (N, 3)
    """
    points = xyz.astype(np.float64)
    normals = normals.astype(np.float64)
    cam_centers = cam_centers.astype(np.float64)

    # Global: normals should point toward nearest camera / 全局：法线应指向最近的相机
    d2 = ((points[:, None, :] - cam_centers[None]) ** 2).sum(-1)
    nearest = cam_centers[d2.argmin(axis=1)]
    dirs = nearest - points
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-8
    flip = (normals * dirs).sum(axis=1) < 0
    normals[flip] *= -1

    # Local consistency / 局部一致性
    tree = KDTree(points)
    _, indices = tree.query(points, k=16)
    neighbor_normals = normals[indices[:, 1:]]
    dot_products = (normals[:, None, :] * neighbor_normals).sum(axis=2)
    flip_local = dot_products.sum(axis=1) < 0
    normals[flip_local] *= -1

    return normals.astype(np.float32)


def unify_winding_order(vertices, triangles, cam_centers):
    """
    Flip triangles whose face normals point away from the majority of cameras / 翻转那些面法线指向远离大多数相机的三角形.
    
    For each triangle, computes the face normal and checks against all camera
    directions. If fewer than half of the cameras see the face normal as
    pointing toward them, the triangle winding order is flipped.
    对每个三角形，计算面法线并检查所有相机方向。如果少于一半的相机看到面法线指向它们，则翻转三角形缠绕顺序。

    Args / 参数:
        vertices: (N, 3) float32 numpy array / 顶点数组 (N, 3)
        triangles: (M, 3) int32 numpy array / 三角形数组 (M, 3)
        cam_centers: (C, 3) float32 numpy array / 相机中心数组 (C, 3)

    Returns / 返回值:
        triangles: (M, 3) int32 numpy array with unified winding order / 统一缠绕顺序的三角形数组 (M, 3)
    """
    v0 = vertices[triangles[:, 0]].astype(np.float64)
    v1 = vertices[triangles[:, 1]].astype(np.float64)
    v2 = vertices[triangles[:, 2]].astype(np.float64)

    face_normals = np.cross(v1 - v0, v2 - v0)
    centers = (v0 + v1 + v2) / 3.0

    cam_centers = cam_centers.astype(np.float64)
    to_cams = cam_centers[None, :, :] - centers[:, None, :]
    to_cams /= np.linalg.norm(to_cams, axis=-1, keepdims=True) + 1e-8

    dots = (face_normals[:, None, :] * to_cams).sum(axis=-1)
    vote = (dots > 0).sum(axis=1)
    flip = vote < (cam_centers.shape[0] / 2)

    triangles_out = triangles.copy()
    triangles_out[flip] = triangles_out[flip][:, [0, 2, 1]]
    n_flipped = flip.sum()
    if n_flipped > 0:
        print(f"[mesh_utils] unify_winding_order: {n_flipped}/{len(triangles)} triangles flipped")
    return triangles_out