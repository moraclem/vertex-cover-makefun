import os

BITS = [1 << i for i in range(40)]


def matching_size(adj, left_mask):
    # Maximum bipartite matching (Kuhn) from the left colour class;
    # by Koenig's theorem its size is the minimum cover of a
    # bipartite component.
    match_to = [-1] * 40
    seen = [0] * 40
    stamp = [0]
    left = []
    q = left_mask
    while q:
        b = q & -q
        u = b.bit_length() - 1
        q ^= b
        if adj[u]:
            left.append(u)
    left.sort(key=lambda u: adj[u].bit_count())
    nbrs = {}
    for u in left:
        lst = []
        nb = adj[u]
        while nb:
            b = nb & -nb
            lst.append(b.bit_length() - 1)
            nb ^= b
        nbrs[u] = lst

    def try_k(u):
        for v in nbrs[u]:
            if seen[v] == stamp[0]:
                continue
            seen[v] = stamp[0]
            if match_to[v] < 0 or try_k(match_to[v]):
                match_to[v] = u
                return True
        return False

    m = 0
    for u in left:
        stamp[0] += 1
        if try_k(u):
            m += 1
    return m


def alpha_bbmc(adj, comp):
    # Maximum independent set size of the induced subgraph on comp,
    # found as a maximum clique of the complement graph.  Branch and
    # bound: a greedy clique cover of the remaining vertices (a proper
    # colouring of the complement) bounds how many more can be taken.
    # On sparse components with uneven degrees, relabelling vertices
    # by decreasing degree makes the colouring pick low-degree
    # vertices first, which shrinks the search a lot there.
    verts0 = []
    degs = []
    p = comp
    while p:
        b = p & -p
        v = b.bit_length() - 1
        p ^= b
        verts0.append(v)
        degs.append((adj[v] & comp).bit_count())
    k0 = len(verts0)
    if k0 > 8 and max(degs) - min(degs) >= 3 and sum(degs) <= 10 * k0:
        order = sorted(range(k0), key=lambda i: -degs[i])
        pos = [0] * 40
        for new, oi in enumerate(order):
            pos[verts0[oi]] = new
        newadj = [0] * k0
        for new, oi in enumerate(order):
            m = 0
            nb = adj[verts0[oi]] & comp
            while nb:
                b = nb & -nb
                m |= BITS[pos[b.bit_length() - 1]]
                nb ^= b
            newadj[new] = m
        adj = newadj
        comp = (1 << k0) - 1
    cadj = [0] * 40
    p = comp
    while p:
        b = p & -p
        v = b.bit_length() - 1
        cadj[v] = comp & ~adj[v] & ~b
        p ^= b
    # Cheap greedy independent set as first incumbent.
    best = 0
    rest = comp
    while rest:
        v = rest.bit_length() - 1
        best += 1
        rest &= ~(adj[v] | BITS[v])
    best = [best]
    seen = {}

    def expand(cur, cand):
        prev = seen.get(cand, -1)
        if prev >= cur:
            return
        seen[cand] = cur
        # Colour-sort cand: classes are cliques of the original graph,
        # so at most one independent-set vertex comes from each class.
        verts = []
        colors = []
        va = verts.append
        ca = colors.append
        left = cand
        k = 0
        while left:
            k += 1
            avail = left
            while avail:
                v = avail.bit_length() - 1
                b = BITS[v]
                va(v)
                ca(k)
                left ^= b
                avail &= adj[v] & left
        if k == len(verts):
            # No edges left: everything remaining can be taken.
            if cur + k > best[0]:
                best[0] = cur + k
            return
        for i in range(len(verts) - 1, -1, -1):
            if cur + colors[i] <= best[0]:
                return
            v = verts[i]
            new = cand & cadj[v]
            if new:
                expand(cur + 1, new)
            elif cur + 1 > best[0]:
                best[0] = cur + 1
            cand ^= BITS[v]

    expand(0, comp)
    return best[0]


def cover_size(n, adj):
    if n == 0:
        return 0
    full = (1 << n) - 1
    tau = 0
    done = 0
    while done != full:
        # One connected component, found layer by layer.  An edge
        # inside a BFS layer means the component is not bipartite;
        # otherwise layer parity is a proper two-colouring.
        rest = full & ~done
        frontier = rest & -rest
        comp = 0
        left_mask = 0
        parity = 0
        bip = True
        while frontier:
            nb_all = 0
            f = frontier
            while f:
                b = f & -f
                v = b.bit_length() - 1
                f ^= b
                av = adj[v]
                if bip and av & frontier:
                    bip = False
                nb_all |= av
            comp |= frontier
            if parity == 0:
                left_mask |= frontier
            parity ^= 1
            frontier = nb_all & ~comp
        done |= comp
        if comp & (comp - 1) == 0:
            continue
        if bip:
            tau += matching_size(adj, left_mask)
        else:
            tau += comp.bit_count() - alpha_bbmc(adj, comp)
    return tau


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    t = nums[0]
    i = 1
    out = []
    bits = BITS
    for _ in range(t):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[i]
            v = nums[i + 1]
            i += 2
            adj[u] |= bits[v]
            adj[v] |= bits[u]
        out.append(str(cover_size(n, adj)))
    return ("\n".join(out) + "\n").encode()


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [x for x in os.listdir(in_dir) if x.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        result = solve(data)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as fh:
            fh.write(result)
    else:
        import sys
        sys.stdout.buffer.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
