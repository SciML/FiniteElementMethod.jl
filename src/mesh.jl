# Ferrite implementations of the PDEBase mesh-domain interface (spec §3.4, §6.1).

_meshdim(::Ferrite.Grid{dim}) where {dim} = dim

_facetset_names(grid::Ferrite.Grid) = sort!(Symbol.(collect(keys(grid.facetsets))))

_cellset_names(grid::Ferrite.Grid) = sort!(Symbol.(collect(keys(grid.cellsets))))

function _contains_point(grid::Ferrite.Grid{dim}, x) where {dim}
    length(x) == dim ||
        throw(DimensionMismatch("point has $(length(x)) coordinates but the mesh is $(dim)-dimensional"))
    all(isfinite, x) || return false
    point = [Ferrite.Vec{dim, Float64}(Tuple(x))]
    Ferrite.PointEvalHandler(grid, point; warn = false).cells[1] === nothing || return true
    # The default search only visits cells around the 3 nearest nodes, which misses points on graded
    # meshes; retry over every node, after a bounding-box test that settles most outside points.
    all(1:dim) do d
        lo, hi = extrema(node -> node.x[d], grid.nodes)
        lo <= x[d] <= hi
    end || return false
    handler = Ferrite.PointEvalHandler(grid, point; warn = false, search_nneighbors = Ferrite.getnnodes(grid))
    return handler.cells[1] !== nothing
end

# Ferrite's `generate_grid` face names, renamed to the PDEBase `BoundaryPiece` names of a box.
const _BOX_FACE_NAMES = Dict(
    1 => ("left" => "x1_lo", "right" => "x1_hi"),
    2 => ("bottom" => "bottom", "right" => "right", "top" => "top", "left" => "left"),
    3 => (
        "left" => "x1_lo", "right" => "x1_hi", "front" => "x2_lo",
        "back" => "x2_hi", "bottom" => "x3_lo", "top" => "x3_hi",
    ),
)

"""
    rectangle_grid(celltype, cells::NTuple{N, Int}; lo = zeros(N), hi = ones(N))

`Ferrite.generate_grid` on the box `[lo, hi]` (default the unit box, not Ferrite's `[-1, 1]^N`) with the
boundary facet sets named as DomainSets names the box faces: `"bottom"`, `"right"`, `"top"`, `"left"` in 2D
and `"x1_lo"`, `"x1_hi"`, `"x2_lo"`, … in every other dimension. No other facet sets are kept.
"""
function rectangle_grid(
        celltype, cells::NTuple{N, Int};
        lo = ntuple(Returns(0.0), N), hi = ntuple(Returns(1.0), N)
    ) where {N}
    grid = Ferrite.generate_grid(
        celltype, cells, Ferrite.Vec{N, Float64}(Tuple(lo)), Ferrite.Vec{N, Float64}(Tuple(hi))
    )
    named = Dict(new => grid.facetsets[old] for (old, new) in _BOX_FACE_NAMES[N])
    empty!(grid.facetsets)
    merge!(grid.facetsets, named)
    return grid
end

_facet_key(fi::Ferrite.FacetIndex) = (fi[1], fi[2])

"""
    check_facetsets(grid, names; disjoint = true)

Validate the facet sets that boundary conditions refer to (spec §4.6, §6.1): every name must be a facet set
of `grid`, no facet may lie in two of the named sets (unless `disjoint = false`), and a set containing
interior facets (shared by two cells) is an error, since a boundary piece lies on the boundary. Returns
`nothing`.
"""
function check_facetsets(grid::Ferrite.Grid, names; disjoint::Bool = true)
    available = _facetset_names(grid)
    used = unique(Symbol.(names))
    for name in used
        name in available || throw(
            ArgumentError(
                "unknown facet set $(repr(name)); the mesh has facet sets $(join(repr.(available), ", "))"
            )
        )
    end
    owner = Dict{Ferrite.FacetIndex, Symbol}()
    for name in used, fi in (disjoint ? Ferrite.getfacetset(grid, String(name)) : ())
        first_owner = get!(owner, fi, name)
        first_owner === name && continue
        shared = sort!(
            [f for f in Ferrite.getfacetset(grid, String(name)) if get(owner, f, name) === first_owner];
            by = _facet_key
        )
        throw(
            ArgumentError(
                "facet sets $(repr(first_owner)) and $(repr(name)) share $(length(shared)) facets " *
                    "(first: cell $(shared[1][1]), local facet $(shared[1][2])); boundary pieces must be disjoint"
            )
        )
    end
    (isempty(used) || _none_shared(grid, used)) && return nothing
    topology = Ferrite.ExclusiveTopology(grid)
    for name in used
        interior = sort!(
            [fi for fi in Ferrite.getfacetset(grid, String(name)) if !isempty(Ferrite.getneighborhood(topology, grid, fi))];
            by = _facet_key
        )
        isempty(interior) || throw(
            ArgumentError(
                "facet set $(repr(name)) is not on the boundary: it contains $(length(interior)) interior facets " *
                    "(shared by two cells; first: cell $(interior[1][1]), local facet $(interior[1][2]))"
            )
        )
    end
    return nothing
end

# Ferrite's own cell types whose facets have at most three corners, by the dimension of the mesh they fill.
const _ONE_PASS_CELLS = (
    (Ferrite.Line, Ferrite.QuadraticLine),
    (
        Ferrite.Triangle, Ferrite.QuadraticTriangle, Ferrite.Quadrilateral, Ferrite.QuadraticQuadrilateral,
        Ferrite.SerendipityQuadraticQuadrilateral,
    ),
    (Ferrite.Tetrahedron, Ferrite.QuadraticTetrahedron),
)

# Local vertex numbers of each local facet of a `celltype`, one of `_ONE_PASS_CELLS`, padded with 0 to three. Ferrite
# exports no accessor for them, so ask it which facets of a one-cell grid touch each vertex.
function _facet_vertices(celltype)
    interpolation = Ferrite.geometric_interpolation(celltype)
    nnodes = Ferrite.getnbasefunctions(interpolation)
    nvertices = Ferrite.getnbasefunctions(Ferrite.Lagrange{Ferrite.getrefshape(interpolation), 1}())
    cell = celltype(ntuple(identity, nnodes))
    grid = Ferrite.Grid([cell], [Ferrite.Node((Float64(i),)) for i in 1:nnodes])
    touching = map(1:nvertices) do v
        Ferrite.addfacetset!(grid, string(v), x -> x[1] == v; all = false)
        Ferrite.getfacetset(grid, string(v))
    end
    return map(1:Ferrite.nfacets(cell)) do f
        vertices = filter(v -> Ferrite.FacetIndex(1, f) in touching[v], 1:nvertices)
        ntuple(i -> get(vertices, i, 0), Val(3))
    end
end

# Sorted node ids of the corners `facet`, from `_facet_vertices`, of a cell with node ids `ids`, padded to three.
function _corner_key(ids, facet)
    a, b, c = map(i -> i == 0 ? typemax(Int) : ids[i], facet)
    a, b = minmax(a, b)
    b, c = minmax(b, c)
    a, b = minmax(a, b)
    return (a, b, c)
end

# The node ids of cell `c`.
_node_ids!(cache, c) = Ferrite.getnodes(Ferrite.reinit!(cache, c))

# Proves in one pass that no facet of the sets `names` is shared, so `ExclusiveTopology` is not needed; `false`
# leaves the answer, and any error, to it. Neighbouring facets of these cell types have equal corner keys, so a key
# counted once is unshared. A higher count decides nothing, e.g. for duplicated cells. In 2D `ExclusiveTopology` is
# cheap enough that the pass only pays off with at most one named facet for every two cells.
function _none_shared(grid::Ferrite.Grid{dim}, names) where {dim}
    # Before anything that asks a cell type for its metadata: other types need not define it.
    Ferrite.getcelltype(grid) in get(_ONE_PASS_CELLS, dim, ()) || return false
    cells = Ferrite.getcells(grid)
    # `ExclusiveTopology` throws on a grid without cells.
    isempty(cells) && return false
    dim == 2 && 2 * sum(name -> length(Ferrite.getfacetset(grid, String(name))), names) > length(cells) && return false
    facets = _facet_vertices(Ferrite.getcelltype(grid))
    cache = Ferrite.CellCache(grid)
    # Only the keys of the named facets are stored, not those of the whole mesh.
    count = Dict{NTuple{3, Int}, Int}()
    try
        for name in names, fi in Ferrite.getfacetset(grid, String(name))
            checkbounds(Bool, cells, fi[1]) && checkbounds(Bool, facets, fi[2]) || return false
            count[_corner_key(_node_ids!(cache, fi[1]), facets[fi[2]])] = 0
        end
        # Skips hashing most facets: a key starts with its lowest node.
        lowest = BitSet(first(key) for key in keys(count))
        for c in eachindex(cells)
            ids = _node_ids!(cache, c)
            for facet in facets
                key = _corner_key(ids, facet)
                first(key) in lowest && haskey(count, key) && (count[key] += 1)
            end
        end
    catch err
        # Refilling the cache reads the coordinates of the cell's nodes, so a node id outside the mesh ends here.
        err isa BoundsError || rethrow()
        return false
    end
    return all(==(1), values(count))
end

# Sorted corner-node ids of local facet `lf` of `cell`: the identity of a facet of a conforming mesh, whatever the
# cell order and orientation.
_facet_corners(cell, lf) = sort!([Ferrite.vertices(cell)[i] for i in Ferrite.reference_facets(cell)[lf]])

# Every facet of `grid`, keyed by its corner nodes: a boundary facet has one owner, an interior facet two.
function _facet_owners(grid::Ferrite.Grid)
    owners = Dict{Vector{Int}, Vector{Ferrite.FacetIndex}}()
    for (c, cell) in enumerate(Ferrite.getcells(grid)), lf in 1:Ferrite.nfacets(cell)
        push!(get!(owners, _facet_corners(cell, lf), Ferrite.FacetIndex[]), Ferrite.FacetIndex(c, lf))
    end
    return owners
end

_boundary_facets(grid::Ferrite.Grid) = Set(only(fs) for fs in values(_facet_owners(grid)) if length(fs) == 1)

# Map each node of `sub` to the parent node within `atol` of it (the nearest one), through a hash of `atol`-wide
# buckets, so that a point's candidates lie in the 3^dim buckets around its own.
function _match_nodes(grid::Ferrite.Grid{dim}, sub::Ferrite.Grid, atol) where {dim}
    # Relative to the parent's lowest corner, and clamped, so a translated mesh or a tiny `atol` cannot overflow `Int`.
    origin = ntuple(d -> minimum(n -> n.x[d], Ferrite.getnodes(grid)), dim)
    bucket(x) = ntuple(d -> floor(Int, clamp((x[d] - origin[d]) / atol, -1.0e15, 1.0e15)), dim)
    buckets = Dict{NTuple{dim, Int}, Vector{Int}}()
    for (i, node) in enumerate(Ferrite.getnodes(grid))
        push!(get!(buckets, bucket(node.x), Int[]), i)
    end
    offsets = Iterators.product(ntuple(Returns(-1:1), dim)...)
    return map(Ferrite.getnodes(sub)) do node
        b = bucket(node.x)
        best, bestdist = 0, Inf
        for off in offsets, i in get(buckets, b .+ off, ())
            dist = norm(Ferrite.get_node_coordinate(grid, i) - node.x)
            dist <= atol && dist < bestdist && ((best, bestdist) = (i, dist))
        end
        best
    end
end

function _submesh_facets(grid::Ferrite.Grid{dim}, name, sub::Ferrite.Grid, atol, owners) where {dim}
    _meshdim(sub) == dim || throw(
        ArgumentError(
            "boundary piece $(repr(name)): the submesh has $(_meshdim(sub))-dimensional coordinates but the parent mesh " *
                "has $(dim)-dimensional ones; give the submesh its nodes in the coordinates of the parent"
        )
    )
    cells = Ferrite.getcells(sub)
    isempty(cells) && throw(ArgumentError("boundary piece $(repr(name)): the submesh has no cells"))
    all(c -> Ferrite.getrefdim(c) == dim - 1, cells) || throw(
        ArgumentError(
            "boundary piece $(repr(name)): the cells of the submesh must have dimension $(dim - 1), the facets of the " *
                "$(dim)-dimensional parent mesh"
        )
    )
    atol = something(atol, 1.0e-8 * max(1.0, maximum(d -> maximum(n -> n.x[d], Ferrite.getnodes(grid)) - minimum(n -> n.x[d], Ferrite.getnodes(grid)), 1:dim)))
    parent = _match_nodes(grid, sub, atol)
    unmatched = findall(iszero, parent)
    isempty(unmatched) || throw(
        ArgumentError(
            "boundary piece $(repr(name)): $(length(unmatched)) of $(length(parent)) submesh nodes are not within " *
                "atol = $atol of a node of the parent mesh (first: submesh node $(unmatched[1]) at " *
                "$(Tuple(Ferrite.get_node_coordinate(sub, unmatched[1]))))"
        )
    )
    facets = valtype(grid.facetsets)()
    missing_cells, interior_cells = Int[], Int[]
    for (k, cell) in enumerate(cells)
        found = get(owners, sort!([parent[i] for i in Ferrite.vertices(cell)]), nothing)
        found === nothing && (push!(missing_cells, k); continue)
        length(found) == 1 || (push!(interior_cells, k); continue)
        push!(facets, only(found))
    end
    centre(k) = Tuple(sum(Ferrite.get_node_coordinate(sub, i) for i in Ferrite.vertices(cells[k])) / length(Ferrite.vertices(cells[k])))
    isempty(missing_cells) || throw(
        ArgumentError(
            "boundary piece $(repr(name)): $(length(missing_cells)) of $(length(cells)) submesh cells match no facet of " *
                "the parent mesh, whose corner nodes they share (first: submesh cell $(missing_cells[1]) centred at " *
                "$(centre(missing_cells[1])))"
        )
    )
    isempty(interior_cells) || throw(
        ArgumentError(
            "boundary piece $(repr(name)): $(length(interior_cells)) of $(length(cells)) submesh cells match an interior " *
                "facet of the parent mesh (shared by two cells), not a boundary facet (first: submesh cell " *
                "$(interior_cells[1]) centred at $(centre(interior_cells[1])))"
        )
    )
    return facets
end

"""
    ferrite_grid(mesh)

The `Ferrite.Grid` of `mesh`, a mesh from another Julia meshing package, for `MeshDomain` and
[`add_boundary_pieces!`](@ref). A package is supported by an extension that loads with it:

  - Meshes.jl (`using Meshes`): a mesh in Cartesian coordinates whose elements are segments, triangles,
    quadrangles, tetrahedra or hexahedra. The nodes are the vertices of the mesh in its length unit, without
    the unit. A cell with the other orientation, such as a clockwise triangle in 2D, has its nodes reordered,
    since Ferrite needs cells with a positive Jacobian.

A `Ferrite.Grid` is returned as it is.
"""
ferrite_grid(grid::Ferrite.Grid) = grid
function ferrite_grid(mesh)
    throw(ArgumentError("ferrite_grid converts a Ferrite.Grid, or a Meshes.jl mesh after `using Meshes`; got a $(nameof(typeof(mesh)))"))
end

"""
    gmsh_domain(path; allow_scripts = false, flatten_tol = 0.0)

The `MeshDomain` of the Gmsh mesh file `path` (a `.msh` file), read with FerriteGmsh.jl, which must be loaded
(`using FerriteGmsh`). It is `MeshDomain(FerriteGmsh.togrid(path))`: physical groups of dimension `dim - 1`
become facet sets (`boundarypiece(Ω, :inlet)`), and cell sets are keyed by group name, or the tag of an unnamed
group. A group used for an exterior boundary condition must contain only exterior facets.

Only this is supported; anything else is an `ArgumentError`:

  - ASCII MSH 2.2 or 4.1, sections `MeshFormat`, `PhysicalNames`, `Entities`, `Nodes`, `Elements`, `NodeData`.
  - Points, lines (2 or 3 nodes), triangles (3, 6), quadrilaterals (4, 9), tetrahedra (4, 10), hexahedra (8, 27),
    one order per shape in an entity. No partitions or periodic links.
  - Every cell entity and every entity of a physical group meshed, no cell twice, lines and faces on cell nodes.
  - Named, distinct boundary groups, at least one; distinct cell set keys.
  - Each boundary element has the nodes of one cell facet in the same roles (corners in cyclic order, either way
    round, edge midside nodes, centre node), and FerriteGmsh gives its group only such facets.
  - Each dropped coordinate (`z` in 2D, `y` and `z` in 1D) is `==` at all cell nodes. `flatten_tol` (finite,
    nonnegative) instead accepts `max - min <= flatten_tol` and drops it, whatever that does to the shape.

Gmsh runs a file that it does not recognise as a mesh as a script, whatever its name, and a `.geo` script can
run shell commands (`SystemCall`); after opening a file it also runs the option file `path.opt` next to it. So
by default only a file that starts with `\$MeshFormat` is read, from a temporary copy with no option file
next to it; anything else is an `ArgumentError`. With `allow_scripts = true` Gmsh opens `path` itself: a
`.geo` file is run and meshed and `path.opt` is applied, with the rights of the Julia process, so pass it only
for files you trust. A Gmsh session started by `gmsh_domain` does not read your Gmsh option files
(`~/.gmshrc`, `~/.gmsh-options`), which Gmsh also runs as scripts; a session you started has read them as
you started it. An MSH file is still parsed by Gmsh's C++ reader, so read untrusted input with that in mind.
A malformed mesh may raise a Gmsh error. After a load error, a caller-owned Gmsh session may need to be restarted
before it can open another file.

Gmsh has one session per process. Calls of `gmsh_domain` from several tasks take turns; your own calls into Gmsh
from other tasks must not run at the same time. In a session of yours the current model stays current; since Gmsh
selects models by name, an `ArgumentError` is thrown if another model has the name of the current one.
"""
function gmsh_domain(path; allow_scripts = false, flatten_tol = 0.0)
    throw(ArgumentError("gmsh_domain needs FerriteGmsh.jl; run `using FerriteGmsh` first"))
end

"""
    add_boundary_pieces!(grid, name => submesh, ...; atol = nothing)
    add_boundary_pieces!(grid, pieces::AbstractDict; atol = nothing)

Add a boundary piece to the `Ferrite.Grid` `grid` for each pair `name => submesh`: a facet set called `name`
holding the facets of `grid` that the cells of `submesh` coincide with. `submesh` is a `Ferrite.Grid` of one
dimension less than `grid`, in the coordinates of `grid`: the boundary mesh that Gmsh gives for a physical
group, or any grid whose cells are facets of `grid`. It may also be a mesh that [`ferrite_grid`](@ref)
converts, such as a Meshes.jl mesh. Afterwards `boundarypiece(MeshDomain(grid), name)` is the piece, exactly
as for any other facet set; `grid` is modified, as by `Ferrite.addfacetset!`, and returns.

A submesh cell is matched to a facet of `grid` through the nodes: each node of the submesh is the node of `grid`
within `atol > 0` of it (by coordinates, since the two grids number their nodes independently; the default `atol`
is `1e-8` times the larger of `1` and the largest extent of `grid`), and the cell is the facet whose corner
nodes are those of the cell. Nothing is added, for any of the pieces, if a node has no node of `grid` within
`atol`, a cell matches no facet of `grid`, a cell matches an interior facet (shared by two cells) or `name` is
already a facet set of `grid`; each is an `ArgumentError` that says which.
"""
function add_boundary_pieces!(grid::Ferrite.Grid, pieces::Pair...; atol = nothing)
    atol === nothing || atol > 0 || throw(ArgumentError("atol must be positive, got $atol"))
    names = [String(first(p)) for p in pieces]
    allunique(names) || throw(ArgumentError("boundary piece names must be unique; got $(Symbol.(names))"))
    for name in names
        haskey(grid.facetsets, name) &&
            throw(ArgumentError("the mesh already has a facet set $(repr(Symbol(name))); pick another name for the boundary piece"))
    end
    owners = _facet_owners(grid)
    sets = [_submesh_facets(grid, Symbol(n), ferrite_grid(last(p)), atol, owners) for (n, p) in zip(names, pieces)]
    foreach((n, s) -> Ferrite.addfacetset!(grid, n, s), names, sets)
    return grid
end
add_boundary_pieces!(grid::Ferrite.Grid, pieces::AbstractDict; kwargs...) = add_boundary_pieces!(grid, pieces...; kwargs...)
