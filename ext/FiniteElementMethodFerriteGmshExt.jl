module FiniteElementMethodFerriteGmshExt

using FiniteElementMethod: FiniteElementMethod, MeshDomain
using FerriteGmsh: FerriteGmsh

const gmsh = FerriteGmsh.gmsh
const Ferrite = FiniteElementMethod.Ferrite

const GMSH_LOCK = ReentrantLock() # Gmsh has one process-wide session and current model

# What `gmsh_domain` supports is what its tests import; the rest is refused rather than read wrongly.
const MSH_VERSIONS = ("2.2 0 8", "4.1 0 8") # ASCII
const MSH_SECTIONS = ("\$MeshFormat", "\$PhysicalNames", "\$Entities", "\$Nodes", "\$Elements", "\$NodeData")
# Gmsh element types: point; lines of 2 and 3 nodes; triangles of 3 and 6; quadrilaterals of 4 and 9; tetrahedra of
# 4 and 10; hexahedra of 8 and 27
const ELEMENT_TYPES = (15, 1, 8, 2, 9, 3, 10, 4, 11, 5, 12)

_unsupported(file, feature) = throw(ArgumentError("gmsh_domain: $(repr(file)) has $feature, which gmsh_domain does not support"))

# The format and sections of a file that Gmsh reads as MSH, before Gmsh does; a script has neither.
function _check_msh_text(path, file)
    open(path) do io
        startswith(readline(io), "\$MeshFormat") || return nothing
        version = readline(io)
        split(version) in split.(MSH_VERSIONS) || _unsupported(file, "the MSH format $(repr(version))")
        for line in eachline(io)
            startswith(line, '$') && !startswith(line, "\$End") && !(line in MSH_SECTIONS) && _unsupported(file, "the section $line")
        end
    end
    return nothing
end

# The current model, which also a script can have made; FerriteGmsh would leave out or misread what is refused here.
function _check_model(file, dim)
    gmsh.model.getNumberOfPartitions() == 0 || _unsupported(file, "mesh partitions")
    all(((d, tag),) -> gmsh.model.mesh.getPeriodic(d, [tag]) == [tag], gmsh.model.getEntities()) || _unsupported(file, "periodic links")
    for type in gmsh.model.mesh.getElementTypes()
        type in ELEMENT_TYPES || _unsupported(file, "elements of type $(gmsh.model.mesh.getElementProperties(type)[1])")
    end
    meshed(d, entity) = !isempty(first(gmsh.model.mesh.getElements(d, entity)))
    for (_, entity) in gmsh.model.getEntities(dim)
        meshed(dim, entity) || throw(
            ArgumentError("gmsh_domain: the entity of dimension $dim and tag $entity of $(repr(file)) has no mesh elements, so the domain would lack it; mesh the whole geometry (in a .geo script, `Mesh $dim;` after all of it is defined), and save all of it in a .msh file (every such entity in a physical group, or `Mesh.SaveAll`)")
        )
    end
    for (d, tag) in gmsh.model.getPhysicalGroups(), entity in gmsh.model.getEntitiesForPhysicalGroup(d, tag)
        meshed(d, entity) || throw(
            ArgumentError("gmsh_domain: the physical group $(repr(gmsh.model.getPhysicalName(d, tag))) in $(repr(file)) contains the entity of dimension $d and tag $entity, which has no mesh elements, so the group would cover less than it names; mesh and save every entity of the group")
        )
    end
    return nothing
end

# Lines and faces off the cells (a mesh of mixed dimension) would be left out, and a repeated cell counted twice.
function _check_cells(file, grid, dim)
    allunique(sort!(collect(cell.nodes)) for cell in grid.cells) ||
        _unsupported(file, "a cell listed twice (as an MSH 2.2 file does for an entity in two physical groups)")
    used = Set(n for cell in grid.cells for n in cell.nodes)
    for d in 1:(dim - 1)
        all(in(used), Iterators.flatten(last(gmsh.model.mesh.getElements(d)))) ||
            _unsupported(file, "elements of dimension $d off its $(dim)D cells (a mesh of mixed dimension)")
    end
    return nothing
end

# A cell set is keyed by the name of its physical group, or by the tag of an unnamed one (`FerriteGmsh.tocellsets`),
# so two groups with one key would be merged into one region.
function _check_cell_groups(file, dim)
    groups = [tag for (_, tag) in gmsh.model.getPhysicalGroups(dim)]
    keys = [(name = gmsh.model.getPhysicalName(dim, tag); isempty(name) ? string(tag) : name) for tag in groups]
    for key in unique(keys)
        tags = groups[keys .== key]
        length(tags) > 1 && throw(
            ArgumentError("gmsh_domain: the physical groups $(join(tags, " and ")) of dimension $dim in $(repr(file)) have the same cell set key $(repr(key)) (the name of a group, or the tag of an unnamed group), so their cells would be merged into one region; rename one")
        )
    end
    return nothing
end

# Each node is read in its first `dim` coordinates (`FerriteGmsh.tonodes`), which drops the others, so they must be
# equal at the nodes of all cells, or within the caller's `flatten_tol`. After `togrid`, node `i` of `grid` is the
# `i`-th node that Gmsh lists.
function _check_coordinates(file, grid, dim, flatten_tol)
    _, coords = gmsh.model.mesh.getNodes()
    for d in (dim + 1):3
        lo, hi = extrema(coords[3 * (n - 1) + d] for cell in grid.cells for n in cell.nodes)
        hi - lo <= flatten_tol || throw(
            ArgumentError("gmsh_domain: the $("xyz"[d]) coordinate of the cell nodes of the $(dim)D mesh in $(repr(file)) ranges from $lo to $hi, which reading its domain in the first $dim coordinates would drop; flatten the coordinates first (the same $("xyz"[d]) at every node), or pass a `flatten_tol` of at least that range to accept the distortion")
        )
    end
    return nothing
end

# Gmsh holds the elements of two orders in one entity, but `getElements`, which FerriteGmsh reads, lists those of one
# order only. `getBarycenters` has one for each element of a shape that Gmsh holds. Not `getElementsByType`: it
# overruns its buffer on such an entity.
function _check_listed_elements(file)
    for (dim, entity) in gmsh.model.getEntities()
        types, tags, _ = gmsh.model.mesh.getElements(dim, entity)
        for (type, listed) in zip(types, tags)
            held = length(gmsh.model.mesh.getBarycenters(type, entity, false, true)) ÷ 3
            held == length(listed) || throw(
                ArgumentError("gmsh_domain: Gmsh lists only $(length(listed)) of the $held elements of one shape in the entity of dimension $dim and tag $entity of $(repr(file)), as it does when their orders differ; give all elements of an entity the same order")
            )
        end
    end
    return nothing
end

# A facet or a boundary element with `n` corners by the role of each node, the same for every rotation and reflection:
# `nodes` are the corners in cyclic order, then the midside node after each corner, then the centre node (the order of
# Gmsh's elements and of Ferrite's facets).
_node_roles(nodes, n) = (length(nodes), get(nodes, 2n + 1, 0), Set((minmax(nodes[i], nodes[mod1(i + 1, n)]), get(nodes, n + i, 0)) for i in 1:n))

# The local nodes of each facet of a cell, in the order of Ferrite's `reference_facets`: the corners in cyclic order,
# the midside node after each corner, then the centre node. Not `Ferrite.dirichlet_facetdof_indices`, whose generated
# code can throw an `UndefVarError` on Julia 1.12.
_facet_nodes(::Union{Ferrite.Line, Ferrite.QuadraticLine}) = ((1,), (2,))
_facet_nodes(::Ferrite.Triangle) = ((1, 2), (2, 3), (3, 1))
_facet_nodes(::Ferrite.QuadraticTriangle) = ((1, 2, 4), (2, 3, 5), (3, 1, 6))
_facet_nodes(::Ferrite.Quadrilateral) = ((1, 2), (2, 3), (3, 4), (4, 1))
_facet_nodes(::Ferrite.QuadraticQuadrilateral) = ((1, 2, 5), (2, 3, 6), (3, 4, 7), (4, 1, 8))
_facet_nodes(::Ferrite.Tetrahedron) = ((1, 3, 2), (1, 2, 4), (2, 3, 4), (1, 4, 3))
_facet_nodes(::Ferrite.QuadraticTetrahedron) = ((1, 3, 2, 7, 6, 5), (1, 2, 4, 5, 9, 8), (2, 3, 4, 6, 10, 9), (1, 4, 3, 8, 10, 7))
_facet_nodes(::Ferrite.Hexahedron) = ((1, 4, 3, 2), (1, 2, 6, 5), (2, 3, 7, 6), (3, 4, 8, 7), (1, 5, 8, 4), (5, 6, 7, 8))
_facet_nodes(::Ferrite.QuadraticHexahedron) = (
    (1, 4, 3, 2, 12, 11, 10, 9, 21), (1, 2, 6, 5, 9, 18, 13, 17, 22), (2, 3, 7, 6, 10, 19, 14, 18, 23),
    (3, 4, 8, 7, 11, 20, 15, 19, 24), (1, 5, 8, 4, 17, 16, 20, 12, 25), (5, 6, 7, 8, 13, 14, 15, 16, 26),
)

# FerriteGmsh gives a boundary element every cell facet whose corners are among its nodes (the first one of a cell),
# and drops an element that has none, so a group could lose, move or straighten facets. After `togrid`, the node tags
# are the node ids of `grid`, so each element must have the nodes of a facet in their roles, and the facet set must be
# exactly those facets: a neighbouring cell of another order or shape can have a facet on some of the same nodes.
function _check_boundary_groups(file, grid, facedim)
    owners = Dict{Any, Vector{Ferrite.FacetIndex}}() # keyed by `_node_roles`
    for (c, cell) in enumerate(grid.cells)
        for (f, local_nodes) in enumerate(_facet_nodes(cell))
            roles = _node_roles([cell.nodes[i] for i in local_nodes], length(FiniteElementMethod._facet_corners(cell, f)))
            push!(get!(owners, roles, Ferrite.FacetIndex[]), Ferrite.FacetIndex(c, f))
        end
    end
    for (_, tag) in gmsh.model.getPhysicalGroups(facedim)
        name = gmsh.model.getPhysicalName(facedim, tag)
        total, unmatched, facets = 0, Vector{Int}[], Set{Ferrite.FacetIndex}()
        for entity in gmsh.model.getEntitiesForPhysicalGroup(facedim, tag)
            types, _, nodetags = gmsh.model.mesh.getElements(facedim, entity)
            for (type, tags) in zip(types, nodetags)
                _, _, _, numnodes, _, numcorners = gmsh.model.mesh.getElementProperties(type)
                for i in 1:numnodes:length(tags)
                    total += 1
                    nodes = Int.(tags[i:(i + numnodes - 1)])
                    roles = _node_roles(nodes, numcorners)
                    haskey(owners, roles) ? union!(facets, owners[roles]) : push!(unmatched, nodes)
                end
            end
        end
        isempty(unmatched) || throw(
            ArgumentError("gmsh_domain: $(length(unmatched)) of the $total elements of the physical group $(repr(name)) in $(repr(file)) are not facets of a cell (first: nodes $(join(first(unmatched), ", "))); a boundary element must have the nodes of a cell facet in the same roles (corners, the midside node of each edge, the centre), not other nodes at the same place")
        )
        issetequal(facets, grid.facetsets[name]) || throw(
            ArgumentError("gmsh_domain: FerriteGmsh gave the physical group $(repr(name)) in $(repr(file)) other cell facets than those with the nodes of its elements; neighbouring cells must have the same nodes on their common facet")
        )
    end
    return nothing
end

# Opens `opened` as a new model, checks its physical groups and converts that model; the errors name `file`.
# FerriteGmsh.togrid(opened) would open it a second time. A model without cells, from a script, is meshed first,
# as `togrid` does. A Gmsh session that the caller started stays as it was, with its current model, views,
# `Mesh.SaveAll` and `Mesh.FirstNodeTag`; a session started here, without the user's Gmsh option files, is
# finalized, also when the conversion throws.
function _read_grid(opened, file, flatten_tol)
    should_finalize = iszero(gmsh.isInitialized())
    should_finalize && gmsh.initialize(String[], false)
    previous = gmsh.model.getCurrent()
    count(==(previous), gmsh.model.list()) > 1 && throw(
        ArgumentError("gmsh_domain: the name $(repr(previous)) of the current Gmsh model is not unique, and Gmsh selects models by name, so it might not be made current again; make a uniquely named model current first, e.g. with `gmsh.model.add`")
    )
    models = gmsh.model.list()
    save_all = gmsh.option.getNumber("Mesh.SaveAll") # togrid sets it and does not restore it when it throws
    first_node_tag = gmsh.option.getNumber("Mesh.FirstNodeTag")
    views = gmsh.view.getTags()
    view_names = [gmsh.view.option.getString(view, "Name") for view in views]
    try
        # Gmsh appends a data section of the file to the view of the same name, so the caller's are renamed meanwhile,
        # with the random path of the copy so that the file cannot hold that name (an allowed script is trusted anyway)
        foreach(view -> gmsh.view.option.setString(view, "Name", "$opened view $view"), views)
        gmsh.model.add("FiniteElementMethod gmsh_domain") # Gmsh.open loads into an empty current model, so the caller's is never reused
        gmsh.open(opened)
        dim = Int(gmsh.model.getDimension())
        isempty(first(gmsh.model.mesh.getElements(dim))) && gmsh.model.mesh.generate(dim)
        _check_model(file, dim)
        facedim = dim - 1
        names = [gmsh.model.getPhysicalName(d, tag) for (d, tag) in gmsh.model.getPhysicalGroups(facedim)]
        isempty(names) && throw(
            ArgumentError("gmsh_domain: $(repr(file)) has no physical groups of boundary dimension to become boundary pieces; name them with `gmsh.model.addPhysicalGroup`")
        )
        (any(isempty, names) || !allunique(names)) && throw(
            ArgumentError("gmsh_domain: $(repr(file)) has boundary physical groups that are unnamed or share a name, and FerriteGmsh keys boundary pieces by name; every physical group must be named, in a .geo file `Physical Curve(\"name\") = {...}`")
        )
        _check_cell_groups(file, dim)
        _check_listed_elements(file)
        gmsh.option.setNumber("Mesh.FirstNodeTag", 1) # `togrid` renumbers from it and takes the node tags as indices
        grid = FerriteGmsh.togrid()
        _check_coordinates(file, grid, dim, flatten_tol)
        _check_boundary_groups(file, grid, facedim)
        _check_cells(file, grid, dim)
        return grid
    finally
        gmsh.option.setNumber("Mesh.SaveAll", save_all)
        gmsh.option.setNumber("Mesh.FirstNodeTag", first_node_tag)
        if should_finalize
            gmsh.finalize()
        else
            foreach(gmsh.view.remove, setdiff(gmsh.view.getTags(), views))
            foreach((view, name) -> gmsh.view.option.setString(view, "Name", name), views, view_names)
            # Gmsh adds a model at the end of the list and selects the last model of a name, so the models made here,
            # also by a script and with the name of one of the caller's, are removed from the end
            for name in reverse(gmsh.model.list()[(length(models) + 1):end])
                gmsh.model.setCurrent(name)
                gmsh.model.remove()
            end
            gmsh.model.setCurrent(previous) # also "", the name of the default model
        end
    end
end

function FiniteElementMethod.gmsh_domain(path::AbstractString; allow_scripts::Bool = false, flatten_tol::Real = 0.0)
    0 <= flatten_tol < Inf || throw(ArgumentError("gmsh_domain: flatten_tol = $flatten_tol must be finite and nonnegative"))
    file = String(path)
    isfile(file) || throw(ArgumentError("gmsh_domain: no such file $(repr(file))"))
    if allow_scripts
        _check_msh_text(file, file)
        return MeshDomain(lock(() -> _read_grid(file, file, flatten_tol), GMSH_LOCK))
    end
    # Gmsh runs a file that it does not recognise as a mesh as a script, whatever its name, and after opening a file
    # it does the same with `<file>.opt`. So it gets a copy with no neighbours, and only if the content is MSH.
    return mktempdir() do dir
        copied = cp(file, joinpath(dir, "mesh.msh"); follow_symlinks = true)
        read(copied, ncodeunits("\$MeshFormat")) == codeunits("\$MeshFormat") || throw(
            ArgumentError("gmsh_domain: $(repr(file)) is not a Gmsh MSH file, which starts with `\$MeshFormat`, and Gmsh would run it as a script; pass `allow_scripts = true` to run a trusted .geo file")
        )
        _check_msh_text(copied, file)
        MeshDomain(lock(() -> _read_grid(copied, file, flatten_tol), GMSH_LOCK))
    end
end

end # module
