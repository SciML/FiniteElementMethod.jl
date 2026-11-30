module FiniteElementMethodFerriteGmshExt

using FiniteElementMethod: FiniteElementMethod, MeshDomain
using FerriteGmsh: FerriteGmsh

const gmsh = FerriteGmsh.gmsh

const GMSH_LOCK = ReentrantLock() # Gmsh has one process-wide session and current model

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

# FerriteGmsh gives a boundary element every cell facet whose corners are among its nodes (the first one of a cell),
# and drops an element that has none, so a group could lose, move or straighten facets. After `togrid`, the node tags
# are the node ids of `grid`, so each element must have the nodes of a facet in their roles, and the facet set must be
# exactly those facets: a neighbouring cell of another order or shape can have a facet on some of the same nodes.
function _check_boundary_groups(file, grid, facedim)
    Ferrite = FiniteElementMethod.Ferrite
    owners = Dict{Any, Vector{Ferrite.FacetIndex}}() # keyed by `_node_roles`
    for (c, cell) in enumerate(grid.cells)
        for (f, local_nodes) in enumerate(Ferrite.dirichlet_facetdof_indices(Ferrite.geometric_interpolation(typeof(cell))))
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
# as `togrid` does. A Gmsh session that the caller started stays as it was, with its current model, views and
# `Mesh.SaveAll`; a session started here, without the user's Gmsh option files, is finalized, also when the
# conversion throws.
function _read_grid(opened, file, flatten_tol)
    should_finalize = iszero(gmsh.isInitialized())
    should_finalize && gmsh.initialize(String[], false)
    previous = gmsh.model.getCurrent()
    count(==(previous), gmsh.model.list()) > 1 && throw(
        ArgumentError("gmsh_domain: the name $(repr(previous)) of the current Gmsh model is not unique, and Gmsh selects models by name, so it might not be made current again; make a uniquely named model current first, e.g. with `gmsh.model.add`")
    )
    models = gmsh.model.list()
    save_all = gmsh.option.getNumber("Mesh.SaveAll") # togrid sets it and does not restore it when it throws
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
        for (_, entity) in gmsh.model.getEntities(dim)
            isempty(first(gmsh.model.mesh.getElements(dim, entity))) && throw(
                ArgumentError("gmsh_domain: the entity of dimension $dim and tag $entity of $(repr(file)) has no mesh elements, so the domain would lack it; mesh the whole geometry (in a .geo script, `Mesh $dim;` after all of it is defined), and save all of it in a .msh file (every such entity in a physical group, or `Mesh.SaveAll`)")
            )
        end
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
        grid = FerriteGmsh.togrid()
        _check_coordinates(file, grid, dim, flatten_tol)
        _check_boundary_groups(file, grid, facedim)
        return grid
    finally
        gmsh.option.setNumber("Mesh.SaveAll", save_all)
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
    allow_scripts && return MeshDomain(lock(() -> _read_grid(file, file, flatten_tol), GMSH_LOCK))
    # Gmsh runs a file that it does not recognise as a mesh as a script, whatever its name, and after opening a file
    # it does the same with `<file>.opt`. So it gets a copy with no neighbours, and only if the content is MSH.
    return mktempdir() do dir
        copied = cp(file, joinpath(dir, "mesh.msh"); follow_symlinks = true)
        read(copied, ncodeunits("\$MeshFormat")) == codeunits("\$MeshFormat") || throw(
            ArgumentError("gmsh_domain: $(repr(file)) is not a Gmsh MSH file, which starts with `\$MeshFormat`, and Gmsh would run it as a script; pass `allow_scripts = true` to run a trusted .geo file")
        )
        MeshDomain(lock(() -> _read_grid(copied, file, flatten_tol), GMSH_LOCK))
    end
end

end # module
