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

# Each node is read in its first `dim` coordinates (`FerriteGmsh.tonodes`), which projects a mesh whose other
# coordinates vary. Each cell is judged on its own, so that neither moving the mesh nor a distant cell can hide a
# tilt: a spread of a few ulps of its values is rounding (an MSH file has 16 digits), allowed only where it is
# negligible against the cell's extent in its first `dim` coordinates. After `togrid`, node `i` of `grid` is the
# `i`-th node that Gmsh lists.
function _check_coordinates(file, grid, dim)
    _, coords = gmsh.model.mesh.getNodes()
    xyz = reshape(coords, 3, :)
    for (c, cell) in enumerate(grid.cells)
        x = xyz[:, collect(cell.nodes)]
        extent = maximum(d -> ((lo, hi) = extrema(view(x, d, :)); hi - lo), 1:dim)
        for d in (dim + 1):3
            lo, hi = extrema(view(x, d, :))
            rounding = 4 * eps(max(abs(lo), abs(hi), extent))
            (hi == lo || (hi - lo <= rounding && rounding <= sqrt(eps()) * extent)) || throw(
                ArgumentError("gmsh_domain: cell $c of the $(dim)D mesh in $(repr(file)) has nodes with $("xyz"[d]) coordinate from $lo to $hi, but its domain is read in the first $dim coordinates, which would distort it; a $(dim)D mesh must have constant $(join(collect("xyz")[(dim + 1):3], " and ")) coordinates")
            )
        end
    end
    return nothing
end

# FerriteGmsh gives a boundary element the first cell facet whose corners are among all of its nodes, and drops one
# that has none, so a group could lose or move facets. After `togrid`, the node tags are the node ids of `grid`, so
# each element must be a facet by its corner nodes, and the facet set must be exactly those facets.
function _check_boundary_groups(file, grid, facedim)
    owners = FiniteElementMethod._facet_owners(grid)
    for (_, tag) in gmsh.model.getPhysicalGroups(facedim)
        name = gmsh.model.getPhysicalName(facedim, tag)
        total, unmatched, facets = 0, Vector{Int}[], Set{FiniteElementMethod.Ferrite.FacetIndex}()
        for entity in gmsh.model.getEntitiesForPhysicalGroup(facedim, tag)
            types, _, nodetags = gmsh.model.mesh.getElements(facedim, entity)
            for (type, tags) in zip(types, nodetags)
                _, _, _, numnodes, _, numcorners = gmsh.model.mesh.getElementProperties(type)
                for i in 1:numnodes:length(tags)
                    total += 1
                    corners = sort!(Int.(tags[i:(i + numcorners - 1)]))
                    haskey(owners, corners) ? union!(facets, owners[corners]) : push!(unmatched, corners)
                end
            end
        end
        isempty(unmatched) || throw(
            ArgumentError("gmsh_domain: $(length(unmatched)) of the $total elements of the physical group $(repr(name)) in $(repr(file)) are not facets of a cell (first: nodes $(join(first(unmatched), ", "))); a boundary element must have the corner nodes of a cell facet, not other nodes at the same place")
        )
        issetequal(facets, grid.facetsets[name]) || throw(
            ArgumentError("gmsh_domain: FerriteGmsh gave the physical group $(repr(name)) in $(repr(file)) other cell facets than those with the corner nodes of its elements; a boundary element must have the order of the cells, with its nodes in Gmsh's order")
        )
    end
    return nothing
end

# Opens `opened` as a new model, checks its physical groups and converts that model; the errors name `file`.
# FerriteGmsh.togrid(opened) would open it a second time. A model without cells, from a script, is meshed first,
# as `togrid` does. A Gmsh session that the caller started stays as it was, with its current model, views and
# `Mesh.SaveAll`; a session started here, without the user's Gmsh option files, is finalized, also when the
# conversion throws.
function _read_grid(opened, file)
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
        facedim = dim - 1
        names = [gmsh.model.getPhysicalName(d, tag) for (d, tag) in gmsh.model.getPhysicalGroups(facedim)]
        isempty(names) && throw(
            ArgumentError("gmsh_domain: $(repr(file)) has no physical groups of boundary dimension to become boundary pieces; name them with `gmsh.model.addPhysicalGroup`")
        )
        (any(isempty, names) || !allunique(names)) && throw(
            ArgumentError("gmsh_domain: $(repr(file)) has boundary physical groups that are unnamed or share a name, and FerriteGmsh keys boundary pieces by name; every physical group must be named, in a .geo file `Physical Curve(\"name\") = {...}`")
        )
        _check_cell_groups(file, dim)
        grid = FerriteGmsh.togrid()
        _check_coordinates(file, grid, dim)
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

function FiniteElementMethod.gmsh_domain(path::AbstractString; allow_scripts::Bool = false)
    file = String(path)
    isfile(file) || throw(ArgumentError("gmsh_domain: no such file $(repr(file))"))
    allow_scripts && return MeshDomain(lock(() -> _read_grid(file, file), GMSH_LOCK))
    # Gmsh runs a file that it does not recognise as a mesh as a script, whatever its name, and after opening a file
    # it does the same with `<file>.opt`. So it gets a copy with no neighbours, and only if the content is MSH.
    return mktempdir() do dir
        copied = cp(file, joinpath(dir, "mesh.msh"); follow_symlinks = true)
        read(copied, ncodeunits("\$MeshFormat")) == codeunits("\$MeshFormat") || throw(
            ArgumentError("gmsh_domain: $(repr(file)) is not a Gmsh MSH file, which starts with `\$MeshFormat`, and Gmsh would run it as a script; pass `allow_scripts = true` to run a trusted .geo file")
        )
        MeshDomain(lock(() -> _read_grid(copied, file), GMSH_LOCK))
    end
end

end # module
