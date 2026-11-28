module FiniteElementMethodFerriteGmshExt

using FiniteElementMethod: FiniteElementMethod, MeshDomain
using FerriteGmsh: FerriteGmsh

const gmsh = FerriteGmsh.gmsh

const GMSH_LOCK = ReentrantLock() # Gmsh has one process-wide session and current model

# Opens `copied` as a new model, checks the names of its boundary physical groups and converts that model; the
# errors name `file`. FerriteGmsh.togrid(copied) would open it a second time. A Gmsh session that the caller
# started stays as it was, with its current model, views and `Mesh.SaveAll`; a session started here is finalized,
# also when the conversion throws.
function _read_grid(copied, file)
    should_finalize = FerriteGmsh.Gmsh.initialize(; finalize_atexit = false)
    previous = gmsh.model.getCurrent()
    count(==(previous), gmsh.model.list()) > 1 && throw(
        ArgumentError("gmsh_domain: the name $(repr(previous)) of the current Gmsh model is not unique, and Gmsh selects models by name, so it might not be made current again; make a uniquely named model current first, e.g. with `gmsh.model.add`")
    )
    save_all = gmsh.option.getNumber("Mesh.SaveAll") # togrid sets it and does not restore it when it throws
    views = gmsh.view.getTags()
    view_names = [gmsh.view.option.getString(view, "Name") for view in views]
    try
        # Gmsh appends a data section of the file to the view of the same name, so the caller's are renamed meanwhile,
        # with the random path of the copy so that the file cannot hold that name
        foreach(view -> gmsh.view.option.setString(view, "Name", "$copied view $view"), views)
        gmsh.model.add("FiniteElementMethod gmsh_domain") # Gmsh.open loads into an empty current model, so the caller's is never reused
        gmsh.open(copied)
        facedim = Int(gmsh.model.getDimension()) - 1
        names = [gmsh.model.getPhysicalName(d, tag) for (d, tag) in gmsh.model.getPhysicalGroups(facedim)]
        isempty(names) && throw(
            ArgumentError("gmsh_domain: $(repr(file)) has no physical groups of boundary dimension to become boundary pieces; name them with `gmsh.model.addPhysicalGroup`")
        )
        (any(isempty, names) || !allunique(names)) && throw(
            ArgumentError("gmsh_domain: $(repr(file)) has boundary physical groups that are unnamed or share a name, and FerriteGmsh keys boundary pieces by name; every physical group must be named, in a .geo file `Physical Curve(\"name\") = {...}`")
        )
        return FerriteGmsh.togrid()
    finally
        gmsh.option.setNumber("Mesh.SaveAll", save_all)
        if should_finalize
            FerriteGmsh.Gmsh.finalize()
        else
            foreach(gmsh.view.remove, setdiff(gmsh.view.getTags(), views))
            foreach((view, name) -> gmsh.view.option.setString(view, "Name", name), views, view_names)
            gmsh.model.remove()
            gmsh.model.setCurrent(previous) # also "", the name of the default model
        end
    end
end

function FiniteElementMethod.gmsh_domain(path::AbstractString)
    file = String(path)
    isfile(file) || throw(ArgumentError("gmsh_domain: no such file $(repr(file))"))
    # Gmsh runs a file that it does not recognise as a mesh as a script, and after opening a file it does the same
    # with `<file>.opt`. So it gets a copy with no neighbours, and only if the content is MSH.
    return mktempdir() do dir
        copied = cp(file, joinpath(dir, "mesh.msh"); follow_symlinks = true)
        read(copied, ncodeunits("\$MeshFormat")) == codeunits("\$MeshFormat") ||
            throw(ArgumentError("gmsh_domain: $(repr(file)) is not a Gmsh MSH file, which starts with `\$MeshFormat`"))
        MeshDomain(lock(() -> _read_grid(copied, file), GMSH_LOCK))
    end
end

end # module
