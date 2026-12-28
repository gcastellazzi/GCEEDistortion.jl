# Command-line options shared by the two spherical-cavity drivers.

"""Value of `--name v` or `--name=v` in `args`, or `default`."""
function cli_option(args, name::AbstractString, default::AbstractString)
    i = findfirst(==("--" * name), args)
    i !== nothing && i < length(args) && return args[i + 1]
    j = findfirst(a -> startswith(a, "--$name="), args)
    j !== nothing && return split(args[j], "="; limit=2)[2]
    return default
end

"""Element space asked for on the command line, `:H8` by default."""
function cli_space(args)
    s = Symbol(uppercase(cli_option(args, "space", "H8")))
    s in CAVITY_SPACES || error("--space must be one of $CAVITY_SPACES, got :$s")
    return s
end

cli_ints(args, name, default) =
    Tuple(parse(Int, strip(t)) for t in split(cli_option(args, name, default), ","))
cli_floats(args, name, default) =
    Tuple(parse(Float64, strip(t)) for t in split(cli_option(args, name, default), ","))
cli_symbols(args, name, default) =
    Tuple(Symbol(strip(t)) for t in split(cli_option(args, name, default), ","))

"""Lower-case tag of a space, used in the data file names."""
space_tag(space::Symbol) = lowercase(String(space))
