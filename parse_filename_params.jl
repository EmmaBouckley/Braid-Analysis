# parse_filename_params.jl

"""
    parse_filename_params(filename::String) -> Dict{Symbol, Any}

Parses key=value fields from the given filename and returns a dictionary mapping symbols to values.
Values are automatically parsed as Float64 or Int depending on format.
"""
function parse_filename_params(filename::String)
    pattern = r"_([A-Za-z][A-Za-z0-9]*)=([^_/]+)"  # Match _Key=Value
    matches = eachmatch(pattern, filename)

    params = Dict{Symbol, Any}()
    for m in matches
        name = Symbol(m.captures[1])
        strval = m.captures[2]
        val = occursin(r"[.eE]", strval) ? parse(Float64, strval) : parse(Int, strval)
        params[name] = val
    end

    return params
end
