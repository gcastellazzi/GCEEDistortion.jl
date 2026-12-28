# The colours of the article, used by every figure of this repository.
#
# Lines: the Gram red, the TMOP blue, the geometric green and a neutral grey.
# Fields: `FIELD_CMAP` is the sequential map used for every coloured mesh in
# the article.

using Plots

const C_GCEE    = RGB(0.659, 0.216, 0.173)   # #a8372c
const C_TMOP    = RGB(0.141, 0.384, 0.545)   # #24628b
const C_THIRD   = RGB(0.220, 0.525, 0.357)   # #38865b
const C_ACCENT  = RGB(0.720, 0.450, 0.160)   # #b87329
const C_NEUTRAL = RGB(0.267, 0.267, 0.267)   # #444444

"""Sequential colormap for coloured meshes, as in the article."""
const FIELD_CMAP = :YlOrRd

"""Plot defaults of the figures."""
function paper_defaults()
    gr()
    default(;
        guidefontsize = 10,
        tickfontsize = 8,
        legendfontsize = 8,
        titlefontsize = 10,
        linewidth = 1.4,
        grid = false,
        framestyle = :box,
    )
    return nothing
end
