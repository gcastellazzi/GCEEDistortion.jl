# Prints the obstruction table, the transition table, the interference locus and the offset
# formulas from the Julia algebra:  julia --project=. scripts/verify_algebra.jl
using GCEEDistortion
const GA = GCEEDistortion
h = variable(:h)
show_obs(ch, sp, fam; maxo=4) = begin
    r = obstruction_hierarchy(ch, sp, fam; max_order=maxo)
    println(rpad(ch,4), " ", rpad(sp.name,10), " ", rpad(fam.name,12), " ",
      isempty(r) ? "none" : join(["O($(k)): " * join(["$(a)=>$(b)" for (a,b) in o], "; ") for (k,o) in r[1:1]], " | "))
end
println("--- Table obstruction")
for (c,s,f) in (("y2",S8,CURVED_S8),("y2",Q9,CURVED_Q9),("xy",S8,TANGENTIAL),("x2",Q4,HOURGLASS),("xy",S8,CURVED_S8),("x2",S8,TANGENTIAL),("xy",Q4,HOURGLASS))
    show_obs(c,s,f)
    println("     G[2] = ", gram_entry(c,c,s,f;order=2))
end
println("--- Transition table")
for s in (Q4,T5_S,T6_SE,T6_SN,T7_SNE,S8), c in QUADRATIC_CHANNELS
    show_obs(c,s,HOURGLASS)
end
println("--- Q4B"); for c in QUADRATIC_CHANNELS; show_obs(c,Q4B,HOURGLASS); end
println("--- covariances Q4 hourglass")
for (i,j) in (("x2","xy"),("x2","y2"),("xy","y2"))
    println(i," ",j," ",gram_entry(i,j,Q4,HOURGLASS;order=2))
end
println("--- 6x6 curved pattern")
names=["xy","y2","x3","x2y","xy2","y3"]
for (s,f) in ((S8,CURVED_S8),(Q9,CURVED_Q9))
    z=0;nz=0
    for a in 1:6,b in a:6
        g=gram_entry(names[a],names[b],s,f;order=2)
        if iszero(g); z+=1; print("0 "); else nz+=1; end
    end
    println(s.name," zero=",z," nonzero=",nz)
end
println("--- interference")
for c in ("x2y","xy2")
    for (m,co) in leading_obstruction(c,S8,COMBINED;order=1)
        println(c," ",m," => ",co)
    end
end
g=gram_entry("x2y","x2y",S8,COMBINED;order=2)
sub=Dict(:dx=>Poly(0),:cb=>Poly(0),:ct=>Poly(0),:tt=>variable(:tb))
println("G x2y locus = ", substitute_simul(g,sub))
println("--- transition offset")
gn=gram_entry("xy","xy",T5_S,TRANSITION_OFFSET;order=2)
println("nodal: ",substitute_simul(gn,Dict(:dx=>Poly(0))))
gp=gram_entry("xy","xy",T5_S,TRANSITION_OFFSET;projection=:h1,order=2)
println("h1: ",substitute_simul(gp,Dict(:dx=>Poly(0))))
