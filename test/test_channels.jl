# The channel engine must reproduce the published catalogue before it is
# trusted. The expected values are the distortion Taylor coefficients of the
# first paper. Matching them is a regression against that catalogue, not an
# independent check of the untruncated finite-distortion channel.

@testset "exact rational polynomial algebra" begin
    p = 1 + dx * η + dy * ξ
    iv = inv_series(p, (:dx, :dy), 4)
    @test iszero(truncate_params(p * iv - 1, (:dx, :dy), 4))
    @test integrate_box(ξ^2 * η^2, :ξ, :η) == Poly(4 // 9)
    @test integrate_box(ξ^3, :ξ) == Poly(0)
    @test exact_divide(ξ^2 - 1, ξ - 1, :ξ) == 1 + ξ
    @test exact_divide(ξ^2 + 1, ξ - 1, :ξ) === nothing
    @test derivative(ξ^3 * η, :ξ) == 3 * ξ^2 * η
    @test substitute_simul(ξ + η, Dict(:ξ => η, :η => ξ)) == ξ + η
end

@testset "element spaces reproduce their nodes" begin
    for space in (Q4, S8, Q9, T5_S, T6_SN, T6_SE, T7_SNE)
        @test has_nodal_interpolant(space)
        # A function in the space is its own nodal interpolant.
        f = space.basis[end]
        @test iszero(f - nodal_interpolant(f, space))
    end
    @test !has_nodal_interpolant(Q4B)
    @test length(Q4B.basis) == 6
end

@testset "published hourglass catalogue" begin
    h = variable(:h)
    @test gram_entry("x2", "x2", Q4, HOURGLASS; order=2) == (h^4 / 45) * (15 + 60 * dx^2)
    @test gram_entry("xy", "xy", Q4, HOURGLASS; order=2) == (11 // 45) * h^4 * (dx^2 + dy^2)
    @test gram_entry("y2", "y2", Q4, HOURGLASS; order=2) == (h^4 / 45) * (15 + 60 * dy^2)
    @test gram_entry("x2", "x2", S8, HOURGLASS; order=4) == (16 // 45) * h^4 * dx^4
    @test gram_entry("xy", "xy", S8, HOURGLASS; order=4) == (16 // 45) * h^4 * dx^2 * dy^2
    @test gram_entry("x2y", "x2y", S8, HOURGLASS; order=2) ==
          (h^6 / 1260) * (448 * dx^2 + 27 * dy^2)
    @test gram_entry("x3", "x3", S8, HOURGLASS; order=2) == (h^6 / 420) * (21 + 105 * dx^2)
    # The complementary locus: Q9 absorbs the hourglass quadratic channels.
    @test iszero(gram_entry("x2", "x2", Q9, HOURGLASS; order=4))
    @test iszero(gram_entry("xy", "xy", Q9, HOURGLASS; order=4))
    @test gram_entry("x2y", "x2y", Q9, HOURGLASS; order=2) == (3 // 140) * h^6 * dy^2
end

@testset "published curved and tangential catalogue" begin
    h = variable(:h)
    @test gram_entry("xy", "xy", S8, CURVED_S8; order=2) ==
          h^4 * (5 * cb^2 + 4 * cb * ct + 5 * ct^2) / 70
    @test gram_entry("y2", "y2", S8, CURVED_S8; order=2) == (16 // 45) * h^4 * (cb - ct)^2
    @test gram_entry("xy", "xy", Q9, CURVED_Q9; order=2) ==
          h^4 * (9163 * cb^2 - 2464 * cb * ct + 9163 * ct^2) / 242550
    @test gram_entry("y2", "y2", Q9, CURVED_Q9; order=2) == (208 // 1575) * h^4 * (cb + ct)^2
    @test gram_entry("x3", "x3", Q9, CURVED_Q9; order=2) == h^6 * (315 + 75 * (ct - cb)) / 6300
    @test gram_entry("x2", "x2", S8, TANGENTIAL; order=2) ==
          2 * h^4 / 35 * (5 * tb^2 + 4 * tb * tt + 5 * tt^2)
    @test gram_entry("xy", "xy", S8, TANGENTIAL; order=2) == (4 // 45) * h^4 * (tb - tt)^2
    @test gram_entry("x3", "x3", S8, TANGENTIAL; order=2) ==
          (h^6 / 2520) * (126 - 77 * tb^2 - 140 * tb * tt - 77 * tt^2)
end

@testset "declared parameter actions are verified, not asserted" begin
    for fam in (HOURGLASS, CURVED_S8, CURVED_Q9, TANGENTIAL), sym in GENERATORS
        ok = check_family_action(fam, sym)
        ok === nothing || @test ok
    end
    for space in (Q4, S8, Q9), sym in GENERATORS
        @test space_is_invariant(space, sym)
    end
end

@testset "equivariance of the Gram operator" begin
    for (space, fam) in ((Q4, HOURGLASS), (S8, HOURGLASS), (S8, TANGENTIAL)),
        sym in GENERATORS
        r = check_gram_equivariance(QUADRATIC_CHANNELS, space, fam, sym; order=2)
        r === nothing || @test r[1]
    end
end

@testset "obstruction grades the pullback" begin
    # Q9 absorbs every order of the hourglass pullback of a quadratic.
    for name in QUADRATIC_CHANNELS
        @test is_reachable(name, Q9, HOURGLASS; max_order=4)
    end
    # The Wilson modes do not: the first obstruction is at order one.
    for name in QUADRATIC_CHANNELS
        f = first_obstruction(name, Q4B, HOURGLASS; max_order=4)
        @test f !== nothing
        @test f[1] == 1
    end
    # A bilinear space cannot absorb a quadratic even on the affine map.
    @test first_obstruction("x2", Q4, HOURGLASS; max_order=2)[1] == 0
end

@testset "covariance selection rule admits what the Gram entry shows" begin
    lowest(p, params, maxd) = findfirst(d -> !iszero(param_part(p, params, d)), 0:maxd)
    for (space, fam) in ((Q4, HOURGLASS), (S8, HOURGLASS), (S8, CURVED_S8), (S8, TANGENTIAL))
        for i in 1:3, j in (i + 1):3
            pred, _, _ = predicted_leading_degree(QUADRATIC_CHANNELS[i],
                                                  QUADRATIC_CHANNELS[j],
                                                  QUADRATIC_CHANNELS, fam; max_degree=4)
            g = gram_entry(QUADRATIC_CHANNELS[i], QUADRATIC_CHANNELS[j], space, fam; order=4)
            if pred === nothing
                # No admissible form at any degree forces the entry to vanish.
                @test iszero(g)
            else
                k = lowest(g, fam.params, 4)
                @test k === nothing || k - 1 >= pred
            end
        end
    end
end
