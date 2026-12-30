
//
// Return true if we should continue iterating, false if we should stop (period found).
//

namespace HpShark::RefOrbitArithmetic {

template <class SharkFloatParams>
static __device__ void
PeriodicityChecker(cooperative_groups::grid_group &grid,
                   cooperative_groups::thread_block &block,
                   uint64_t currentLocalIteration,
                   const typename SharkFloatParams::Float *SharkRestrict cx_cast,
                   const typename SharkFloatParams::Float *SharkRestrict cy_cast,
                   typename SharkFloatParams::Float *dzdcX,
                   typename SharkFloatParams::Float *dzdcY,
                   HpSharkReferenceResults<SharkFloatParams> *SharkRestrict reference)
{
    const auto *ConstantReal = &reference->Add.C_A;
    const auto *ConstantImaginary = &reference->Add.E_B;
    const auto *Out_A_B_C = &reference->Multiply.A;
    const auto *Out_D_E = &reference->Multiply.B;
    const auto radiusY = reference->RadiusY;

    auto *gpuReferenceIters = reference->OutputIters;
    constexpr auto MaxOutputIters = HpSharkReferenceResults<SharkFloatParams>::MaxOutputIters;

    // Now lets do periodicity checking and store the results
    // Note: first iteration (current overall iteration == 0) requires Out_A_B_C
    // and Out_D_E to be initialized to 0.
    typename SharkFloatParams::Float double_zx = Out_A_B_C->ToHDRFloat<SharkFloatParams::SubType>(0);
    typename SharkFloatParams::Float double_zy = Out_D_E->ToHDRFloat<SharkFloatParams::SubType>(0);

    gpuReferenceIters[currentLocalIteration].x = double_zx;
    gpuReferenceIters[currentLocalIteration].y = double_zy;

    // x^2+2*I*x*y-y^2
    // dzdc = 2.0 * z * dzdc + real(1.0);
    // dzdc = 2.0 * (zx + zy * i) * (dzdcX + dzdcY * i) + FractalShark::HighPrecision(1.0);
    // dzdc = 2.0 * (zx * dzdcX + zx * dzdcY * i + zy * i * dzdcX + zy * i * dzdcY * i) +
    // FractalShark::HighPrecision(1.0); dzdc = 2.0 * zx * dzdcX + 2.0 * zx * dzdcY * i + 2.0 * zy * i *
    // dzdcX
    // + 2.0 * zy * i * dzdcY * i + FractalShark::HighPrecision(1.0); dzdc = 2.0 * zx * dzdcX + 2.0 * zx
    // * dzdcY * i + 2.0 * zy * i * dzdcX - 2.0 * zy * dzdcY + FractalShark::HighPrecision(1.0);
    //
    // dzdcX = 2.0 * zx * dzdcX - 2.0 * zy * dzdcY + FractalShark::HighPrecision(1.0)
    // dzdcY = 2.0 * zx * dzdcY + 2.0 * zy * dzdcX

    HdrReduce(*dzdcX);
    auto dzdcX1 = HdrAbs(*dzdcX);

    HdrReduce(*dzdcY);
    auto dzdcY1 = HdrAbs(*dzdcY);

    HdrReduce(double_zx);
    auto zxCopy1 = HdrAbs(double_zx);

    HdrReduce(double_zy);
    auto zyCopy1 = HdrAbs(double_zy);

    typename SharkFloatParams::Float n2 = HdrMaxPositiveReduced(zxCopy1, zyCopy1);

    const typename SharkFloatParams::Float HighTwo{2.0f};
    const typename SharkFloatParams::Float HighOne{1.0f};
    const typename SharkFloatParams::Float TwoFiftySix{256.0f};

    typename SharkFloatParams::Float r0 = HdrMaxPositiveReduced(dzdcX1, dzdcY1);
    auto n3 = radiusY * r0 * HighTwo;
    HdrReduce(n3);

    if (HdrCompareToBothPositiveReducedLT(n2, n3)) {
        reference->OutputIterCount = currentLocalIteration + 1;
        reference->PeriodicityStatus = PeriodicityResult::PeriodFound;
        return;
    } else {
        auto dzdcXOrig = *dzdcX;
        *dzdcX = HighTwo * (double_zx * *dzdcX - double_zy * *dzdcY) + HighOne;
        *dzdcY = HighTwo * (double_zx * *dzdcY + double_zy * dzdcXOrig);
    }

    typename SharkFloatParams::Float tempZX = double_zx + *cx_cast;
    typename SharkFloatParams::Float tempZY = double_zy + *cy_cast;
    typename SharkFloatParams::Float zn_size = tempZX * tempZX + tempZY * tempZY;

    if (HdrCompareToBothPositiveReducedGT(zn_size, TwoFiftySix)) {

        //
        // Escaped
        //

        reference->PeriodicityStatus = PeriodicityResult::Escaped;
        reference->OutputIterCount = currentLocalIteration + 1;
        return;
    }

    reference->PeriodicityStatus = PeriodicityResult::Continue;
    reference->OutputIterCount = currentLocalIteration + 1;
    return;
}

} // namespace HpShark::RefOrbitArithmetic
